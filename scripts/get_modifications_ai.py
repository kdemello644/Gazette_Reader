# -*- coding: utf-8 -*-
"""
Pipeline acelerada para classificar publicações do Diário Oficial em:
  nova_norma | alteracao | revogacao | retificacao | prorrogacao | republicacao

Destaques de performance:
- Asyncio com concorrência limitada e backoff para 429/5xx
- Cache SQLite por hash do trecho (evita chamadas repetidas)
- Deduplicação simples (Jaccard de tokens) antes de chamar o modelo
- Recorte de texto por parágrafos com orçamento de tokens
- Parser JSON estrito + modo tolerante
- Pré-filtro opcional por regex (FAST_MODE)

Como usar (exemplo):

    import pandas as pd
    from classifier_openai_fast import filtrar_publicacoes_classificadas_openai

    df = pd.read_parquet("publicacoes.parquet")  # deve ter coluna 'content'
    out = filtrar_publicacoes_classificadas_openai(df,
            content_col="content",
            max_paragraphs=2,
            max_tokens=320,
            concurrency=8,
            fast_mode=True,
            cache_path=".cache_classificador.sqlite")
    print(out.head())

Variáveis de ambiente (recomendado):
- AZURE_OPENAI_ENDPOINT (ex.: https://<seu-endpoint>.openai.azure.com/openai/v1/)
- AZURE_OPENAI_API_KEY
- AZURE_OPENAI_DEPLOYMENT (ex.: "Phi-4-reasoning")
"""
from __future__ import annotations
import os
import re
import json
import time
import math
import sqlite3
import unicodedata
import asyncio
import hashlib
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List, Iterable

import pandas as pd

# OpenAI SDK (v1.x)
try:
    from openai import AsyncOpenAI
except Exception as _e:  # fallback: o usuário pode instalar depois
    AsyncOpenAI = None  # type: ignore

# Tokenizer opcional (melhor precisão). Se não houver, caímos no fallback por palavras.
try:
    import tiktoken  # type: ignore
except Exception:
    tiktoken = None  # type: ignore

from scripts.config import PHI_4_KEY

# ========================= CONFIG OPENAI (AZURE) =========================
ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://projectlawsearcher.services.ai.azure.com/openai/v1/")
API_KEY = os.getenv("AZURE_OPENAI_API_KEY", PHI_4_KEY)
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "Phi-4-reasoning")

# ========================= CLASSES PERMITIDAS =========================
_ALLOWED = {
    "nova_norma", "alteracao", "revogacao", "retificacao", "prorrogacao", "republicacao"
}

# ========================= REGEX/FILTERS =========================
_HINTS = {
    "republicacao": re.compile(r"\b(republicaç|republicac|republicado|republica\w*)\b", re.I),
    "retificacao": re.compile(r"\b(retificaç|retificac|retificado|corrig[ie])\b", re.I),
    "prorrogacao": re.compile(r"\b(prorrogaç|prorrogac|prorrogado|prorroga\w*)\b", re.I),
    "revogacao": re.compile(r"\b(revog|revogaç|revogac)\b", re.I),
    "alteracao": re.compile(r"\b(alteraç|alterac|alterado|modific\w*)\b", re.I),
}

# ========================= TOKENIZATION =========================

def _strip_accents(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _count_tokens(text: str, *, model_hint: str = "gpt-4o-mini") -> int:
    """Conta tokens via tiktoken quando disponível; caso contrário, aproxima por palavras*1.3."""
    if not text:
        return 0
    if tiktoken is not None:
        try:
            enc = tiktoken.get_encoding("cl100k_base")  # padrão amplo
            return len(enc.encode(text))
        except Exception:
            pass
    # fallback simples
    return max(1, int(len(text.split()) * 1.3))


def _truncate_to_token_budget(text: str, *, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if _count_tokens(text) <= max_tokens:
        return text
    # fallback por palavras em blocos, mantendo limites com margem
    words = text.split()
    lo, hi = 0, len(words)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        chunk = " ".join(words[:mid])
        if _count_tokens(chunk) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return " ".join(words[:best])


# ========================= INTRO/EXTRACTION =========================

def make_intro(text: str, *, max_paragraphs: int = 2, max_tokens: int = 320) -> str:
    """
    Junta até `max_paragraphs` parágrafos não vazios do começo do texto e
    trunca ao orçamento de `max_tokens`.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    paras: List[str] = []
    buf: List[str] = []
    for line in t.split("\n"):
        if line.strip():
            buf.append(line.strip())
        else:
            if buf:
                paras.append(" ".join(buf))
                buf = []
            if len(paras) >= max_paragraphs:
                break
    if buf and len(paras) < max_paragraphs:
        paras.append(" ".join(buf))
    snippet = "\n\n".join(paras[:max_paragraphs]).strip()
    if not snippet:
        return ""
    return _truncate_to_token_budget(snippet, max_tokens=max_tokens)


# ========================= PARSER JSON =========================
_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


def _normalize_label(label: str) -> Optional[str]:
    if not label:
        return None
    s = str(label).strip().lower()
    replacements = {
        "nova norma": "nova_norma",
        "alteração": "alteracao",
        "revogação": "revogacao",
        "retificação": "retificacao",
        "prorrogação": "prorrogacao",
        "republicação": "republicacao",
    }
    s = replacements.get(s, s)
    return s if s in _ALLOWED else None


def parse_model_json(text: str) -> Tuple[Optional[str], Optional[float], Optional[str]]:
    """Extrai (tipo, confidence, evidencia) de um JSON possivelmente cercado de texto."""
    if not isinstance(text, str) or not text.strip():
        return None, None, None
    m = _JSON_BLOCK_RE.search(text)
    candidate = text if m is None else m.group(0)
    try:
        obj = json.loads(candidate)
        tipo = _normalize_label(obj.get("tipo") or obj.get("label") or obj.get("class"))
        conf = obj.get("confidence", None)
        if isinstance(conf, (int, float)):
            conf = max(0.0, min(1.0, float(conf)))
        else:
            conf = None
        evidencia = obj.get("evidencia", None)
        return tipo, conf, evidencia
    except Exception:
        low = text.lower()
        for lab in _ALLOWED:
            if lab in low or lab.replace("_", " ") in low:
                return lab, None, None
    return None, None, None


# ========================= CACHE (SQLite) =========================
class SqliteCache:
    def __init__(self, path: str = ".cache_classificador.sqlite") -> None:
        self.path = path
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS results (
                    k TEXT PRIMARY KEY,
                    tipo TEXT,
                    confidence REAL,
                    evidencia TEXT,
                    raw TEXT,
                    ts REAL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _key(intro: str) -> str:
        h = hashlib.sha256(intro.encode("utf-8", errors="ignore")).hexdigest()
        return h

    def get(self, intro: str) -> Optional[Dict[str, Any]]:
        k = self._key(intro)
        conn = sqlite3.connect(self.path)
        try:
            cur = conn.execute("SELECT tipo, confidence, evidencia, raw FROM results WHERE k=?", (k,))
            row = cur.fetchone()
            if row:
                tipo, conf, ev, raw = row
                return {"tipo": tipo, "confidence": conf, "evidencia": ev, "raw": raw}
            return None
        finally:
            conn.close()

    def put(self, intro: str, res: Dict[str, Any]) -> None:
        k = self._key(intro)
        conn = sqlite3.connect(self.path)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO results (k, tipo, confidence, evidencia, raw, ts) VALUES (?,?,?,?,?,?)",
                (
                    k,
                    res.get("tipo"),
                    res.get("confidence"),
                    res.get("evidencia"),
                    res.get("raw"),
                    time.time(),
                ),
            )
            conn.commit()
        finally:
            conn.close()


# ========================= DEDUP SIMPLES =========================

def _tokenize(s: str) -> List[str]:
    s = _strip_accents(s.lower())
    return [t for t in re.split(r"\W+", s) if t]


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


# ========================= CLIENTE OPENAI (ASYNC) =========================
@dataclass
class OpenAISettings:
    endpoint: str = ENDPOINT
    api_key: str = API_KEY
    deployment: str = DEPLOYMENT


class ModelClient:
    def __init__(self, settings: OpenAISettings) -> None:
        if AsyncOpenAI is None:
            raise RuntimeError("openai>=1.x não está instalado. Instale 'openai' para usar o cliente assíncrono.")
        self.client = AsyncOpenAI(base_url=settings.endpoint, api_key=settings.api_key)
        self.deployment = settings.deployment

    async def classify(self, intro: str, *, use_json_mode: bool = True) -> Dict[str, Any]:
        system = (
            "Você é um classificador jurídico de publicações do Diário Oficial. "
            "Classifique o texto em EXATAMENTE UMA das classes: "
            "nova_norma, alteracao, revogacao, retificacao, prorrogacao, republicacao. "
            "Responda ONLY JSON, sem comentários."
        )
        user_prompt = (
            "Classifique o texto a seguir em EXATAMENTE UMA das classes:\n\n"
            "- nova_norma (quando é uma nova lei/ato)\n"
            "- alteracao\n- revogacao\n- retificacao\n- prorrogacao\n- republicacao\n\n"
            "Responda STRICT JSON (sem texto extra) com o formato:\n"
            "{\n  \"tipo\": \"<uma das opções acima>\",\n  \"confidence\": <número 0..1>,\n  \"evidencia\": \"<trecho curto que justifica>\"\n}\n\n"
            f"TEXTO:\n\"\"\"{intro}\"\"\""
        )
        kwargs: Dict[str, Any] = {
            "model": self.deployment,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "top_p": 1,
            "timeout": 60,
            "max_tokens": 128,
        }
        # JSON mode (quando suportado pelo endpoint)
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = await self.client.chat.completions.create(**kwargs)
        raw = resp.choices[0].message.content if resp.choices and resp.choices[0].message else ""
        tipo, conf, ev = parse_model_json(raw)
        return {"tipo": tipo, "confidence": conf, "evidencia": ev, "raw": raw}


# ========================= CLASSIFICAÇÃO COM CONTROLE DE FLUXO =========================
async def _worker_classify(
    sem: asyncio.Semaphore,
    model: ModelClient,
    intro: str,
    *,
    cache: Optional[SqliteCache],
    use_json_mode: bool,
    backoff_base: float = 0.8,
    backoff_cap: float = 6.0,
    max_retries: int = 5,
) -> Dict[str, Any]:
    # Cache hit
    if cache is not None:
        cached = cache.get(intro)
        if cached:
            return {**cached, "_source_cached": True}

    async with sem:
        attempt = 0
        while True:
            try:
                res = await model.classify(intro, use_json_mode=use_json_mode)
                if cache is not None and res.get("tipo") in _ALLOWED:
                    cache.put(intro, res)
                res["_source_cached"] = False
                return res
            except Exception as e:
                attempt += 1
                if attempt > max_retries:
                    return {"tipo": None, "confidence": None, "evidencia": None, "raw": f"<error: {e!r}>", "_source_cached": False}
                # backoff com jitter
                delay = min(backoff_cap, backoff_base * (2 ** attempt)) * (0.5 + 0.5 * os.urandom(1)[0] / 255)
                await asyncio.sleep(delay)


def _hint_label(text: str) -> Optional[str]:
    for lab, rx in _HINTS.items():
        if rx.search(text):
            return lab
    return None


@dataclass
class PipelineSettings:
    content_col: str = "content"
    max_paragraphs: int = 2
    max_tokens: int = 320  # orçamento para o intro
    concurrency: int = 8
    use_json_mode: bool = True
    fast_mode: bool = False  # ativa pré-filtro por regex
    cache_path: Optional[str] = ".cache_classificador.sqlite"
    dedup_jaccard_threshold: float = 0.92  # >= corta como duplicado


async def _classify_dataframe_async(
    df: pd.DataFrame,
    settings: PipelineSettings,
    client_settings: OpenAISettings,
) -> pd.DataFrame:
    if settings.content_col not in df.columns:
        raise ValueError(f"O DataFrame precisa conter a coluna '{settings.content_col}'.")

    # prepara cache
    cache = SqliteCache(settings.cache_path) if settings.cache_path else None

    # pré-processa intros e deduplica
    records: List[Tuple[int, str, str]] = []  # (row_idx, intro, raw_content_for_hints)
    token_sets: List[Tuple[int, set]] = []

    for idx, row in df.iterrows():
        content = row.get(settings.content_col, "") or ""
        intro = make_intro(content, max_paragraphs=settings.max_paragraphs, max_tokens=settings.max_tokens)
        if not intro:
            continue
        records.append((idx, intro, content))
        token_sets.append((idx, set(_tokenize(intro))))

    # deduplicação simples por Jaccard
    unique_indices: List[int] = []
    idx_to_rep: Dict[int, int] = {}
    for i, (idx_i, set_i) in enumerate(token_sets):
        # verifica se é muito parecido com algum representante já escolhido
        is_dup = False
        for rep_idx in unique_indices:
            set_rep = next(s for j, s in token_sets if j == rep_idx)
            if jaccard(set_i, set_rep) >= settings.dedup_jaccard_threshold:
                idx_to_rep[idx_i] = rep_idx
                is_dup = True
                break
        if not is_dup:
            unique_indices.append(idx_i)
            idx_to_rep[idx_i] = idx_i

    # mapa idx -> intro/content
    idx_to_intro: Dict[int, str] = {idx: intro for idx, intro, _ in records}
    idx_to_content: Dict[int, str] = {idx: content for idx, _, content in records}

    # tarefas assíncronas
    sem = asyncio.Semaphore(max(1, settings.concurrency))
    model = ModelClient(client_settings)

    tasks: Dict[int, asyncio.Task] = {}
    for idx in unique_indices:
        intro = idx_to_intro[idx]
        # chama modelo
        tasks[idx] = asyncio.create_task(_worker_classify(
            sem, model, intro, cache=cache, use_json_mode=settings.use_json_mode
        ))

    # coleta resultados
    results: Dict[int, Dict[str, Any]] = {}
    for idx, task in tasks.items():
        results[idx] = await task

    # propaga para duplicados
    for idx, rep in idx_to_rep.items():
        if idx not in results and rep in results:
            results[idx] = results[rep]

    # monta saída
    base_cols = list(df.columns) + [
        "classificacao", "classificacao_confidence", "classificacao_evidencia", "model_raw", "source_cached", "dup_rep_idx"
    ]
    out_rows: List[Dict[str, Any]] = []

    for idx in df.index:
        if idx not in results:
            continue
        res = results[idx]
        if res.get("tipo") in _ALLOWED:
            rec = dict(df.loc[idx])
            rec["classificacao"] = res.get("tipo")
            rec["classificacao_confidence"] = res.get("confidence")
            rec["classificacao_evidencia"] = res.get("evidencia")
            rec["model_raw"] = res.get("raw")
            rec["source_cached"] = bool(res.get("_source_cached"))
            rec["dup_rep_idx"] = idx_to_rep.get(idx, idx)
            out_rows.append(rec)

    if not out_rows:
        return pd.DataFrame(columns=base_cols)
    return pd.DataFrame(out_rows, columns=base_cols)


# ========================= WRAPPER SÍNCRONO =========================
async def async_filtrar_publicacoes_classificadas_openai(
    df: pd.DataFrame,
    *,
    content_col: str = "content",
    max_paragraphs: int = 2,
    max_tokens: int = 320,
    client_endpoint: str = ENDPOINT,
    client_api_key: str = API_KEY,
    client_deployment: str = DEPLOYMENT,
    concurrency: int = 8,
    fast_mode: bool = False,
    use_json_mode: bool = True,
    cache_path: Optional[str] = ".cache_classificador.sqlite",
    dedup_jaccard_threshold: float = 0.92,
) -> pd.DataFrame:
    """Versão 100% assíncrona (use **await** em notebooks/ambientes com event loop)."""
    settings = PipelineSettings(
        content_col=content_col,
        max_paragraphs=max_paragraphs,
        max_tokens=max_tokens,
        concurrency=concurrency,
        use_json_mode=use_json_mode,
        fast_mode=fast_mode,
        cache_path=cache_path,
        dedup_jaccard_threshold=dedup_jaccard_threshold,
    )
    client_settings = OpenAISettings(
        endpoint=client_endpoint,
        api_key=client_api_key,
        deployment=client_deployment,
    )
    return await _classify_dataframe_async(df, settings, client_settings)


def filtrar_publicacoes_classificadas_openai(
    df: pd.DataFrame,
    *,
    content_col: str = "content",
    max_paragraphs: int = 2,
    max_tokens: int = 320,
    client_endpoint: str = ENDPOINT,
    client_api_key: str = API_KEY,
    client_deployment: str = DEPLOYMENT,
    concurrency: int = 8,
    fast_mode: bool = False,
    use_json_mode: bool = True,
    cache_path: Optional[str] = ".cache_classificador.sqlite",
    dedup_jaccard_threshold: float = 0.92,
) -> pd.DataFrame:
    """
    Wrapper síncrono **compatível com notebooks**: se já houver event loop rodando,
    executa a coroutine em um **novo loop em thread separada**; caso contrário,
    usa `asyncio.run` normalmente.
    """
    settings = PipelineSettings(
        content_col=content_col,
        max_paragraphs=max_paragraphs,
        max_tokens=max_tokens,
        concurrency=concurrency,
        use_json_mode=use_json_mode,
        fast_mode=fast_mode,
        cache_path=cache_path,
        dedup_jaccard_threshold=dedup_jaccard_threshold,
    )
    client_settings = OpenAISettings(
        endpoint=client_endpoint,
        api_key=client_api_key,
        deployment=client_deployment,
    )

    coro_factory = lambda: _classify_dataframe_async(df, settings, client_settings)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # Não há loop → caminho normal
        return asyncio.run(coro_factory())
    else:
        # Já existe loop (Jupyter/Colab/etc.) → roda em nova thread com novo loop
        from threading import Thread
        result_holder: Dict[str, Any] = {}
        exc_holder: Dict[str, BaseException] = {}

        def _runner():
            try:
                new_loop = asyncio.new_event_loop()
                try:
                    asyncio.set_event_loop(new_loop)
                    res = new_loop.run_until_complete(coro_factory())
                    result_holder["res"] = res
                finally:
                    new_loop.close()
            except BaseException as e:
                exc_holder["exc"] = e

        t = Thread(target=_runner, daemon=True)
        t.start()
        t.join()
        if "exc" in exc_holder:
            raise exc_holder["exc"]
        return result_holder.get("res")


# ========================= MAIN (exemplo manual) =========================
if __name__ == "__main__":
    # Exemplo rápido (descomentando):
    # import pandas as pd
    # df = pd.DataFrame({"content": [
    #     "REPUBLICAÇÃO: Fica republicado o decreto 123...",
    #     "RETIFICAÇÃO: Corrige-se o art. 3º da Portaria...",
    #     "Fica prorrogado o prazo de vigência...",
    #     "Cria-se a Lei nº 9.999 de...",
    # ]})
    # out = filtrar_publicacoes_classificadas_openai(df, fast_mode=True, concurrency=8)
    # print(out)
    pass

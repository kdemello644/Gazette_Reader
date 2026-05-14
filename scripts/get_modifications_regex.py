# -*- coding: utf-8 -*-
import re
import pandas as pd
import unicodedata
from typing import List, Dict, Tuple, Optional

# --- fuzzy (RapidFuzz se disponível; fallback em difflib) ---
try:
    from rapidfuzz import fuzz
    _HAS_RAPID = True
except Exception:
    import difflib
    _HAS_RAPID = False

# ---------------- normalização / tokenização ----------------
def _strip_accents(s: str) -> str:
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)

def _norm_text(s: str) -> str:
    return _strip_accents(s).lower()

def _tokens(s: str) -> List[str]:
    return _WORD_RE.findall(_norm_text(s))

# ---------------- recorte rápido do content ----------------
def _first_paragraphs_max_words(text: str, *, max_paragraphs: int = 2, max_words: int = 100) -> str:
    """
    Pega até 2 parágrafos não-vazios do início e limita a 100 palavras.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras, buf = [], []
    for line in text.split("\n"):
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
    snippet = "\n\n".join(paras[:max_paragraphs])
    # limita a 100 palavras
    words = snippet.split()
    if len(words) > max_words:
        snippet = " ".join(words[:max_words])
    return snippet

# ---------------- fuzzy helpers ----------------
def _token_ratio(a: str, b: str) -> int:
    if _HAS_RAPID:
        return fuzz.ratio(a, b)
    return int(100 * difflib.SequenceMatcher(None, a, b).ratio())

def _contains_fuzzy_tokens(tokens: List[str], phrase: str, *, thr: int = 90) -> bool:
    """
    Verifica se todos os tokens relevantes de `phrase` aparecem no texto
    com similaridade >= thr (palavra por palavra). Usa tokens únicos p/ acelerar.
    """
    stop = {"de","da","do","das","dos","a","o","as","os","e","em","para","por","no","na","nos","nas","ao","à","às","aos"}
    phrase_toks = [t for t in _tokens(phrase) if t not in stop]
    if not phrase_toks:
        return False
    # dedup tokens do texto para reduzir comparações
    uniq_tokens = list(dict.fromkeys(tokens))
    for pt in phrase_toks:
        ok = False
        # filtro grosso por tamanho acelera
        min_len = max(1, len(pt) - max(2, len(pt)//2))
        max_len = len(pt) + max(2, len(pt)//2)
        for tt in uniq_tokens:
            L = len(tt)
            if L < min_len or L > max_len:
                continue
            if _token_ratio(tt, pt) >= thr:
                ok = True
                break
        if not ok:
            return False
    return True

# ---------------- categorias (ordem = prioridade) ----------------
# Se bater numa categoria, para imediatamente (apenas UM tipo por linha).
CATEGORIES: List[Tuple[str, Dict]] = [
    ("errata", {
        "regex": r"\berrata(s)?\b",
        "phrases": ["errata"],
    }),
    ("retificacao", {
        "regex": r"\bretifica(?:c?[aã]o)?\b|\bretifica-se\b|\bretificam-se\b|\bcorre[cç][aã]o\b|\bcorrig(?:e|em|iu|iram|ir-se)\b",
        "phrases": ["retificação", "retificacao", "corrigir", "correção", "correcao"],
    }),
    ("republicacao", {
        "regex": r"\brepublica(?:c?[aã]o)?\b|\brepublica-se\b|\brepublicam-se\b|\brepublicad[oa]s?\b",
        "phrases": ["republicação", "republicacao"],
    }),
    ("prorrogacao", {
        "regex": r"\bprorrog(?:a[cç][aã]o|a)?\b|\bprorroga-se\b|\bprorrogam-se\b|\bprorrogad[oa]s?\b|\bestende o prazo\b",
        "phrases": ["prorrogação do prazo", "prorrogacao do prazo", "prorrogar"],
    }),
    ("revogacao", {
        "regex": r"\brevoga(?:c?[aã]o)?\b|\brevoga-se\b|\brevogam-se\b|\brevogad[oa]s?\b",
        "phrases": ["revogação", "revogacao", "revogar"],
    }),
    ("alteracao", {
        "regex": r"\baltera(?:c?[aã]o)?\b|\bmodifica(?:c?[aã]o)?\b|\bmuda (?:a )?redac[aã]o\b|\bda nova redac[aã]o\b|\bacrescenta(?:-se)?\b|\binclui(?:-se)?\b|\brenumera(?:-se)?\b",
        "phrases": ["alteração", "alteracao", "modificação", "mudança de redação", "nova redação", "acréscimo", "inclusão", "renumeração"],
    }),
    # nova norma (nova lei/ato): verbo de criação + substantivo normativo próximos
    ("nova_norma", {
        "regex": r"(institui(?:-se)?|cria(?:-se)?|disp[oó]e sobre|estabelece|aprova(?:c[aã]o)?|regulamenta|decreta|promulga).{0,100}"
                 r"(lei(?: complementar)?|decreto(?:-lei)?|portaria|resolu[cç][aã]o|instru[cç][aã]o normativa|instru[cç][aã]o|edital|ato|ordem de servi[cç]o|delibera[cç][aã]o|emenda constitucional)"
                 r"|"
                 r"(lei(?: complementar)?|decreto(?:-lei)?|portaria|resolu[cç][aã]o|instru[cç][aã]o normativa|instru[cç][aã]o|edital|ato|ordem de servi[cç]o|delibera[cç][aã]o|emenda constitucional).{0,100}"
                 r"(institui(?:-se)?|cria(?:-se)?|disp[oó]e sobre|estabelece|aprova(?:c[aã]o)?|regulamenta|decreta|promulga)",
        "phrases": [
            "institui lei", "cria lei", "dispõe sobre lei", "aprova lei", "regulamenta lei",
            "institui decreto", "cria decreto", "aprova resolução", "institui portaria", "promulga lei",
        ],
    }),
]

_COMPILED = [(name, re.compile(desc["regex"], re.IGNORECASE | re.DOTALL), desc["phrases"]) for name, desc in CATEGORIES]

def _first_match_span(rgx: re.Pattern, text: str) -> Optional[Tuple[int,int]]:
    m = rgx.search(text)
    return (m.start(), m.end()) if m else None

def _snippet(text: str, span: Tuple[int,int], pad: int = 50) -> str:
    s, e = span
    a = max(0, s - pad)
    b = min(len(text), e + pad)
    return text[a:b].strip()

# ---------------- FUNÇÃO PRINCIPAL (rápida e 1 tipo só) ----------------
def filtrar_normas_content_fast(
    df: pd.DataFrame,
    *,
    content_col: str = "content",
    fuzzy_threshold_token: int = 90,
    max_paragraphs: int = 2,
    max_words: int = 100
) -> pd.DataFrame:
    """
    Lê SOMENTE `content`, usa um recorte curto (2 parágrafos ou 100 palavras),
    detecta EXATAMENTE UM tipo por linha (para no primeiro match) e
    RETORNA APENAS as linhas classificadas, com colunas extras:
      - tipo_detectado
      - evidencia (trecho do match no texto normalizado)
    """
    if content_col not in df.columns:
        raise ValueError(f"O DataFrame precisa conter a coluna '{content_col}'.")

    out_rows: List[Dict] = []

    for idx, row in df.iterrows():
        content_raw = row.get(content_col, "") or ""
        snippet_raw = _first_paragraphs_max_words(content_raw, max_paragraphs=max_paragraphs, max_words=max_words)
        if not snippet_raw:
            continue

        text_norm = _norm_text(snippet_raw)
        # tokens p/ fuzzy
        toks = _tokens(text_norm)

        tipo_found: Optional[str] = None
        span_found: Optional[Tuple[int,int]] = None

        # percorre categorias e para no primeiro match (regex > fuzzy)
        for name, rgx, phrases in _COMPILED:
            sp = _first_match_span(rgx, text_norm)
            if sp:
                tipo_found, span_found = name, sp
                break
            # tenta fuzzy apenas se regex não encontrou
            if phrases:
                for phr in phrases:
                    if _contains_fuzzy_tokens(toks, phr, thr=fuzzy_threshold_token):
                        # gera span aproximado (usa 1º token da frase se existir)
                        phr_toks = _tokens(phr)
                        if phr_toks:
                            pos = text_norm.find(phr_toks[0])
                            if pos < 0:
                                pos = 0
                        else:
                            pos = 0
                        sp = (pos, min(len(text_norm), pos + max(30, len(phr))))
                        tipo_found, span_found = name, sp
                        break
            if tipo_found:
                break

        if tipo_found:
            rec = dict(row)
            rec["tipo_detectado"] = tipo_found
            rec["evidencia"] = _snippet(text_norm, span_found or (0, min(60, len(text_norm))))
            out_rows.append(rec)

    if not out_rows:
        return pd.DataFrame(columns=list(df.columns) + ["tipo_detectado", "evidencia"])

    return pd.DataFrame(out_rows, columns=list(df.columns) + ["tipo_detectado", "evidencia"])

# ---------------- exemplo de uso ----------------
if __name__ == "__main__":
    # df = pd.read_parquet("publicacoes.parquet")  # precisa ter 'content'
    # df_filtrado = filtrar_normas_content_fast(df)
    # print(df_filtrado[["tipo_detectado","evidencia"]].head(10))
    pass

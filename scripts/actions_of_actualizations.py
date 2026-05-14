# -*- coding: utf-8 -*-
import os
import re
import json
from datetime import date, datetime
from typing import List, Dict, Optional, Tuple
from textwrap import fill

# Se você usa um módulo de config, mantenha esta importação; caso não tenha, remova-a.
try:
    from scripts.config import GPT_4O_KEY
except Exception:
    GPT_4O_KEY = None

# ================
# Azure OpenAI (GPT)
# ================
try:
    from openai import AzureOpenAI
except Exception:
    AzureOpenAI = None

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://projectlawsearcher.cognitiveservices.azure.com/")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o_for_analysis")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY") or os.getenv("OPENAI_API_KEY") or GPT_4O_KEY

_client = None
def _get_client():
    global _client
    if _client is None:
        if AzureOpenAI is None:
            raise RuntimeError("Pacote 'openai' (AzureOpenAI) não disponível. Instale e configure.")
        _client = AzureOpenAI(
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_key=AZURE_OPENAI_KEY,
        )
    return _client

def _gpt_chat_json(system_prompt: str, user_prompt: str, *, max_tokens: int = 2048, temperature: float = 0.2) -> Dict:
    """
    Chama o Azure OpenAI e tenta retornar JSON.
    Se o modelo não devolver JSON válido, retorna {}.
    """
    client = _get_client()
    resp = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=1.0,
        model=AZURE_OPENAI_DEPLOYMENT,
    )
    content = resp.choices[0].message.content if resp and resp.choices else ""
    if not content:
        return {}
    try:
        return json.loads(content)
    except Exception:
        m = re.search(r"\{[\s\S]+\}", content)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {}

# =========================
# Regex e utilitários gerais
# =========================

# Verbos/âncoras por ação
RE_TOK_RETIF = re.compile(r'\b(retifica(m|-se)?|retifica[cç][aã]o|errata)\b', re.IGNORECASE)
RE_TOK_REPUB = re.compile(r'\b(republica(m|-se)?|republica[cç][aã]o)\b', re.IGNORECASE)
RE_TOK_PRORR = re.compile(r'\b(prorrog(a|a[cç][aã]o)|prorroga-se|fica prorrogado)\b', re.IGNORECASE)
RE_TOK_REVOG = re.compile(r'\b(revoga(m|-se)?|revoga[cç][aã]o|revogam-se)\b', re.IGNORECASE)
RE_TOK_ALTER = re.compile(r'\b(altera(m|-se)?|altera[cç][aã]o|nova\s+reda[cç][aã]o|passa\s+a\s+vigorar)\b', re.IGNORECASE)

# Dispositivos (para mapear blocos)
RE_DISPOSITIVO = re.compile(
    r'\b(art\.?\s*\d+[A-Za-zº°]?\b|§\s*\d+\b|inciso\s+[IVXLCDM]+\b|al[ií]nea\s+[a-z]\b)',
    re.IGNORECASE
)

# Datas
RE_DATA_ANY = re.compile(r'\b(\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2})\b')
RE_DATA_TEXTUAL = re.compile(
    r'\b(\d{1,2})\s+de\s+(janeiro|fevereiro|mar[cç]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)\s+de\s+(\d{4})\b',
    re.IGNORECASE
)
MESES = {
    'janeiro': '01','fevereiro':'02','março':'03','marco':'03','abril':'04','maio':'05',
    'junho':'06','julho':'07','agosto':'08','setembro':'09','outubro':'10','novembro':'11','dezembro':'12'
}

def _norm_date(s: str) -> Optional[str]:
    """Normaliza DD/MM/YYYY ou '30 de setembro de 2025' para YYYY-MM-DD."""
    if not s:
        return None
    s = s.strip()
    m = re.match(r'^(\d{1,2})/(\d{1,2})/(\d{2,4})$', s)
    if m:
        d, mo, y = m.groups()
        if len(y) == 2:
            y = '20' + y
        return f"{y.zfill(4)}-{mo.zfill(2)}-{d.zfill(2)}"
    m2 = RE_DATA_TEXTUAL.search(s)
    if m2:
        d, mes, y = m2.groups()
        mes_num = MESES.get(mes.lower().replace('ç','c'), None)
        if mes_num:
            return f"{y}-{mes_num}-{str(d).zfill(2)}"
    if re.match(r'^\d{4}-\d{2}-\d{2}$', s):
        return s
    m3 = RE_DATA_ANY.search(s)
    if m3:
        return _norm_date(m3.group(1))
    return None

def _hoje_iso() -> str:
    # Se quiser “fixar” o hoje, substitua aqui por '2025-09-26'
    return date.today().isoformat()

def _data_eh_passada(iso: Optional[str]) -> bool:
    if not iso:
        return False
    try:
        return iso < _hoje_iso()
    except Exception:
        return False

def _limpar_boilerplate_do(texto: str) -> str:
    """Remove linhas típicas de cabeçalho/rodapé/avisos de DO e ruído conhecido."""
    if not isinstance(texto, str):
        return ""
    linhas = []
    for lin in texto.splitlines():
        l = lin.strip()
        if not l:
            linhas.append(lin)
            continue
        if any(x in l.lower() for x in [
            'diário oficial', 'diario oficial', 'imprensa oficial',
            'secretaria de', 'seção', 'publicado em', 'poder executivo'
        ]):
            if len(l) < 120:  # um pouco mais seletivo
                continue
        linhas.append(lin)
    return "\n".join(linhas).strip()

def _extrair_ementa(titulo: str, conteudo: str) -> str:
    if titulo and len(titulo.strip()) > 5:
        return titulo.strip()
    for lin in conteudo.splitlines():
        if len(lin.strip()) > 20:
            return lin.strip()
    return (conteudo or "").strip()[:200]

def _normalizar_texto(texto: str) -> str:
    return _limpar_boilerplate_do(texto or "")

def _coletar_dispositivos(texto: str) -> List[str]:
    return [m.group(0) for m in RE_DISPOSITIVO.finditer(texto or "")]

def _find_blocks_by_dispositivo(texto: str) -> Dict[str, Tuple[int, int]]:
    """
    Indexa blocos por dispositivo (ex.: 'Art. 1º' → (start_idx, end_idx do bloco)).
    """
    spans = {}
    matches = list(RE_DISPOSITIVO.finditer(texto or ""))
    if not matches:
        return spans
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i+1].start() if i+1 < len(matches) else len(texto)
        key = m.group(0)
        key_norm = re.sub(r'\s+', ' ', key.strip().lower())
        spans[key_norm] = (start, end)
    return spans

def _substituir_bloco(texto: str, alvo_span: Tuple[int, int], novo_conteudo: str) -> str:
    a, b = alvo_span
    return (texto[:a] + novo_conteudo.rstrip() + "\n" + texto[b:]).strip()

def _normalizar_espacos(s: str) -> str:
    return re.sub(r'\s+', ' ', (s or '').strip())

# =========================
# Referência normativa (ROBUSTA)
# =========================

# TIPOS (protege "MP" de colar com MPO etc.)
RE_TIPO_BASE = r'(?:Lei(?:\s+Complementar)?|Decreto|Portaria|Resolu[cç][aã]o|Instru[cç][aã]o|Medida\s+Provis[oó]ria|MP(?![A-Za-z]))'

# Ex.: "Portaria de Pessoal SETEC/SOF/MPO Nº 628, de 30 de agosto de 2024"
RE_NORMA_COMPLETA = re.compile(
    rf'\b(?P<tipo>{RE_TIPO_BASE})\b'
    r'(?P<qualif>(?:\s+(?:de|da|do|dos|das)\s+[A-Za-zÀ-ÿ0-9/.\-]+){0,8})?\s*'
    r',?\s*(?:n[ºo°]\s*\.?\s*|n\s*º\s*|n\.)?\s*'
    r'(?P<num>\d{1,6}(?:[./-]\d{1,4})?)'
    r'(?P<dataparte>(?:,\s+de\s+\d{1,2}\s+de\s+[A-Za-zçáéíóúãõâêô]+\s+de\s+\d{4})?)',
    re.IGNORECASE
)

# Fallback: "Portaria 55/2023" (sem “nº”)
RE_NORMA_SEM_NO = re.compile(
    rf'\b(?P<tipo>{RE_TIPO_BASE})\s+(?P<num>\d{{1,6}}(?:/\d{{2,4}})?)',
    re.IGNORECASE
)

# Fallback derradeiro (bem permissivo)
RE_TIPO_NUM = re.compile(
    rf'\b({RE_TIPO_BASE})\s*n?[ºo.]?\s*([\w\-./]+)',
    re.IGNORECASE
)

def _listar_referencias_norma(texto: str) -> List[str]:
    """Lista referências normativas completas no texto (preferindo RE_NORMA_COMPLETA)."""
    if not texto:
        return []
    refs = []
    seen = set()

    for m in RE_NORMA_COMPLETA.finditer(texto):
        ref = _normalizar_espacos(texto[m.start():m.end()])
        if ref not in seen:
            seen.add(ref); refs.append(ref)

    if not refs:
        for m in RE_NORMA_SEM_NO.finditer(texto):
            ref = _normalizar_espacos(texto[m.start():m.end()])
            if ref not in seen:
                seen.add(ref); refs.append(ref)

    if not refs:
        for m in RE_TIPO_NUM.finditer(texto):
            ref = _normalizar_espacos(m.group(0))
            if ref not in seen:
                seen.add(ref); refs.append(ref)

    return refs

def _melhor_referencia_perto_de(texto: str, prefer_pos: Optional[int]) -> Optional[Tuple[str, int, int]]:
    """Escolhe a referência mais próxima de prefer_pos; devolve (ref, start, end)."""
    candidatos = []
    for m in RE_NORMA_COMPLETA.finditer(texto):
        candidatos.append( (texto[m.start():m.end()], m.start(), m.end()) )
    if not candidatos:
        for m in RE_NORMA_SEM_NO.finditer(texto):
            candidatos.append( (texto[m.start():m.end()], m.start(), m.end()) )
    if not candidatos:
        for m in RE_TIPO_NUM.finditer(texto):
            candidatos.append( (m.group(0), m.start(), m.end()) )

    if not candidatos:
        return None

    if prefer_pos is None:
        return candidatos[0]

    best = min(candidatos, key=lambda t: abs(t[1] - prefer_pos))
    return best

_VERB_BY_ACTION = {
    "alteracao": RE_TOK_ALTER,
    "revogacao": RE_TOK_REVOG,
    "retificacao": RE_TOK_RETIF,
    "prorrogacao": RE_TOK_PRORR,
    "republicacao": RE_TOK_REPUB,
    "nova_norma": RE_TOK_ALTER,  # fallback neutro
}

def _inferir_alvo_norma(acao: str, titulo: str, conteudo: str) -> Dict:
    """
    Identifica a referência de norma/ato a ser modificada, com evidência (trecho exato) e fonte.
    """
    txt_tit = titulo or ""
    txt_con = conteudo or ""
    txt = (txt_tit + "\n" + txt_con).strip()
    if not txt:
        return {"norma_ref": None, "evidencia": None, "fonte": None}

    verb_re = _VERB_BY_ACTION.get(acao, None)
    verb_pos = None
    if verb_re:
        mverb = verb_re.search(txt)
        if mverb:
            verb_pos = mverb.start()

    best = _melhor_referencia_perto_de(txt, verb_pos)
    if best:
        ref, a, b = best
        ref_norm = _normalizar_espacos(ref)
        evid = _normalizar_espacos(txt[a:b])
        fonte = "titulo" if a < len(txt_tit) else "conteudo"
        return {"norma_ref": ref_norm, "evidencia": evid, "fonte": fonte}

    # fallback: primeira referência no título, depois no conteúdo
    refs_titulo = _listar_referencias_norma(txt_tit)
    if refs_titulo:
        ref_norm = refs_titulo[0]
        return {"norma_ref": ref_norm, "evidencia": ref_norm, "fonte": "titulo"}
    refs_conteudo = _listar_referencias_norma(txt_con)
    if refs_conteudo:
        ref_norm = refs_conteudo[0]
        return {"norma_ref": ref_norm, "evidencia": ref_norm, "fonte": "conteudo"}

    return {"norma_ref": None, "evidencia": None, "fonte": None}

# =========================
# HELPERS: GPT prompts
# =========================

def resolver_alteracao_com_modelo(titulo: str, conteudo: str, texto_vigente: str) -> List[Dict]:
    system = """Você é um assistente jurídico que interpreta publicações de Diário Oficial.
Extraia alterações de redação de dispositivos (art., §, incisos, alíneas) e retorne apenas JSON válido."""
    user = f"""
Título do ato:
{titulo}

Texto da publicação (contendo a alteração):
{conteudo}

Texto vigente (base para aplicação):
{texto_vigente}

Tarefa:
1) Identifique cada dispositivo alterado.
2) Extraia o texto da NOVA REDAÇÃO limpo.
3) Indique se a substituição é "total" (todo o dispositivo) ou "parcial".
4) Para substituições parciais, informe "expressao_antiga" e "expressao_nova".
5) Sempre identifique claramente a NORMA ALVO pelo título completo encontrado no texto.

Retorne JSON:
{{
  "norma_alvo": "...",
  "alteracoes": [
    {{
      "dispositivo": "art. 1º",
      "tipo_aplicacao": "total|parcial",
      "texto_novo": "...",
      "expressao_antiga": "...",
      "expressao_nova": "...",
      "confianca": 0.0
    }}
  ]
}}
"""
    data = _gpt_chat_json(system, user, max_tokens=2048, temperature=0.1)
    return data.get("alteracoes", []) if isinstance(data, dict) else []

def resolver_revogacao_com_modelo(titulo: str, conteudo: str, texto_vigente: str) -> Dict:
    system = "Você identifica revogações em atos oficiais e retorna JSON válido."
    user = f"""
Ato: {titulo}

Publicação:
{conteudo}

Texto vigente (para contexto):
{texto_vigente}

Tarefa:
- Dizer se a revogação é expressa ou tácita.
- Dizer se é total ou parcial.
- Listar alvos: norma(s) e, se houver, dispositivos.
- Indicar a NORMA ALVO principal (título completo).

JSON:
{{
  "forma": "expressa|tacita",
  "escopo": "total|parcial|indefinido",
  "norma_alvo": "...",
  "alvos": [
    {{ "norma_ref": "Lei 123/2020", "dispositivos": ["art. 1º", "art. 2º"] }}
  ],
  "confianca": 0.0
}}
"""
    data = _gpt_chat_json(system, user, max_tokens=1024, temperature=0.1)
    return data if isinstance(data, dict) else {}

def resolver_retificacao_com_modelo(conteudo: str, texto_alvo: str) -> List[Dict]:
    system = "Você extrai pares 'onde se lê' → 'leia-se' (ou equivalentes) e retorna JSON válido."
    user = f"""
Publicação (retificação):
{conteudo}

Texto alvo (antes da correção):
{texto_alvo}

Tarefa:
Liste correções seguras com menor trecho necessário e indique a NORMA ALVO (título completo) quando possível.

JSON:
{{ "norma_alvo": "...", "correcoes": [ {{ "onde_se_le": "...", "leia_se": "...", "confianca": 0.0 }} ] }}
"""
    data = _gpt_chat_json(system, user, max_tokens=1024, temperature=0.1)
    return data.get("correcoes", []) if isinstance(data, dict) else []

def resolver_prorrogacao_com_modelo(conteudo: str) -> Dict:
    system = "Você extrai nova data de prorrogação de vigência/prazo em atos oficiais e retorna JSON válido."
    user = f"""
Publicação:
{conteudo}

Tarefa:
- Identifique a nova data (responda em YYYY-MM-DD).
- Indique a NORMA/DISPOSITIVO alvo pelo título completo, quando possível.
- Indique se deve substituir uma data existente ou apenas registrar nota.

JSON:
{{ "norma_alvo": "...", "nova_data_iso": "YYYY-MM-DD", "alvo": {{ "norma_ref": null, "dispositivo": null }}, "modo": "substituicao|nota", "confianca": 0.0 }}
"""
    data = _gpt_chat_json(system, user, max_tokens=512, temperature=0.1)
    return data if isinstance(data, dict) else {}

def resolver_republicacao_com_modelo(conteudo: str, texto_vigente: str) -> Dict:
    system = "Você determina escopo de republicação (integral/parcial) e o bloco a republicar; retorne JSON."
    user = f"""
Publicação:
{conteudo}

Texto vigente (para mescla):
{texto_vigente}

Tarefa:
- Dizer se a republicação é integral ou parcial.
- Se parcial, indicar alvo (nível/nós) e fornecer o texto consolidado do(s) bloco(s).
- Indicar a NORMA ALVO (título completo).

JSON:
{{
  "escopo": "integral|parcial",
  "norma_alvo": "...",
  "alvo": {{ "nivel": "artigo|anexo|ementa|...", "ids": ["art. 1º"] }},
  "texto_para_republicar": "...",
  "motivo": null,
  "confianca": 0.0
}}
"""
    data = _gpt_chat_json(system, user, max_tokens=2048, temperature=0.1)
    return data if isinstance(data, dict) else {}

# =========================
# Funções por AÇÃO (MODO INSTRUÇÕES + MODO PATCH)
# =========================

def processar_nova_norma(titulo: str, conteudo: str, texto_vigente_anterior: Optional[str] = None) -> Dict:
    limpo = _normalizar_texto(conteudo or "")
    linhas_filtradas = [lin for lin in limpo.splitlines() if not (RE_TOK_RETIF.search(lin) or RE_TOK_REPUB.search(lin))]
    corpo = "\n".join(linhas_filtradas).strip()
    ementa = _extrair_ementa(titulo, corpo)

    alvo = _inferir_alvo_norma("nova_norma", titulo, conteudo)
    alvos_normas_pub = _listar_referencias_norma(titulo + "\n" + conteudo)

    return {
        "acao": "nova_norma",
        "modo": "instrucoes",
        "alvo": alvo,
        "instrucoes": [
            {
                "operacao": "publicar_inteiro_teor",
                "norma_ref": alvo.get("norma_ref"),
                "texto": corpo,
                "ementa": ementa
            }
        ],
        "texto_publicavel": corpo,
        "auditoria": {
            "alvos_normas_pub": alvos_normas_pub,
            "evidencia_alvo": alvo.get("evidencia"),
            "fonte_alvo": alvo.get("fonte"),
            "dispositivos_detectados": _coletar_dispositivos(corpo),
        },
        "todo_review": alvo.get("norma_ref") is None
    }

def processar_alteracao(titulo: str, conteudo: str, texto_vigente_anterior: Optional[str]) -> Dict:
    pub = _normalizar_texto(conteudo or "")
    alvo = _inferir_alvo_norma("alteracao", titulo, conteudo)
    alvos_normas_pub = _listar_referencias_norma(titulo + "\n" + conteudo)

    # ---------- MODO INSTRUÇÕES ----------
    if not texto_vigente_anterior or not str(texto_vigente_anterior).strip():
        instrucoes = []
        marcadores = [r'passa\s+a\s+vigorar\s+com\s+a\s+seguinte\s+reda[cç][aã]o', r'nova\s+reda[cç][aã]o']
        RE_MARC = re.compile('|'.join(marcadores), re.IGNORECASE)
        dispositivos_pub = list(RE_DISPOSITIVO.finditer(pub))
        for idx, m in enumerate(dispositivos_pub):
            disp_label = _normalizar_espacos(m.group(0).lower())
            start = m.end()
            m_marc = RE_MARC.search(pub, pos=start)
            if not m_marc:
                continue
            start_red = m_marc.end()
            end_red = dispositivos_pub[idx+1].start() if idx+1 < len(dispositivos_pub) else len(pub)
            novo_trecho = pub[start_red:end_red].strip()
            if len(novo_trecho) >= 5:
                instrucoes.append({
                    "operacao": "substituir_dispositivo_total",
                    "norma_ref": alvo.get("norma_ref"),
                    "dispositivo": disp_label,
                    "texto_novo": novo_trecho
                })

        difusas = []
        difusa_pat = re.compile(
            r'(substitui\s*-?\s*se|fica\s+substitu[ií]da)\s+a?\s*express[aã]o\s+[“"\'“](.+?)[”"\'”]\s+por\s+[“"\'“](.+?)[”"\'”]',
            re.IGNORECASE
        )
        for m in difusa_pat.finditer(pub):
            x = m.group(2).strip(); y = m.group(3).strip()
            difusas.append({
                "operacao": "substituir_expressao",
                "norma_ref": alvo.get("norma_ref"),
                "expressao_antiga": x,
                "expressao_nova": y
            })

        if not instrucoes and not difusas:
            try:
                sugestoes = resolver_alteracao_com_modelo(titulo, pub, "")
                for s in sugestoes:
                    disp = _normalizar_espacos((s.get("dispositivo") or "").lower())
                    tip = (s.get("tipo_aplicacao") or "").strip().lower()
                    if tip == "total" and s.get("texto_novo"):
                        instrucoes.append({
                            "operacao": "substituir_dispositivo_total",
                            "norma_ref": alvo.get("norma_ref"),
                            "dispositivo": disp,
                            "texto_novo": s["texto_novo"].strip(),
                            "via": "gpt", "confianca": s.get("confianca")
                        })
                    elif tip == "parcial" and s.get("expressao_antiga") and s.get("expressao_nova"):
                        difusas.append({
                            "operacao": "substituir_expressao",
                            "norma_ref": alvo.get("norma_ref"),
                            "expressao_antiga": s["expressao_antiga"].strip(),
                            "expressao_nova": s["expressao_nova"].strip(),
                            "via": "gpt", "confianca": s.get("confianca")
                        })
            except Exception as e:
                return {"acao": "alteracao", "modo": "instrucoes", "alvo": alvo,
                        "instrucoes": [], "substituicoes_parciais": [],
                        "auditoria": {"erro_modelo": str(e), "alvos_normas_pub": alvos_normas_pub},
                        "todo_review": True}

        return {"acao": "alteracao", "modo": "instrucoes", "alvo": alvo,
                "instrucoes": instrucoes, "substituicoes_parciais": difusas,
                "auditoria": {"alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia")},
                "todo_review": not (instrucoes or difusas) or alvo.get("norma_ref") is None}

    # ---------- MODO PATCH ----------
    texto_vig = str(texto_vigente_anterior)
    marcadores = [r'passa\s+a\s+vigorar\s+com\s+a\s+seguinte\s+reda[cç][aã]o', r'nova\s+reda[cç][aã]o']
    RE_MARC = re.compile('|'.join(marcadores), re.IGNORECASE)

    alteracoes: List[Dict] = []
    dispositivos_pub = list(RE_DISPOSITIVO.finditer(pub))
    for idx, m in enumerate(dispositivos_pub):
        disp_label = _normalizar_espacos(m.group(0).lower())
        start = m.end()
        m_marc = RE_MARC.search(pub, pos=start)
        if not m_marc:
            continue
        start_red = m_marc.end()
        end_red = dispositivos_pub[idx+1].start() if idx+1 < len(dispositivos_pub) else len(pub)
        novo_trecho = pub[start_red:end_red].strip()
        if len(novo_trecho) >= 5:
            alteracoes.append({"dispositivo": disp_label, "tipo_aplicacao": "total", "texto_novo": novo_trecho})

    spans_vig = _find_blocks_by_dispositivo(texto_vig)
    aplicado, pendente = [], []
    for alt in alteracoes:
        disp = alt["dispositivo"]
        if disp in spans_vig:
            texto_vig = _substituir_bloco(texto_vig, spans_vig[disp], f"{disp.capitalize()}.\n{alt['texto_novo']}\n")
            aplicado.append(alt); spans_vig = _find_blocks_by_dispositivo(texto_vig)
        else:
            pendente.append({**alt, "motivo": "dispositivo_nao_encontrado_no_vigente"})

    # Substituições difusas
    difusas = []
    difusa_pat = re.compile(r'(substitui\s*-?\s*se|fica\s+substitu[ií]da)\s+a?\s*express[aã]o\s+[“"\'“](.+?)[”"\'”]\s+por\s+[“"\'“](.+?)[”"\'”]', re.IGNORECASE)
    for m in difusa_pat.finditer(pub):
        x = m.group(2).strip(); y = m.group(3).strip()
        if re.match(r'^\w[\w\s\-]+\w$', x):
            pad = re.compile(rf'\b{re.escape(x)}\b', re.IGNORECASE); novo, n = pad.subn(y, texto_vig)
        else:
            novo, n = texto_vig.replace(x, y), texto_vig.count(x)
        if n > 0:
            texto_vig = novo; difusas.append({"de": x, "para": y, "ocorrencias": n})
        else:
            difusas.append({"de": x, "para": y, "ocorrencias": 0, "nota": "sem_match"})

    precisa_modelo = (len(pendente) > 0) or any(d.get("ocorrencias", 0) == 0 for d in difusas)
    if precisa_modelo:
        try:
            sugestoes = resolver_alteracao_com_modelo(titulo, pub, texto_vig)
            for sug in sugestoes:
                disp = _normalizar_espacos((sug.get("dispositivo") or "").lower())
                spans_vig = _find_blocks_by_dispositivo(texto_vig)
                if sug.get("tipo_aplicacao") == "total" and disp in spans_vig and sug.get("texto_novo"):
                    texto_vig = _substituir_bloco(texto_vig, spans_vig[disp], f"{disp.capitalize()}.\n{sug['texto_novo'].strip()}\n")
                    aplicado.append({**sug, "via": "gpt"})
                elif sug.get("tipo_aplicacao") == "parcial" and sug.get("expressao_antiga") and sug.get("expressao_nova"):
                    x = sug["expressao_antiga"].strip(); y = sug["expressao_nova"].strip()
                    pad = re.compile(rf'\b{re.escape(x)}\b', re.IGNORECASE) if re.match(r'^\w[\w\s\-]+\w$', x) else None
                    if pad: texto_vig, n = pad.subn(y, texto_vig)
                    else:   n = texto_vig.count(x); texto_vig = texto_vig.replace(x, y)
                    difusas.append({"de": x, "para": y, "ocorrencias": n, "via": "gpt"})
                    if n == 0: pendente.append({**sug, "motivo": "gpt_sem_match_no_texto"})
                else:
                    pendente.append({**sug, "motivo": "sugestao_incompleta"})
        except Exception as e:
            pendente.append({"erro_modelo": str(e)})

    return {"acao": "alteracao", "modo": "patch", "alvo": alvo,
            "texto_consolidado": texto_vig.strip(),
            "auditoria": {"aplicado": aplicado, "pendente": pendente, "substituicoes_difusas": difusas,
                          "alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia")},
            "todo_review": len(pendente) > 0}

def processar_revogacao(titulo: str, conteudo: str, texto_vigente_anterior: Optional[str]) -> Dict:
    pub = _normalizar_texto(conteudo or "")
    alvo = _inferir_alvo_norma("revogacao", titulo, conteudo)
    alvos_normas_pub = _listar_referencias_norma(titulo + "\n" + conteudo)

    escopo = "parcial"
    if re.search(r'\b(no\s+todo|na\s+integralidade|integralmente|revoga-se\s+esta\s+Lei|revoga-se\s+o\s+presente\s+Decreto)\b', pub, re.IGNORECASE):
        escopo = "total"
    alvos_disp = _coletar_dispositivos(pub)

    # ---------- MODO INSTRUÇÕES ----------
    if not texto_vigente_anterior or not str(texto_vigente_anterior).strip():
        forma = "expressa" if RE_TOK_REVOG.search(pub) else "indefinido"
        instrucoes = []
        if escopo == "total":
            instrucoes.append({"operacao": "revogar_totalmente_norma", "norma_ref": alvo.get("norma_ref")})
        else:
            instrucoes.append({"operacao": "revogar_dispositivos", "norma_ref": alvo.get("norma_ref"), "dispositivos": alvos_disp})

        # fallback GPT se nada detectado
        if not alvos_disp and escopo != "total":
            try:
                sug = resolver_revogacao_com_modelo(titulo, pub, "")
                forma = sug.get("forma", forma); escopo = sug.get("escopo", escopo)
                if sug.get("alvos"):
                    instrucoes = [{"operacao": "revogar_dispositivos", "norma_ref": alvo.get("norma_ref"), "dispositivos": sug["alvos"][0].get("dispositivos", [])}]
            except Exception:
                pass

        return {"acao": "revogacao", "modo": "instrucoes", "alvo": alvo, "instrucoes": instrucoes,
                "auditoria": {"forma": forma, "escopo": escopo, "alvos_normas_pub": alvos_normas_pub,
                              "evidencia_alvo": alvo.get("evidencia")},
                "todo_review": alvo.get("norma_ref") is None}

    # ---------- MODO PATCH ----------
    texto_vig = str(texto_vigente_anterior)
    if escopo == "total":
        return {"acao": "revogacao", "escopo": "total", "modo": "patch", "alvo": alvo,
                "texto_consolidado": f"[NORMA REVOGADA]\nAto: {titulo.strip()}",
                "auditoria": {"alvos_normas_pub": alvos_normas_pub, "alvos_dispositivos_pub": alvos_disp,
                              "evidencia_alvo": alvo.get("evidencia")},
                "todo_review": False}

    spans = _find_blocks_by_dispositivo(texto_vig)
    removidos = []
    for disp in alvos_disp:
        key = _normalizar_espacos(disp.lower())
        if key in spans:
            a, b = spans[key]
            nota = f"{disp.capitalize()}.\n[DISPOSITIVO REVOGADO pelo ato: {titulo.strip()}]\n"
            texto_vig = texto_vig[:a] + nota + texto_vig[b:]
            removidos.append(disp); spans = _find_blocks_by_dispositivo(texto_vig)

    return {"acao": "revogacao", "escopo": "parcial", "modo": "patch", "alvo": alvo,
            "texto_consolidado": texto_vig.strip(),
            "auditoria": {"removidos": removidos, "alvos_normas_pub": alvos_normas_pub,
                          "alvos_dispositivos_pub": alvos_disp, "evidencia_alvo": alvo.get("evidencia")},
            "todo_review": not removidos}

def processar_retificacao(titulo: str, conteudo: str, texto_vigente_anterior: Optional[str]) -> Dict:
    pub = _normalizar_texto(conteudo or "")
    alvo = _inferir_alvo_norma("retificacao", titulo, conteudo)
    alvos_normas_pub = _listar_referencias_norma(titulo + "\n" + conteudo)

    # ---------- MODO INSTRUÇÕES ----------
    if not texto_vigente_anterior or not str(texto_vigente_anterior).strip():
        correcoes = [{"onde_se_le": m.group(1).strip(), "leia_se": m.group(2).strip()} for m in RE_ONDE_LEIA.finditer(pub)]
        via = None
        if not correcoes:
            try:
                correcoes = resolver_retificacao_com_modelo(pub, "")
                via = "gpt"
            except Exception:
                pass
        return {"acao": "retificacao", "modo": "instrucoes", "alvo": alvo,
                "correcoes": correcoes,
                "auditoria": {"via": via, "alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia")},
                "todo_review": alvo.get("norma_ref") is None or not bool(correcoes)}

    # ---------- MODO PATCH ----------
    texto = str(texto_vigente_anterior)
    correcoes_aplicadas: List[Dict] = []
    for m in RE_ONDE_LEIA.finditer(pub):
        onde = m.group(1).strip(); leia = m.group(2).strip()
        if re.match(r'^\w[\w\s\-]+\w$', onde):
            pad = re.compile(rf'\b{re.escape(onde)}\b', re.IGNORECASE); texto, aplicado = pad.subn(leia, texto)
        else:
            aplicado = texto.count(onde); texto = texto.replace(onde, leia)
        correcoes_aplicadas.append({"onde_se_le": onde, "leia_se": leia, "ocorrencias": aplicado})

    if not correcoes_aplicadas or all(c.get("ocorrencias", 0) == 0 for c in correcoes_aplicadas):
        try:
            sugest = resolver_retificacao_com_modelo(pub, texto)
            for c in sugest:
                onde = (c.get("onde_se_le") or "").strip(); leia = (c.get("leia_se") or "").strip()
                if not onde or not leia: continue
                if re.match(r'^\w[\w\s\-]+\w$', onde):
                    pad = re.compile(rf'\b{re.escape(onde)}\b', re.IGNORECASE); texto, aplicado = pad.subn(leia, texto)
                else:
                    aplicado = texto.count(onde); texto = texto.replace(onde, leia)
                correcoes_aplicadas.append({"onde_se_le": onde, "leia_se": leia, "ocorrencias": aplicado, "via": "gpt"})
        except Exception:
            pass

    return {"acao": "retificacao", "modo": "patch", "alvo": alvo,
            "texto_corrigido": texto.strip(),
            "auditoria": {"correcoes": correcoes_aplicadas, "alvos_normas_pub": alvos_normas_pub,
                          "evidencia_alvo": alvo.get("evidencia")},
            "todo_review": any(c.get("ocorrencias", 0) == 0 for c in correcoes_aplicadas)}

def processar_prorrogacao(titulo: str, conteudo: str, texto_vigente_anterior: Optional[str]) -> Dict:
    pub = _normalizar_texto(conteudo or "")
    alvo = _inferir_alvo_norma("prorrogacao", titulo, conteudo)
    alvos_normas_pub = _listar_referencias_norma(titulo + "\n" + conteudo)

    nova_data = None
    m_any = RE_DATA_ANY.search(pub)
    if m_any: nova_data = _norm_date(m_any.group(1))
    else:
        m_txt = RE_DATA_TEXTUAL.search(pub)
        if m_txt: nova_data = _norm_date(m_txt.group(0))
    if not nova_data:
        try:
            sug = resolver_prorrogacao_com_modelo(pub)
            nova_data = sug.get("nova_data_iso")
        except Exception:
            pass

    meta = {
        "nova_data_iso": nova_data,
        "flag_data_passada": _data_eh_passada(nova_data),
        "justificativa_flag": "Nova data anterior à data atual" if _data_eh_passada(nova_data) else None,
        "campo_sugerido": "cláusula de vigência/prazo"
    }

    # ---------- MODO INSTRUÇÕES ----------
    if not texto_vigente_anterior or not str(texto_vigente_anterior).strip():
        return {"acao": "prorrogacao", "modo": "instrucoes", "alvo": alvo,
                "instrucoes": [{
                    "operacao": "registrar_prorrogacao",
                    "norma_ref": alvo.get("norma_ref"),
                    "nova_data_iso": nova_data,
                    "aplicar_em": "cláusula de vigência/prazo"
                }],
                "auditoria": {"alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia"), **meta},
                "todo_review": (nova_data is None) or (alvo.get("norma_ref") is None)}

    # ---------- MODO PATCH ----------
    texto_vig = str(texto_vigente_anterior)
    linhas = texto_vig.splitlines(); idx_tocado = -1
    if nova_data:
        for i, lin in enumerate(linhas):
            if re.search(r'\b(vig[eê]ncia|prazo|fica\s+prorrogado|prorrogado)\b', lin, re.IGNORECASE):
                if RE_DATA_ANY.search(lin) or RE_DATA_TEXTUAL.search(lin):
                    lin2 = RE_DATA_ANY.sub(nova_data, lin); lin2 = RE_DATA_TEXTUAL.sub(nova_data, lin2)
                    if lin2 == lin: lin2 = lin.rstrip('.') + f' até {nova_data}.'
                    linhas[i] = lin2; idx_tocado = i; break
    if idx_tocado == -1:
        linhas.append(f"[PRORROGAÇÃO] Nova data: {nova_data or 'INDEFINIDA'} (ato: {titulo.strip()})")

    return {"acao": "prorrogacao", "modo": "patch", "alvo": alvo,
            "texto_consolidado": "\n".join(linhas).strip(),
            "auditoria": {"linha_editada": idx_tocado, "alvos_normas_pub": alvos_normas_pub,
                          "evidencia_alvo": alvo.get("evidencia"), **meta},
            "todo_review": nova_data is None}

def processar_republicacao(titulo: str, conteudo: str, texto_vigente_anterior: Optional[str]) -> Dict:
    pub = _normalizar_texto(conteudo or "")
    alvo = _inferir_alvo_norma("republicacao", titulo, conteudo)
    alvos_normas_pub = _listar_referencias_norma(titulo + "\n" + conteudo)

    escopo = "parcial"
    if re.search(r'\b(inteiro\s+teor|integralmente|no\s+seu\s+inteiro\s+teor)\b', pub, re.IGNORECASE):
        escopo = "integral"

    # ---------- MODO INSTRUÇÕES ----------
    if not texto_vigente_anterior or not str(texto_vigente_anterior).strip():
        if escopo == "integral":
            return {"acao": "republicacao", "modo": "instrucoes", "escopo": "integral", "alvo": alvo,
                    "instrucoes": [{"operacao": "republicar_inteiro_teor", "norma_ref": alvo.get("norma_ref"), "texto_para_republicar": pub}],
                    "auditoria": {"alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia")},
                    "todo_review": alvo.get("norma_ref") is None}
        spans_pub = _find_blocks_by_dispositivo(pub)
        if spans_pub:
            ids = list(spans_pub.keys())
            a0, b0 = next(iter(spans_pub.values()))
            bloco = pub[a0:b0].strip()
            return {"acao": "republicacao", "modo": "instrucoes", "escopo": "parcial", "alvo": alvo,
                    "instrucoes": [{"operacao": "republicar_parcial", "norma_ref": alvo.get("norma_ref"), "alvo_ids": ids, "texto_para_republicar": bloco}],
                    "auditoria": {"alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia")},
                    "todo_review": alvo.get("norma_ref") is None}

        # fallback GPT
        try:
            sug = resolver_republicacao_com_modelo(pub, "")
            return {"acao": "republicacao", "modo": "instrucoes", "escopo": sug.get("escopo", "parcial"), "alvo": alvo,
                    "instrucoes": [{"operacao": "republicar", "norma_ref": alvo.get("norma_ref"), "alvo": sug.get("alvo"), "texto_para_republicar": sug.get("texto_para_republicar")}],
                    "auditoria": {"via": "gpt", "alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia")},
                    "todo_review": alvo.get("norma_ref") is None}
        except Exception:
            return {"acao": "republicacao", "modo": "instrucoes", "escopo": "parcial", "alvo": alvo,
                    "instrucoes": [], "auditoria": {"alvos_normas_pub": alvos_normas_pub, "evidencia_alvo": alvo.get("evidencia")},
                    "todo_review": True}

    # ---------- MODO PATCH ----------
    if escopo == "integral":
        return {"acao": "republicacao", "escopo": "integral", "modo": "patch", "alvo": alvo,
                "texto_oficial": pub,
                "auditoria": {"motivo_inferido": "republicacao_integral", "alvos_normas_pub": alvos_normas_pub,
                              "evidencia_alvo": alvo.get("evidencia")},
                "todo_review": False}

    vigente = str(texto_vigente_anterior)
    spans_vig = _find_blocks_by_dispositivo(vigente)
    spans_pub = _find_blocks_by_dispositivo(pub)
    substituidos = []
    for disp_norm, span_pub in spans_pub.items():
        if disp_norm in spans_vig:
            a_pub, b_pub = span_pub
            bloco_pub = pub[a_pub:b_pub].strip()
            vigente = _substituir_bloco(vigente, spans_vig[disp_norm], bloco_pub + "\n")
            substituidos.append(disp_norm); spans_vig = _find_blocks_by_dispositivo(vigente)

    return {"acao": "republicacao", "escopo": "parcial", "modo": "patch", "alvo": alvo,
            "texto_oficial": vigente.strip(),
            "auditoria": {"dispositivos_substituidos": substituidos, "alvos_normas_pub": alvos_normas_pub,
                          "evidencia_alvo": alvo.get("evidencia")},
            "todo_review": len(substituidos) == 0}

# =========================
# Roteador
# =========================

RE_ONDE_LEIA = re.compile(
    r'onde\s+se\s+l[eé]\s*[:\-]?\s*(.+?)\s*(?:;|,|\.)?\s*leia\s*-\s*se\s*[:\-]?\s*(.+)',
    re.IGNORECASE | re.DOTALL
)

def aplicar_por_modificacao(modificacao: str, titulo: str, conteudo: str, texto_vigente_anterior: Optional[str] = None) -> Dict:
    m = (modificacao or "").strip().lower()
    if m == "nova_norma":
        return processar_nova_norma(titulo, conteudo, texto_vigente_anterior)
    if m == "alteracao":
        return processar_alteracao(titulo, conteudo, texto_vigente_anterior)
    if m == "revogacao":
        return processar_revogacao(titulo, conteudo, texto_vigente_anterior)
    if m == "retificacao":
        return processar_retificacao(titulo, conteudo, texto_vigente_anterior)
    if m == "prorrogacao":
        return processar_prorrogacao(titulo, conteudo, texto_vigente_anterior)
    if m == "republicacao":
        return processar_republicacao(titulo, conteudo, texto_vigente_anterior)
    return {"erro": f"modificacao desconhecida: {modificacao}"}

# =========================
# Utilitário de impressão (opcional para debug / logs)
# =========================

def pretty_print_modificacao(df, col: str = "modificacao", width: int = 100):
    """
    Imprime linha a linha um dicionário de modificações de forma legível,
    com quebras de linha e destaque para alvo_norma/evidência.
    """
    for idx, row in df.iterrows():
        mod = row.get(col, {}) or {}
        print("=" * 80)
        print(f"Linha: {idx}")
        acao = mod.get("acao"); modo = mod.get("modo")
        print(f"Ação: {acao} | Modo: {modo}")

        alvo = mod.get("alvo") or {}
        if alvo:
            if alvo.get("norma_ref"):
                print(f"- Norma alvo: {alvo.get('norma_ref')}")
            if alvo.get("evidencia"):
                print(f"- Evidência alvo: {alvo.get('evidencia')}")

        # Instruções (modo instruções)
        if modo == "instrucoes":
            instr = mod.get("instrucoes") or []
            subs_parc = mod.get("substituicoes_parciais") or []
            if instr:
                for i, it in enumerate(instr, 1):
                    print(f"- Operação {i}: {it.get('operacao')}")
                    for k, v in it.items():
                        if k == "operacao": 
                            continue
                        if isinstance(v, str) and len(v) > 0:
                            print(f"  {k}:")
                            print(fill(v, width=width, subsequent_indent="    "))
                        else:
                            print(f"  {k}: {v}")
            if subs_parc:
                print("Substituições parciais:")
                for i, it in enumerate(subs_parc, 1):
                    print(f"  {i}. {it.get('expressao_antiga')} -> {it.get('expressao_nova')} (norma_ref={it.get('norma_ref')})")

        # Texto consolidado (modo patch)
        if modo == "patch":
            for key in ("texto_consolidado", "texto_corrigido", "texto_oficial"):
                if key in mod and isinstance(mod[key], str):
                    print(f"{key.replace('_',' ').title()}:")
                    print(fill(mod[key], width=width, subsequent_indent="  "))

        # Auditoria/metadados
        aud = mod.get("auditoria") or {}
        if aud:
            print("Auditoria:")
            for k, v in aud.items():
                if isinstance(v, str):
                    print(f"  {k}: {fill(v, width=width, subsequent_indent='    ')}")
                else:
                    print(f"  {k}: {v}")
        print("=" * 80)

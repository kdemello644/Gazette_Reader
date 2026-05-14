import unicodedata
import pandas as pd
from typing import Dict

def _norm(s: str) -> str:
    """normaliza: minúsculas, sem acentos, espaços→underscore"""
    s = str(s).strip().lower()
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return s.replace(" ", "_")

def split_by_classificacao(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Separa `df` em sub-DataFrames por `classificacao` e retorna um dicionário
    com as chaves exatamente: df_nova_norma, df_alteracao, df_revogacao,
    df_retificacao, df_prorrogacao, df_republicacao.
    """
    expected = ["nova_norma", "alteracao", "revogacao", "retificacao", "prorrogacao", "republicacao"]

    # normaliza a coluna classificacao (aceita 'revogação', 'nova norma', etc.)
    cls_norm = df.get("classificacao", pd.Series(index=df.index, dtype="object")).map(_norm)

    # alias comuns → forma esperada
    alias = {
        "nova_norma": "nova_norma",
        "nova-norma": "nova_norma",
        "novanorma": "nova_norma",
        "revogacao": "revogacao",
        "revogação": "revogacao",
        "alteracao": "alteracao",
        "alteração": "alteracao",
        "retificacao": "retificacao",
        "retificação": "retificacao",
        "prorrogacao": "prorrogacao",
        "prorrogação": "prorrogacao",
        "republicacao": "republicacao",
        "republicação": "republicacao",
    }
    cls_norm = cls_norm.map(lambda x: alias.get(x, x))

    # constrói resultado com DataFrames vazios quando a classe não existir
    empty_like = df.iloc[0:0].copy()
    out: Dict[str, pd.DataFrame] = {}
    for cat in expected:
        sub = df[cls_norm == cat].copy()
        out[f"df_{cat}"] = sub if not sub.empty else empty_like.copy()

    return out

# ===== Uso =====
# dfs = split_by_classificacao(df)
# df_nova_norma     = dfs["df_nova_norma"]
# df_alteracao      = dfs["df_alteracao"]
# df_revogacao      = dfs["df_revogacao"]
# df_retificacao    = dfs["df_retificacao"]
# df_prorrogacao    = dfs["df_prorrogacao"]
# df_republicacao   = dfs["df_republicacao"]
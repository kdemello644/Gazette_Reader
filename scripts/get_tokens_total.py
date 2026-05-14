# -*- coding: utf-8 -*-
"""
add_token_count_column.py

Adiciona ao DataFrame uma coluna com a contagem de *tokens* da coluna `content`.
- Se `tiktoken` estiver instalado, usa o vocabulário cl100k_base (compatível com GPT-4/4o etc.).
- Caso contrário, faz um fallback simples contando palavras (aproximação).

Uso:
    from add_token_count_column import add_token_count_column
    df = add_token_count_column(df, content_col="content", new_col="n_tokens")
"""

from __future__ import annotations
import pandas as pd

try:
    import tiktoken  # type: ignore
except Exception:
    tiktoken = None  # type: ignore


def _count_tokens(text: str) -> int:
    """
    Conta tokens usando tiktoken (cl100k_base) quando disponível.
    Fallback: número de palavras.
    """
    if not isinstance(text, str) or not text:
        return 0

    if tiktoken is not None:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            pass

    # Fallback simples: aproxima por número de palavras
    return len(text.split())


def add_token_count_column(
    df: pd.DataFrame,
    *,
    content_col: str = "content",
    new_col: str = "n_tokens"
) -> pd.DataFrame:
    """
    Retorna uma cópia do DataFrame com uma nova coluna `new_col`
    contendo a contagem de tokens de cada linha de `content_col`.

    Parâmetros:
        df: DataFrame de entrada.
        content_col: nome da coluna com o texto (default: "content").
        new_col: nome da coluna de saída com a contagem (default: "n_tokens").
    """
    if content_col not in df.columns:
        raise ValueError(f"O DataFrame precisa conter a coluna '{content_col}'.")

    out = df.copy()
    out[new_col] = out[content_col].apply(lambda x: _count_tokens("" if x is None else str(x)))
    return out
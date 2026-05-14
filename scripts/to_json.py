import json
import pandas as pd
from pandas import json_normalize
from typing import Literal, Union, Optional

def expand_json_column(
    df: pd.DataFrame,
    json_col: str,
    *,
    prefix: Optional[str] = None,
    list_policy: Literal["join", "explode", "flatten"] = "join",
    join_sep: str = "; ",
    drop_original: bool = False,
    errors: Literal["ignore", "raise"] = "ignore",
    # ---- novos parâmetros para CSV ----
    csv_path: Optional[str] = None,
    csv_index: bool = False,
    csv_sep: str = ",",
    csv_encoding: str = "utf-8",
    csv_na_rep: Optional[str] = None
) -> pd.DataFrame:
    """
    Expande os campos JSON de df[json_col] em novas colunas (mesma linha) e,
    opcionalmente, salva o DataFrame resultante em CSV.

    Parâmetros principais:
      - json_col: coluna com dict ou string JSON.
      - prefix: prefixo das colunas novas (padrão: nome da coluna).
      - list_policy: como tratar listas ("join" | "explode" | "flatten").
      - drop_original: remove a coluna original se True.
      - errors: "ignore" (padrão) ou "raise" para erros de parse JSON.
      - csv_path: se informado, salva o resultado nesse caminho.
      - csv_*: opções de saída do CSV (índice, separador, encoding, na_rep).

    Retorna:
      DataFrame com as colunas expandidas.
    """
    if json_col not in df.columns:
        raise KeyError(f"Coluna '{json_col}' não existe no DataFrame.")

    def _parse_cell(x):
        if isinstance(x, (dict, list)) or pd.isna(x):
            return x
        if isinstance(x, str):
            s = x.strip()
            if not s:
                return None
            try:
                return json.loads(s)
            except Exception:
                if errors == "raise":
                    raise
                return None
        return None

    parsed = df[json_col].map(_parse_cell)
    out = df.copy()

    if list_policy == "explode" and parsed.apply(lambda v: isinstance(v, list)).any():
        normalized_for_explode = parsed.map(
            lambda v: v if isinstance(v, list)
            else ([v] if isinstance(v, dict) else [None])
        )
        out = out.drop(columns=[json_col]).assign(**{json_col: normalized_for_explode}) \
                 .explode(json_col, ignore_index=False)
        parsed = out[json_col]

    rows = []
    for _, val in parsed.items():
        if isinstance(val, dict):
            rows.append(val)
        elif isinstance(val, list):
            if list_policy == "join":
                rows.append({"_list": join_sep.join(map(str, val))})
            elif list_policy == "flatten":
                flat = {}
                for i, item in enumerate(val):
                    if isinstance(item, dict):
                        for k, v in item.items():
                            flat[f"{k}_{i}"] = v
                    else:
                        flat[f"value_{i}"] = item
                rows.append(flat)
            else:  # explode já tratado; cai num fallback seguro
                rows.append({"_list": join_sep.join(map(str, val))})
        elif val is None:
            rows.append({})
        else:
            rows.append({"_value": val})

    meta = json_normalize(rows)
    meta.index = out.index

    if prefix is None:
        prefix = json_col
    if not meta.empty:
        meta.columns = [f"{prefix}.{c}" for c in meta.columns]

    result = pd.concat([out, meta], axis=1)
    if drop_original:
        result = result.drop(columns=[json_col], errors="ignore")

    # ---- salvar CSV se solicitado ----
    if csv_path:
        result.to_csv(
            csv_path,
            index=csv_index,
            sep=csv_sep,
            encoding=csv_encoding,
            na_rep=csv_na_rep
        )

    return result

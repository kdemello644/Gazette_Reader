# pip install pandas pyarrow adlfs

from __future__ import annotations
from typing import Optional, List, Union
import pandas as pd
import pyarrow.dataset as ds
import fsspec
from datetime import datetime, timezone

def _to_utc_dt(x) -> datetime:
    if isinstance(x, pd.Timestamp): x = x.to_pydatetime()
    dt = pd.to_datetime(x).to_pydatetime() if isinstance(x, str) else x
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

def load_parquet_from_azure_blob(
    *,
    account_name: str,
    account_key: str,                 # <-- OBRIGATÓRIO AGORA
    container: str,
    prefix: str = "",
    columns: Optional[List[str]] = None,
    filters: Optional[Union[list, tuple]] = None,
    min_last_modified: Optional[Union[str, datetime, pd.Timestamp]] = None,
) -> pd.DataFrame:
    """Lê todos os .parquet do container/prefix usando apenas account key."""
    storage_options = {"account_name": account_name, "account_key": account_key}

    # use abfss (TLS) do ADLS Gen2
    fs = fsspec.filesystem("abfss", **storage_options)

    norm_prefix = prefix.lstrip("/")
    glob1 = f"{container}/{norm_prefix}/**/*.parquet" if norm_prefix else f"{container}/**/*.parquet"
    glob2 = f"{container}/{norm_prefix}/*.parquet"    if norm_prefix else f"{container}/*.parquet"
    parquet_paths = fs.glob(glob1) or fs.glob(glob2)
    if not parquet_paths:
        raise FileNotFoundError(f"Nenhum .parquet em abfss://{container}/{norm_prefix}")

    if min_last_modified is not None:
        cutoff = _to_utc_dt(min_last_modified)
        kept = []
        for p in parquet_paths:
            try:
                lm = fs.info(p).get("last_modified")
                if lm is None or _to_utc_dt(pd.to_datetime(lm).to_pydatetime()) >= cutoff:
                    kept.append(p)
            except Exception:
                kept.append(p)
        parquet_paths = kept
        if not parquet_paths:
            raise FileNotFoundError("Nenhum .parquet após aplicar min_last_modified.")

    dataset = ds.dataset(parquet_paths, format="parquet", filesystem=fs)
    return dataset.to_table(columns=columns, filter=filters).to_pandas()

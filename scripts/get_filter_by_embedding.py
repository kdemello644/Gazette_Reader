# -*- coding: utf-8 -*-
import math
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_TERMS = ["nova norma","alteração","revogação","retificação","prorrogação","republicação"]

def _word_count(text: str) -> int:
    return 0 if not isinstance(text, str) else len(text.split())

def _chunk_words(text: str, words_per_chunk: int) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    ws = text.split()
    if len(ws) <= words_per_chunk:
        return [" ".join(ws)]
    return [" ".join(ws[i:i+words_per_chunk]) for i in range(0, len(ws), words_per_chunk)]

def _l2norm_np(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n if n else 1.0)

def _safe_encode(model: SentenceTransformer, texts: List[str], batch_size: int, device: str) -> np.ndarray:
    """
    Faz encode com batch adaptativo. Em caso de OOM na GPU:
      - limpa cache
      - reduz batch pela metade
      - se chegar em 1 e ainda falhar, muda para CPU
    Retorna np.ndarray [N, D] L2-normalizado.
    """
    bs = max(1, batch_size)
    cur_device = device
    while True:
        try:
            embs = model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=True,      # já devolve vetores L2-normalizados
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return embs
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                if cur_device.startswith("cuda"):
                    torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    continue
                # bs == 1 e ainda assim OOM: fallback p/ CPU
                if cur_device.startswith("cuda"):
                    cur_device = "cpu"
                    model.to(cur_device)
                    continue
            raise  # outros erros: propaga

def filtrar_por_embedding_bge_st(
    df: pd.DataFrame,
    *,
    content_col: str = "content",
    terms: Optional[List[str]] = None,
    model_name: str = "BAAI/bge-m3",
    device: str = "auto",              # "auto" | "cuda" | "cpu"
    init_batch_size: int = 16,         # comece baixo p/ GPU pequena
    max_seq_length: int = 512,         # reduzir seq. ajuda MUITO na VRAM
    model_max_tokens: int = 8192,      # só p/ cálculo de chunk; não usado no encoder
    safety_ratio: float = 0.90,
    words_per_token: float = 1.0,
    threshold: float = 0.80
) -> pd.DataFrame:
    """
    - Conta 'tokens'≈palavras, chunking abaixo do limite (por palavras).
    - Embedding (BGE-M3) por chunk -> média L2-normalizada por doc.
    - Embedding dos termos e cosine.
    - Filtra linhas com score >= threshold (retorna apenas filtradas).
    Colunas extras: token_count, chunk_count, best_term, best_score, term_scores.
    """
    if content_col not in df.columns:
        raise ValueError(f"O DataFrame precisa conter a coluna '{content_col}'.")

    terms = terms or DEFAULT_TERMS

    # --- escolher device ---
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SentenceTransformer(model_name, device=device)
    # reduzir o contexto efetivo p/ poupar memória
    model.max_seq_length = max_seq_length

    # --- preparar chunks por linha ---
    words_per_chunk = max(1, int(model_max_tokens * safety_ratio / max(1e-9, words_per_token)))
    doc_chunks_map: List[List[str]] = []
    token_counts: List[int] = []
    for _, row in df.iterrows():
        content = (row.get(content_col) or "").strip()
        token_counts.append(_word_count(content))
        doc_chunks_map.append(_chunk_words(content, words_per_chunk=words_per_chunk))

    # --- flatten dos chunks e mapeamento por doc ---
    flat_chunks: List[str] = []
    idx_ranges: List[Tuple[int, int]] = []
    cursor = 0
    for chunks in doc_chunks_map:
        start = cursor
        flat_chunks.extend(chunks)
        cursor += len(chunks)
        idx_ranges.append((start, cursor))

    # --- embeddings dos chunks com batch adaptativo ---
    dense_vecs_all: np.ndarray = np.zeros((0, 1))
    if flat_chunks:
        dense_vecs_all = _safe_encode(model, flat_chunks, init_batch_size, device)  # [M, D]

    # --- média por documento + renormaliza ---
    doc_vecs: List[Optional[np.ndarray]] = []
    for (start, end) in idx_ranges:
        if end - start == 0 or dense_vecs_all.size == 0:
            doc_vecs.append(None)
        else:
            mean_vec = dense_vecs_all[start:end].mean(axis=0)
            doc_vecs.append(_l2norm_np(mean_vec))

    # --- embeddings dos termos ---
    term_vecs = _safe_encode(model, terms, init_batch_size, device)  # [T, D]

    # --- similaridades + filtro ---
    out_rows: List[Dict[str, Any]] = []
    base_cols = list(df.columns) + ["token_count", "chunk_count", "best_term", "best_score", "term_scores"]

    for i, (_, row) in enumerate(df.iterrows()):
        vdoc = doc_vecs[i]
        if vdoc is None:
            continue
        # dot == cosine porque vetores já estão normalizados
        sims = (term_vecs @ vdoc)  # shape [T]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        if best_score >= threshold:
            scores = {terms[j]: float(sims[j]) for j in range(len(terms))}
            rec = dict(row)
            rec["token_count"] = token_counts[i]
            rec["chunk_count"] = idx_ranges[i][1] - idx_ranges[i][0]
            rec["best_term"] = terms[best_idx]
            rec["best_score"] = best_score
            rec["term_scores"] = scores
            out_rows.append(rec)

    if not out_rows:
        return pd.DataFrame(columns=base_cols)
    return pd.DataFrame(out_rows, columns=base_cols)

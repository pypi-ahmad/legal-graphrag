"""Embedding + FAISS indexing utilities for Legal GraphRAG."""

from __future__ import annotations

import hashlib
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from loguru import logger
from tqdm import tqdm

from src.config import FAISS_DIR
from src.ingest import Chunk
from src.ollama_client import embed_with_retry
from src.runtime import strict_runtime_enabled

DEFAULT_MODEL = "qwen3-embedding:4b"
DEFAULT_DIM = 2_560


def _extract_embeddings(response: Any) -> list[list[float]]:
    """Normalize different ollama-python response shapes to list[list[float]]."""

    if isinstance(response, dict):
        if "embeddings" in response:
            embeddings = response["embeddings"]
        elif "embedding" in response:
            embeddings = [response["embedding"]]
        else:
            raise KeyError("No embedding(s) key found in Ollama response")
    else:
        if hasattr(response, "embeddings"):
            embeddings = response.embeddings
        elif hasattr(response, "embedding"):
            embeddings = [response.embedding]
        else:
            raise KeyError("No embedding(s) attribute found in Ollama response")

    if not embeddings:
        raise ValueError("Ollama returned an empty embeddings list")
    return [[float(v) for v in row] for row in embeddings]


def _hash_fallback_embeddings(texts: list[str], dim: int = DEFAULT_DIM) -> np.ndarray:
    """Deterministic local fallback when Ollama embedding is unavailable.

    This preserves end-to-end pipeline continuity in degraded mode.
    """

    rows: list[np.ndarray] = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little", signed=False)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim).astype(np.float32)
        rows.append(vec)
    matrix = np.vstack(rows) if rows else np.zeros((0, dim), dtype=np.float32)
    return _l2_normalise(matrix)


def _embed_batch(texts: list[str], model: str, max_retries: int | None = None) -> np.ndarray:
    """Embed a batch of texts with retries and return float32 matrix."""

    clipped = [text[:7_000] for text in texts]
    try:
        response = embed_with_retry(model=model, input=clipped, max_retries=max_retries)
        matrix = np.asarray(_extract_embeddings(response), dtype=np.float32)
        return matrix
    except Exception as exc:  # pragma: no cover - runtime-dependent degraded mode
        if strict_runtime_enabled():
            raise RuntimeError(
                f"Embedding batch failed in strict mode for model={model} (n_texts={len(clipped)}): {exc!r}"
            ) from exc
        logger.error(
            "Embedding batch failed for model={} (n_texts={}): {!r}. Using deterministic hash fallback.",
            model,
            len(clipped),
            exc,
        )
        return _hash_fallback_embeddings(clipped, dim=DEFAULT_DIM)


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows, guarding zero vectors."""

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_MODEL,
    batch_size: int = 16,
    normalise: bool = True,
    max_workers: int = 4,
) -> np.ndarray:
    """Embed texts in parallel batches using local Ollama.

    Args:
        texts: Input texts.
        model: Ollama embedding model name.
        batch_size: Number of texts per API call.
        normalise: L2-normalize row vectors.
        max_workers: Parallel worker count for API calls.

    Returns:
        Numpy matrix with shape `(len(texts), embedding_dim)`.
    """

    if not texts:
        return np.zeros((0, DEFAULT_DIM), dtype=np.float32)

    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    total = len(texts)
    batches: list[tuple[int, list[str]]] = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batches.append((start, texts[start:end]))

    matrix: np.ndarray | None = None
    t0 = time.time()

    logger.info(
        "Embedding {} texts with {} (batch_size={}, workers={})",
        total,
        model,
        batch_size,
        max_workers,
    )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_embed_batch, batch_texts, model): start
            for start, batch_texts in batches
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Embedding batches"):
            start = futures[fut]
            batch_matrix = fut.result()

            if matrix is None:
                dim = int(batch_matrix.shape[1])
                matrix = np.zeros((total, dim), dtype=np.float32)

            matrix[start : start + batch_matrix.shape[0]] = batch_matrix

    assert matrix is not None
    if normalise:
        matrix = _l2_normalise(matrix)

    elapsed = time.time() - t0
    logger.info("Embedding complete: shape={} elapsed={:.2f}s", matrix.shape, elapsed)
    return matrix


@lru_cache(maxsize=4_096)
def _embed_query_cached(text: str, model: str) -> tuple[float, ...]:
    """Cache query embeddings to avoid duplicate Ollama calls across systems."""

    matrix = _embed_batch([text], model=model)
    matrix = _l2_normalise(matrix)
    return tuple(float(value) for value in matrix[0].tolist())


def embed_query(text: str, model: str = DEFAULT_MODEL) -> np.ndarray:
    """Embed a single query and return a normalized `(1, D)` vector."""

    normalized = text.strip()
    if not normalized:
        return np.zeros((1, DEFAULT_DIM), dtype=np.float32)
    vector = np.asarray(_embed_query_cached(normalized, model), dtype=np.float32).reshape(1, -1)
    return vector


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Build exact cosine-similarity index via normalized vectors + inner product."""

    if embeddings.ndim != 2:
        raise ValueError(f"Expected embeddings with shape (N, D), got {embeddings.shape}")

    matrix = embeddings.astype(np.float32)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    logger.info("Built FAISS IndexFlatIP with ntotal={} dim={}", index.ntotal, index.d)
    return index


def faiss_search(index: faiss.Index, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Search FAISS index and return `(scores, ids)` arrays."""

    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    return index.search(query_vec.astype(np.float32), k)


def save_index_and_chunks(
    index: faiss.Index,
    chunks: list[Chunk],
    out_dir: Path = FAISS_DIR,
    name: str = "legal_index",
) -> None:
    """Persist FAISS index and chunks list."""

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / f"{name}.faiss"))
    with (out_dir / f"{name}.pkl").open("wb") as file:
        pickle.dump(chunks, file)
    logger.info("Saved FAISS index and {} chunks to {}", len(chunks), out_dir)


def load_index_and_chunks(
    out_dir: Path = FAISS_DIR,
    name: str = "legal_index",
) -> tuple[faiss.Index, list[Chunk]]:
    """Load FAISS index and chunks list from disk."""

    faiss_path = out_dir / f"{name}.faiss"
    chunks_path = out_dir / f"{name}.pkl"
    if not faiss_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Missing index artifacts: {faiss_path} and/or {chunks_path}"
        )

    index = faiss.read_index(str(faiss_path))
    with chunks_path.open("rb") as file:
        chunks = pickle.load(file)

    logger.info("Loaded FAISS index ntotal={} and {} chunks", index.ntotal, len(chunks))
    return index, chunks

"""Multimodal retrievers for legal RAG (text + table + diagram)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.preprocessing import minmax_scale

from src.embeddings import embed_query
from src.multimodal_index import MultimodalIndexBundle
from src.multimodal_schema import MultimodalRecord, MultimodalRetrieved


STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "at",
        "with",
        "by",
        "from",
        "as",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "which",
        "who",
        "whom",
    }
)


def _tokenise(text: str) -> list[str]:
    tokens = re.sub(r"[^a-z0-9]", " ", text.lower()).split()
    return [token for token in tokens if token not in STOP_WORDS and len(token) > 1]


def _minmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    if float(values.max()) == float(values.min()):
        return np.zeros_like(values)
    return minmax_scale(values)


def infer_legal_modality_bias(query: str) -> dict[str, float]:
    """Infer modality weighting for a legal question.

    Returns multiplicative weights for ``text``, ``table``, and ``diagram``.
    """

    q = query.lower()
    weights = {
        "text": 1.0,
        "table": 1.0,
        "diagram": 1.0,
        "ocr": 1.0,
        "vision": 1.0,
    }

    table_markers = ("trend", "distribution", "statistics", "compare", "counts", "ratio", "table")
    diagram_markers = ("relationship", "network", "connected", "diagram", "graph", "path")
    text_markers = ("statute", "case", "holding", "article", "amendment", "doctrine")
    image_markers = ("image", "figure", "chart", "screenshot", "visual", "read text from")
    extraction_markers = ("extract", "ocr", "exact text", "citation", "clause number")

    if any(marker in q for marker in table_markers):
        weights["table"] *= 1.2
        weights["ocr"] *= 1.1
    if any(marker in q for marker in diagram_markers):
        weights["diagram"] *= 1.2
        weights["vision"] *= 1.1
    if any(marker in q for marker in text_markers):
        weights["text"] *= 1.15
    if any(marker in q for marker in image_markers):
        weights["vision"] *= 1.25
        weights["ocr"] *= 1.1
    if any(marker in q for marker in extraction_markers):
        weights["ocr"] *= 1.3

    return weights


def _record_to_hit(record: MultimodalRecord, score: float, retriever: str, rank: int) -> MultimodalRetrieved:
    return MultimodalRetrieved(
        chunk_id=record.record_id,
        doc_id=record.source_doc_id,
        source=record.source_subset,
        text=record.content_text,
        score=float(score),
        retriever=retriever,
        rank=rank,
        modality=record.modality,
        asset_path=record.asset_path,
    )


@dataclass
class MultimodalDenseRetriever:
    """Dense multimodal retrieval over textual surrogates."""

    records: list[MultimodalRecord]
    index_bundle: MultimodalIndexBundle
    query_embed_fn: Callable[[str, str], np.ndarray] | None = None

    def retrieve(
        self,
        query: str,
        k: int = 5,
        modality_weights: dict[str, float] | None = None,
        candidate_pool: int | None = None,
    ) -> list[MultimodalRetrieved]:
        if k <= 0 or not query.strip():
            return []

        query_embed = self.query_embed_fn or (lambda q, model: embed_query(q, model=model))
        query_vec = query_embed(query, self.index_bundle.embed_model).astype(np.float32)

        pool = candidate_pool or max(k * 4, 20)
        scores, indices = self.index_bundle.index.search(query_vec, pool)

        inferred = infer_legal_modality_bias(query)
        explicit = modality_weights or {}

        rows: list[tuple[MultimodalRecord, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            record = self.records[int(idx)]
            modality_weight = inferred.get(record.modality, 1.0) * explicit.get(record.modality, 1.0)
            rows.append((record, float(score) * modality_weight))

        rows.sort(key=lambda item: item[1], reverse=True)
        return [_record_to_hit(record, score, "multimodal_dense", rank) for rank, (record, score) in enumerate(rows[:k], start=1)]


@dataclass
class MultimodalSparseRetriever:
    """Sparse multimodal retrieval with BM25 over multimodal text."""

    records: list[MultimodalRecord]

    def __post_init__(self) -> None:
        tokenized = [_tokenise(record.content_text) for record in self.records]
        self._bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

    def retrieve(
        self,
        query: str,
        k: int = 5,
        modality_weights: dict[str, float] | None = None,
        candidate_pool: int | None = None,
    ) -> list[MultimodalRetrieved]:
        if k <= 0 or not query.strip():
            return []

        toks = _tokenise(query)
        if not toks:
            return []

        raw_scores = np.asarray(self._bm25.get_scores(toks), dtype=np.float32)
        norm_scores = _minmax(raw_scores)

        inferred = infer_legal_modality_bias(query)
        explicit = modality_weights or {}

        weighted_scores = []
        for idx, score in enumerate(norm_scores):
            record = self.records[idx]
            modality_weight = inferred.get(record.modality, 1.0) * explicit.get(record.modality, 1.0)
            weighted_scores.append(float(score) * modality_weight)

        weighted_arr = np.asarray(weighted_scores, dtype=np.float32)
        pool = candidate_pool or max(k * 4, 20)
        top_indices = np.argsort(-weighted_arr)[:pool]

        rows = [(self.records[int(idx)], float(weighted_arr[idx])) for idx in top_indices]
        rows.sort(key=lambda item: item[1], reverse=True)
        return [_record_to_hit(record, score, "multimodal_sparse", rank) for rank, (record, score) in enumerate(rows[:k], start=1)]


@dataclass
class MultimodalHybridRetriever:
    """Hybrid retriever combining multimodal dense and sparse scores."""

    dense: MultimodalDenseRetriever
    sparse: MultimodalSparseRetriever
    alpha: float = 0.7

    def retrieve(
        self,
        query: str,
        k: int = 5,
        modality_weights: dict[str, float] | None = None,
        candidate_pool: int | None = None,
    ) -> list[MultimodalRetrieved]:
        if k <= 0 or not query.strip():
            return []

        pool = candidate_pool or max(k * 4, 24)
        dense_hits = self.dense.retrieve(query, k=pool, modality_weights=modality_weights, candidate_pool=pool)
        sparse_hits = self.sparse.retrieve(query, k=pool, modality_weights=modality_weights, candidate_pool=pool)

        dense_scores = {hit.chunk_id: hit.score for hit in dense_hits}
        sparse_scores = {hit.chunk_id: hit.score for hit in sparse_hits}

        if dense_scores:
            d_values = np.asarray(list(dense_scores.values()), dtype=np.float32)
            d_norm = dict(zip(dense_scores.keys(), _minmax(d_values), strict=False))
        else:
            d_norm = {}

        if sparse_scores:
            s_values = np.asarray(list(sparse_scores.values()), dtype=np.float32)
            s_norm = dict(zip(sparse_scores.keys(), _minmax(s_values), strict=False))
        else:
            s_norm = {}

        dense_lookup = {hit.chunk_id: hit for hit in dense_hits}
        sparse_lookup = {hit.chunk_id: hit for hit in sparse_hits}

        union_ids = set(dense_scores) | set(sparse_scores)
        if not union_ids:
            return []

        rows: list[tuple[MultimodalRetrieved, float]] = []
        for record_id in union_ids:
            fused = self.alpha * d_norm.get(record_id, 0.0) + (1.0 - self.alpha) * s_norm.get(record_id, 0.0)
            base = dense_lookup.get(record_id) or sparse_lookup.get(record_id)
            assert base is not None
            base.retriever = "multimodal_hybrid"
            rows.append((base, float(fused)))

        rows.sort(key=lambda item: item[1], reverse=True)

        out: list[MultimodalRetrieved] = []
        for rank, (base, score) in enumerate(rows[:k], start=1):
            out.append(
                MultimodalRetrieved(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    source=base.source,
                    text=base.text,
                    score=score,
                    retriever="multimodal_hybrid",
                    rank=rank,
                    modality=base.modality,
                    asset_path=base.asset_path,
                    graph_expanded=base.graph_expanded,
                    entities=list(base.entities),
                    doc_label_names=list(base.doc_label_names),
                )
            )
        return out

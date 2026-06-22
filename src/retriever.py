"""Retrieval strategies for Legal GraphRAG.

Implemented retrievers:
- DenseRetriever
- BM25Retriever
- HybridRetriever
- LocalGraphRetriever (GraphRAG local search)
- GlobalGraphRetriever (GraphRAG global search over community summaries)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx
import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi
from sklearn.preprocessing import minmax_scale

from src.config import RetrievalConfig
from src.embeddings import embed_query, embed_texts
from src.ingest import Chunk


BM25_STOP_WORDS = frozenset(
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
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "we",
        "our",
        "they",
        "their",
        "which",
        "who",
        "and",
        "or",
        "but",
        "not",
        "nor",
        "so",
        "yet",
        "both",
        "each",
        "about",
        "than",
        "more",
        "also",
        "such",
        "into",
        "over",
    }
)


def _tokenise(text: str) -> list[str]:
    """Tokenize legal text conservatively for BM25."""

    tokens = re.sub(r"[^a-z0-9]", " ", text.lower()).split()
    return [token for token in tokens if token not in BM25_STOP_WORDS and len(token) > 1]


def _minmax(values: np.ndarray) -> np.ndarray:
    """Min-max normalize values with degenerate guard."""

    if values.size == 0:
        return values
    if float(values.max()) == float(values.min()):
        return np.zeros_like(values)
    return minmax_scale(values)


@dataclass
class RetrievedChunk:
    """Uniform retrieval record consumed by generator/evaluator/agent."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    score: float
    retriever: str
    rank: int
    graph_expanded: bool = False
    entities: list[str] = field(default_factory=list)
    doc_label_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "score": self.score,
            "retriever": self.retriever,
            "rank": self.rank,
            "graph_expanded": self.graph_expanded,
            "entities": list(self.entities),
            "doc_label_names": list(self.doc_label_names),
        }


class DenseRetriever:
    """Dense vector retrieval using FAISS."""

    def __init__(self, faiss_index, chunks: list[Chunk], model: str = "qwen3-embedding:4b"):
        self.index = faiss_index
        self.chunks = chunks
        self.model = model

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if not query.strip() or k <= 0:
            return []

        query_vec = embed_query(query, model=self.model)
        scores, indices = self.index.search(query_vec.astype(np.float32), k)

        hits: list[RetrievedChunk] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    source=chunk.source,
                    text=chunk.text,
                    score=float(score),
                    retriever="dense",
                    rank=rank,
                )
            )
        return hits


class BM25Retriever:
    """Keyword retriever using Okapi BM25."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.bm25 = BM25Okapi([_tokenise(chunk.text) for chunk in chunks], k1=k1, b=b)
        logger.info("BM25 index built with {} chunks", len(chunks))

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        tokens = _tokenise(query)
        if not tokens or k <= 0:
            return []

        raw_scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        scores = _minmax(raw_scores)

        top_indices = np.argsort(-scores)[:k]
        hits: list[RetrievedChunk] = []
        for rank, idx in enumerate(top_indices, start=1):
            chunk = self.chunks[int(idx)]
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    source=chunk.source,
                    text=chunk.text,
                    score=float(scores[idx]),
                    retriever="bm25",
                    rank=rank,
                )
            )
        return hits


class HybridRetriever:
    """Dense + BM25 fusion using normalized weighted sum."""

    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, cfg: RetrievalConfig):
        self.dense = dense
        self.bm25 = bm25
        self.cfg = cfg

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if k <= 0:
            return []

        pool = self.cfg.candidate_pool
        dense_hits = self.dense.retrieve(query, k=pool)
        bm25_hits = self.bm25.retrieve(query, k=pool)

        dense_scores = {hit.chunk_id: hit.score for hit in dense_hits}
        bm25_scores = {hit.chunk_id: hit.score for hit in bm25_hits}

        dense_norm: dict[str, float]
        bm25_norm: dict[str, float]

        if dense_scores:
            dense_values = np.asarray(list(dense_scores.values()), dtype=np.float32)
            dense_norm_values = _minmax(dense_values)
            dense_norm = dict(zip(dense_scores.keys(), dense_norm_values, strict=False))
        else:
            dense_norm = {}

        if bm25_scores:
            bm25_values = np.asarray(list(bm25_scores.values()), dtype=np.float32)
            bm25_norm_values = _minmax(bm25_values)
            bm25_norm = dict(zip(bm25_scores.keys(), bm25_norm_values, strict=False))
        else:
            bm25_norm = {}

        union_ids = set(dense_scores) | set(bm25_scores)
        if not union_ids:
            return []

        dense_lookup = {hit.chunk_id: hit for hit in dense_hits}
        bm25_lookup = {hit.chunk_id: hit for hit in bm25_hits}

        scored_rows: list[tuple[RetrievedChunk, float]] = []
        alpha = self.cfg.hybrid_alpha
        for chunk_id in union_ids:
            fused = alpha * dense_norm.get(chunk_id, 0.0) + (1.0 - alpha) * bm25_norm.get(chunk_id, 0.0)
            base = dense_lookup.get(chunk_id) or bm25_lookup.get(chunk_id)
            assert base is not None
            scored_rows.append((base, float(fused)))

        scored_rows.sort(key=lambda row: row[1], reverse=True)

        hits: list[RetrievedChunk] = []
        for rank, (base, score) in enumerate(scored_rows[:k], start=1):
            hits.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    source=base.source,
                    text=base.text,
                    score=score,
                    retriever="hybrid",
                    rank=rank,
                )
            )
        return hits


class LocalGraphRetriever:
    """GraphRAG local search: dense seeds + graph expansion."""

    def __init__(
        self,
        dense: DenseRetriever,
        graph: nx.Graph,
        chunks_by_id: dict[str, Chunk],
        cfg: RetrievalConfig,
    ):
        self.dense = dense
        self.graph = graph
        self.chunks_by_id = chunks_by_id
        self.cfg = cfg

        self.doc_to_chunk_ids: dict[str, list[str]] = {}
        for chunk in chunks_by_id.values():
            self.doc_to_chunk_ids.setdefault(chunk.doc_id, []).append(chunk.chunk_id)

    def _doc_entities(self, doc_id: str) -> list[str]:
        doc_node = f"doc::{doc_id}"
        if doc_node not in self.graph:
            return []
        return [
            node
            for node in self.graph.neighbors(doc_node)
            if self.graph.nodes[node].get("node_type") == "entity"
        ]

    def _docs_for_entities(self, entity_ids: Iterable[str]) -> set[str]:
        doc_nodes: set[str] = set()
        for entity_id in entity_ids:
            if entity_id not in self.graph:
                continue
            for neighbor in self.graph.neighbors(entity_id):
                if self.graph.nodes[neighbor].get("node_type") == "doc":
                    doc_nodes.add(neighbor)
        return doc_nodes

    def _pick_representative_chunk(self, doc_id: str) -> Chunk | None:
        chunk_ids = self.doc_to_chunk_ids.get(doc_id, [])
        if not chunk_ids:
            return None
        return self.chunks_by_id.get(chunk_ids[0])

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if k <= 0:
            return []

        seeds = self.dense.retrieve(query, k=self.cfg.candidate_pool)

        seen_chunk_ids: set[str] = set()
        rows: list[RetrievedChunk] = []

        for seed in seeds:
            if seed.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(seed.chunk_id)

            entity_ids = self._doc_entities(seed.doc_id)
            entity_names = [self.graph.nodes[eid].get("name", eid) for eid in entity_ids]
            doc_attrs = self.graph.nodes.get(f"doc::{seed.doc_id}", {})

            rows.append(
                RetrievedChunk(
                    chunk_id=seed.chunk_id,
                    doc_id=seed.doc_id,
                    source=seed.source,
                    text=seed.text,
                    score=float(seed.score),
                    retriever="graph_local",
                    rank=0,
                    graph_expanded=False,
                    entities=entity_names,
                    doc_label_names=list(doc_attrs.get("label_names", [])),
                )
            )

        # Expansion from seed docs via shared entities.
        for seed in seeds:
            seed_entities = self._doc_entities(seed.doc_id)
            expanded_doc_nodes = self._docs_for_entities(seed_entities)
            expanded_doc_nodes.discard(f"doc::{seed.doc_id}")

            for doc_node in list(expanded_doc_nodes)[: self.cfg.graph_expansion_docs_per_seed]:
                doc_id = str(self.graph.nodes[doc_node].get("doc_id", ""))
                if not doc_id:
                    continue

                expanded_chunk = self._pick_representative_chunk(doc_id)
                if expanded_chunk is None:
                    continue
                if expanded_chunk.chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(expanded_chunk.chunk_id)

                rows.append(
                    RetrievedChunk(
                        chunk_id=expanded_chunk.chunk_id,
                        doc_id=expanded_chunk.doc_id,
                        source=expanded_chunk.source,
                        text=expanded_chunk.text,
                        score=float(seed.score) * self.cfg.graph_expansion_score_discount,
                        retriever="graph_local",
                        rank=0,
                        graph_expanded=True,
                        entities=[self.graph.nodes[eid].get("name", eid) for eid in seed_entities],
                        doc_label_names=list(self.graph.nodes[doc_node].get("label_names", [])),
                    )
                )

        rows.sort(key=lambda row: row.score, reverse=True)
        for rank, row in enumerate(rows[:k], start=1):
            row.rank = rank
        return rows[:k]


class GlobalGraphRetriever:
    """GraphRAG global search over LLM community summaries."""

    def __init__(self, community_summaries: dict[int, dict], embed_model: str = "qwen3-embedding:4b"):
        self.summaries = community_summaries
        self.embed_model = embed_model

        self.community_ids: list[int] = sorted(self.summaries.keys())
        self.summary_texts: list[str] = [self.summaries[cid]["summary"] for cid in self.community_ids]

        if self.summary_texts:
            logger.info("Embedding {} global community summaries", len(self.summary_texts))
            self.summary_vectors = embed_texts(
                self.summary_texts,
                model=self.embed_model,
                batch_size=8,
                max_workers=2,
            )
        else:
            self.summary_vectors = np.zeros((0, 1), dtype=np.float32)

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        if not self.community_ids or k <= 0:
            return []

        query_vector = embed_query(query, model=self.embed_model)
        scores = (self.summary_vectors @ query_vector.T).reshape(-1)
        top_indices = np.argsort(-scores)[:k]

        hits: list[RetrievedChunk] = []
        for rank, idx in enumerate(top_indices, start=1):
            community_id = self.community_ids[int(idx)]
            summary_record = self.summaries[community_id]
            hits.append(
                RetrievedChunk(
                    chunk_id=f"community::{community_id}",
                    doc_id=f"community::{community_id}",
                    source="community",
                    text=str(summary_record.get("summary", "")),
                    score=float(scores[idx]),
                    retriever="graph_global",
                    rank=rank,
                    graph_expanded=False,
                    entities=list(summary_record.get("entity_names", [])),
                )
            )
        return hits

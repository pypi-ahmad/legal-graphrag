"""Unit tests for multimodal dense/sparse/hybrid retrieval."""

from __future__ import annotations

import faiss
import numpy as np

from src.multimodal_index import MultimodalIndexBundle
from src.multimodal_retriever import (
    MultimodalDenseRetriever,
    MultimodalHybridRetriever,
    MultimodalSparseRetriever,
    infer_legal_modality_bias,
)
from src.multimodal_schema import MultimodalRecord


def _bundle() -> tuple[list[MultimodalRecord], MultimodalIndexBundle]:
    records = [
        MultimodalRecord(
            record_id="text::1",
            modality="text",
            source_doc_id="doc1",
            source_subset="scotus",
            content_text="The holding addresses due process doctrine.",
        ),
        MultimodalRecord(
            record_id="table::1",
            modality="table",
            source_doc_id="doc2",
            source_subset="mixed",
            content_text="Distribution table of SCOTUS labels and counts.",
        ),
        MultimodalRecord(
            record_id="diagram::1",
            modality="diagram",
            source_doc_id="doc3",
            source_subset="mixed",
            content_text="Relationship diagram connecting entities and legal documents.",
        ),
    ]

    matrix = np.asarray(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(2)
    index.add(matrix)

    bundle = MultimodalIndexBundle(records=records, embeddings=matrix, index=index, embed_model="dummy-embed")
    return records, bundle


def test_infer_legal_modality_bias_detects_table_intent():
    weights = infer_legal_modality_bias("Compare counts and distribution by source.")
    assert weights["table"] > 1.0


def test_multimodal_dense_retriever_with_stubbed_query_embedding():
    records, bundle = _bundle()
    retriever = MultimodalDenseRetriever(
        records=records,
        index_bundle=bundle,
        query_embed_fn=lambda _q, _model: np.asarray([[1.0, 0.0]], dtype=np.float32),
    )

    hits = retriever.retrieve("due process holding", k=2)
    assert len(hits) == 2
    assert hits[0].chunk_id in {"text::1", "table::1"}


def test_multimodal_sparse_retriever_finds_lexical_match():
    records, _ = _bundle()
    retriever = MultimodalSparseRetriever(records=records)

    hits = retriever.retrieve("distribution counts table", k=2)
    assert len(hits) == 2
    assert hits[0].modality in {"table", "text"}


def test_multimodal_hybrid_retriever_combines_signals():
    records, bundle = _bundle()
    dense = MultimodalDenseRetriever(
        records=records,
        index_bundle=bundle,
        query_embed_fn=lambda _q, _model: np.asarray([[0.9, 0.1]], dtype=np.float32),
    )
    sparse = MultimodalSparseRetriever(records=records)
    hybrid = MultimodalHybridRetriever(dense=dense, sparse=sparse, alpha=0.7)

    hits = hybrid.retrieve("distribution table with legal counts", k=3)
    assert len(hits) == 3
    assert hits[0].retriever == "multimodal_hybrid"

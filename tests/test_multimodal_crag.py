"""Unit tests for multimodal CRAG controller."""

from __future__ import annotations

from dataclasses import dataclass

from src.multimodal_crag import MultimodalCRAG, RetrievalGrade
from src.multimodal_schema import MultimodalRetrieved
from src.retriever import RetrievedChunk


@dataclass
class _StubRetriever:
    rows: list[MultimodalRetrieved]
    called: int = 0

    def retrieve(self, query: str, k: int = 5, modality_weights=None, candidate_pool=None):
        del query, modality_weights, candidate_pool
        self.called += 1
        return self.rows[:k]


@dataclass
class _StubGraphFallback:
    rows: list[RetrievedChunk]
    called: int = 0

    def retrieve(self, query: str, k: int = 5):
        del query
        self.called += 1
        return self.rows[:k]


def _row(chunk_id: str, score: float, modality: str = "text") -> MultimodalRetrieved:
    return MultimodalRetrieved(
        chunk_id=chunk_id,
        doc_id=f"{chunk_id}_doc",
        source="mixed",
        text=f"Context for {chunk_id}",
        score=score,
        retriever="stub",
        rank=1,
        modality=modality,
    )


def _grade_high(_q: str, hit: MultimodalRetrieved, _model: str) -> RetrievalGrade:
    return RetrievalGrade(
        chunk_id=hit.chunk_id,
        relevance=5,
        legal_specificity=5,
        groundedness=5,
        score=1.0,
        reason="high",
    )


def _grade_low(_q: str, hit: MultimodalRetrieved, _model: str) -> RetrievalGrade:
    return RetrievalGrade(
        chunk_id=hit.chunk_id,
        relevance=1,
        legal_specificity=1,
        groundedness=1,
        score=0.2,
        reason="low",
    )


def test_crag_accepts_high_quality_initial_context():
    base = _StubRetriever(rows=[_row("base_1", 0.9), _row("base_2", 0.8)])
    fallback = _StubRetriever(rows=[_row("fallback_1", 0.95, modality="table")])

    crag = MultimodalCRAG(
        base_retriever=base,  # type: ignore[arg-type]
        fallback_multimodal=fallback,
        fallback_graph_text=None,
        grader_fn=_grade_high,
        quality_threshold=0.6,
        min_useful_hits=1,
    )

    result = crag.retrieve_with_trace("What is the holding?", k=2)
    assert len(result.hits) == 2
    assert result.trace.decision == "accept_initial"
    assert fallback.called == 0


def test_crag_runs_corrective_branch_for_low_quality_context():
    base = _StubRetriever(rows=[_row("base_1", 0.6)])
    fallback = _StubRetriever(rows=[_row("fallback_1", 0.9, modality="table")])
    graph_fallback = _StubGraphFallback(
        rows=[
            RetrievedChunk(
                chunk_id="graph_1",
                doc_id="graph_doc_1",
                source="scotus",
                text="Graph-expanded legal context.",
                score=0.7,
                retriever="graph_local",
                rank=1,
            )
        ]
    )

    crag = MultimodalCRAG(
        base_retriever=base,  # type: ignore[arg-type]
        fallback_multimodal=fallback,
        fallback_graph_text=graph_fallback,  # type: ignore[arg-type]
        grader_fn=_grade_low,
        quality_threshold=0.7,
        min_useful_hits=2,
    )

    result = crag.retrieve_with_trace("Compare distribution and relationships", k=3)
    ids = {hit.chunk_id for hit in result.hits}
    assert result.trace.decision == "corrective_retrieval"
    assert "fallback_1" in ids
    assert "graph_1" in ids
    assert fallback.called == 1
    assert graph_fallback.called == 1

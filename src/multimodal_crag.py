"""Corrective RAG (CRAG) controller for multimodal legal retrieval.

This module grades retrieval quality, decides whether context is sufficient,
and triggers corrective retrieval when initial context quality is too low.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from loguru import logger

from src.multimodal_retriever import (
    MultimodalDenseRetriever,
    MultimodalHybridRetriever,
    MultimodalSparseRetriever,
)
from src.multimodal_schema import MultimodalRetrieved
from src.ollama_client import chat_with_retry
from src.retriever import LocalGraphRetriever, RetrievedChunk
from src.runtime import strict_runtime_enabled


class MultimodalRetrieverLike(Protocol):
    """Protocol for multimodal retrievers used by CRAG."""

    def retrieve(
        self,
        query: str,
        k: int = 5,
        modality_weights: dict[str, float] | None = None,
        candidate_pool: int | None = None,
    ) -> list[MultimodalRetrieved]:
        """Return ranked multimodal retrieval hits."""


def _safe_json_loads(text: str) -> dict:
    """Parse JSON with a fenced-code fallback."""

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        cleaned = text.replace("```json", "").replace("```", "").strip()
        return json.loads(cleaned)


def _chunk_to_multimodal(hit: RetrievedChunk, rank: int, retriever_name: str) -> MultimodalRetrieved:
    """Convert text retrieval hit into multimodal-compatible retrieval row."""

    return MultimodalRetrieved(
        chunk_id=hit.chunk_id,
        doc_id=hit.doc_id,
        source=hit.source,
        text=hit.text,
        score=float(hit.score),
        retriever=retriever_name,
        rank=rank,
        modality="text",
        asset_path=None,
        graph_expanded=hit.graph_expanded,
        entities=list(hit.entities),
        doc_label_names=list(hit.doc_label_names),
    )


def _corrective_modality_weights(query: str) -> dict[str, float]:
    """Return CRAG corrective modality weights for legal queries."""

    q = query.lower()
    weights = {"text": 1.0, "table": 1.0, "diagram": 1.0}

    if any(marker in q for marker in ("compare", "distribution", "trend", "count", "ratio", "table")):
        weights["table"] *= 1.35
    if any(marker in q for marker in ("relationship", "network", "path", "connected", "diagram")):
        weights["diagram"] *= 1.35
    if any(marker in q for marker in ("holding", "statute", "article", "constitutional", "doctrine")):
        weights["text"] *= 1.2

    return weights


CRAG_GRADER_PROMPT = """\
You are grading retrieval context quality for legal QA.

Given a legal question and one retrieved context item, score:
- relevance (1-5)
- legal_specificity (1-5)
- groundedness (1-5)

Return strict JSON only:
{{
  "relevance": 1,
  "legal_specificity": 1,
  "groundedness": 1,
  "reason": "short reason"
}}

Question: {question}
Modality: {modality}
Source: {source}
Context:
{context}
"""


@dataclass
class RetrievalGrade:
    """One CRAG grade row for a retrieved context item."""

    chunk_id: str
    relevance: int
    legal_specificity: int
    groundedness: int
    score: float
    reason: str

    def to_dict(self) -> dict:
        """Serialize grade row."""

        return {
            "chunk_id": self.chunk_id,
            "relevance": int(self.relevance),
            "legal_specificity": int(self.legal_specificity),
            "groundedness": int(self.groundedness),
            "score": float(self.score),
            "reason": self.reason,
        }


@dataclass
class MultimodalCRAGTrace:
    """Trace payload describing CRAG routing decisions."""

    question: str
    initial_hit_count: int
    useful_hit_count: int
    quality_score: float
    decision: str
    steps: list[str] = field(default_factory=list)
    grades: list[RetrievalGrade] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize trace to JSON-safe dict."""

        return {
            "question": self.question,
            "initial_hit_count": int(self.initial_hit_count),
            "useful_hit_count": int(self.useful_hit_count),
            "quality_score": float(self.quality_score),
            "decision": self.decision,
            "steps": list(self.steps),
            "grades": [grade.to_dict() for grade in self.grades],
        }


@dataclass
class MultimodalCRAGResult:
    """Final CRAG retrieval output."""

    hits: list[MultimodalRetrieved]
    trace: MultimodalCRAGTrace


class MultimodalCRAG:
    """Corrective retrieval controller for multimodal legal RAG.

    Example:
        >>> controller = MultimodalCRAG(base_retriever=hybrid)
        >>> result = controller.retrieve_with_trace(
        ...     "Compare the corpus-level rights distributions.",
        ...     k=5,
        ... )
        >>> len(result.hits)
        5
    """

    def __init__(
        self,
        base_retriever: MultimodalHybridRetriever,
        *,
        fallback_multimodal: MultimodalRetrieverLike | None = None,
        fallback_graph_text: LocalGraphRetriever | None = None,
        judge_model: str = "granite4.1:8b",
        quality_threshold: float = 0.55,
        min_useful_hits: int = 1,
        max_grade_hits: int = 3,
        grader_fn: Callable[[str, MultimodalRetrieved, str], RetrievalGrade] | None = None,
    ):
        self.base_retriever = base_retriever
        self.fallback_multimodal = fallback_multimodal
        self.fallback_graph_text = fallback_graph_text
        self.judge_model = judge_model
        self.quality_threshold = quality_threshold
        self.min_useful_hits = min_useful_hits
        self.max_grade_hits = max_grade_hits
        self.grader_fn = grader_fn or self._grade_hit_with_llm

    def _grade_hit_with_llm(
        self,
        question: str,
        hit: MultimodalRetrieved,
        judge_model: str,
    ) -> RetrievalGrade:
        """Grade one hit with the configured LLM judge."""

        prompt = CRAG_GRADER_PROMPT.format(
            question=question,
            modality=hit.modality,
            source=hit.source,
            context=hit.text[:2_500],
        )
        last_exc: Exception | None = None
        try:
            response = None
            for attempt, timeout_s in enumerate((20, 30, 45), start=1):
                try:
                    response = chat_with_retry(
                        model=judge_model,
                        messages=[{"role": "user", "content": prompt}],
                        format="json",
                        options={"temperature": 0, "num_predict": 140},
                        keep_alive="30m",
                        timeout_seconds=timeout_s,
                        max_retries=2,
                        request_label="multimodal_crag_grade",
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt == 3:
                        raise
                    time.sleep(float(attempt))
            if response is None:
                raise RuntimeError(f"CRAG grader returned no response: {last_exc!r}")
            parsed = _safe_json_loads(response["message"]["content"])
            relevance = int(parsed.get("relevance", 3))
            legal_specificity = int(parsed.get("legal_specificity", 3))
            groundedness = int(parsed.get("groundedness", 3))
            reason = str(parsed.get("reason", "")).strip()[:220]
        except Exception as exc:  # pragma: no cover - runtime LLM failures
            if strict_runtime_enabled():
                raise RuntimeError(
                    f"CRAG grading failed in strict mode for chunk={hit.chunk_id}: {exc!r}"
                ) from exc
            logger.warning("CRAG grading failed for {}: {!r}", hit.chunk_id, exc)
            relevance, legal_specificity, groundedness = 3, 3, 3
            reason = f"grader_failed: {type(exc).__name__}"

        mean_score = (relevance + legal_specificity + groundedness) / 15.0
        return RetrievalGrade(
            chunk_id=hit.chunk_id,
            relevance=relevance,
            legal_specificity=legal_specificity,
            groundedness=groundedness,
            score=float(mean_score),
            reason=reason,
        )

    def _grade_hits(self, question: str, hits: list[MultimodalRetrieved]) -> list[RetrievalGrade]:
        """Grade top hits and return per-hit CRAG scores."""

        grades: list[RetrievalGrade] = []
        for hit in hits[: self.max_grade_hits]:
            grades.append(self.grader_fn(question, hit, self.judge_model))
        return grades

    @staticmethod
    def _quality_summary(grades: list[RetrievalGrade], threshold: float) -> tuple[float, int]:
        """Return average quality score and count of useful hits."""

        if not grades:
            return 0.0, 0
        scores = [grade.score for grade in grades]
        useful = sum(1 for score in scores if score >= threshold)
        return float(sum(scores) / len(scores)), useful

    @staticmethod
    def _dedupe_merge(rows: list[MultimodalRetrieved], k: int) -> list[MultimodalRetrieved]:
        """Merge hits by chunk id, keeping highest-score instance."""

        best: dict[str, MultimodalRetrieved] = {}
        for row in rows:
            current = best.get(row.chunk_id)
            if current is None or row.score > current.score:
                best[row.chunk_id] = row

        merged = sorted(best.values(), key=lambda row: row.score, reverse=True)[:k]
        for rank, row in enumerate(merged, start=1):
            row.rank = rank
        return merged

    def retrieve_with_trace(
        self,
        question: str,
        k: int = 5,
        modality_weights: dict[str, float] | None = None,
    ) -> MultimodalCRAGResult:
        """Retrieve multimodal context with CRAG quality control."""

        if k <= 0 or not question.strip():
            trace = MultimodalCRAGTrace(
                question=question,
                initial_hit_count=0,
                useful_hit_count=0,
                quality_score=0.0,
                decision="empty_input",
                steps=["Input was empty or k<=0; returning empty list."],
                grades=[],
            )
            return MultimodalCRAGResult(hits=[], trace=trace)

        candidate_pool = max(k * 4, 24)
        initial_hits = self.base_retriever.retrieve(
            question,
            k=candidate_pool,
            modality_weights=modality_weights,
            candidate_pool=candidate_pool,
        )

        grades = self._grade_hits(question, initial_hits)
        quality_score, useful_count = self._quality_summary(grades, self.quality_threshold)

        trace = MultimodalCRAGTrace(
            question=question,
            initial_hit_count=len(initial_hits),
            useful_hit_count=useful_count,
            quality_score=quality_score,
            decision="accept_initial",
            steps=[
                f"Retrieved {len(initial_hits)} initial multimodal candidates.",
                f"Graded top {len(grades)} candidates with judge={self.judge_model}.",
                f"Quality score={quality_score:.3f}, useful_hits={useful_count}.",
            ],
            grades=grades,
        )

        if useful_count >= self.min_useful_hits and quality_score >= self.quality_threshold:
            final_hits = self._dedupe_merge(initial_hits, k=k)
            trace.steps.append("Initial context quality passed threshold; no corrective retrieval.")
            return MultimodalCRAGResult(hits=final_hits, trace=trace)

        trace.decision = "corrective_retrieval"
        trace.steps.append("Initial context quality below threshold; running corrective retrieval.")

        corrective_hits: list[MultimodalRetrieved] = list(initial_hits)

        corrective_weights = _corrective_modality_weights(question)
        if modality_weights:
            for key, value in modality_weights.items():
                corrective_weights[key] = corrective_weights.get(key, 1.0) * float(value)

        if self.fallback_multimodal is not None:
            fallback_hits = self.fallback_multimodal.retrieve(
                question,
                k=candidate_pool,
                modality_weights=corrective_weights,
                candidate_pool=candidate_pool,
            )
            corrective_hits.extend(fallback_hits)
            trace.steps.append(
                f"Fallback multimodal retriever added {len(fallback_hits)} candidates with corrective modality boosts."
            )

        if self.fallback_graph_text is not None:
            graph_hits = self.fallback_graph_text.retrieve(question, k=candidate_pool)
            converted = [
                _chunk_to_multimodal(hit, rank=idx + 1, retriever_name="crag_graph_text")
                for idx, hit in enumerate(graph_hits)
            ]
            corrective_hits.extend(converted)
            trace.steps.append(
                f"Graph-text fallback added {len(converted)} text candidates from local graph expansion."
            )

        final_hits = self._dedupe_merge(corrective_hits, k=k)
        trace.steps.append(f"Returning {len(final_hits)} deduplicated candidates after corrective branch.")

        return MultimodalCRAGResult(hits=final_hits, trace=trace)

    def retrieve(
        self,
        question: str,
        k: int = 5,
        modality_weights: dict[str, float] | None = None,
    ) -> list[MultimodalRetrieved]:
        """Compatibility wrapper returning only retrieved hits."""

        return self.retrieve_with_trace(question=question, k=k, modality_weights=modality_weights).hits


def build_default_multimodal_crag(
    *,
    dense: MultimodalDenseRetriever,
    sparse: MultimodalSparseRetriever,
    hybrid: MultimodalHybridRetriever,
    graph_local_fallback: LocalGraphRetriever | None = None,
    judge_model: str = "granite4.1:8b",
) -> MultimodalCRAG:
    """Build a default CRAG controller for multimodal legal retrieval.

    The default corrective branch uses:
    1) hybrid multimodal retrieval with corrective modality boosts
    2) optional local graph-text fallback
    """

    fallback = MultimodalHybridRetriever(dense=dense, sparse=sparse, alpha=hybrid.alpha)
    return MultimodalCRAG(
        base_retriever=hybrid,
        fallback_multimodal=fallback,
        fallback_graph_text=graph_local_fallback,
        judge_model=judge_model,
    )

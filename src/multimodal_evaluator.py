"""Evaluation utilities for multimodal legal RAG.

This module extends the base evaluator with RAG-specific metrics:
- faithfulness
- context_precision
- context_recall
- answer_relevancy
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.config import EvalConfig, ModelConfig
from src.evaluator import (
    GenerationEval,
    evaluate_generation,
    f1_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def _norm(text: str) -> str:
    """Normalize text for lexical-overlap metrics."""

    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _token_set(text: str) -> set[str]:
    """Tokenize normalized text into a set."""

    if not text:
        return set()
    return set(_norm(text).split())


def _overlap_f1(left: set[str], right: set[str]) -> float:
    """Compute F1 overlap between two token sets."""

    if not left or not right:
        return 0.0
    overlap = len(left & right)
    precision = overlap / len(left) if left else 0.0
    recall = overlap / len(right) if right else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def faithfulness_score(answer: str, contexts: list[str]) -> float:
    """Approximate faithfulness via answer/context lexical support."""

    answer_tokens = _token_set(answer)
    context_tokens = set().union(*[_token_set(text) for text in contexts]) if contexts else set()
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def context_precision_score(contexts: list[str], reference: str) -> float:
    """Context precision: context tokens that match reference tokens."""

    context_tokens = set().union(*[_token_set(text) for text in contexts]) if contexts else set()
    reference_tokens = _token_set(reference)
    if not context_tokens:
        return 0.0
    return len(context_tokens & reference_tokens) / len(context_tokens)


def context_recall_score(contexts: list[str], reference: str) -> float:
    """Context recall: reference tokens covered by contexts."""

    context_tokens = set().union(*[_token_set(text) for text in contexts]) if contexts else set()
    reference_tokens = _token_set(reference)
    if not reference_tokens:
        return 0.0
    return len(context_tokens & reference_tokens) / len(reference_tokens)


def answer_relevancy_score(question: str, answer: str, reference: str | None = None) -> float:
    """Answer relevancy from token-overlap F1 with question (and optional reference)."""

    answer_tokens = _token_set(answer)
    question_tokens = _token_set(question)
    query_score = _overlap_f1(answer_tokens, question_tokens)

    if reference is None:
        return query_score

    reference_tokens = _token_set(reference)
    ref_score = _overlap_f1(answer_tokens, reference_tokens)
    return (query_score + ref_score) / 2.0


@dataclass
class MultimodalRetrievalEval:
    """Per-query retrieval evaluation row for multimodal systems."""

    query: str
    retrieved_ids: list[str]
    relevant_ids: list[str]
    k: int
    p_at_k: float
    r_at_k: float
    f1_at_k: float
    rr: float
    ndcg_at_k: float


@dataclass
class MultimodalRAGEval:
    """Per-query RAG quality row."""

    query: str
    faithfulness: float
    context_precision: float
    context_recall: float
    answer_relevancy: float


@dataclass
class MultimodalSystemReport:
    """Full multimodal evaluation report container."""

    system_name: str
    retrieval: list[MultimodalRetrievalEval] = field(default_factory=list)
    generation: list[GenerationEval] = field(default_factory=list)
    rag: list[MultimodalRAGEval] = field(default_factory=list)

    def retrieval_summary(self) -> dict[str, float | int]:
        """Aggregate retrieval metrics."""

        if not self.retrieval:
            return {}
        keys = ["p_at_k", "r_at_k", "f1_at_k", "rr", "ndcg_at_k"]
        return {
            key: round(float(np.mean([getattr(row, key) for row in self.retrieval])), 4)
            for key in keys
        } | {"n_queries": len(self.retrieval)}

    def generation_summary(self) -> dict[str, float | int]:
        """Aggregate generation metrics (including optional judge metrics)."""

        if not self.generation:
            return {}

        keys = [
            "em",
            "bleu",
            "rouge1",
            "rouge2",
            "rougeL",
            "meteor",
            "bertscore_p",
            "bertscore_r",
            "bertscore_f1",
        ]
        summary = {
            key: round(float(np.mean([getattr(row, key) for row in self.generation])), 4)
            for key in keys
        }

        judged = [row.judge for row in self.generation if row.judge is not None]
        if judged:
            for dim in (
                "correctness",
                "relevance",
                "completeness",
                "groundedness",
                "hallucination_risk",
            ):
                summary[f"judge_{dim}"] = round(float(np.mean([judge[dim] for judge in judged])) / 5.0, 4)
            summary["judge_n"] = len(judged)

        summary["n_queries"] = len(self.generation)
        return summary

    def rag_summary(self) -> dict[str, float | int]:
        """Aggregate RAG-specific metrics."""

        if not self.rag:
            return {}

        keys = ["faithfulness", "context_precision", "context_recall", "answer_relevancy"]
        return {
            key: round(float(np.mean([getattr(row, key) for row in self.rag])), 4)
            for key in keys
        } | {"n_queries": len(self.rag)}

    def to_payload(self) -> dict[str, Any]:
        """Serialize report to dict."""

        return {
            "system_name": self.system_name,
            "retrieval_summary": self.retrieval_summary(),
            "generation_summary": self.generation_summary(),
            "rag_summary": self.rag_summary(),
            "retrieval": [asdict(row) for row in self.retrieval],
            "generation": [asdict(row) for row in self.generation],
            "rag": [asdict(row) for row in self.rag],
        }


def evaluate_multimodal_retrieval(
    queries: list[dict],
    retriever,
    k: int,
    relevant_key: str = "relevant_doc_ids",
) -> list[MultimodalRetrievalEval]:
    """Evaluate retrieval for multimodal retrievers.

    Args:
        queries: Evaluation query objects.
        retriever: Retriever exposing ``retrieve(query, k)``.
        k: Retrieval cutoff.
        relevant_key: Field with relevant document IDs.

    Returns:
        List of :class:`MultimodalRetrievalEval`.
    """

    rows: list[MultimodalRetrievalEval] = []
    for query in queries:
        question = query["question"]
        relevant_ids = list(query[relevant_key])
        hits = retriever.retrieve(question, k=k)
        retrieved_ids = [hit.doc_id for hit in hits]

        rows.append(
            MultimodalRetrievalEval(
                query=question,
                retrieved_ids=retrieved_ids,
                relevant_ids=relevant_ids,
                k=k,
                p_at_k=precision_at_k(retrieved_ids, relevant_ids, k),
                r_at_k=recall_at_k(retrieved_ids, relevant_ids, k),
                f1_at_k=f1_at_k(retrieved_ids, relevant_ids, k),
                rr=mrr(retrieved_ids, relevant_ids),
                ndcg_at_k=ndcg_at_k(retrieved_ids, relevant_ids, k),
            )
        )
    return rows


def evaluate_multimodal_rag(
    queries: list[dict],
    generated: list,
) -> list[MultimodalRAGEval]:
    """Evaluate RAG-specific quality metrics for generated outputs."""

    if len(queries) != len(generated):
        raise ValueError("`queries` and `generated` must have identical length")

    rows: list[MultimodalRAGEval] = []
    for query, answer_obj in zip(queries, generated, strict=False):
        contexts = [chunk.text for chunk in answer_obj.context_chunks]
        question = str(query["question"])
        reference = str(query.get("reference", ""))

        rows.append(
            MultimodalRAGEval(
                query=question,
                faithfulness=faithfulness_score(answer_obj.answer, contexts),
                context_precision=context_precision_score(contexts, reference),
                context_recall=context_recall_score(contexts, reference),
                answer_relevancy=answer_relevancy_score(question, answer_obj.answer, reference=reference),
            )
        )

    return rows


def evaluate_multimodal_system(
    *,
    system_name: str,
    queries: list[dict],
    retriever,
    generated: list,
    references: list[str],
    eval_cfg: EvalConfig,
    model_cfg: ModelConfig,
    run_judge: bool = True,
) -> MultimodalSystemReport:
    """Run full multimodal evaluation for one system.

    Args:
        system_name: Report/system name.
        queries: Evaluation query rows.
        retriever: Retrieval system.
        generated: Generated answers list.
        references: Ground-truth references aligned with ``generated``.
        eval_cfg: Evaluation configuration.
        model_cfg: Model configuration (judge model included).
        run_judge: Whether to run LLM-as-a-judge.

    Returns:
        Fully populated :class:`MultimodalSystemReport`.
    """

    if len(generated) != len(references):
        raise ValueError("`generated` and `references` must have identical length")
    if len(queries) != len(generated):
        raise ValueError("`queries` and `generated` must have identical length")

    report = MultimodalSystemReport(system_name=system_name)
    report.retrieval = evaluate_multimodal_retrieval(queries, retriever, k=eval_cfg.k)
    report.generation = evaluate_generation(
        generated=generated,
        references=references,
        cfg=eval_cfg,
        model_cfg=model_cfg,
        run_judge=run_judge,
    )
    report.rag = evaluate_multimodal_rag(queries=queries, generated=generated)
    return report


def save_multimodal_report(report: MultimodalSystemReport, path: Path) -> None:
    """Persist multimodal report as JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_payload(), indent=2, default=str))


def harmonic_mean(values: list[float]) -> float:
    """Compute harmonic mean with zero-safe handling."""

    filtered = [value for value in values if value > 0]
    if not filtered:
        return 0.0
    return len(filtered) / sum(1.0 / value for value in filtered)


def composite_rag_score(row: MultimodalRAGEval) -> float:
    """Compute one composite RAG quality score from the four RAG metrics."""

    return harmonic_mean(
        [
            max(0.0, min(1.0, row.faithfulness)),
            max(0.0, min(1.0, row.context_precision)),
            max(0.0, min(1.0, row.context_recall)),
            max(0.0, min(1.0, row.answer_relevancy)),
        ]
    )


def ndcg_from_graded_relevance(relevances: list[float], k: int) -> float:
    """Compute NDCG@K for graded relevance values.

    This utility is useful when multimodal annotations provide graded
    relevance labels instead of binary relevance.
    """

    if k <= 0:
        return 0.0

    gains = relevances[:k]
    if not gains:
        return 0.0

    dcg = 0.0
    for rank, gain in enumerate(gains, start=1):
        dcg += (2.0 ** gain - 1.0) / math.log2(rank + 1)

    ideal = sorted(gains, reverse=True)
    idcg = 0.0
    for rank, gain in enumerate(ideal, start=1):
        idcg += (2.0 ** gain - 1.0) / math.log2(rank + 1)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg

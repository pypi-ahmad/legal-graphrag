"""Evaluation suite for Legal GraphRAG.

Includes:
- Retrieval metrics: Precision@K, Recall@K, F1@K, MRR, NDCG@K
- Generation metrics: EM, BLEU, ROUGE-1/2/L, METEOR, BERTScore
- LLM-as-a-Judge: correctness, relevance, completeness, groundedness,
  hallucination risk
"""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
import numpy as np
from loguru import logger
from tqdm import tqdm

from src.config import EvalConfig, ModelConfig
from src.ollama_client import chat_with_retry
from src.retriever import RetrievedChunk
from src.runtime import strict_runtime_enabled


def _norm(text: str) -> str:
    """Normalize text for exact-match style metrics."""

    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------
def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Precision@K for binary relevance."""

    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant = set(relevant_ids)
    return float(sum(1 for item in top_k if item in relevant)) / float(k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Recall@K for binary relevance."""

    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant = set(relevant_ids)
    return float(sum(1 for item in top_k if item in relevant)) / float(len(relevant))


def f1_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """F1@K as harmonic mean of precision and recall."""

    precision = precision_at_k(retrieved_ids, relevant_ids, k)
    recall = recall_at_k(retrieved_ids, relevant_ids, k)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def mrr(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Reciprocal rank of first relevant hit."""

    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1.0 / float(rank)
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """NDCG@K with binary relevance and logarithmic discount."""

    if k <= 0:
        return 0.0

    relevant = set(relevant_ids)
    gains = [1.0 if item in relevant else 0.0 for item in retrieved_ids[:k]]

    dcg = 0.0
    for rank, gain in enumerate(gains, start=1):
        dcg += gain / math.log2(rank + 1)

    ideal_hits = min(k, len(relevant))
    if ideal_hits == 0:
        return 0.0

    idcg = 0.0
    for rank in range(1, ideal_hits + 1):
        idcg += 1.0 / math.log2(rank + 1)

    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Generation metrics
# ---------------------------------------------------------------------------
def exact_match(prediction: str, reference: str) -> float:
    """Exact match over normalized strings."""

    return 1.0 if _norm(prediction) == _norm(reference) else 0.0


def _bleu_score(prediction: str, reference: str) -> float:
    """Smoothed BLEU score for single prediction-reference pair."""

    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    pred_tokens = _norm(prediction).split()
    ref_tokens = _norm(reference).split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    smoothing = SmoothingFunction().method1
    try:
        return float(corpus_bleu([[ref_tokens]], [pred_tokens], smoothing_function=smoothing))
    except Exception:
        return 0.0


def _rouge_scores(prediction: str, reference: str) -> dict[str, float]:
    """ROUGE-1/2/L F1 scores."""

    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return {
        "rouge1": float(scores["rouge1"].fmeasure),
        "rouge2": float(scores["rouge2"].fmeasure),
        "rougeL": float(scores["rougeL"].fmeasure),
    }


def _meteor_score(prediction: str, reference: str) -> float:
    """METEOR score for one prediction-reference pair."""

    from nltk.translate.meteor_score import meteor_score

    pred_tokens = _norm(prediction).split()
    ref_tokens = _norm(reference).split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    try:
        return float(meteor_score([ref_tokens], pred_tokens))
    except Exception:
        return 0.0


_BERT_SCORER = None
_BERT_SCORER_MODEL = None


def _bertscore_batch(predictions: list[str], references: list[str], model_type: str) -> dict[str, list[float]]:
    """Batch BERTScore computation with lazy model initialization."""

    global _BERT_SCORER, _BERT_SCORER_MODEL

    from bert_score import BERTScorer

    if _BERT_SCORER is None or _BERT_SCORER_MODEL != model_type:
        _BERT_SCORER = BERTScorer(
            model_type=model_type,
            lang="en",
            rescale_with_baseline=False,
            device="cpu",
        )
        _BERT_SCORER_MODEL = model_type

    precision, recall, f1 = _BERT_SCORER.score(predictions, references)
    return {
        "bertscore_p": [float(value) for value in precision],
        "bertscore_r": [float(value) for value in recall],
        "bertscore_f1": [float(value) for value in f1],
    }


JUDGE_PROMPT = """\
You are a strict legal QA evaluator.

Given a question, answer, and retrieval context, score from 1 to 5:
- correctness
- relevance
- completeness
- groundedness
- hallucination_risk

Return JSON only:
{{
  "correctness": 1,
  "relevance": 1,
  "completeness": 1,
  "groundedness": 1,
  "hallucination_risk": 1,
  "reason": "one short sentence"
}}

Context:
{context}

Question: {question}

Answer: {answer}
"""


def _judge_one(question: str, answer: str, context: str, cfg: ModelConfig) -> dict:
    """Run one LLM-as-a-judge evaluation call."""

    prompt = JUDGE_PROMPT.format(
        context=context[:7_000],
        question=question,
        answer=answer[:3_000],
    )
    try:
        response = chat_with_retry(
            model=cfg.judge_model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0, "num_predict": 300},
            timeout_seconds=20,
            max_retries=3,
            request_label="llm_judge",
        )
        parsed = json.loads(response["message"]["content"])

        return {
            "correctness": int(parsed.get("correctness", 3)),
            "relevance": int(parsed.get("relevance", 3)),
            "completeness": int(parsed.get("completeness", 3)),
            "groundedness": int(parsed.get("groundedness", 3)),
            "hallucination_risk": int(parsed.get("hallucination_risk", 3)),
            "reason": str(parsed.get("reason", "")).strip()[:280],
        }
    except Exception as exc:  # pragma: no cover
        if strict_runtime_enabled():
            raise RuntimeError(
                f"LLM judge failed in strict mode for model={cfg.judge_model}: {exc!r}"
            ) from exc
        logger.warning("LLM judge failed: {!r}", exc)
        return {
            "correctness": 3,
            "relevance": 3,
            "completeness": 3,
            "groundedness": 3,
            "hallucination_risk": 3,
            "reason": f"judge_failed: {type(exc).__name__}",
        }


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class RetrievalEval:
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
class GenerationEval:
    query: str
    answer: str
    reference: str
    em: float
    bleu: float
    rouge1: float
    rouge2: float
    rougeL: float
    meteor: float
    bertscore_p: float
    bertscore_r: float
    bertscore_f1: float
    judge: dict | None = None


@dataclass
class SystemReport:
    system_name: str
    retrieval: list[RetrievalEval] = field(default_factory=list)
    generation: list[GenerationEval] = field(default_factory=list)

    def retrieval_summary(self) -> dict:
        if not self.retrieval:
            return {}

        keys = ["p_at_k", "r_at_k", "f1_at_k", "rr", "ndcg_at_k"]
        return {
            key: round(float(np.mean([getattr(row, key) for row in self.retrieval])), 4)
            for key in keys
        } | {"n_queries": len(self.retrieval)}

    def generation_summary(self) -> dict:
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


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------
def _build_context_text(chunks: list[RetrievedChunk]) -> str:
    """Concatenate retrieved chunks for judge context."""

    blocks = [f"[{idx + 1}] {chunk.text}" for idx, chunk in enumerate(chunks)]
    return "\n\n---\n\n".join(blocks)


def evaluate_retrieval(queries: list[dict], retriever, k: int, relevant_key: str = "relevant_doc_ids") -> list[RetrievalEval]:
    """Evaluate retrieval metrics for one retriever over a query set."""

    rows: list[RetrievalEval] = []

    for query in queries:
        question = query["question"]
        relevant_ids = list(query[relevant_key])
        hits = retriever.retrieve(question, k=k)

        if hits and hits[0].source == "community":
            # For global retriever, map communities to member doc IDs.
            expanded_doc_ids: list[str] = []
            for hit in hits:
                if isinstance(query.get("community_doc_map"), dict):
                    expanded_doc_ids.extend(query["community_doc_map"].get(hit.chunk_id, []))
            retrieved_ids = expanded_doc_ids if expanded_doc_ids else [hit.doc_id for hit in hits]
        else:
            retrieved_ids = [hit.doc_id for hit in hits]

        rows.append(
            RetrievalEval(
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


def evaluate_generation(
    generated: list,
    references: list[str],
    cfg: EvalConfig,
    model_cfg: ModelConfig,
    run_judge: bool = True,
) -> list[GenerationEval]:
    """Evaluate generated answers with rule-based metrics and optional LLM judge."""

    if len(generated) != len(references):
        raise ValueError("`generated` and `references` must have identical length")

    n = len(generated)
    if n == 0:
        return []

    logger.info("Running BERTScore for {} generations", n)
    bert = _bertscore_batch(
        predictions=[item.answer for item in generated],
        references=references,
        model_type=cfg.bertscore_model,
    )

    rows: list[GenerationEval] = []
    for idx in tqdm(range(n), desc="Rule-based generation metrics"):
        answer = generated[idx].answer
        reference = references[idx]
        rouge = _rouge_scores(answer, reference)

        rows.append(
            GenerationEval(
                query=generated[idx].question,
                answer=answer,
                reference=reference,
                em=exact_match(answer, reference),
                bleu=_bleu_score(answer, reference),
                rouge1=rouge["rouge1"],
                rouge2=rouge["rouge2"],
                rougeL=rouge["rougeL"],
                meteor=_meteor_score(answer, reference),
                bertscore_p=bert["bertscore_p"][idx],
                bertscore_r=bert["bertscore_r"][idx],
                bertscore_f1=bert["bertscore_f1"][idx],
                judge=None,
            )
        )

    if run_judge:
        judge_workers = 1 if strict_runtime_enabled() else model_cfg.judge_workers
        logger.info("Running LLM judge for {} generations (workers={})", n, judge_workers)
        with ThreadPoolExecutor(max_workers=judge_workers) as pool:
            futures = {}
            for idx, item in enumerate(generated):
                context = _build_context_text(item.context_chunks)
                futures[pool.submit(_judge_one, item.question, item.answer, context, model_cfg)] = idx

            for fut in tqdm(as_completed(futures), total=len(futures), desc="LLM judge"):
                idx = futures[fut]
                rows[idx].judge = fut.result()

    return rows


def save_report(report: SystemReport, path: Path) -> None:
    """Persist full report payload as JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "system_name": report.system_name,
        "retrieval_summary": report.retrieval_summary(),
        "generation_summary": report.generation_summary(),
        "retrieval": [asdict(row) for row in report.retrieval],
        "generation": [asdict(row) for row in report.generation],
    }
    path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Saved report to {}", path)

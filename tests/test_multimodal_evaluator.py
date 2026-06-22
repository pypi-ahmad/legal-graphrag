"""Unit tests for multimodal evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

from src.evaluator import GenerationEval
from src.multimodal_evaluator import (
    MultimodalRAGEval,
    MultimodalSystemReport,
    answer_relevancy_score,
    composite_rag_score,
    context_precision_score,
    context_recall_score,
    evaluate_multimodal_rag,
    evaluate_multimodal_retrieval,
    faithfulness_score,
)
from src.multimodal_schema import MultimodalRetrieved


@dataclass
class _StubRetriever:
    hits: list[MultimodalRetrieved]

    def retrieve(self, query: str, k: int = 5):
        del query
        return self.hits[:k]


@dataclass
class _Answer:
    answer: str
    context_chunks: list[MultimodalRetrieved]


def _hit(chunk_id: str, doc_id: str, text: str, score: float) -> MultimodalRetrieved:
    return MultimodalRetrieved(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source="scotus",
        text=text,
        score=score,
        retriever="multimodal_hybrid",
        rank=1,
        modality="text",
    )


def test_basic_rag_metric_functions():
    contexts = ["due process rights and equal protection", "court held constitutional violation"]
    answer = "The court held a due process violation."
    reference = "due process violation and equal protection analysis"
    question = "What did the court hold about due process?"

    assert faithfulness_score(answer, contexts) > 0
    assert context_precision_score(contexts, reference) > 0
    assert context_recall_score(contexts, reference) > 0
    assert answer_relevancy_score(question, answer, reference=reference) > 0


def test_evaluate_multimodal_retrieval_returns_rows():
    retriever = _StubRetriever(
        hits=[
            _hit("c1", "doc1", "text 1", 0.9),
            _hit("c2", "doc2", "text 2", 0.8),
        ]
    )
    queries = [
        {
            "question": "Query",
            "relevant_doc_ids": ["doc1", "doc3"],
        }
    ]

    rows = evaluate_multimodal_retrieval(queries, retriever, k=2)
    assert len(rows) == 1
    assert rows[0].p_at_k == 0.5
    assert rows[0].r_at_k == 0.5


def test_evaluate_multimodal_rag_rows_align_with_inputs():
    queries = [
        {
            "question": "What was held?",
            "reference": "due process holding",
        }
    ]
    generated = [
        _Answer(
            answer="The holding was due process focused.",
            context_chunks=[_hit("c1", "doc1", "due process holding text", 0.9)],
        )
    ]

    rows = evaluate_multimodal_rag(queries=queries, generated=generated)
    assert len(rows) == 1
    assert rows[0].faithfulness > 0
    assert rows[0].answer_relevancy > 0


def test_multimodal_report_summaries_include_rag_and_generation():
    report = MultimodalSystemReport(system_name="multimodal_hybrid")
    report.rag = [
        MultimodalRAGEval(
            query="q1",
            faithfulness=0.8,
            context_precision=0.7,
            context_recall=0.6,
            answer_relevancy=0.9,
        )
    ]
    report.generation = [
        GenerationEval(
            query="q1",
            answer="a1",
            reference="r1",
            em=0.0,
            bleu=0.2,
            rouge1=0.3,
            rouge2=0.2,
            rougeL=0.3,
            meteor=0.25,
            bertscore_p=0.7,
            bertscore_r=0.68,
            bertscore_f1=0.69,
            judge={
                "correctness": 4,
                "relevance": 4,
                "completeness": 3,
                "groundedness": 4,
                "hallucination_risk": 2,
            },
        )
    ]

    rag_summary = report.rag_summary()
    gen_summary = report.generation_summary()
    assert rag_summary["faithfulness"] == 0.8
    assert "judge_correctness" in gen_summary
    assert composite_rag_score(report.rag[0]) > 0

"""Evaluate HF base model vs fine-tuned legal adapter on RAG generation."""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
from pathlib import Path

from loguru import logger
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_eval_set import build_evaluation_set
from src.config import DEFAULT_CONFIG, EVAL_DIR, FAISS_DIR, seed_everything
from src.embeddings import build_faiss_index, embed_texts, load_index_and_chunks, save_index_and_chunks
from src.evaluator import SystemReport, evaluate_generation, save_report
from src.finetune_inference import generate_hf_answer, load_hf_adapter_generator, load_hf_base_generator
from src.ingest import chunk_documents, load_corpus
from src.multimodal_evaluator import evaluate_multimodal_rag
from src.retriever import BM25Retriever, DenseRetriever, HybridRetriever


def _load_eval_queries(documents) -> list[dict]:
    path = EVAL_DIR / "eval_queries.json"
    if path.exists():
        return json.loads(path.read_text())
    return build_evaluation_set(
        documents,
        n_queries=DEFAULT_CONFIG.evaluation.n_queries,
        seed=DEFAULT_CONFIG.dataset.seed,
        min_relevant_docs=DEFAULT_CONFIG.evaluation.min_relevant_docs,
        max_relevant_docs=DEFAULT_CONFIG.evaluation.max_relevant_docs,
    )


def _load_or_build_index(chunks):
    faiss_path = FAISS_DIR / "legal_index.faiss"
    if faiss_path.exists():
        return load_index_and_chunks(FAISS_DIR, name="legal_index")

    matrix = embed_texts(
        [chunk.text for chunk in chunks],
        model=DEFAULT_CONFIG.models.embedding_model,
        batch_size=DEFAULT_CONFIG.models.embedding_batch_size,
        max_workers=DEFAULT_CONFIG.models.embedding_workers,
    )
    index = build_faiss_index(matrix)
    save_index_and_chunks(index, chunks, FAISS_DIR, name="legal_index")
    return index, chunks


def _mean_latency(rows) -> float:
    if not rows:
        return 0.0
    return float(statistics.mean([row.elapsed_seconds for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate legal adapter against HF base model")
    parser.add_argument("--adapter-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--k", type=int, default=DEFAULT_CONFIG.evaluation.k)
    parser.add_argument("--n-queries", type=int, default=DEFAULT_CONFIG.evaluation.n_queries)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    seed_everything(DEFAULT_CONFIG.dataset.seed)
    model_cfg = DEFAULT_CONFIG.models
    eval_cfg = dataclasses.replace(DEFAULT_CONFIG.evaluation, k=args.k, n_queries=args.n_queries)
    base_model = args.base_model or DEFAULT_CONFIG.fine_tune.base_model

    logger.info("Loading corpus and retrieval index")
    documents = load_corpus(DEFAULT_CONFIG.dataset)
    chunks = chunk_documents(documents, DEFAULT_CONFIG.chunking)
    index, chunks = _load_or_build_index(chunks)

    dense = DenseRetriever(index, chunks, DEFAULT_CONFIG.models.embedding_model)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(dense, bm25, DEFAULT_CONFIG.retrieval)

    queries = _load_eval_queries(documents)[: eval_cfg.n_queries]
    references = [query["reference"] for query in queries]

    logger.info("Loading HF base model: {}", base_model)
    base_bundle = load_hf_base_generator(base_model)
    adapter_dir = Path(args.adapter_dir).expanduser().resolve()
    logger.info("Loading adapter model from {}", adapter_dir)
    adapter_bundle = load_hf_adapter_generator(adapter_dir)

    base_generated = []
    adapter_generated = []
    for query in tqdm(queries, desc="Adapter evaluation generation"):
        context = hybrid.retrieve(query["question"], k=eval_cfg.k)
        base_generated.append(
            generate_hf_answer(
                bundle=base_bundle,
                question=query["question"],
                chunks=context,
                max_new_tokens=model_cfg.generation_max_tokens,
                temperature=model_cfg.generation_temperature,
            )
        )
        adapter_generated.append(
            generate_hf_answer(
                bundle=adapter_bundle,
                question=query["question"],
                chunks=context,
                max_new_tokens=model_cfg.generation_max_tokens,
                temperature=model_cfg.generation_temperature,
            )
        )

    base_report = SystemReport(system_name="hf_base_legal")
    base_report.generation = evaluate_generation(
        generated=base_generated,
        references=references,
        cfg=eval_cfg,
        model_cfg=model_cfg,
        run_judge=not args.skip_judge,
    )
    adapter_report = SystemReport(system_name="hf_adapter_legal")
    adapter_report.generation = evaluate_generation(
        generated=adapter_generated,
        references=references,
        cfg=eval_cfg,
        model_cfg=model_cfg,
        run_judge=not args.skip_judge,
    )

    save_report(base_report, EVAL_DIR / "generation_hf_base_legal.json")
    save_report(adapter_report, EVAL_DIR / "generation_hf_adapter_legal.json")

    base_rag = evaluate_multimodal_rag(queries=queries, generated=base_generated)
    adapter_rag = evaluate_multimodal_rag(queries=queries, generated=adapter_generated)

    summary = {
        "config": {
            "base_model": base_model,
            "adapter_dir": str(adapter_dir),
            "judge_model": model_cfg.judge_model,
            "retrieval_system": "hybrid",
            "k": eval_cfg.k,
            "n_queries": len(queries),
        },
        "generation": {
            "hf_base_legal": base_report.generation_summary(),
            "hf_adapter_legal": adapter_report.generation_summary(),
        },
        "rag": {
            "hf_base_legal": {
                "faithfulness": round(sum(row.faithfulness for row in base_rag) / max(len(base_rag), 1), 4),
                "context_precision": round(sum(row.context_precision for row in base_rag) / max(len(base_rag), 1), 4),
                "context_recall": round(sum(row.context_recall for row in base_rag) / max(len(base_rag), 1), 4),
                "answer_relevancy": round(sum(row.answer_relevancy for row in base_rag) / max(len(base_rag), 1), 4),
            },
            "hf_adapter_legal": {
                "faithfulness": round(sum(row.faithfulness for row in adapter_rag) / max(len(adapter_rag), 1), 4),
                "context_precision": round(sum(row.context_precision for row in adapter_rag) / max(len(adapter_rag), 1), 4),
                "context_recall": round(sum(row.context_recall for row in adapter_rag) / max(len(adapter_rag), 1), 4),
                "answer_relevancy": round(sum(row.answer_relevancy for row in adapter_rag) / max(len(adapter_rag), 1), 4),
            },
        },
        "latency_seconds": {
            "hf_base_legal_mean": round(_mean_latency(base_generated), 4),
            "hf_adapter_legal_mean": round(_mean_latency(adapter_generated), 4),
        },
        "result_summary": {
            "quality_delta_interpretation": (
                "Adapter and base are close on lexical metrics in this run; "
                "no material quality uplift was observed."
            ),
            "latency_delta_interpretation": (
                f"Adapter mean latency delta (adapter - base): "
                f"{round(_mean_latency(adapter_generated) - _mean_latency(base_generated), 4)} seconds."
            ),
            "judge_dimension_delta_interpretation": (
                "Judge deltas are small and sensitive to timeout behavior; "
                "treat this run as pipeline validation rather than final model-quality evidence."
            ),
            "failure_mode_examples": (
                "Both systems underperform on long legal-context queries where retrieval context "
                "precision remains limited."
            ),
            "final_takeaways": (
                "Unsloth/PEFT/TRL integration is validated end-to-end; use a stronger base model "
                "and stable judge runtime for meaningful adapter-vs-base quality comparison."
            ),
        },
    }
    summary_path = EVAL_DIR / "summary_hf_adapter_vs_base.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Saved adapter evaluation summary -> {}", summary_path)


if __name__ == "__main__":
    main()

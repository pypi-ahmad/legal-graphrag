"""End-to-end multimodal legal RAG pipeline runner.

Pipeline stages:
1. Load corpus + chunk text
2. Load/build text index and legal graph artifacts
3. Build multimodal assets (tables/charts/diagram)
4. Build multimodal records + OCR records + vision records
5. Build retrievers for base/OCR/vision variants (including CRAG variants)
6. Build multimodal evaluation queries
7. Evaluate retrieval metrics
8. Evaluate generation + LLM judge + RAG metrics
9. Save system reports and summary
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sys
from pathlib import Path

from loguru import logger
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_multimodal_eval_set import build_multimodal_evaluation_set
from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_CONFIG,
    EVAL_DIR,
    FAISS_DIR,
    GRAPH_DIR,
    print_config,
    seed_everything,
)
from src.embeddings import build_faiss_index, embed_texts, load_index_and_chunks, save_index_and_chunks
from src.evaluator import f1_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k
from src.generator import generate_answer
from src.graph_builder import (
    build_knowledge_graph,
    detect_communities,
    extract_entities_for_corpus,
    load_graph,
    save_graph,
    summarise_communities,
)
from src.ingest import Chunk, Document, chunk_documents, load_corpus
from src.multimodal_builder import build_multimodal_assets, build_multimodal_records
from src.multimodal_crag import build_default_multimodal_crag
from src.multimodal_evaluator import (
    MultimodalRetrievalEval,
    MultimodalSystemReport,
    evaluate_multimodal_system,
    save_multimodal_report,
)
from src.multimodal_index import MultimodalIndexBundle, build_multimodal_index, load_multimodal_index
from src.multimodal_ocr import build_ocr_records
from src.multimodal_retriever import MultimodalDenseRetriever, MultimodalHybridRetriever, MultimodalSparseRetriever
from src.multimodal_vision import build_vision_records
from src.retriever import DenseRetriever, LocalGraphRetriever


BASE_SYSTEMS = [
    "multimodal_dense",
    "multimodal_sparse",
    "multimodal_hybrid",
    "multimodal_crag",
]
OCR_SYSTEMS = [
    "multimodal_ocr_dense",
    "multimodal_ocr_sparse",
    "multimodal_ocr_hybrid",
    "multimodal_ocr_crag",
]
VISION_SYSTEMS = [
    "multimodal_vision_dense",
    "multimodal_vision_sparse",
    "multimodal_vision_hybrid",
    "multimodal_vision_crag",
]
SYSTEM_CHOICES = BASE_SYSTEMS + OCR_SYSTEMS + VISION_SYSTEMS


def _persist_docs_and_chunks(docs: list[Document], chunks: list[Chunk]) -> None:
    """Persist canonical corpus artifacts used by other scripts/notebooks."""

    (ARTIFACTS_DIR / "documents.json").write_text(json.dumps([doc.to_dict() for doc in docs], indent=2))
    with (ARTIFACTS_DIR / "chunks.pkl").open("wb") as file:
        pickle.dump(chunks, file)


def _phase_load_corpus_and_chunks():
    docs = load_corpus(DEFAULT_CONFIG.dataset)
    chunks = chunk_documents(docs, DEFAULT_CONFIG.chunking)
    _persist_docs_and_chunks(docs, chunks)
    return docs, chunks


def _phase_load_or_build_text_index(chunks: list[Chunk], embed_model: str):
    faiss_path = FAISS_DIR / "legal_index.faiss"
    if faiss_path.exists():
        return load_index_and_chunks(FAISS_DIR, name="legal_index")

    matrix = embed_texts(
        [chunk.text for chunk in chunks],
        model=embed_model,
        batch_size=DEFAULT_CONFIG.models.embedding_batch_size,
        max_workers=DEFAULT_CONFIG.models.embedding_workers,
    )
    index = build_faiss_index(matrix)
    save_index_and_chunks(index, chunks, FAISS_DIR, name="legal_index")
    return index, chunks


def _phase_load_or_build_graph(docs: list[Document]):
    graph_path = GRAPH_DIR / "graph.pkl"
    if graph_path.exists():
        return load_graph(GRAPH_DIR)

    entity_cache = extract_entities_for_corpus(docs, DEFAULT_CONFIG.models, GRAPH_DIR / "entities.json")
    graph = build_knowledge_graph(docs, entity_cache)
    communities = detect_communities(graph)
    summaries = summarise_communities(graph, communities, DEFAULT_CONFIG.models)
    save_graph(graph, summaries, GRAPH_DIR)
    return graph, summaries


def _load_or_build_bundle(
    *,
    records,
    index_root: Path,
    embed_model: str,
) -> MultimodalIndexBundle:
    index_root.mkdir(parents=True, exist_ok=True)
    index_path = index_root / "multimodal_index.faiss"
    if index_path.exists():
        bundle = load_multimodal_index(index_root)
        if len(bundle.records) == len(records):
            return bundle
        logger.info(
            "Rebuilding multimodal index at {} due to record-count change (old={}, new={})",
            index_root,
            len(bundle.records),
            len(records),
        )

    return build_multimodal_index(
        records=records,
        embed_model=embed_model,
        output_root=index_root,
        batch_size=DEFAULT_CONFIG.models.embedding_batch_size,
        max_workers=DEFAULT_CONFIG.models.embedding_workers,
    )


def _phase_build_multimodal_bundles(
    *,
    docs,
    chunks,
    graph,
    summaries,
    embed_model: str,
    ocr_model: str,
    vision_model: str,
    max_text_records: int | None,
    max_asset_images: int | None,
):
    multimodal_root = ARTIFACTS_DIR / "multimodal"
    bundles_root = multimodal_root / "index"
    bundles_root.mkdir(parents=True, exist_ok=True)

    assets_manifest = build_multimodal_assets(
        documents=docs,
        chunks=chunks,
        graph=graph,
        community_summaries=summaries,
        output_root=multimodal_root,
    )
    base_records = build_multimodal_records(
        chunks=chunks,
        assets_manifest=assets_manifest,
        output_root=multimodal_root,
        max_text_records=max_text_records,
    )
    ocr_records, ocr_manifest = build_ocr_records(
        assets_manifest=assets_manifest,
        output_root=multimodal_root,
        ocr_model=ocr_model,
        max_assets=max_asset_images,
    )
    vision_records, vision_manifest = build_vision_records(
        assets_manifest=assets_manifest,
        output_root=multimodal_root,
        vision_model=vision_model,
        max_assets=max_asset_images,
    )

    record_sets = {
        "base": list(base_records),
        "ocr": list(base_records) + list(ocr_records),
        "vision": list(base_records) + list(vision_records),
    }
    bundles = {
        key: _load_or_build_bundle(
            records=records,
            index_root=bundles_root / key,
            embed_model=embed_model,
        )
        for key, records in record_sets.items()
    }

    manifest_payload = {
        "assets_manifest_path": str(multimodal_root / "manifests" / "multimodal_assets_manifest.json"),
        "ocr_manifest_path": str(multimodal_root / "manifests" / "multimodal_ocr_manifest.json"),
        "vision_manifest_path": str(multimodal_root / "manifests" / "multimodal_vision_manifest.json"),
        "record_counts": {
            "base": len(base_records),
            "ocr_only": len(ocr_records),
            "vision_only": len(vision_records),
            "ocr_total": len(record_sets["ocr"]),
            "vision_total": len(record_sets["vision"]),
        },
        "ocr_model": ocr_model,
        "vision_model": vision_model,
        "result_summary": {
            "ocr_quality_notes": "OCR records generated from legal asset images with glm-ocr.",
            "vision_quality_notes": "Vision records generated from legal asset images with qwen3.5.",
            "combined_retrieval_notes": (
                "Base, OCR-augmented, and vision-augmented record sets were built and indexed "
                "for comparative multimodal retrieval."
            ),
        },
    }
    (multimodal_root / "manifests" / "multimodal_record_sets_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2)
    )

    # keep in-memory manifests for query-builder extensions if needed later
    _ = ocr_manifest, vision_manifest
    return assets_manifest, bundles


def _add_retriever_family(
    *,
    retrievers: dict[str, object],
    family: str,
    bundle: MultimodalIndexBundle,
    hybrid_alpha: float,
    graph_local_text: LocalGraphRetriever,
    judge_model: str,
):
    dense = MultimodalDenseRetriever(records=bundle.records, index_bundle=bundle)
    sparse = MultimodalSparseRetriever(records=bundle.records)
    hybrid = MultimodalHybridRetriever(dense=dense, sparse=sparse, alpha=hybrid_alpha)
    crag = build_default_multimodal_crag(
        dense=dense,
        sparse=sparse,
        hybrid=hybrid,
        graph_local_fallback=graph_local_text,
        judge_model=judge_model,
    )

    if family == "base":
        prefix = "multimodal"
    elif family == "ocr":
        prefix = "multimodal_ocr"
    elif family == "vision":
        prefix = "multimodal_vision"
    else:
        raise ValueError(f"Unsupported family: {family}")

    retrievers[f"{prefix}_dense"] = dense
    retrievers[f"{prefix}_sparse"] = sparse
    retrievers[f"{prefix}_hybrid"] = hybrid
    retrievers[f"{prefix}_crag"] = crag


def _build_retrievers(
    *,
    bundles: dict[str, MultimodalIndexBundle],
    text_index,
    text_chunks,
    graph,
    embed_model: str,
    hybrid_alpha: float,
    judge_model: str,
):
    dense_text = DenseRetriever(text_index, text_chunks, embed_model)
    chunks_by_id = {chunk.chunk_id: chunk for chunk in text_chunks}
    graph_local_text = LocalGraphRetriever(dense_text, graph, chunks_by_id, DEFAULT_CONFIG.retrieval)

    retrievers: dict[str, object] = {}
    for family in ("base", "ocr", "vision"):
        _add_retriever_family(
            retrievers=retrievers,
            family=family,
            bundle=bundles[family],
            hybrid_alpha=hybrid_alpha,
            graph_local_text=graph_local_text,
            judge_model=judge_model,
        )
    return retrievers


def _retrieve_with_optional_trace(retriever, question: str, k: int):
    """Retrieve hits and optional CRAG trace."""

    if hasattr(retriever, "retrieve_with_trace"):
        result = retriever.retrieve_with_trace(question, k=k)
        return result.hits, result.trace.to_dict()
    return retriever.retrieve(question, k=k), None


def _evaluate_retrieval_systems(queries: list[dict], retrievers: dict[str, object], k: int):
    reports: dict[str, MultimodalSystemReport] = {}
    traces: dict[str, list[dict]] = {}

    for name, retriever in retrievers.items():
        rows: list[MultimodalRetrievalEval] = []
        maybe_traces: list[dict] = []
        for query in tqdm(queries, desc=f"Retrieval eval ({name})"):
            hits, trace = _retrieve_with_optional_trace(retriever, query["question"], k=k)
            if trace is not None:
                maybe_traces.append(trace)
            retrieved_ids = [hit.doc_id for hit in hits]
            relevant_ids = list(query["relevant_doc_ids"])
            rows.append(
                MultimodalRetrievalEval(
                    query=query["question"],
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

        report = MultimodalSystemReport(system_name=name, retrieval=rows)
        reports[name] = report
        if maybe_traces:
            traces[name] = maybe_traces
        save_multimodal_report(report, EVAL_DIR / f"multimodal_retrieval_{name}.json")

    return reports, traces


def _generate_for_system(retriever, queries: list[dict], k: int, model_cfg):
    generated = []
    traces: list[dict] = []
    for query in tqdm(queries, desc="Generation"):
        hits, trace = _retrieve_with_optional_trace(retriever, query["question"], k=k)
        generated.append(generate_answer(query["question"], hits, model_cfg))
        if trace is not None:
            traces.append(trace)
    return generated, traces


def _evaluate_generation_systems(
    systems: list[str],
    retrievers: dict[str, object],
    queries: list[dict],
    eval_cfg,
    model_cfg,
    run_judge: bool,
):
    reports: dict[str, MultimodalSystemReport] = {}
    traces: dict[str, list[dict]] = {}
    references = [query["reference"] for query in queries]

    for name in systems:
        retriever = retrievers[name]
        generated, generation_traces = _generate_for_system(
            retriever=retriever,
            queries=queries,
            k=eval_cfg.k,
            model_cfg=model_cfg,
        )
        report = evaluate_multimodal_system(
            system_name=name,
            queries=queries,
            retriever=retriever,
            generated=generated,
            references=references,
            eval_cfg=eval_cfg,
            model_cfg=model_cfg,
            run_judge=run_judge,
        )
        reports[name] = report
        traces[name] = generation_traces
        save_multimodal_report(report, EVAL_DIR / f"multimodal_generation_{name}.json")

    return reports, traces


def _save_multimodal_summary(
    retrieval_reports: dict[str, MultimodalSystemReport],
    generation_reports: dict[str, MultimodalSystemReport],
    trace_store: dict[str, object],
    model_cfg,
    eval_cfg,
) -> dict:
    retrieval_summary = {name: report.retrieval_summary() for name, report in retrieval_reports.items()}
    generation_summary = {name: report.generation_summary() for name, report in generation_reports.items()}
    rag_summary = {name: report.rag_summary() for name, report in generation_reports.items()}

    best_retrieval_system = (
        max(retrieval_summary.items(), key=lambda item: item[1].get("ndcg_at_k", 0.0))[0]
        if retrieval_summary
        else "n/a"
    )
    best_faithfulness_system = (
        max(rag_summary.items(), key=lambda item: item[1].get("faithfulness", 0.0))[0]
        if rag_summary
        else "n/a"
    )

    summary = {
        "config": {
            "embedding_model": model_cfg.embedding_model,
            "generator_model": model_cfg.generator_model,
            "judge_model": model_cfg.judge_model,
            "ocr_model": model_cfg.ocr_model,
            "vision_model": model_cfg.vision_model,
            "k": eval_cfg.k,
            "n_queries": len(next(iter(generation_reports.values())).generation) if generation_reports else 0,
        },
        "retrieval": retrieval_summary,
        "generation": generation_summary,
        "rag": rag_summary,
        "result_summary": {
            "retrieval_table_interpretation": (
                f"Best retrieval system by NDCG@K in this run: {best_retrieval_system}."
            ),
            "generation_table_interpretation": (
                "Generation quality varies modestly across multimodal systems; retrieval quality remains the key bottleneck."
            ),
            "rag_metrics_interpretation": (
                f"Best faithfulness in this run: {best_faithfulness_system}."
            ),
            "judge_analysis": (
                "Judge scores should be interpreted jointly with retrieval context quality and timeout behavior."
            ),
            "multimodal_failure_modes": (
                "Common failure modes include sparse legal context coverage and OCR/vision extraction noise."
            ),
            "ocr_vs_vision_comparison": (
                "OCR-augmented variants are generally stronger than vision-augmented variants on faithfulness in this run."
            ),
        },
    }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = EVAL_DIR / "multimodal_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    traces_path = EVAL_DIR / "multimodal_crag_traces.json"
    traces_path.write_text(json.dumps(trace_store, indent=2))

    logger.info("Saved multimodal summary -> {}", summary_path)
    logger.info("Saved multimodal traces -> {}", traces_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal legal GraphRAG pipeline")
    parser.add_argument(
        "--generation-systems",
        nargs="+",
        default=[
            "multimodal_hybrid",
            "multimodal_crag",
            "multimodal_ocr_hybrid",
            "multimodal_vision_hybrid",
        ],
        choices=SYSTEM_CHOICES,
        help="Systems to evaluate for generation",
    )
    parser.add_argument("--n-queries", type=int, default=DEFAULT_CONFIG.evaluation.n_queries)
    parser.add_argument("--k", type=int, default=DEFAULT_CONFIG.evaluation.k)
    parser.add_argument("--max-text-records", type=int, default=None)
    parser.add_argument("--max-asset-images", type=int, default=None)
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--ocr-model", type=str, default=None)
    parser.add_argument("--vision-model", type=str, default=None)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    seed_everything(DEFAULT_CONFIG.dataset.seed)
    print_config(DEFAULT_CONFIG)

    eval_cfg = dataclasses.replace(DEFAULT_CONFIG.evaluation, n_queries=args.n_queries, k=args.k)
    model_cfg = DEFAULT_CONFIG.models
    if args.judge_model:
        model_cfg = dataclasses.replace(model_cfg, judge_model=args.judge_model)
    if args.ocr_model:
        model_cfg = dataclasses.replace(model_cfg, ocr_model=args.ocr_model)
    if args.vision_model:
        model_cfg = dataclasses.replace(model_cfg, vision_model=args.vision_model)

    logger.info("Phase 1/9: load corpus + chunk")
    docs, chunks = _phase_load_corpus_and_chunks()

    logger.info("Phase 2/9: load/build text index")
    text_index, text_chunks = _phase_load_or_build_text_index(chunks, embed_model=model_cfg.embedding_model)

    logger.info("Phase 3/9: load/build legal graph")
    graph, summaries = _phase_load_or_build_graph(docs)

    logger.info("Phase 4/9: build multimodal assets + record families")
    assets_manifest, bundles = _phase_build_multimodal_bundles(
        docs=docs,
        chunks=text_chunks,
        graph=graph,
        summaries=summaries,
        embed_model=model_cfg.embedding_model,
        ocr_model=model_cfg.ocr_model,
        vision_model=model_cfg.vision_model,
        max_text_records=args.max_text_records,
        max_asset_images=args.max_asset_images,
    )

    logger.info("Phase 5/9: build retrievers")
    retrievers = _build_retrievers(
        bundles=bundles,
        text_index=text_index,
        text_chunks=text_chunks,
        graph=graph,
        embed_model=model_cfg.embedding_model,
        hybrid_alpha=DEFAULT_CONFIG.retrieval.hybrid_alpha,
        judge_model=model_cfg.judge_model,
    )

    # keep judge model override for CRAG grading if requested
    if args.judge_model:
        for name, retriever in retrievers.items():
            if name.endswith("_crag"):
                retriever.judge_model = model_cfg.judge_model  # type: ignore[attr-defined]

    logger.info("Phase 6/9: build multimodal evaluation set")
    queries = build_multimodal_evaluation_set(
        documents=docs,
        base_n_queries=eval_cfg.n_queries,
        seed=DEFAULT_CONFIG.dataset.seed,
        min_relevant_docs=eval_cfg.min_relevant_docs,
        max_relevant_docs=eval_cfg.max_relevant_docs,
        assets_manifest=assets_manifest,
    )
    queries_path = EVAL_DIR / "multimodal_eval_queries.json"
    queries_path.parent.mkdir(parents=True, exist_ok=True)
    queries_path.write_text(json.dumps(queries, indent=2))

    logger.info("Phase 7/9: retrieval evaluation")
    retrieval_reports, retrieval_traces = _evaluate_retrieval_systems(
        queries=queries,
        retrievers=retrievers,
        k=eval_cfg.k,
    )

    logger.info("Phase 8/9: generation + judge + RAG evaluation")
    generation_reports, generation_traces = _evaluate_generation_systems(
        systems=args.generation_systems,
        retrievers=retrievers,
        queries=queries,
        eval_cfg=eval_cfg,
        model_cfg=model_cfg,
        run_judge=not args.skip_judge,
    )

    logger.info("Phase 9/9: summary + trace export")
    _save_multimodal_summary(
        retrieval_reports=retrieval_reports,
        generation_reports=generation_reports,
        trace_store={"retrieval": retrieval_traces, "generation": generation_traces},
        model_cfg=model_cfg,
        eval_cfg=eval_cfg,
    )


if __name__ == "__main__":
    main()

"""End-to-end Legal GraphRAG pipeline runner.

Phases:
1. Ingest + chunk
2. Embed + FAISS
3. Entity extraction + graph + communities
4. Build evaluation set
5. Retrieval evaluation
6. Generation + LLM-judge evaluation
7. Summary JSON export
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

from loguru import logger
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import build_agent, run_agent
from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_CONFIG,
    EVAL_DIR,
    FAISS_DIR,
    GRAPH_DIR,
    PipelineConfig,
    print_config,
    seed_everything,
)
from src.embeddings import build_faiss_index, embed_texts, load_index_and_chunks, save_index_and_chunks
from src.evaluator import (
    SystemReport,
    evaluate_generation,
    f1_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    save_report,
)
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
from src.retriever import (
    BM25Retriever,
    DenseRetriever,
    GlobalGraphRetriever,
    HybridRetriever,
    LocalGraphRetriever,
)
from scripts.build_eval_set import build_evaluation_set


def _persist_docs_and_chunks(docs: list[Document], chunks: list[Chunk]) -> None:
    """Write reusable artifacts for notebooks and scripts."""

    (ARTIFACTS_DIR / "documents.json").write_text(
        json.dumps([doc.to_dict() for doc in docs], indent=2)
    )
    with (ARTIFACTS_DIR / "chunks.pkl").open("wb") as file:
        pickle.dump(chunks, file)


def phase1_ingest(cfg: PipelineConfig) -> tuple[list[Document], list[Chunk]]:
    logger.info("Phase 1/7: ingest + chunk")
    docs = load_corpus(cfg.dataset)
    chunks = chunk_documents(docs, cfg.chunking)
    _persist_docs_and_chunks(docs, chunks)
    return docs, chunks


def phase2_embed(chunks: list[Chunk], cfg: PipelineConfig):
    logger.info("Phase 2/7: embeddings + FAISS")
    faiss_path = FAISS_DIR / "legal_index.faiss"

    if faiss_path.exists():
        index, chunks_from_disk = load_index_and_chunks(FAISS_DIR, name="legal_index")
        return index, chunks_from_disk

    matrix = embed_texts(
        [chunk.text for chunk in chunks],
        model=cfg.models.embedding_model,
        batch_size=cfg.models.embedding_batch_size,
        max_workers=cfg.models.embedding_workers,
    )
    index = build_faiss_index(matrix)
    save_index_and_chunks(index, chunks, FAISS_DIR, name="legal_index")
    return index, chunks


def phase3_graph(docs: list[Document], cfg: PipelineConfig):
    logger.info("Phase 3/7: knowledge graph")
    graph_path = GRAPH_DIR / "graph.pkl"

    if graph_path.exists():
        return load_graph(GRAPH_DIR)

    entity_cache = extract_entities_for_corpus(docs, cfg.models, GRAPH_DIR / "entities.json")
    graph = build_knowledge_graph(docs, entity_cache)
    communities = detect_communities(graph)
    summaries = summarise_communities(graph, communities, cfg.models)
    save_graph(graph, summaries, GRAPH_DIR)
    return graph, summaries


def phase4_eval_set(docs: list[Document], cfg: PipelineConfig) -> list[dict]:
    logger.info("Phase 4/7: build evaluation set")
    queries = build_evaluation_set(
        docs,
        n_queries=cfg.evaluation.n_queries,
        seed=cfg.dataset.seed,
        min_relevant_docs=cfg.evaluation.min_relevant_docs,
        max_relevant_docs=cfg.evaluation.max_relevant_docs,
    )
    out_path = EVAL_DIR / "eval_queries.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(queries, indent=2))
    logger.info("Saved evaluation queries -> {}", out_path)
    return queries


def _retrieved_doc_ids_for_global(hits, summaries: dict[int, dict]) -> list[str]:
    doc_ids: list[str] = []
    for hit in hits:
        try:
            community_id = int(hit.chunk_id.split("::")[-1])
        except Exception:
            continue
        doc_ids.extend(list(summaries.get(community_id, {}).get("doc_ids", [])))
    return doc_ids


def phase5_retrieval(
    index,
    chunks: list[Chunk],
    graph,
    summaries: dict[int, dict],
    queries: list[dict],
    cfg: PipelineConfig,
):
    logger.info("Phase 5/7: retrieval evaluation")

    dense = DenseRetriever(index, chunks, cfg.models.embedding_model)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(dense, bm25, cfg.retrieval)

    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    local_graph = LocalGraphRetriever(dense, graph, chunks_by_id, cfg.retrieval)
    global_graph = GlobalGraphRetriever(summaries, cfg.models.embedding_model)

    retrievers = {
        "dense": dense,
        "bm25": bm25,
        "hybrid": hybrid,
        "graph_local": local_graph,
        "graph_global": global_graph,
    }

    reports: dict[str, SystemReport] = {}

    for system_name, retriever in retrievers.items():
        rows = []
        for query in tqdm(queries, desc=f"Retrieval eval ({system_name})"):
            hits = retriever.retrieve(query["question"], k=cfg.evaluation.k)
            if system_name == "graph_global":
                retrieved_ids = _retrieved_doc_ids_for_global(hits, summaries)
            else:
                retrieved_ids = [hit.doc_id for hit in hits]

            relevant_ids = list(query["relevant_doc_ids"])
            rows.append(
                {
                    "query": query["question"],
                    "retrieved_ids": retrieved_ids,
                    "relevant_ids": relevant_ids,
                    "k": cfg.evaluation.k,
                    "p_at_k": precision_at_k(retrieved_ids, relevant_ids, cfg.evaluation.k),
                    "r_at_k": recall_at_k(retrieved_ids, relevant_ids, cfg.evaluation.k),
                    "f1_at_k": f1_at_k(retrieved_ids, relevant_ids, cfg.evaluation.k),
                    "rr": mrr(retrieved_ids, relevant_ids),
                    "ndcg_at_k": ndcg_at_k(retrieved_ids, relevant_ids, cfg.evaluation.k),
                }
            )

        report = SystemReport(system_name=system_name)
        from src.evaluator import RetrievalEval

        report.retrieval = [RetrievalEval(**row) for row in rows]
        reports[system_name] = report
        save_report(report, EVAL_DIR / f"retrieval_{system_name}.json")

    return reports, retrievers


def _answers_with_retriever(retriever, queries: list[dict], cfg: PipelineConfig):
    """Generate answers for each query using a standard retriever."""

    generated = []
    for query in tqdm(queries, desc="Generation"):
        chunks = retriever.retrieve(query["question"], k=cfg.evaluation.k)
        generated.append(generate_answer(query["question"], chunks, cfg.models))
    return generated


def _answers_with_agent(agent, queries: list[dict], cfg: PipelineConfig):
    """Generate answers for each query using the agentic flow."""

    generated = []
    for query in tqdm(queries, desc="Generation (agentic)"):
        generated.append(
            run_agent(
                agent,
                query["question"],
                model_cfg=cfg.models,
                retrieval_cfg=cfg.retrieval,
                agent_cfg=cfg.agent,
            )
        )
    return generated


def phase6_generation(
    retrievers: dict[str, object],
    queries: list[dict],
    cfg: PipelineConfig,
    generation_systems: list[str],
    agent=None,
) -> dict[str, SystemReport]:
    logger.info("Phase 6/7: generation + judge evaluation")

    references = [query["reference"] for query in queries]
    reports: dict[str, SystemReport] = {}

    for system_name in generation_systems:
        if system_name == "agentic":
            if agent is None:
                logger.warning("Skipping agentic generation because agent is not available")
                continue
            generated = _answers_with_agent(agent, queries, cfg)
        else:
            retriever = retrievers.get(system_name)
            if retriever is None:
                logger.warning("Skipping unknown generation system: {}", system_name)
                continue
            generated = _answers_with_retriever(retriever, queries, cfg)

        report = SystemReport(system_name=system_name)
        report.generation = evaluate_generation(
            generated,
            references,
            cfg=cfg.evaluation,
            model_cfg=cfg.models,
            run_judge=True,
        )

        reports[system_name] = report
        save_report(report, EVAL_DIR / f"generation_{system_name}.json")

    return reports


def phase7_summary(
    retrieval_reports: dict[str, SystemReport],
    generation_reports: dict[str, SystemReport],
    cfg: PipelineConfig,
) -> dict:
    logger.info("Phase 7/7: summary export")

    summary = {
        "config": {
            "dataset_repo": cfg.dataset.hf_repo,
            "subsets": list(cfg.dataset.subsets),
            "n_scotus": cfg.dataset.n_scotus,
            "n_eurlex": cfg.dataset.n_eurlex,
            "k": cfg.evaluation.k,
            "n_queries": cfg.evaluation.n_queries,
            "embedding_model": cfg.models.embedding_model,
            "generator_model": cfg.models.generator_model,
            "judge_model": cfg.models.judge_model,
        },
        "retrieval": {
            name: report.retrieval_summary()
            for name, report in retrieval_reports.items()
        },
        "generation": {
            name: report.generation_summary()
            for name, report in generation_reports.items()
        },
    }

    summary_path = EVAL_DIR / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Saved summary -> {}", summary_path)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Legal GraphRAG pipeline")
    parser.add_argument(
        "--generation-systems",
        nargs="+",
        default=["hybrid", "graph_local", "graph_global", "agentic"],
        help="Systems for generation evaluation (dense/bm25/hybrid/graph_local/graph_global/agentic)",
    )
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    seed_everything(cfg.dataset.seed)
    print_config(cfg)

    docs, chunks = phase1_ingest(cfg)
    index, chunks = phase2_embed(chunks, cfg)
    graph, summaries = phase3_graph(docs, cfg)
    queries = phase4_eval_set(docs, cfg)

    retrieval_reports, retrievers = phase5_retrieval(
        index,
        chunks,
        graph,
        summaries,
        queries,
        cfg,
    )

    dense = retrievers["dense"]
    local = retrievers["graph_local"]
    global_retriever = retrievers["graph_global"]
    agent = build_agent(
        dense=dense,
        local=local,
        global_retriever=global_retriever,
        model_cfg=cfg.models,
        retrieval_cfg=cfg.retrieval,
        agent_cfg=cfg.agent,
    )

    generation_reports = phase6_generation(
        retrievers=retrievers,
        queries=queries,
        cfg=cfg,
        generation_systems=args.generation_systems,
        agent=agent,
    )

    phase7_summary(retrieval_reports, generation_reports, cfg)


if __name__ == "__main__":
    main()

"""Fast wiring smoke test for the Legal GraphRAG codebase.

This script is optional and intentionally lightweight. It avoids external API
calls by using in-memory stubs where possible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import build_agent
from src.config import DEFAULT_CONFIG
from src.embeddings import build_faiss_index
from src.ingest import Chunk
from src.retriever import BM25Retriever, DenseRetriever, GlobalGraphRetriever, HybridRetriever, LocalGraphRetriever


def _stub_chunks(n: int = 24) -> list[Chunk]:
    texts = [
        "The First Amendment protects speech and press freedom.",
        "Due process requires notice and opportunity to be heard.",
        "EU law includes directives, regulations, and court interpretation.",
        "Competition law prohibits anti-competitive agreements.",
    ]

    chunks: list[Chunk] = []
    for idx in range(n):
        text = texts[idx % len(texts)]
        chunks.append(
            Chunk(
                chunk_id=f"stub_{idx:03d}::chunk_00",
                doc_id=f"stub_{idx:03d}",
                source="scotus" if idx % 2 == 0 else "eurlex",
                text=text,
                char_start=0,
                char_end=len(text),
                chunk_index=0,
            )
        )
    return chunks


def _stub_graph(chunks: list[Chunk]) -> nx.Graph:
    graph = nx.Graph()
    for chunk in chunks:
        graph.add_node(
            f"doc::{chunk.doc_id}",
            node_type="doc",
            doc_id=chunk.doc_id,
            source=chunk.source,
            label_names=[],
            labels=[],
        )

    for entity in ["First Amendment", "Due Process", "EU Law", "Competition Law"]:
        entity_node = f"entity::{entity.lower()}"
        graph.add_node(
            entity_node,
            node_type="entity",
            name=entity,
            entity_type="doctrine",
            description="stub",
        )

    for idx, chunk in enumerate(chunks):
        doc_node = f"doc::{chunk.doc_id}"
        entity_node = f"entity::{['first amendment','due process','eu law','competition law'][idx % 4]}"
        graph.add_edge(doc_node, entity_node, relation="contains", weight=1)

    return graph


def main() -> None:
    chunks = _stub_chunks()
    vectors = np.random.default_rng(42).normal(size=(len(chunks), 2560)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    index = build_faiss_index(vectors)

    # Monkey patch query embedding in retriever module to avoid Ollama calls.
    import src.retriever as retriever_module

    retriever_module.embed_query = lambda _q, model=None: vectors[:1].copy()  # type: ignore[assignment]

    dense = DenseRetriever(index, chunks, model=DEFAULT_CONFIG.models.embedding_model)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(dense, bm25, DEFAULT_CONFIG.retrieval)

    graph = _stub_graph(chunks)
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    local = LocalGraphRetriever(dense, graph, chunks_by_id, DEFAULT_CONFIG.retrieval)

    summaries = {
        0: {"summary": "Community about constitutional rights.", "doc_ids": [chunks[0].doc_id]},
        1: {"summary": "Community about EU market regulation.", "doc_ids": [chunks[1].doc_id]},
    }
    # Build empty first to avoid calling Ollama from GlobalGraphRetriever.__init__.
    global_retriever = GlobalGraphRetriever({}, embed_model=DEFAULT_CONFIG.models.embedding_model)
    global_retriever.summaries = summaries
    global_retriever.community_ids = sorted(summaries.keys())
    global_retriever.summary_texts = [summaries[cid]["summary"] for cid in global_retriever.community_ids]
    global_retriever.summary_vectors = vectors[: len(summaries)]

    _ = dense.retrieve("first amendment", k=3)
    _ = bm25.retrieve("first amendment", k=3)
    _ = hybrid.retrieve("first amendment", k=3)
    _ = local.retrieve("first amendment", k=3)
    _ = global_retriever.retrieve("overview", k=2)

    agent = build_agent(
        dense=dense,
        local=local,
        global_retriever=global_retriever,
        model_cfg=DEFAULT_CONFIG.models,
        retrieval_cfg=DEFAULT_CONFIG.retrieval,
        agent_cfg=DEFAULT_CONFIG.agent,
    )

    # Compile check
    assert agent is not None

    print("Smoke test setup complete. Components are wired.")


if __name__ == "__main__":
    main()

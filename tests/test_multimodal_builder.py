"""Unit tests for multimodal asset and record builders."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from src.ingest import Chunk, Document
from src.multimodal_builder import build_multimodal_assets, build_multimodal_records


def _sample_documents() -> list[Document]:
    return [
        Document(
            doc_id="scotus_00001",
            source="scotus",
            text="The Court addressed due process and equal protection rights.",
            labels=[1],
            label_names=["Civil Rights"],
        ),
        Document(
            doc_id="eurlex_00001",
            source="eurlex",
            text="Directive on environmental policy and public health obligations.",
            labels=[13, 25],
            label_names=["environmental policy", "public health"],
        ),
    ]


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="scotus_00001::chunk_00",
            doc_id="scotus_00001",
            source="scotus",
            text="Due process and equal protection analysis.",
            char_start=0,
            char_end=43,
            chunk_index=0,
        ),
        Chunk(
            chunk_id="eurlex_00001::chunk_00",
            doc_id="eurlex_00001",
            source="eurlex",
            text="Environmental policy and public health obligations.",
            char_start=0,
            char_end=51,
            chunk_index=0,
        ),
    ]


def _sample_graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_node("doc::scotus_00001", node_type="doc", doc_id="scotus_00001")
    graph.add_node("doc::eurlex_00001", node_type="doc", doc_id="eurlex_00001")
    graph.add_node(
        "entity::due process",
        node_type="entity",
        name="Due Process",
        entity_type="doctrine",
        doc_count=1,
    )
    graph.add_node(
        "entity::environment policy",
        node_type="entity",
        name="Environmental Policy",
        entity_type="doctrine",
        doc_count=1,
    )
    graph.add_edge("doc::scotus_00001", "entity::due process", relation="contains", weight=1)
    graph.add_edge("doc::eurlex_00001", "entity::environment policy", relation="contains", weight=1)
    return graph


def test_build_multimodal_assets_creates_manifest(tmp_path: Path):
    docs = _sample_documents()
    chunks = _sample_chunks()
    graph = _sample_graph()
    summaries = {0: {"size": 2, "entity_names": ["Due Process", "Environmental Policy"], "doc_ids": [d.doc_id for d in docs]}}

    manifest = build_multimodal_assets(
        documents=docs,
        chunks=chunks,
        graph=graph,
        community_summaries=summaries,
        output_root=tmp_path / "multimodal",
    )

    assert "records" in manifest
    assert len(manifest["records"]) >= 3
    assert (tmp_path / "multimodal" / "manifests" / "multimodal_assets_manifest.json").exists()

    modalities = {record["modality"] for record in manifest["records"]}
    assert "table" in modalities
    assert "diagram" in modalities


def test_build_multimodal_records_includes_text_and_assets(tmp_path: Path):
    docs = _sample_documents()
    chunks = _sample_chunks()
    graph = _sample_graph()
    summaries = {0: {"size": 2, "entity_names": ["Due Process"], "doc_ids": [docs[0].doc_id]}}

    manifest = build_multimodal_assets(
        documents=docs,
        chunks=chunks,
        graph=graph,
        community_summaries=summaries,
        output_root=tmp_path / "multimodal",
    )
    records = build_multimodal_records(
        chunks=chunks,
        assets_manifest=manifest,
        output_root=tmp_path / "multimodal",
        max_text_records=1,
    )

    assert len(records) >= 2
    assert records[0].modality == "text"
    assert any(record.modality in {"table", "diagram"} for record in records)
    assert (tmp_path / "multimodal" / "records" / "multimodal_records.json").exists()

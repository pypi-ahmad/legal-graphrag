"""Build corpus-derived multimodal assets and records for legal RAG.

This module creates chart/table/diagram artifacts from existing legal data and
converts them into retrievable text records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from loguru import logger

from src.config import ARTIFACTS_DIR
from src.ingest import Chunk, Document
from src.multimodal_schema import MultimodalRecord


def _default_multimodal_root() -> Path:
    return ARTIFACTS_DIR / "multimodal"


def _ensure_dirs(root: Path) -> dict[str, Path]:
    assets_dir = root / "assets"
    tables_dir = root / "tables"
    manifests_dir = root / "manifests"
    records_dir = root / "records"

    for path in (root, assets_dir, tables_dir, manifests_dir, records_dir):
        path.mkdir(parents=True, exist_ok=True)

    return {
        "root": root,
        "assets": assets_dir,
        "tables": tables_dir,
        "manifests": manifests_dir,
        "records": records_dir,
    }


def _save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_label_charts(documents: list[Document], assets_dir: Path) -> list[dict[str, Any]]:
    """Create label-distribution charts for SCOTUS and EUR-Lex."""

    scotus_labels = [doc.labels[0] for doc in documents if doc.source == "scotus" and doc.labels]
    eurlex_label_cardinality = [len(doc.labels) for doc in documents if doc.source == "eurlex"]

    chart_records: list[dict[str, Any]] = []

    if scotus_labels:
        fig, ax = plt.subplots(figsize=(10, 4))
        pd.Series(scotus_labels).value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_title("SCOTUS Label Distribution")
        ax.set_xlabel("Label ID")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

        chart_path = assets_dir / "scotus_label_distribution.png"
        _save_figure(fig, chart_path)
        chart_records.append(
            {
                "asset_id": "chart::scotus_label_distribution",
                "modality": "diagram",
                "asset_path": str(chart_path),
                "source_doc_id": "corpus::all",
                "source_subset": "scotus",
                "content_text": (
                    "Bar chart showing SCOTUS issue-label distribution across sampled legal documents. "
                    "Useful for legal class imbalance analysis and retrieval interpretation."
                ),
                "metadata": {"chart_type": "bar", "x": "label_id", "y": "count"},
            }
        )

    if eurlex_label_cardinality:
        fig, ax = plt.subplots(figsize=(10, 4))
        pd.Series(eurlex_label_cardinality).plot(kind="hist", bins=20, ax=ax)
        ax.set_title("EUR-Lex Label Cardinality")
        ax.set_xlabel("Number of labels per document")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

        chart_path = assets_dir / "eurlex_label_cardinality.png"
        _save_figure(fig, chart_path)
        chart_records.append(
            {
                "asset_id": "chart::eurlex_label_cardinality",
                "modality": "diagram",
                "asset_path": str(chart_path),
                "source_doc_id": "corpus::all",
                "source_subset": "eurlex",
                "content_text": (
                    "Histogram of EUR-Lex multi-label cardinality, indicating legal-topic density per act. "
                    "Useful for legal retrieval complexity analysis."
                ),
                "metadata": {"chart_type": "hist", "x": "label_cardinality", "y": "count"},
            }
        )

    return chart_records


def _build_community_chart(community_summaries: dict[int, dict], assets_dir: Path) -> list[dict[str, Any]]:
    """Create a community-size chart from graph community summaries."""

    if not community_summaries:
        return []

    rows = []
    for community_id, payload in sorted(community_summaries.items()):
        rows.append({"community_id": community_id, "size": int(payload.get("size", 0))})

    df = pd.DataFrame(rows).sort_values("size", ascending=False).head(20)
    if df.empty:
        return []

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(df["community_id"].astype(str), df["size"])
    ax.set_title("Top Legal Graph Community Sizes")
    ax.set_xlabel("Community ID")
    ax.set_ylabel("Entity Count")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.2)

    chart_path = assets_dir / "community_sizes.png"
    _save_figure(fig, chart_path)

    return [
        {
            "asset_id": "chart::community_sizes",
            "modality": "diagram",
            "asset_path": str(chart_path),
            "source_doc_id": "corpus::all",
            "source_subset": "mixed",
            "content_text": (
                "Bar chart of top legal graph community sizes. Helps identify dominant legal concept clusters "
                "for global GraphRAG retrieval."
            ),
            "metadata": {"chart_type": "bar", "x": "community_id", "y": "entity_count"},
        }
    ]


def _build_relationship_diagram(graph: nx.Graph, assets_dir: Path, max_entities: int = 12) -> list[dict[str, Any]]:
    """Create an entity-doc relationship diagram from the existing legal graph."""

    entity_nodes = [node for node, attrs in graph.nodes(data=True) if attrs.get("node_type") == "entity"]
    if not entity_nodes:
        return []

    ranked_entities = sorted(
        entity_nodes,
        key=lambda node: int(graph.nodes[node].get("doc_count", 0)),
        reverse=True,
    )[:max_entities]

    selected_doc_nodes: set[str] = set()
    for entity_node in ranked_entities:
        for neighbor in graph.neighbors(entity_node):
            if graph.nodes[neighbor].get("node_type") == "doc":
                selected_doc_nodes.add(neighbor)

    sub_nodes = set(ranked_entities) | set(list(selected_doc_nodes)[: max_entities * 2])
    subgraph = graph.subgraph(sub_nodes).copy()
    if subgraph.number_of_nodes() == 0:
        return []

    fig, ax = plt.subplots(figsize=(12, 8))
    pos = nx.spring_layout(subgraph, seed=42, k=0.7)

    entity_draw_nodes = [n for n in subgraph.nodes if subgraph.nodes[n].get("node_type") == "entity"]
    doc_draw_nodes = [n for n in subgraph.nodes if subgraph.nodes[n].get("node_type") == "doc"]

    nx.draw_networkx_nodes(subgraph, pos, nodelist=entity_draw_nodes, node_color="#ffcc66", node_size=600, ax=ax)
    nx.draw_networkx_nodes(subgraph, pos, nodelist=doc_draw_nodes, node_color="#66c2a5", node_size=420, ax=ax)
    nx.draw_networkx_edges(subgraph, pos, alpha=0.35, width=1.0, ax=ax)

    labels = {}
    for node in subgraph.nodes:
        attrs = subgraph.nodes[node]
        if attrs.get("node_type") == "entity":
            labels[node] = str(attrs.get("name", node)).split(" ")[0]
        else:
            labels[node] = str(attrs.get("doc_id", node)).replace("doc::", "")
    nx.draw_networkx_labels(subgraph, pos, labels=labels, font_size=7, ax=ax)

    ax.set_title("Legal Entity-Document Relationship Diagram")
    ax.axis("off")

    diagram_path = assets_dir / "legal_relationship_diagram.png"
    _save_figure(fig, diagram_path)

    return [
        {
            "asset_id": "diagram::legal_relationship",
            "modality": "diagram",
            "asset_path": str(diagram_path),
            "source_doc_id": "corpus::all",
            "source_subset": "mixed",
            "content_text": (
                "Relationship diagram linking top legal entities to documents. Useful for multi-hop legal retrieval "
                "and tracing doctrine/statute co-occurrence paths."
            ),
            "metadata": {
                "diagram_type": "entity_doc_network",
                "entity_nodes": len(entity_draw_nodes),
                "doc_nodes": len(doc_draw_nodes),
            },
        }
    ]


def _build_tables(
    documents: list[Document],
    community_summaries: dict[int, dict],
    tables_dir: Path,
) -> list[dict[str, Any]]:
    """Create legal-analysis tables and return retrievable table records."""

    table_records: list[dict[str, Any]] = []

    source_counts = pd.Series([doc.source for doc in documents]).value_counts().reset_index()
    source_counts.columns = ["source", "count"]
    source_path = tables_dir / "source_distribution.csv"
    source_counts.to_csv(source_path, index=False)
    table_records.append(
        {
            "asset_id": "table::source_distribution",
            "modality": "table",
            "asset_path": str(source_path),
            "source_doc_id": "corpus::all",
            "source_subset": "mixed",
            "content_text": (
                "Table of document counts by legal source subset. "
                + source_counts.to_csv(index=False)
            ),
            "metadata": {"columns": ["source", "count"], "rows": int(len(source_counts))},
        }
    )

    label_rows: list[dict[str, Any]] = []
    for doc in documents:
        for idx, label in enumerate(doc.labels):
            label_name = doc.label_names[idx] if idx < len(doc.label_names) else f"label_{label}"
            label_rows.append(
                {
                    "source": doc.source,
                    "label_id": int(label),
                    "label_name": label_name,
                }
            )

    if label_rows:
        labels_df = pd.DataFrame(label_rows)
        agg = (
            labels_df.groupby(["source", "label_id", "label_name"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values(["source", "count"], ascending=[True, False])
        )
        labels_path = tables_dir / "label_distribution.csv"
        agg.to_csv(labels_path, index=False)

        table_records.append(
            {
                "asset_id": "table::label_distribution",
                "modality": "table",
                "asset_path": str(labels_path),
                "source_doc_id": "corpus::all",
                "source_subset": "mixed",
                "content_text": (
                    "Table summarizing legal label frequencies across SCOTUS and EUR-Lex. "
                    + agg.head(60).to_csv(index=False)
                ),
                "metadata": {"columns": list(agg.columns), "rows": int(len(agg))},
            }
        )

    if community_summaries:
        community_rows = []
        for community_id, payload in community_summaries.items():
            community_rows.append(
                {
                    "community_id": int(community_id),
                    "size": int(payload.get("size", 0)),
                    "top_entities": "; ".join(payload.get("entity_names", [])[:8]),
                }
            )
        community_df = pd.DataFrame(community_rows).sort_values("size", ascending=False)
        community_path = tables_dir / "community_overview.csv"
        community_df.to_csv(community_path, index=False)

        table_records.append(
            {
                "asset_id": "table::community_overview",
                "modality": "table",
                "asset_path": str(community_path),
                "source_doc_id": "corpus::all",
                "source_subset": "mixed",
                "content_text": (
                    "Table describing legal graph communities by size and top entities. "
                    + community_df.head(40).to_csv(index=False)
                ),
                "metadata": {"columns": list(community_df.columns), "rows": int(len(community_df))},
            }
        )

    return table_records


def build_multimodal_assets(
    documents: list[Document],
    chunks: list[Chunk],
    graph: nx.Graph,
    community_summaries: dict[int, dict],
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Build corpus-derived multimodal legal assets.

    Args:
        documents: Loaded legal documents.
        chunks: Existing chunk corpus (unused for chart generation, kept for parity).
        graph: Knowledge graph from legal entities.
        community_summaries: Community summaries from graph stage.
        output_root: Optional custom output root. Defaults to
            ``artifacts/multimodal``.

    Returns:
        A manifest dictionary containing all generated assets/tables.

    Example:
        >>> manifest = build_multimodal_assets(docs, chunks, graph, summaries)
        >>> len(manifest["records"])
        5
    """

    del chunks  # Documented in signature for tutorial continuity.

    root = output_root or _default_multimodal_root()
    dirs = _ensure_dirs(root)

    records: list[dict[str, Any]] = []
    records.extend(_build_label_charts(documents, dirs["assets"]))
    records.extend(_build_community_chart(community_summaries, dirs["assets"]))
    records.extend(_build_relationship_diagram(graph, dirs["assets"]))
    records.extend(_build_tables(documents, community_summaries, dirs["tables"]))

    manifest = {
        "root": str(dirs["root"]),
        "assets_dir": str(dirs["assets"]),
        "tables_dir": str(dirs["tables"]),
        "records": records,
    }

    manifest_path = dirs["manifests"] / "multimodal_assets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("Saved multimodal asset manifest with {} records -> {}", len(records), manifest_path)

    return manifest


def build_multimodal_records(
    chunks: list[Chunk],
    assets_manifest: dict[str, Any],
    output_root: Path | None = None,
    max_text_records: int | None = None,
) -> list[MultimodalRecord]:
    """Compose text + table + diagram records for multimodal retrieval.

    Args:
        chunks: Existing text chunks from the legal corpus.
        assets_manifest: Manifest returned by :func:`build_multimodal_assets`.
        output_root: Optional multimodal output root path.
        max_text_records: Optional cap for number of chunk-based text records.

    Returns:
        List of :class:`MultimodalRecord` objects.
    """

    root = output_root or _default_multimodal_root()
    dirs = _ensure_dirs(root)

    records: list[MultimodalRecord] = []

    text_chunks = chunks if max_text_records is None else chunks[:max_text_records]
    for chunk in text_chunks:
        records.append(
            MultimodalRecord(
                record_id=f"text::{chunk.chunk_id}",
                modality="text",
                source_doc_id=chunk.doc_id,
                source_subset=chunk.source,
                content_text=chunk.text,
                asset_path=None,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "chunk_index": chunk.chunk_index,
                },
            )
        )

    for asset in assets_manifest.get("records", []):
        records.append(
            MultimodalRecord(
                record_id=asset["asset_id"],
                modality=asset["modality"],
                source_doc_id=asset.get("source_doc_id", "corpus::all"),
                source_subset=asset.get("source_subset", "mixed"),
                content_text=asset.get("content_text", ""),
                asset_path=asset.get("asset_path"),
                metadata=dict(asset.get("metadata", {})),
            )
        )

    records_path = dirs["records"] / "multimodal_records.json"
    records_path.write_text(json.dumps([record.to_dict() for record in records], indent=2))
    logger.info("Saved {} multimodal records -> {}", len(records), records_path)

    return records

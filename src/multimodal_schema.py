"""Schema objects for multimodal legal RAG.

This module defines the canonical records used by multimodal indexing,
retrieval, and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MultimodalRecord:
    """One retrievable multimodal unit.

    Attributes:
        record_id: Stable unique ID for retrieval and evaluation.
        modality: One of ``text``, ``table``, or ``diagram``.
        source_doc_id: Source legal document ID when applicable.
        source_subset: Source subset such as ``scotus`` or ``eurlex``.
        content_text: Textual representation used for embedding and sparse search.
        asset_path: Path to the generated asset file for table/diagram modalities.
        metadata: Additional modality-specific metadata.
    """

    record_id: str
    modality: str
    source_doc_id: str
    source_subset: str
    content_text: str
    asset_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-safe dictionary."""

        return {
            "record_id": self.record_id,
            "modality": self.modality,
            "source_doc_id": self.source_doc_id,
            "source_subset": self.source_subset,
            "content_text": self.content_text,
            "asset_path": self.asset_path,
            "metadata": dict(self.metadata),
        }


@dataclass
class MultimodalRetrieved:
    """Retrieved multimodal context item.

    The field names intentionally overlap with ``RetrievedChunk`` so existing
    generation/evaluation helpers can consume this object without refactoring.
    """

    chunk_id: str
    doc_id: str
    source: str
    text: str
    score: float
    retriever: str
    rank: int
    modality: str
    asset_path: str | None = None
    graph_expanded: bool = False
    entities: list[str] = field(default_factory=list)
    doc_label_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieval object to a dictionary."""

        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "score": float(self.score),
            "retriever": self.retriever,
            "rank": int(self.rank),
            "modality": self.modality,
            "asset_path": self.asset_path,
            "graph_expanded": bool(self.graph_expanded),
            "entities": list(self.entities),
            "doc_label_names": list(self.doc_label_names),
        }

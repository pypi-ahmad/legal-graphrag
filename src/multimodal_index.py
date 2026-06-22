"""Indexing utilities for multimodal legal retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from loguru import logger

from src.config import ARTIFACTS_DIR
from src.embeddings import build_faiss_index, embed_texts
from src.multimodal_schema import MultimodalRecord


def _default_index_root() -> Path:
    return ARTIFACTS_DIR / "multimodal" / "index"


@dataclass
class MultimodalIndexBundle:
    """In-memory bundle of multimodal index artifacts."""

    records: list[MultimodalRecord]
    embeddings: np.ndarray
    index: faiss.Index
    embed_model: str


def _records_from_payload(payload: list[dict]) -> list[MultimodalRecord]:
    return [
        MultimodalRecord(
            record_id=item["record_id"],
            modality=item["modality"],
            source_doc_id=item["source_doc_id"],
            source_subset=item["source_subset"],
            content_text=item["content_text"],
            asset_path=item.get("asset_path"),
            metadata=dict(item.get("metadata", {})),
        )
        for item in payload
    ]


def build_multimodal_index(
    records: list[MultimodalRecord],
    embed_model: str = "qwen3-embedding:4b",
    output_root: Path | None = None,
    batch_size: int = 16,
    max_workers: int = 4,
) -> MultimodalIndexBundle:
    """Build and persist multimodal embeddings + FAISS index.

    Args:
        records: Multimodal records to index.
        embed_model: Ollama embedding model.
        output_root: Directory for persisted index artifacts.
        batch_size: Embedding batch size.
        max_workers: Embedding worker count.

    Returns:
        MultimodalIndexBundle containing records, embeddings, and FAISS index.
    """

    if not records:
        raise ValueError("Cannot build multimodal index with empty records")

    root = output_root or _default_index_root()
    root.mkdir(parents=True, exist_ok=True)

    texts = [record.content_text for record in records]
    embeddings = embed_texts(
        texts,
        model=embed_model,
        batch_size=batch_size,
        max_workers=max_workers,
    )
    index = build_faiss_index(embeddings)

    records_path = root / "multimodal_records.json"
    embeddings_path = root / "multimodal_embeddings.npy"
    index_path = root / "multimodal_index.faiss"
    meta_path = root / "multimodal_index_meta.json"

    records_path.write_text(json.dumps([record.to_dict() for record in records], indent=2))
    np.save(embeddings_path, embeddings)
    faiss.write_index(index, str(index_path))
    meta_path.write_text(
        json.dumps(
            {
                "embed_model": embed_model,
                "n_records": len(records),
                "embedding_dim": int(embeddings.shape[1]),
                "records_path": str(records_path),
                "embeddings_path": str(embeddings_path),
                "index_path": str(index_path),
            },
            indent=2,
        )
    )

    logger.info("Saved multimodal index bundle to {}", root)
    return MultimodalIndexBundle(records=records, embeddings=embeddings, index=index, embed_model=embed_model)


def load_multimodal_index(output_root: Path | None = None) -> MultimodalIndexBundle:
    """Load multimodal index bundle from disk."""

    root = output_root or _default_index_root()

    records_path = root / "multimodal_records.json"
    embeddings_path = root / "multimodal_embeddings.npy"
    index_path = root / "multimodal_index.faiss"
    meta_path = root / "multimodal_index_meta.json"

    for path in (records_path, embeddings_path, index_path, meta_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing multimodal index artifact: {path}")

    payload = json.loads(records_path.read_text())
    records = _records_from_payload(payload)

    embeddings = np.load(embeddings_path)
    index = faiss.read_index(str(index_path))
    meta = json.loads(meta_path.read_text())
    embed_model = str(meta.get("embed_model", "qwen3-embedding:4b"))

    logger.info("Loaded multimodal index bundle from {}", root)
    return MultimodalIndexBundle(records=records, embeddings=embeddings, index=index, embed_model=embed_model)

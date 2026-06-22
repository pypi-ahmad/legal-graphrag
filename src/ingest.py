"""Data ingestion and chunking for lex_glue legal subsets.

This module loads real legal documents from Hugging Face (`coastalcph/lex_glue`),
cleans them lightly, and chunks them for retrieval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from datasets import load_dataset
from loguru import logger
from tqdm import tqdm

from src.config import ChunkingConfig, DatasetConfig


@dataclass
class Document:
    """Canonical document shape used throughout the project."""

    doc_id: str
    source: str
    text: str
    labels: list[int]
    label_names: list[str]

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "labels": list(self.labels),
            "label_names": list(self.label_names),
        }


@dataclass
class Chunk:
    """Chunk metadata used by retrievers and evaluators."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    char_start: int
    char_end: int
    chunk_index: int

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "chunk_index": self.chunk_index,
        }


SCOTUS_LABEL_NAMES: dict[int, str] = {
    0: "Criminal Procedure",
    1: "Civil Rights",
    2: "First Amendment",
    3: "Due Process",
    4: "Privacy",
    5: "Attorneys",
    6: "Unions",
    7: "Economic Activity",
    8: "Judicial Power",
    9: "Federalism",
    10: "Interstate Relations",
    11: "Federal Taxation",
    12: "Miscellaneous",
}


EURLEX_LABEL_NAMES: dict[int, str] = {
    3: "civil law",
    6: "criminal law",
    12: "energy policy",
    13: "environmental policy",
    15: "consumer protection",
    17: "external relations",
    18: "common foreign and security policy",
    19: "development cooperation",
    21: "human rights",
    23: "asylum and immigration policy",
    25: "public health",
    26: "food safety",
    28: "transport policy",
    29: "competition policy",
    31: "social policy",
    32: "agriculture and fisheries",
    36: "research and technological development",
    40: "european union law",
    41: "internal market and customs union",
    44: "industrial policy",
    48: "culture and education",
    50: "tourism",
    53: "economic, monetary and fiscal policy",
    55: "free movement of workers",
    60: "eu finance, budget and monetary system",
    66: "intergovernmental cooperation",
    70: "general political and institutional framework",
    74: "justice and home affairs",
    82: "customs union",
    84: "tariff policy",
    90: "trade policy",
    92: "monetary policy",
    94: "fiscal policy",
}


_WHITESPACE_RE = re.compile(r"\s+")
_PAGE_RE = re.compile(r"\[?Page\s+\d+\]?", re.IGNORECASE)


def clean_legal_text(text: str) -> str:
    """Apply conservative cleaning that preserves legal semantics."""

    text = text.strip()
    text = _PAGE_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _normalise_labels(subset: str, raw_label: int | list[int]) -> tuple[list[int], list[str]]:
    """Map raw dataset labels to integer IDs and human-friendly names."""

    if isinstance(raw_label, int):
        label_ids = [int(raw_label)]
    else:
        label_ids = [int(x) for x in raw_label]

    label_map = SCOTUS_LABEL_NAMES if subset == "scotus" else EURLEX_LABEL_NAMES
    names = [label_map.get(label, f"label_{label}") for label in label_ids]
    return label_ids, names


def load_lexglue_subset(subset: str, n_samples: int, cfg: DatasetConfig) -> list[Document]:
    """Load one lex_glue subset (`scotus` or `eurlex`) from Hugging Face.

    Args:
        subset: Dataset config name in lex_glue.
        n_samples: Max samples to keep after deterministic shuffle.
        cfg: Dataset configuration.

    Returns:
        List of cleaned `Document` objects.
    """

    if subset not in {"scotus", "eurlex"}:
        raise ValueError(f"Unsupported subset: {subset!r}")

    logger.info(
        "Loading dataset repo={} subset={} split={}",
        cfg.hf_repo,
        subset,
        cfg.split,
    )
    ds = load_dataset(cfg.hf_repo, subset, split=cfg.split)
    ds = ds.shuffle(seed=cfg.seed).select(range(min(n_samples, len(ds))))

    label_column = "label" if subset == "scotus" else "labels"
    documents: list[Document] = []

    for idx, row in enumerate(tqdm(ds, desc=f"Parsing {subset}")):
        cleaned = clean_legal_text(str(row["text"]))[: cfg.max_chars]
        if len(cleaned) < 200:
            continue

        labels, label_names = _normalise_labels(subset, row[label_column])
        documents.append(
            Document(
                doc_id=f"{subset}_{idx:05d}",
                source=subset,
                text=cleaned,
                labels=labels,
                label_names=label_names,
            )
        )

    avg_chars = int(sum(len(doc.text) for doc in documents) / max(1, len(documents)))
    logger.info(
        "{} loaded: {} docs (avg_chars={})",
        subset,
        len(documents),
        avg_chars,
    )
    return documents


def load_corpus(cfg: DatasetConfig) -> list[Document]:
    """Load the full corpus from configured subsets (SCOTUS + EUR-Lex)."""

    docs: list[Document] = []
    docs.extend(load_lexglue_subset("scotus", cfg.n_scotus, cfg))
    docs.extend(load_lexglue_subset("eurlex", cfg.n_eurlex, cfg))
    logger.info("Total corpus size: {} documents", len(docs))
    return docs


def _char_chunks(text: str, size: int, overlap: int) -> Iterator[tuple[int, int, str]]:
    """Yield overlapping character windows as `(start, end, chunk_text)` tuples."""

    if size <= 0:
        raise ValueError(f"chunk size must be positive, got {size}")
    if overlap < 0 or overlap >= size:
        raise ValueError(f"chunk overlap must be in [0, {size}), got {overlap}")

    n = len(text)
    if n <= size:
        yield 0, n, text
        return

    step = size - overlap
    for start in range(0, n, step):
        end = min(start + size, n)
        yield start, end, text[start:end]
        if end >= n:
            break


def chunk_documents(documents: list[Document], cfg: ChunkingConfig) -> list[Chunk]:
    """Chunk each document into overlapping windows for retrieval."""

    chunks: list[Chunk] = []
    for doc in tqdm(documents, desc="Chunking documents"):
        for idx, (start, end, chunk_text) in enumerate(
            _char_chunks(doc.text, cfg.chunk_size, cfg.chunk_overlap)
        ):
            if len(chunk_text) < cfg.min_chunk_chars:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::chunk_{idx:02d}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    text=chunk_text,
                    char_start=start,
                    char_end=end,
                    chunk_index=idx,
                )
            )

    avg_chunk_chars = int(sum(len(chunk.text) for chunk in chunks) / max(1, len(chunks)))
    logger.info(
        "Chunking finished: {} docs -> {} chunks (avg_chunk_chars={})",
        len(documents),
        len(chunks),
        avg_chunk_chars,
    )
    return chunks

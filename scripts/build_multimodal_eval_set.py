"""Build modality-aware evaluation queries for legal multimodal RAG.

This script extends the base label-driven evaluation set with additional
cross-document legal-analysis prompts that explicitly target tables/diagrams.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_eval_set import build_evaluation_set
from src.config import DEFAULT_CONFIG, EVAL_DIR
from src.ingest import Document, load_corpus


def _infer_preferred_modalities(question: str) -> list[str]:
    """Infer likely helpful modalities for a legal query."""

    q = question.lower()
    modalities = ["text"]
    if any(marker in q for marker in ("compare", "distribution", "trend", "count", "table", "ratio")):
        modalities.append("table")
    if any(marker in q for marker in ("relationship", "network", "diagram", "graph", "connected", "path")):
        modalities.append("diagram")
    if any(marker in q for marker in ("ocr", "extract", "exact text", "citation", "read text")):
        modalities.append("ocr")
    if any(marker in q for marker in ("image", "visual", "figure", "chart")):
        modalities.append("vision")
    return modalities


def _query_reference_from_manifest(manifest: dict, asset_id: str) -> str:
    """Fetch textual surrogate from multimodal asset manifest."""

    for record in manifest.get("records", []):
        if record.get("asset_id") == asset_id:
            return str(record.get("content_text", "")).strip()
    return ""


def _build_multimodal_extra_queries(
    documents: list[Document],
    manifest: dict,
    seed: int,
    max_relevant_docs: int,
) -> list[dict]:
    """Create multimodal-specific legal questions grounded in real assets."""

    rng = random.Random(seed)
    by_source: dict[str, list[Document]] = {"scotus": [], "eurlex": []}
    for doc in documents:
        by_source.setdefault(doc.source, []).append(doc)

    scotus_docs = list(by_source.get("scotus", []))
    eurlex_docs = list(by_source.get("eurlex", []))
    rng.shuffle(scotus_docs)
    rng.shuffle(eurlex_docs)

    mixed_relevant = [doc.doc_id for doc in (scotus_docs[:8] + eurlex_docs[:8])][:max_relevant_docs]
    scotus_relevant = [doc.doc_id for doc in scotus_docs[:max_relevant_docs]]
    eurlex_relevant = [doc.doc_id for doc in eurlex_docs[:max_relevant_docs]]

    extras = [
        {
            "question": "Compare the legal topic distribution between SCOTUS and EUR-Lex in this corpus.",
            "source": "mixed",
            "label": -1,
            "label_name": "cross-corpus distribution",
            "relevant_doc_ids": mixed_relevant,
            "reference": _query_reference_from_manifest(manifest, "table::label_distribution")
            or _query_reference_from_manifest(manifest, "table::source_distribution"),
            "preferred_modalities": ["table", "text"],
            "query_type": "multimodal_table",
        },
        {
            "question": "What legal entity relationship patterns appear across major doctrine clusters?",
            "source": "mixed",
            "label": -1,
            "label_name": "entity relationships",
            "relevant_doc_ids": mixed_relevant,
            "reference": _query_reference_from_manifest(manifest, "diagram::legal_relationship"),
            "preferred_modalities": ["diagram", "text"],
            "query_type": "multimodal_diagram",
        },
        {
            "question": "Summarize dominant SCOTUS issue categories and how imbalanced they are.",
            "source": "scotus",
            "label": -1,
            "label_name": "scotus label imbalance",
            "relevant_doc_ids": scotus_relevant,
            "reference": _query_reference_from_manifest(manifest, "chart::scotus_label_distribution")
            or _query_reference_from_manifest(manifest, "table::label_distribution"),
            "preferred_modalities": ["table", "diagram", "text"],
            "query_type": "multimodal_chart",
        },
        {
            "question": "Describe EUR-Lex label cardinality patterns and what they imply for retrieval complexity.",
            "source": "eurlex",
            "label": -1,
            "label_name": "eurlex label cardinality",
            "relevant_doc_ids": eurlex_relevant,
            "reference": _query_reference_from_manifest(manifest, "chart::eurlex_label_cardinality")
            or _query_reference_from_manifest(manifest, "table::label_distribution"),
            "preferred_modalities": ["table", "diagram", "text"],
            "query_type": "multimodal_chart",
        },
        {
            "question": "Extract exact visible legal labels and numeric counts from the corpus visual artifacts.",
            "source": "mixed",
            "label": -1,
            "label_name": "ocr extraction from legal visuals",
            "relevant_doc_ids": mixed_relevant,
            "reference": (
                _query_reference_from_manifest(manifest, "table::label_distribution")
                or _query_reference_from_manifest(manifest, "chart::scotus_label_distribution")
            ),
            "preferred_modalities": ["ocr", "table", "diagram"],
            "query_type": "multimodal_ocr",
        },
        {
            "question": "Interpret visual relationship structure between legal entities and documents in the diagram.",
            "source": "mixed",
            "label": -1,
            "label_name": "vision interpretation of legal relationships",
            "relevant_doc_ids": mixed_relevant,
            "reference": _query_reference_from_manifest(manifest, "diagram::legal_relationship"),
            "preferred_modalities": ["vision", "diagram", "text"],
            "query_type": "multimodal_vision",
        },
    ]

    for row in extras:
        if not row["reference"]:
            row["reference"] = (
                "Reference text will be filled from generated multimodal assets during execution."
            )
    return extras


def build_multimodal_evaluation_set(
    documents: list[Document],
    *,
    base_n_queries: int,
    seed: int,
    min_relevant_docs: int,
    max_relevant_docs: int,
    assets_manifest: dict | None = None,
) -> list[dict]:
    """Build a multimodal legal evaluation set with modality hints.

    Example:
        >>> docs = load_corpus(DEFAULT_CONFIG.dataset)
        >>> queries = build_multimodal_evaluation_set(
        ...     docs,
        ...     base_n_queries=12,
        ...     seed=42,
        ...     min_relevant_docs=3,
        ...     max_relevant_docs=25,
        ... )
        >>> len(queries) >= 12
        True
    """

    base_queries = build_evaluation_set(
        documents,
        n_queries=base_n_queries,
        seed=seed,
        min_relevant_docs=min_relevant_docs,
        max_relevant_docs=max_relevant_docs,
    )

    for row in base_queries:
        row["preferred_modalities"] = _infer_preferred_modalities(str(row["question"]))
        row["query_type"] = "base_legal_qa"

    extras: list[dict] = []
    if assets_manifest is not None:
        extras = _build_multimodal_extra_queries(
            documents=documents,
            manifest=assets_manifest,
            seed=seed,
            max_relevant_docs=max_relevant_docs,
        )

    return base_queries + extras


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multimodal legal evaluation set")
    parser.add_argument("--base-n-queries", type=int, default=DEFAULT_CONFIG.evaluation.n_queries)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.dataset.seed)
    parser.add_argument("--assets-manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "multimodal_eval_queries.json")
    args = parser.parse_args()

    docs = load_corpus(DEFAULT_CONFIG.dataset)

    manifest = None
    if args.assets_manifest is not None and args.assets_manifest.exists():
        manifest = json.loads(args.assets_manifest.read_text())
        logger.info("Loaded multimodal asset manifest from {}", args.assets_manifest)
    elif args.assets_manifest is not None:
        logger.warning("Assets manifest not found at {}. Continuing without extras.", args.assets_manifest)

    queries = build_multimodal_evaluation_set(
        docs,
        base_n_queries=args.base_n_queries,
        seed=args.seed,
        min_relevant_docs=DEFAULT_CONFIG.evaluation.min_relevant_docs,
        max_relevant_docs=DEFAULT_CONFIG.evaluation.max_relevant_docs,
        assets_manifest=manifest,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(queries, indent=2))
    logger.info("Saved {} multimodal evaluation queries -> {}", len(queries), args.out)


if __name__ == "__main__":
    main()

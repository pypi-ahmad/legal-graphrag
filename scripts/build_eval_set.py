"""Build retrieval/generation evaluation set from lex_glue labels.

This script constructs legal-domain evaluation queries from real dataset labels and
attaches relevant document IDs from the actual corpus.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from loguru import logger

from src.config import DEFAULT_CONFIG, EVAL_DIR
from src.ingest import Document, load_corpus


SCOTUS_LABEL_QUERIES = {
    0: "U.S. Supreme Court cases about criminal procedure and accused rights",
    1: "U.S. Supreme Court decisions on civil rights and equal protection",
    2: "First Amendment rulings from the U.S. Supreme Court",
    3: "U.S. Supreme Court due process jurisprudence",
    4: "Supreme Court privacy doctrine and constitutional privacy disputes",
    5: "Supreme Court cases about attorneys and legal profession regulation",
    6: "Supreme Court labor law and union-related decisions",
    7: "Supreme Court economic activity and business regulation cases",
    8: "Supreme Court cases involving judicial power and court authority",
    9: "Supreme Court federalism and state-federal allocation disputes",
    10: "Supreme Court interstate relations disputes",
    11: "Supreme Court federal taxation jurisprudence",
    12: "U.S. Supreme Court miscellaneous legal issues",
}


EURLEX_LABEL_QUERIES = {
    3: "European Union legislation on civil law",
    6: "EU criminal law and judicial cooperation",
    12: "EU legal acts on energy policy",
    13: "EU directives and regulations on environmental policy",
    15: "EU consumer protection legal framework",
    17: "EU external relations legal instruments",
    21: "EU human rights legal instruments",
    23: "EU asylum and immigration law",
    25: "EU public health directives and regulations",
    28: "EU transport policy legislation",
    29: "EU competition and antitrust law",
    31: "EU social policy and employment legal framework",
    36: "EU research and technological development legal programmes",
    40: "Foundational European Union law and treaty framework",
    41: "EU internal market and customs union legal framework",
    44: "EU industrial policy legal instruments",
    48: "EU education and culture legal programmes",
    53: "EU economic, monetary, and fiscal policy law",
    60: "EU financial and budgetary legal framework",
    70: "EU institutional and constitutional framework law",
}


def _query_for_label(source: str, label: int) -> str:
    if source == "scotus":
        return SCOTUS_LABEL_QUERIES[label]
    return EURLEX_LABEL_QUERIES[label]


def _build_reference_from_docs(documents: list[Document], max_docs: int = 3, max_chars_per_doc: int = 240) -> str:
    """Create extractive reference text from relevant documents.

    The reference is not synthetic data; it is assembled from real corpus snippets.
    """

    snippets = [doc.text[:max_chars_per_doc] for doc in documents[:max_docs]]
    return " ".join(snippets)


def build_evaluation_set(
    documents: list[Document],
    n_queries: int = 25,
    seed: int = 17,
    min_relevant_docs: int = 3,
    max_relevant_docs: int = 25,
) -> list[dict]:
    """Build label-driven evaluation queries from real corpus labels."""

    rng = random.Random(seed)

    buckets: dict[tuple[str, int], list[Document]] = {}
    label_names: dict[tuple[str, int], str] = {}

    for doc in documents:
        for label_idx, label in enumerate(doc.labels):
            key = (doc.source, int(label))
            buckets.setdefault(key, []).append(doc)
            if key not in label_names:
                if doc.label_names and label_idx < len(doc.label_names):
                    label_names[key] = doc.label_names[label_idx]
                else:
                    label_names[key] = f"label_{label}"

    candidates: list[tuple[str, int]] = []
    for key, docs in buckets.items():
        source, label = key
        if len(docs) < min_relevant_docs:
            continue
        if source == "scotus" and label not in SCOTUS_LABEL_QUERIES:
            continue
        if source == "eurlex" and label not in EURLEX_LABEL_QUERIES:
            continue
        candidates.append(key)

    rng.shuffle(candidates)
    selected = candidates[:n_queries]

    queries: list[dict] = []
    for source, label in selected:
        docs = list(buckets[(source, label)])
        rng.shuffle(docs)
        relevant_docs = docs[:max_relevant_docs]

        queries.append(
            {
                "question": _query_for_label(source, label),
                "source": source,
                "label": label,
                "label_name": label_names[(source, label)],
                "relevant_doc_ids": [doc.doc_id for doc in relevant_docs],
                "reference": _build_reference_from_docs(relevant_docs),
            }
        )

    return queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Build label-driven evaluation set")
    parser.add_argument("--n-queries", type=int, default=DEFAULT_CONFIG.evaluation.n_queries)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "eval_queries.json")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    docs = load_corpus(cfg.dataset)
    queries = build_evaluation_set(
        docs,
        n_queries=args.n_queries,
        seed=args.seed,
        min_relevant_docs=cfg.evaluation.min_relevant_docs,
        max_relevant_docs=cfg.evaluation.max_relevant_docs,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(queries, indent=2))

    logger.info("Wrote {} evaluation queries to {}", len(queries), args.out)


if __name__ == "__main__":
    main()

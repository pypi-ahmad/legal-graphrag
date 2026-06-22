"""Train optional legal-domain adapter with Unsloth + PEFT + TRL.

This script is additive and does not modify the base Ollama GraphRAG path.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sys
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, DEFAULT_CONFIG, FineTuneConfig, seed_everything
from src.finetune_data import build_legal_sft_examples, split_examples, to_hf_dataset
from src.finetune_trainer import train_legal_adapter
from src.ingest import chunk_documents, load_corpus


def _resolve_output_dir(ft_cfg: FineTuneConfig, override: str | None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    path = Path(ft_cfg.output_dir)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _persist_chunks(chunks) -> None:
    path = ARTIFACTS_DIR / "chunks.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(chunks, file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train optional legal adapter (Unsloth + PEFT + TRL)")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--train-split-ratio", type=float, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    ft_cfg = cfg.fine_tune
    if args.base_model:
        ft_cfg = dataclasses.replace(ft_cfg, base_model=args.base_model)
    if args.max_examples is not None:
        ft_cfg = dataclasses.replace(ft_cfg, max_train_examples=args.max_examples)
    if args.train_split_ratio is not None:
        ft_cfg = dataclasses.replace(ft_cfg, train_split_ratio=args.train_split_ratio)
    if args.num_train_epochs is not None:
        ft_cfg = dataclasses.replace(ft_cfg, num_train_epochs=args.num_train_epochs)
    if args.learning_rate is not None:
        ft_cfg = dataclasses.replace(ft_cfg, learning_rate=args.learning_rate)

    output_dir = _resolve_output_dir(ft_cfg, args.output_dir)
    seed_everything(ft_cfg.seed)
    logger.info("Loading legal corpus and building chunk store")

    documents = load_corpus(cfg.dataset)
    chunks = chunk_documents(documents, cfg.chunking)
    _persist_chunks(chunks)

    logger.info("Building legal SFT examples from real chunks")
    examples = build_legal_sft_examples(
        chunks,
        max_examples=ft_cfg.max_train_examples,
        min_chunk_chars=ft_cfg.min_chunk_chars,
        seed=ft_cfg.seed,
    )
    train_examples, eval_examples = split_examples(
        examples,
        train_ratio=ft_cfg.train_split_ratio,
        seed=ft_cfg.seed,
    )
    train_dataset = to_hf_dataset(train_examples)
    eval_dataset = to_hf_dataset(eval_examples) if eval_examples else None

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_prompt = train_examples[0].prompt[:500] if train_examples else ""
    sample_completion = train_examples[0].completion[:500] if train_examples else ""
    prep_manifest = {
        "base_model": ft_cfg.base_model,
        "output_dir": str(output_dir),
        "n_examples_total": len(examples),
        "n_examples_train": len(train_examples),
        "n_examples_eval": len(eval_examples),
        "train_split_ratio": ft_cfg.train_split_ratio,
        "config": dataclasses.asdict(ft_cfg),
        "result_summary": {
            "sample_prompt_preview": sample_prompt,
            "sample_completion_preview": sample_completion,
            "dataset_quality_notes": (
                "Examples are built from real SCOTUS + EUR-Lex chunks only; "
                "no synthetic labels are used."
            ),
        },
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(prep_manifest, indent=2))
    logger.info("Saved dataset manifest -> {}", output_dir / "dataset_manifest.json")

    if args.prepare_only:
        logger.info("Prepare-only mode enabled; skipping training.")
        return

    train_legal_adapter(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        ft_cfg=ft_cfg,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()

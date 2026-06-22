"""Central configuration for the Legal GraphRAG tutorial project.

All notebooks and scripts import the same configuration object so the tutorial
and the production pipeline stay aligned.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

HF_CACHE_DIR = DATA_DIR / "hf_cache"
FAISS_DIR = ARTIFACTS_DIR / "faiss_index"
GRAPH_DIR = ARTIFACTS_DIR / "graph"
EVAL_DIR = ARTIFACTS_DIR / "eval_results"

for path in (
    DATA_DIR,
    ARTIFACTS_DIR,
    FIGURES_DIR,
    NOTEBOOKS_DIR,
    HF_CACHE_DIR,
    FAISS_DIR,
    GRAPH_DIR,
    EVAL_DIR,
):
    path.mkdir(parents=True, exist_ok=True)

# Keep Hugging Face artifacts local to this project.
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE_DIR / "datasets"))


# ---------------------------------------------------------------------------
# Dataclass configuration blocks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetConfig:
    """Dataset controls for lex_glue subsets used in this project."""

    hf_repo: str = "coastalcph/lex_glue"
    subsets: tuple[str, ...] = ("scotus", "eurlex")
    split: str = "train"
    n_scotus: int = 220
    n_eurlex: int = 80
    max_chars: int = 8_000
    seed: int = 42


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunking parameters for long legal documents."""

    chunk_size: int = 800
    chunk_overlap: int = 100
    min_chunk_chars: int = 80


@dataclass(frozen=True)
class ModelConfig:
    """Ollama model settings for embedding, generation, and judging."""

    embedding_model: str = "qwen3-embedding:4b"
    generator_model: str = "granite4.1:8b"
    judge_model: str = "granite4.1:8b"
    entity_extraction_model: str = "granite4.1:8b"
    ocr_model: str = "glm-ocr:latest"
    vision_model: str = "qwen3.5:4b"

    embedding_dim: int = 2_560
    embedding_batch_size: int = 16
    embedding_workers: int = 4

    generation_temperature: float = 0.1
    generation_max_tokens: int = 450

    entity_workers: int = 3
    judge_workers: int = 4


@dataclass(frozen=True)
class RetrievalConfig:
    """Retriever behavior and cutoffs."""

    default_top_k: int = 5
    candidate_pool: int = 20
    hybrid_alpha: float = 0.7
    graph_expansion_hops: int = 1
    graph_expansion_docs_per_seed: int = 5
    graph_expansion_score_discount: float = 0.6
    global_top_k: int = 3


@dataclass(frozen=True)
class AgentConfig:
    """Agentic policy knobs."""

    min_useful_chunks: int = 2
    max_chunks_to_grade: int = 10


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation controls."""

    n_queries: int = 25
    k: int = 5
    min_relevant_docs: int = 3
    max_relevant_docs: int = 25
    bertscore_model: str = "distilbert-base-uncased"
    bertscore_lang: str = "en"


@dataclass(frozen=True)
class FineTuneConfig:
    """Optional Unsloth/PEFT/TRL adapter-training controls."""

    enabled: bool = False
    base_model: str = "unsloth/qwen3-0.6b-unsloth-bnb-4bit"
    output_dir: str = "artifacts/finetune/adapter_qwen3_legal"
    train_split_ratio: float = 0.95
    max_train_examples: int = 600
    min_chunk_chars: int = 220
    max_seq_length: int = 2_048

    load_in_4bit: bool = True
    gradient_checkpointing: str = "unsloth"

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_bias: str = "none"
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    learning_rate: float = 2e-4
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 200
    packing: bool = True
    assistant_only_loss: bool = False
    seed: int = 42


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level immutable pipeline configuration."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    fine_tune: FineTuneConfig = field(default_factory=FineTuneConfig)


DEFAULT_CONFIG = PipelineConfig()


def seed_everything(seed: int) -> None:
    """Set deterministic seeds for reproducibility in local runs."""

    random.seed(seed)
    np.random.seed(seed)


def print_config(cfg: PipelineConfig = DEFAULT_CONFIG) -> None:
    """Pretty-print the active configuration for notebooks/scripts."""

    lines = [
        "=" * 80,
        "Legal GraphRAG Configuration",
        "=" * 80,
        f"Dataset repo            : {cfg.dataset.hf_repo}",
        f"Subsets                 : {', '.join(cfg.dataset.subsets)}",
        f"SCOTUS docs             : {cfg.dataset.n_scotus}",
        f"EUR-Lex docs            : {cfg.dataset.n_eurlex}",
        f"Max chars per document  : {cfg.dataset.max_chars}",
        f"Random seed             : {cfg.dataset.seed}",
        "-" * 80,
        f"Chunk size / overlap    : {cfg.chunking.chunk_size} / {cfg.chunking.chunk_overlap}",
        f"Embedding model         : {cfg.models.embedding_model}",
        f"Generator model         : {cfg.models.generator_model}",
        f"Judge model             : {cfg.models.judge_model}",
        f"OCR model               : {cfg.models.ocr_model}",
        f"Vision model            : {cfg.models.vision_model}",
        "-" * 80,
        f"Top-K                   : {cfg.retrieval.default_top_k}",
        f"Candidate pool          : {cfg.retrieval.candidate_pool}",
        f"Hybrid alpha            : {cfg.retrieval.hybrid_alpha}",
        f"Eval queries            : {cfg.evaluation.n_queries}",
        "-" * 80,
        f"Fine-tune enabled       : {cfg.fine_tune.enabled}",
        f"Fine-tune base model    : {cfg.fine_tune.base_model}",
        f"Fine-tune output dir    : {cfg.fine_tune.output_dir}",
        "=" * 80,
    ]
    print("\n".join(lines))


if __name__ == "__main__":
    print_config(DEFAULT_CONFIG)

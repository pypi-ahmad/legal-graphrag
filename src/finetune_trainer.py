"""Optional Unsloth + PEFT + TRL adapter training utilities.

These utilities are intentionally isolated so the base project can run without
finetuning dependencies installed.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import FineTuneConfig


def require_finetune_dependencies() -> dict[str, Any]:
    """Import optional finetuning dependencies lazily.

    Raises:
        RuntimeError: If required dependencies are missing.
    """

    # Import Unsloth first (when available) so its optimizations can patch
    # compatible stacks before TRL/Transformers are imported.
    FastLanguageModel = None
    unsloth_error: Exception | None = None
    try:  # pragma: no cover - environment dependent
        from unsloth import FastLanguageModel as _FastLanguageModel  # type: ignore

        FastLanguageModel = _FastLanguageModel
    except Exception as exc:  # pragma: no cover - environment dependent
        unsloth_error = exc

    try:
        import torch  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from trl import SFTConfig, SFTTrainer  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Optional finetuning dependencies are missing. "
            "Install with: uv sync --extra finetune"
        ) from exc

    return {
        "torch": torch,
        "LoraConfig": LoraConfig,
        "TaskType": TaskType,
        "get_peft_model": get_peft_model,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "SFTConfig": SFTConfig,
        "SFTTrainer": SFTTrainer,
        "FastLanguageModel": FastLanguageModel,
        "unsloth_error": unsloth_error,
    }


def build_lora_config(
    ft_cfg: FineTuneConfig,
    *,
    target_modules_override: list[str] | None = None,
):
    """Create PEFT LoRA config from project settings."""

    deps = require_finetune_dependencies()
    target_modules = target_modules_override or list(ft_cfg.target_modules)
    return deps["LoraConfig"](
        r=ft_cfg.lora_r,
        lora_alpha=ft_cfg.lora_alpha,
        lora_dropout=ft_cfg.lora_dropout,
        bias=ft_cfg.lora_bias,
        task_type=deps["TaskType"].CAUSAL_LM,
        target_modules=target_modules,
    )


def build_sft_config(ft_cfg: FineTuneConfig, output_dir: Path):
    """Create TRL SFTConfig from project settings."""

    deps = require_finetune_dependencies()
    torch = deps["torch"]
    use_cuda = bool(torch.cuda.is_available())
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_cuda and not use_bf16)
    return deps["SFTConfig"](
        output_dir=str(output_dir),
        learning_rate=ft_cfg.learning_rate,
        num_train_epochs=ft_cfg.num_train_epochs,
        per_device_train_batch_size=ft_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=ft_cfg.gradient_accumulation_steps,
        warmup_ratio=ft_cfg.warmup_ratio,
        weight_decay=ft_cfg.weight_decay,
        logging_steps=ft_cfg.logging_steps,
        save_steps=ft_cfg.save_steps,
        bf16=use_bf16,
        fp16=use_fp16,
        max_length=ft_cfg.max_seq_length,
        packing=ft_cfg.packing,
        assistant_only_loss=ft_cfg.assistant_only_loss,
        # Keep preprocessing single-process to avoid dataset.map pickling issues
        # from local config objects in constrained runtimes.
        dataset_num_proc=1,
        # Avoid extra worker process startup overhead / serialization surprises.
        dataloader_num_workers=0,
        report_to=[],
        seed=ft_cfg.seed,
    )


def _resolve_dtype(torch_module):
    """Pick a sensible dtype for the current runtime."""

    if not torch_module.cuda.is_available():
        return torch_module.float32
    if torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16
    return torch_module.float16


def _load_standard_hf_model(ft_cfg: FineTuneConfig, deps: dict[str, Any]) -> tuple[Any, Any]:
    """Load standard Transformers model/tokenizer for PEFT + TRL fallback."""

    torch = deps["torch"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    AutoTokenizer = deps["AutoTokenizer"]

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = _resolve_dtype(torch)
        model_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(ft_cfg.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(ft_cfg.base_model, **model_kwargs)
    return model, tokenizer


def _infer_target_modules(model: Any, ft_cfg: FineTuneConfig) -> list[str]:
    """Infer compatible LoRA target modules for the active base model."""

    preferred = list(ft_cfg.target_modules)
    available_suffixes = {name.split(".")[-1] for name, _ in model.named_modules()}
    matched = [name for name in preferred if name in available_suffixes]
    if matched:
        return matched

    fallback_candidates = [
        "c_attn",
        "c_proj",
        "c_fc",
        "query_key_value",
        "W_pack",
        "dense",
        "fc1",
        "fc2",
        "up_proj",
        "down_proj",
        "gate_proj",
    ]
    matched = [name for name in fallback_candidates if name in available_suffixes]
    if matched:
        return matched

    linear_like = sorted(
        {
            name.split(".")[-1]
            for name, module in model.named_modules()
            if module.__class__.__name__ in {"Linear", "Conv1D"}
        }
    )
    if linear_like:
        return linear_like

    raise RuntimeError(
        "Could not infer LoRA target modules for this model. "
        f"Available module suffixes sample: {sorted(list(available_suffixes))[:30]}"
    )


def train_legal_adapter(
    *,
    train_dataset,
    eval_dataset,
    ft_cfg: FineTuneConfig,
    output_dir: Path,
) -> dict[str, Any]:
    """Train a legal adapter with Unsloth + TRL + PEFT.

    Args:
        train_dataset: HF dataset with ``messages`` field.
        eval_dataset: Optional eval split (same schema as train).
        ft_cfg: Fine-tuning configuration block.
        output_dir: Directory to write adapter artifacts.

    Returns:
        Training manifest dict.
    """

    deps = require_finetune_dependencies()
    FastLanguageModel = deps["FastLanguageModel"]
    unsloth_error = deps["unsloth_error"]
    SFTTrainer = deps["SFTTrainer"]
    get_peft_model = deps["get_peft_model"]

    output_dir.mkdir(parents=True, exist_ok=True)

    def _sanitize_dataset(dataset, *, name: str):
        """Drop malformed rows and force conversational tokenization path.

        Unsloth's prompt+completion preprocessing can fail if any row tokenizes
        into an empty sequence. We keep only rows with non-empty textual turns.
        """

        if dataset is None:
            return None

        before = len(dataset)
        if "messages" in dataset.column_names:
            dataset = dataset.filter(
                lambda row: bool(row.get("messages"))
                and all(
                    isinstance(turn, dict)
                    and str(turn.get("role", "")).strip()
                    and str(turn.get("content", "")).strip()
                    for turn in row["messages"]
                )
            )

        after = len(dataset)
        if after != before:
            logger.warning("Sanitized {} dataset: kept {}/{} rows", name, after, before)
        else:
            logger.info("Sanitized {} dataset: {}/{} rows valid", name, after, before)
        if after == 0:
            raise RuntimeError(f"{name} dataset became empty after sanitization")
        return dataset

    train_dataset = _sanitize_dataset(train_dataset, name="train")
    eval_dataset = _sanitize_dataset(eval_dataset, name="eval") if eval_dataset is not None else None

    backend = "transformers_peft_trl"
    if FastLanguageModel is not None:
        try:
            logger.info("Loading base model via Unsloth: {}", ft_cfg.base_model)
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=ft_cfg.base_model,
                max_seq_length=ft_cfg.max_seq_length,
                dtype=None,
                load_in_4bit=ft_cfg.load_in_4bit,
            )

            target_modules = _infer_target_modules(model, ft_cfg)
            logger.info("Applying LoRA adapter config via Unsloth (targets={})", target_modules)
            model = FastLanguageModel.get_peft_model(
                model,
                r=ft_cfg.lora_r,
                target_modules=target_modules,
                lora_alpha=ft_cfg.lora_alpha,
                lora_dropout=ft_cfg.lora_dropout,
                bias=ft_cfg.lora_bias,
                use_gradient_checkpointing=ft_cfg.gradient_checkpointing,
                random_state=ft_cfg.seed,
            )
            backend = "unsloth"
        except Exception as exc:  # pragma: no cover - runtime dependent
            logger.warning(
                "Unsloth backend failed ({}). Falling back to Transformers+PEFT+TRL.",
                exc,
            )
            model, tokenizer = _load_standard_hf_model(ft_cfg, deps)
            target_modules = _infer_target_modules(model, ft_cfg)
            logger.info("Applying LoRA adapter config via PEFT (targets={})", target_modules)
            model = get_peft_model(
                model,
                build_lora_config(ft_cfg, target_modules_override=target_modules),
            )
    else:
        if unsloth_error is not None:
            logger.warning(
                "Unsloth unavailable in this runtime ({}). Using Transformers+PEFT+TRL fallback.",
                unsloth_error,
            )
        model, tokenizer = _load_standard_hf_model(ft_cfg, deps)
        target_modules = _infer_target_modules(model, ft_cfg)
        logger.info("Applying LoRA adapter config via PEFT (targets={})", target_modules)
        model = get_peft_model(
            model,
            build_lora_config(ft_cfg, target_modules_override=target_modules),
        )

    sft_cfg = build_sft_config(ft_cfg, output_dir)

    def _render_turns(turns: list[dict[str, Any]] | None) -> str:
        lines: list[str] = []
        for turn in turns or []:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role", "")).strip().lower()
            content = str(turn.get("content", "")).strip()
            if not content:
                continue
            prefix = "User" if role == "user" else "Assistant"
            lines.append(f"{prefix}: {content}")
        return "\n\n".join(lines)

    def _format_messages(example: dict[str, Any]) -> str | list[str]:
        turns = example.get("messages")
        # Some dataset map paths pass batched values as list-of-lists.
        if isinstance(turns, list) and turns and isinstance(turns[0], list):
            return [_render_turns(item if isinstance(item, list) else None) for item in turns]
        if isinstance(turns, list):
            return _render_turns(turns)
        return ""

    def _build_trainer(*, formatting_func=None):
        kwargs = {
            "model": model,
            "processing_class": tokenizer,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "args": sft_cfg,
        }
        if formatting_func is not None:
            kwargs["formatting_func"] = formatting_func
        return SFTTrainer(**kwargs)

    try:
        trainer = _build_trainer()
    except RuntimeError as exc:
        message = str(exc)
        if "must specify a `formatting_func`" in message and "messages" in train_dataset.column_names:
            logger.warning("SFTTrainer requested formatting_func; retrying with messages formatter.")
            trainer = _build_trainer(formatting_func=_format_messages)
        else:
            raise
    except IndexError as exc:
        if "list index out of range" not in str(exc):
            raise
        logger.warning(
            "SFTTrainer hit tokenization edge-case ({}). Retrying with packing disabled.",
            exc,
        )
        sft_cfg = dataclasses.replace(sft_cfg, packing=False)
        trainer = _build_trainer()

    logger.info("Starting adapter training run")
    train_result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    train_metrics = getattr(train_result, "metrics", {})
    global_step = getattr(train_result, "global_step", None)
    best_checkpoint = output_dir / f"checkpoint-{global_step}" if global_step is not None else output_dir

    manifest = {
        "base_model": ft_cfg.base_model,
        "backend": backend,
        "output_dir": str(output_dir),
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
        "config": asdict(ft_cfg),
        "train_result": {
            "global_step": global_step,
            "training_loss": getattr(train_result, "training_loss", None),
            "metrics": train_metrics,
        },
        "result_summary": {
            "best_checkpoint": str(best_checkpoint),
            "train_runtime_seconds": train_metrics.get("train_runtime"),
            "tokens_per_second": train_metrics.get("train_tokens_per_second", "not_reported"),
            "gpu_memory_peak_gb": "not_reported",
        },
    }
    manifest_path = output_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("Saved adapter training manifest -> {}", manifest_path)
    return manifest

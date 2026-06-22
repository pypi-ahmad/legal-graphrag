"""Unit tests for optional finetune dependency guards."""

from __future__ import annotations

from src.config import FineTuneConfig
from src.finetune_inference import require_hf_inference_dependencies
from src.finetune_trainer import require_finetune_dependencies


def test_require_finetune_dependencies_has_clear_error_or_valid_keys():
    try:
        deps = require_finetune_dependencies()
    except RuntimeError as exc:
        assert "uv sync --extra finetune" in str(exc)
        return

    assert "FastLanguageModel" in deps
    assert "SFTTrainer" in deps
    assert "LoraConfig" in deps


def test_require_hf_inference_dependencies_has_clear_error_or_valid_keys():
    try:
        deps = require_hf_inference_dependencies()
    except RuntimeError as exc:
        assert "uv sync --extra finetune" in str(exc)
        return

    assert "AutoModelForCausalLM" in deps
    assert "AutoPeftModelForCausalLM" in deps


def test_finetune_config_defaults_are_training_safe():
    cfg = FineTuneConfig()
    assert cfg.max_seq_length > 0
    assert cfg.lora_r > 0
    assert 0.0 <= cfg.lora_dropout <= 1.0
    assert cfg.train_split_ratio < 1.0

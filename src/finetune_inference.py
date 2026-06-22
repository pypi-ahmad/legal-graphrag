"""HF/PEFT inference utilities for optional legal adapter evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from src.generator import GeneratedAnswer, RAG_SYSTEM_PROMPT, RAG_USER_PROMPT, build_context_block


def require_hf_inference_dependencies() -> dict[str, Any]:
    """Import optional inference dependencies lazily."""

    try:
        import torch  # type: ignore
        from peft import AutoPeftModelForCausalLM  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "HF/PEFT inference dependencies are missing. "
            "Install with: uv sync --extra finetune"
        ) from exc

    return {
        "torch": torch,
        "AutoTokenizer": AutoTokenizer,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoPeftModelForCausalLM": AutoPeftModelForCausalLM,
    }


@dataclass
class HFGeneratorBundle:
    """In-memory bundle for HF generation."""

    name: str
    model: Any
    tokenizer: Any


def _resolve_dtype(torch_module):
    """Prefer BF16 when available, fallback to FP16."""

    if not torch_module.cuda.is_available():
        return torch_module.float32
    if torch_module.cuda.is_available() and torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16
    return torch_module.float16


def load_hf_base_generator(model_name: str) -> HFGeneratorBundle:
    """Load base HF causal LM for evaluation."""

    deps = require_hf_inference_dependencies()
    torch = deps["torch"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    AutoTokenizer = deps["AutoTokenizer"]
    dtype = _resolve_dtype(torch)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    return HFGeneratorBundle(name=f"base::{model_name}", model=model, tokenizer=tokenizer)


def load_hf_adapter_generator(adapter_dir: Path) -> HFGeneratorBundle:
    """Load PEFT adapter model directory for evaluation."""

    deps = require_hf_inference_dependencies()
    torch = deps["torch"]
    AutoTokenizer = deps["AutoTokenizer"]
    AutoPeftModelForCausalLM = deps["AutoPeftModelForCausalLM"]
    dtype = _resolve_dtype(torch)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoPeftModelForCausalLM.from_pretrained(
        str(adapter_dir),
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    return HFGeneratorBundle(name=f"adapter::{adapter_dir}", model=model, tokenizer=tokenizer)


def generate_hf_answer(
    *,
    bundle: HFGeneratorBundle,
    question: str,
    chunks: list,
    max_context_chars: int = 4_800,
    max_new_tokens: int = 450,
    temperature: float = 0.1,
) -> GeneratedAnswer:
    """Generate one legal RAG answer via HF model bundle."""

    deps = require_hf_inference_dependencies()
    torch = deps["torch"]

    context = build_context_block(chunks, max_chars=max_context_chars) if chunks else "(No context retrieved.)"
    user_prompt = RAG_USER_PROMPT.format(context=context, question=question)
    messages = [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    t0 = time.time()
    tokenizer = bundle.tokenizer
    model = bundle.model

    try:
        model_inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            tokenize=True,
            return_dict=True,
        )
    except TypeError:
        # Some tokenizers return only input_ids from chat template.
        chat_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            tokenize=True,
        )
        model_inputs = {"input_ids": chat_ids}
    except Exception:
        # Fallback if tokenizer lacks a chat template.
        flat_prompt = f"{RAG_SYSTEM_PROMPT}\n\n{user_prompt}"
        model_inputs = tokenizer(flat_prompt, return_tensors="pt")

    if not isinstance(model_inputs, dict):
        model_inputs = {"input_ids": model_inputs}

    input_ids = model_inputs["input_ids"]
    if isinstance(input_ids, dict) and "input_ids" in input_ids:
        input_ids = input_ids["input_ids"]
    if hasattr(input_ids, "input_ids") and not isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.input_ids
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.as_tensor(input_ids, dtype=torch.long)

    attention_mask = model_inputs.get("attention_mask")
    if isinstance(attention_mask, dict) and "attention_mask" in attention_mask:
        attention_mask = attention_mask["attention_mask"]
    if hasattr(attention_mask, "attention_mask") and not isinstance(attention_mask, torch.Tensor):
        attention_mask = attention_mask.attention_mask
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    elif not isinstance(attention_mask, torch.Tensor):
        attention_mask = torch.as_tensor(attention_mask, dtype=torch.long)

    # Keep prompt length inside the model's context window.
    max_positions = getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", None) or 2048
    reserve_tokens = min(max_new_tokens, max(32, max_positions // 4))
    max_input_tokens = max(64, max_positions - reserve_tokens)
    if input_ids.shape[-1] > max_input_tokens:
        input_ids = input_ids[:, -max_input_tokens:]
        attention_mask = attention_mask[:, -max_input_tokens:]

    input_ids = input_ids.to(model.device)
    attention_mask = attention_mask.to(model.device)

    # Ensure generation stays within model positional embeddings.
    available_new_tokens = max_positions - int(input_ids.shape[-1]) - 1
    safe_max_new_tokens = max(8, min(max_new_tokens, available_new_tokens))

    with torch.no_grad():
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=safe_max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            pad_token_id=pad_token_id,
        )

    output_tokens = generated[:, input_ids.shape[-1] :]
    answer = tokenizer.decode(output_tokens[0], skip_special_tokens=True).strip()
    elapsed = time.time() - t0
    logger.debug("HF generation ({}) in {:.2f}s", bundle.name, elapsed)

    return GeneratedAnswer(
        question=question,
        answer=answer,
        context_chunks=chunks,
        model=bundle.name,
        elapsed_seconds=elapsed,
    )

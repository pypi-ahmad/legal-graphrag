# Tutorial 07: Optional Unsloth + PEFT + TRL Legal Adaptation

## What this stage is

An optional adapter-training stage that uses parameter-efficient fine-tuning to adapt a base HF model to legal-domain continuation behavior.

## Why this stage exists

If retrieval is already stable, generation style/faithfulness can be further tuned with lightweight adapters instead of full-model fine-tuning.

## Where this appears in code

- Dataset build from real chunks:
  - `src/finetune_data.py::build_legal_sft_examples`
  - `split_examples`, `to_hf_dataset`
- Dependency and trainer orchestration:
  - `src/finetune_trainer.py::require_finetune_dependencies`
  - `train_legal_adapter`
- Evaluation against base:
  - `scripts/evaluate_legal_adapter.py`

## Technique definitions and usage in this project

### Unsloth

What it is:

- Runtime/training optimization stack used here as the primary backend when available.

Why used here:

- Faster/more memory-efficient local adapter training flow.

Where used:

- `src/finetune_trainer.py`, inside `train_legal_adapter()`.

### PEFT

What it is:

- Parameter-efficient adaptation framework (LoRA config attached to base model).

Why used here:

- Lower-cost adaptation versus full model finetuning.

Where used:

- `build_lora_config()` and fallback `get_peft_model(...)` path in `src/finetune_trainer.py`.

### TRL

What it is:

- Supervised fine-tuning trainer stack (`SFTConfig`, `SFTTrainer`).

Why used here:

- Standardized SFT loop for conversational/message-format legal examples.

Where used:

- `build_sft_config()` and trainer construction in `train_legal_adapter()`.

## Data flow

```mermaid
flowchart TD
  A[Real legal chunks] --> B[Continuation prompt/completion examples]
  B --> C[HF train/eval datasets]
  C --> D[Unsloth/PEFT/TRL training]
  D --> E[Adapter artifacts]
  E --> F[Hybrid-context generation eval vs base]
```

## Real outputs from artifacts

### Training manifest (`artifacts/finetune/adapter_qwen3_legal/training_manifest.json`)

- Backend: `unsloth`
- Train examples: 570
- Eval examples: 30
- Train loss: 3.2101
- Train runtime: 30.4254 seconds

### Evaluation summary (`artifacts/eval_results/summary_hf_adapter_vs_base.json`, n=17)

| System | ROUGE-L | BERTScore F1 | Judge Correctness | Faithfulness | Mean Latency (s) |
|---|---:|---:|---:|---:|---:|
| hf_base_legal | 0.0997 | 0.6904 | 0.6941 | 0.4838 | 16.3416 |
| hf_adapter_legal | 0.1022 | 0.6827 | 0.6824 | 0.4992 | 27.2051 |

## What changed because of this stage

1. Added optional train/eval scripts and adapter artifact path.
2. Added base-vs-adapter comparison outputs with same retrieval context policy.
3. Added measurable latency-quality tradeoff analysis.

## Practical interpretation

- The stage is functionally complete and reproducible.
- In this run, quality deltas are modest and latency increases for adapter inference.
- Recommendation: keep this stage optional unless legal-domain output style improvements are a hard requirement.

## Manifest caveat

The strict orchestrator run failed at notebook 07 retry exhaustion, but adapter training/evaluation script stages succeeded and produced valid adapter artifacts and evaluation summaries.

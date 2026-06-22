# Legal Document GraphRAG (SCOTUS + EUR-Lex) — Zero-to-Hero Tutorial Project

Production-quality, tutorial-first Legal GraphRAG project built on **real Hugging Face legal data**:
- Dataset: `coastalcph/lex_glue`
- Subsets: `scotus` and `eurlex`
- Embeddings: `qwen3-embedding:4b` (Ollama)
- Generator: `granite4.1:8b` (Ollama)
- LLM Judge: `granite4.1:8b` (Ollama)

This repository is intentionally structured as a **mini-book**:
1. Start with data and legal-domain understanding.
2. Build a dense baseline.
3. Add graph-aware local/global retrieval.
4. Add an agentic layer and full evaluation.
5. Add multimodal + OCR + vision retrieval extensions.
6. (Optional advanced stage) add adapter fine-tuning with Unsloth + PEFT + TRL.

## Current Status (Important)

This project was executed end-to-end locally on **June 21, 2026**.

Completed artifacts include:
- Core evaluation outputs in `artifacts/eval_results/summary.json` and per-system retrieval/generation reports
- Multimodal outputs in `artifacts/eval_results/multimodal_summary.json` and CRAG traces
- Adapter outputs in `artifacts/finetune/adapter_qwen3_legal/training_manifest.json` and `artifacts/eval_results/summary_hf_adapter_vs_base.json`
- Executed tutorial notebooks: `notebooks/*.executed.ipynb`
- Generated figures in `figures/`

## Why This Project Exists

Naive RAG (vector search + LLM) is often insufficient for legal corpora because legal QA needs:
- exact legal references,
- cross-document relational reasoning,
- high groundedness with low hallucination risk.

GraphRAG addresses this by combining semantic retrieval with a legal entity graph and community-level summaries.

## What You Build

### Core capabilities
- Real legal corpus ingestion (`scotus`, `eurlex`)
- Chunking and dense indexing (FAISS)
- Knowledge graph construction from extracted legal entities
- Graph-aware local retrieval (neighborhood expansion)
- Graph-aware global retrieval (community-summary matching)
- Agentic routing/fallback flow (LangGraph)
- Retrieval + generation evaluation with both automated metrics and LLM judge

### Tutorial notebooks
1. `notebooks/01_setup_and_eda.ipynb`
2. `notebooks/02_naive_rag.ipynb`
3. `notebooks/03_graphrag_local_global.ipynb`
4. `notebooks/04_agentic_graphrag_evaluation.ipynb`
5. `notebooks/05_multimodal_rag_legal.ipynb`
6. `notebooks/06_multimodal_ocr_vision_rag.ipynb`
7. `notebooks/07_unsloth_peft_trl_legal_domain_adaptation.ipynb` (optional advanced stage)

## Environment Requirements

- Ubuntu (local execution)
- Python `3.12.10`
- `uv`
- Ollama

### Install and setup

```bash
cd /home/ahmad/AI/legal-graphrag

# Python environment (inside project folder)
uv venv --python 3.12.10
source .venv/bin/activate
uv sync
```

Optional advanced dependencies (only for Notebook 07 and adapter scripts):

```bash
uv sync --extra finetune
```

### Pull required Ollama models

```bash
ollama pull qwen3-embedding:4b
ollama pull granite4.1:8b
ollama pull glm-ocr:latest
ollama pull qwen3.5:4b
```

## Quick Run (Script Path)

```bash
source .venv/bin/activate
python scripts/run_pipeline.py
```

Full strict clean rerun (core + multimodal + optional adapter + all notebooks):

```bash
source .venv/bin/activate
python scripts/run_full_strict.py
```

This command enables strict runtime mode (`LEGAL_GRAPHRAG_STRICT_RUNTIME=1`) so
runtime fallbacks are disabled and each stage retries until it succeeds.

Optional generation systems:

```bash
python scripts/run_pipeline.py --generation-systems hybrid graph_local graph_global agentic
```

## Tutorial Run (Notebook Path)

```bash
source .venv/bin/activate
jupyter notebook notebooks/
```

Run in order: `01 -> 02 -> 03 -> 04`.
For multimodal extension: `05 -> 06`.
Optional advanced stage: `07`.

## Repository Layout

```text
legal-graphrag/
├── README.md
├── pyproject.toml
├── .python-version
├── src/
│   ├── config.py
│   ├── ingest.py
│   ├── embeddings.py
│   ├── graph_builder.py
│   ├── retriever.py
│   ├── generator.py
│   ├── agent.py
│   ├── evaluator.py
│   ├── runtime.py
│   ├── multimodal_builder.py
│   ├── multimodal_index.py
│   ├── multimodal_retriever.py
│   ├── multimodal_crag.py
│   ├── multimodal_evaluator.py
│   ├── multimodal_ocr.py
│   ├── multimodal_vision.py
│   ├── multimodal_asset_images.py
│   ├── finetune_data.py
│   ├── finetune_trainer.py
│   └── finetune_inference.py
├── scripts/
│   ├── build_eval_set.py
│   ├── build_multimodal_eval_set.py
│   ├── run_multimodal_pipeline.py
│   ├── run_pipeline.py
│   ├── run_full_strict.py
│   ├── train_legal_adapter.py
│   ├── evaluate_legal_adapter.py
│   └── smoke_test.py
├── notebooks/
│   ├── 01_setup_and_eda.ipynb
│   ├── 02_naive_rag.ipynb
│   ├── 03_graphrag_local_global.ipynb
│   ├── 04_agentic_graphrag_evaluation.ipynb
│   ├── 05_multimodal_rag_legal.ipynb
│   ├── 06_multimodal_ocr_vision_rag.ipynb
│   └── 07_unsloth_peft_trl_legal_domain_adaptation.ipynb
├── docs/
│   └── ARCHITECTURE.md
├── artifacts/
│   ├── documents.json
│   ├── chunks.pkl
│   ├── faiss_index/
│   ├── graph/
│   └── eval_results/
└── figures/
```

## Architecture Summary

### 1) Ingestion + Chunking
- Load SCOTUS and EUR-Lex from `lex_glue`
- Clean and normalize text
- Chunk documents for retrieval

### 2) Dense Retrieval Baseline
- Embed chunks with `qwen3-embedding:4b`
- Build FAISS index (`IndexFlatIP`)
- Dense retriever for semantic similarity

### 3) GraphRAG Layer
- Extract legal entities using `granite4.1:8b`
- Build heterogeneous doc-entity graph
- Detect communities and summarize them
- Local search: dense seeds + graph neighborhood expansion
- Global search: query-to-community summary retrieval

### 4) Agentic Layer
LangGraph state machine with route selection + corrective fallback:
- route scope (local/global)
- dense retrieval and grading
- graph expansion fallback
- generation from final context

### 5) Optional Advanced Stage (Unsloth + PEFT + TRL)
- Build continuation-style legal SFT dataset from real chunk text
- Train LoRA adapter on a small Qwen3 HF model
- Compare HF base vs adapter under the same hybrid retrieval contexts
- Evaluate with the same generation, judge, and RAG metrics

## Evaluation Methodology

### Retrieval metrics
- Precision@K
- Recall@K
- F1@K
- MRR
- NDCG@K

### Generation metrics
- Exact Match (EM)
- BLEU
- ROUGE-1 / ROUGE-2 / ROUGE-L
- METEOR
- BERTScore

### LLM-as-a-Judge (`granite4.1:8b`)
- correctness
- relevance
- completeness
- groundedness
- hallucination risk

## Design Decisions and Tradeoffs

### Real legal data only
- **Chosen:** `lex_glue` SCOTUS + EUR-Lex
- **Why:** avoids synthetic shortcuts and reflects mixed legal-system realities
- **Tradeoff:** heavier preprocessing/runtime than toy datasets

### Exact FAISS baseline
- **Chosen:** `IndexFlatIP` over normalized vectors
- **Why:** deterministic and transparent at tutorial scale
- **Tradeoff:** not optimal for very large corpora where ANN indices are faster

### Entity-based graph
- **Chosen:** doc-entity + entity co-occurrence graph
- **Why:** captures legal relational structure beyond lexical overlap
- **Tradeoff:** extra LLM extraction stage increases build cost

### Dual GraphRAG search modes
- **Chosen:** both local and global retrieval
- **Why:** local handles focused legal questions; global handles synthesis questions
- **Tradeoff:** routing complexity and additional retrieval logic

### Agentic control flow
- **Chosen:** LangGraph agent with corrective fallback
- **Why:** avoids static retriever assumptions per query
- **Tradeoff:** more moving parts and extra inference calls

## Execution Results

### Retrieval benchmark table

| System | Precision@K | Recall@K | F1@K | MRR | NDCG@K |
|---|---:|---:|---:|---:|---:|
| Dense | 0.0471 | 0.0193 | 0.0265 | 0.0657 | 0.0363 |
| BM25 | 0.1647 | 0.0547 | 0.0769 | 0.2765 | 0.1613 |
| Hybrid | 0.0824 | 0.0293 | 0.0417 | 0.0775 | 0.0594 |
| Graph Local | 0.0471 | 0.0193 | 0.0265 | 0.0657 | 0.0363 |
| Graph Global | 0.0353 | 0.0150 | 0.0199 | 0.0706 | 0.0329 |

### Generation benchmark table

| System | EM | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.0000 | 0.0023 | 0.0334 | 0.0053 | 0.0235 | 0.0196 | 0.6312 |
| Agentic | 0.0000 | 0.0005 | 0.0302 | 0.0022 | 0.0220 | 0.0171 | 0.6307 |

### Judge score table

| System | Correctness | Relevance | Completeness | Groundedness | Hallucination Risk |
|---|---:|---:|---:|---:|---:|
| Hybrid | 0.5412 | 0.5412 | 0.5412 | 0.5412 | 0.6471 |
| Agentic | 0.6000 | 0.5529 | 0.5529 | 0.5529 | 0.6471 |

### Figures / screenshots

- `figures/01_eda_overview.png` (generated)
- `figures/01_chunk_length_distribution.png` (generated)
- `figures/03_graph_overview.png` (generated)
- `figures/04_retrieval_comparison.png` (generated)
- `figures/04_generation_comparison.png` (generated)

## Reproducibility Notes

- Seeded pipeline config (`seed=42`)
- Fixed Python version (`3.12.10`)
- `uv`-managed environment and dependencies
- Local model execution via Ollama
- Script + notebook paths available for full reruns

## Post-Run Notes

1. BM25 is the strongest retrieval baseline in this execution run.
2. Agentic generation improves judge correctness slightly over hybrid generation.
3. Dense and graph retrieval quality degraded under unstable embedding runtime; stabilize embeddings before further tuning.

## Multimodal Addendum (New, Additive)

The project now includes an additive multimodal legal RAG stage that does not
replace existing dense/graph/agentic stages.

### New multimodal components

- `src/multimodal_builder.py`
  - Builds corpus-derived assets (tables/charts/relationship diagram)
  - Produces retrievable multimodal records
- `src/multimodal_index.py`
  - Builds/loads multimodal FAISS index
- `src/multimodal_retriever.py`
  - Multimodal dense, sparse, hybrid retrieval
- `src/multimodal_crag.py`
  - Corrective RAG controller with quality grading and fallback routing
- `src/multimodal_evaluator.py`
  - Retrieval + generation + RAG metric suite
- `src/multimodal_ocr.py`
  - OCR record extraction using `ollama run glm-ocr`
- `src/multimodal_vision.py`
  - Vision-derived retrieval records using `qwen3.5:4b`
- `src/multimodal_asset_images.py`
  - Converts multimodal assets to image inputs (including CSV-to-PNG rendering)

### New scripts

- `scripts/build_multimodal_eval_set.py`
- `scripts/run_multimodal_pipeline.py`

### New tutorial notebooks

- `notebooks/05_multimodal_rag_legal.ipynb`
- `notebooks/06_multimodal_ocr_vision_rag.ipynb`

### Multimodal pipeline run command

```bash
source .venv/bin/activate
python scripts/run_multimodal_pipeline.py
```

Optional judge override (example):

```bash
python scripts/run_multimodal_pipeline.py --judge-model granite4.1:8b
```

Optional OCR / vision overrides:

```bash
python scripts/run_multimodal_pipeline.py \
  --ocr-model glm-ocr:latest \
  --vision-model qwen3.5:4b
```

Example generation-system selection:

```bash
python scripts/run_multimodal_pipeline.py \
  --generation-systems multimodal_hybrid multimodal_crag multimodal_ocr_hybrid multimodal_vision_hybrid
```

### Multimodal execution outputs

- `artifacts/eval_results/multimodal_retrieval_*.json` (generated)
- `artifacts/eval_results/multimodal_generation_*.json` (generated)
- `artifacts/eval_results/multimodal_summary.json` (generated; `n_queries=23`)
- `artifacts/eval_results/multimodal_crag_traces.json` (generated)

Observed highlights:
- Sparse multimodal retrieval variants outperform dense-only multimodal retrieval in this run.
- `multimodal_ocr_hybrid` yields the strongest multimodal faithfulness score.
- CRAG slightly improves multimodal faithfulness versus plain multimodal hybrid.

## Optional Advanced Addendum: Unsloth + PEFT + TRL

This branch adds an **optional generation-adaptation stage** and does not
replace the existing Ollama-first GraphRAG pipeline.

### Why optional?

- Fine-tuning is useful only when retrieval is already strong and generation quality
  is the main bottleneck.
- It adds training complexity and hardware/runtime requirements.
- Keeping it optional preserves a clean baseline path for all users.

### What is added?

- `src/finetune_data.py`
  - Real-data legal SFT example generation (continuation-style)
- `src/finetune_trainer.py`
  - Unsloth + PEFT + TRL training utilities
- `src/finetune_inference.py`
  - HF base/adapter loading and generation helpers
- `scripts/train_legal_adapter.py`
  - Reproducible adapter training CLI
- `scripts/evaluate_legal_adapter.py`
  - Base-vs-adapter evaluation with existing metric suite
- `notebooks/07_unsloth_peft_trl_legal_domain_adaptation.ipynb`
  - Zero-to-hero tutorial for this advanced stage

Runtime default for this optional stage:
- `src.config.FineTuneConfig.base_model` defaults to `unsloth/qwen3-0.6b-unsloth-bnb-4bit`.
- You can override with `--base-model` in `scripts/train_legal_adapter.py`.

### Run commands (optional)

```bash
source .venv/bin/activate
uv sync --extra finetune
python scripts/train_legal_adapter.py --output-dir artifacts/finetune/adapter_qwen3_legal
python scripts/evaluate_legal_adapter.py --adapter-dir artifacts/finetune/adapter_qwen3_legal --n-queries 8
```

### Optional-stage execution outputs

- `artifacts/finetune/adapter_qwen3_legal/dataset_manifest.json` (generated)
- `artifacts/finetune/adapter_qwen3_legal/training_manifest.json` (generated; backend=`unsloth`, train loss=`10.8259`, runtime=`44.03s`)
- `artifacts/eval_results/generation_hf_base_legal.json` (generated)
- `artifacts/eval_results/generation_hf_adapter_legal.json` (generated)
- `artifacts/eval_results/summary_hf_adapter_vs_base.json` (generated; `n_queries=8`)

### Documentation sources used for this stage

- Unsloth requirements and fine-tuning docs:
  - https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements
  - https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
- TRL docs:
  - https://huggingface.co/docs/trl/sft_trainer
  - https://huggingface.co/docs/trl/peft_integration
- PEFT docs:
  - https://huggingface.co/docs/peft/quicktour

# Legal Document GraphRAG (SCOTUS + EUR-Lex)

Production-grade, tutorial-first Legal GraphRAG project built on real legal corpora from Hugging Face (`coastalcph/lex_glue`), with dense/sparse/graph/agentic/multimodal retrieval and reproducible evaluation.

- Dataset subsets: `scotus`, `eurlex`
- Embedding model: `qwen3-embedding:4b` (Ollama)
- Generator model: `granite4.1:8b` (Ollama)
- Judge model: `granite4.1:8b` (Ollama)
- OCR model: `glm-ocr:latest` (Ollama CLI path)
- Vision model: `qwen3.5:4b` (Ollama)

## Table of Contents

- [1. What This Project Implements](#1-what-this-project-implements)
- [2. Run Status and Ground Truth Policy](#2-run-status-and-ground-truth-policy)
- [3. Repository Map](#3-repository-map)
- [4. Environment and Setup](#4-environment-and-setup)
- [5. Exact Execution Workflows](#5-exact-execution-workflows)
- [6. Real Results Snapshot](#6-real-results-snapshot)
- [7. Practical Interpretation](#7-practical-interpretation)
- [8. Documentation Handbook and Tutorials](#8-documentation-handbook-and-tutorials)
- [9. Primary External References](#9-primary-external-references)

## 1. What This Project Implements

This repository contains a full legal-research RAG stack with additive advanced stages:

1. Naive dense RAG baseline
2. Hybrid RAG (dense + BM25 sparse fusion)
3. GraphRAG
   - Local graph expansion (`LocalGraphRetriever`)
   - Global community-summary search (`GlobalGraphRetriever`)
4. Agentic GraphRAG (LangGraph state machine with routing + corrective fallback)
5. Multimodal RAG over legal tables/diagrams + text
6. OCR-enhanced multimodal retrieval (`ollama run glm-ocr`)
7. Vision-enhanced multimodal retrieval (`qwen3.5:4b`)
8. CRAG controller for multimodal retrieval quality grading and correction
9. Optional legal-domain adapter stage with Unsloth + PEFT + TRL

Core code entry points:

- Retrieval: `src/retriever.py`
- Graph build: `src/graph_builder.py`
- Agentic flow: `src/agent.py`
- Multimodal stack: `src/multimodal_*.py`
- Evaluation: `src/evaluator.py`, `src/multimodal_evaluator.py`
- Full orchestration: `scripts/run_full_strict.py`

## 2. Run Status and Ground Truth Policy

### Ground truth used in this documentation

All metric claims in this README are sourced from artifact JSON files in `artifacts/eval_results/`:

- `summary.json` (core retrieval + generation)
- `multimodal_summary.json` (multimodal retrieval + generation + RAG)
- `summary_hf_adapter_vs_base.json` (HF base vs adapter)

### Strict full-run status

Latest strict orchestrator manifest:

- `artifacts/run_manifests/full_strict_run_20260621T215113Z.json`
- Status: `failed`
- Failure: retry exhaustion at `notebook::07_unsloth_peft_trl_legal_domain_adaptation.ipynb`

Stages that did succeed in that strict run:

- `pipeline::core`
- `pipeline::multimodal`
- `pipeline::train_adapter`
- `pipeline::evaluate_adapter`
- Notebooks `01` to `06`

Important caveat:

- `notebooks/07_unsloth_peft_trl_legal_domain_adaptation.executed.ipynb` exists and contains executed output from a later standalone notebook execution path (outside the failed strict manifest attempt).

## 3. Repository Map

```text
legal-graphrag/
├── README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── HANDBOOK.md
│   └── tutorials/
│       ├── 01_setup_and_eda.md
│       ├── 02_naive_rag.md
│       ├── 03_graphrag_local_global.md
│       ├── 04_agentic_graphrag_evaluation.md
│       ├── 05_multimodal_rag_legal.md
│       ├── 06_multimodal_ocr_vision_rag.md
│       └── 07_unsloth_peft_trl_legal_domain_adaptation.md
├── src/
├── scripts/
├── notebooks/
├── artifacts/
└── figures/
```

## 4. Environment and Setup

### Requirements

- Ubuntu local environment
- Python `3.12.10`
- `uv`
- Ollama daemon running locally

### Install

```bash
cd /home/ahmad/AI/legal-graphrag
uv venv --python 3.12.10
source .venv/bin/activate
uv sync
```

Optional finetuning extras (only for optional adapter stage):

```bash
uv sync --extra finetune
```

### Pull models

```bash
ollama pull qwen3-embedding:4b
ollama pull granite4.1:8b
ollama pull glm-ocr:latest
ollama pull qwen3.5:4b
```

## 5. Exact Execution Workflows

### A) Core pipeline

```bash
source .venv/bin/activate
python scripts/run_pipeline.py
```

Pipeline stages implemented in `scripts/run_pipeline.py`:

1. Ingest and chunk legal corpus
2. Build/load FAISS index
3. Build/load knowledge graph + community summaries
4. Build evaluation set
5. Retrieval evaluation
6. Generation + judge evaluation
7. Save `summary.json`

### B) Multimodal pipeline

```bash
source .venv/bin/activate
python scripts/run_multimodal_pipeline.py \
  --judge-model granite4.1:8b \
  --ocr-model glm-ocr:latest \
  --vision-model qwen3.5:4b
```

Multimodal stages in `scripts/run_multimodal_pipeline.py`:

1. Build multimodal assets (tables + diagrams)
2. Build base records + OCR records + vision records
3. Build multimodal indices/retrievers
4. Build multimodal eval queries
5. Evaluate retrieval
6. Evaluate generation + judge + RAG metrics
7. Save `multimodal_summary.json`

### C) Optional adapter training/evaluation

```bash
source .venv/bin/activate
python scripts/train_legal_adapter.py \
  --output-dir artifacts/finetune/adapter_qwen3_legal

python scripts/evaluate_legal_adapter.py \
  --adapter-dir artifacts/finetune/adapter_qwen3_legal
```

### D) Strict orchestrated run

```bash
source .venv/bin/activate
python scripts/run_full_strict.py
```

The strict orchestrator (`scripts/run_full_strict.py`) applies per-stage retry and manifests every stage result in `artifacts/run_manifests/`.

## 6. Real Results Snapshot

### 6.1 Core retrieval (`artifacts/eval_results/summary.json`, n=17)

| System | Precision@K | Recall@K | F1@K | MRR | NDCG@K |
|---|---:|---:|---:|---:|---:|
| dense | 0.2588 | 0.0991 | 0.1373 | 0.3873 | 0.2613 |
| bm25 | 0.1647 | 0.0547 | 0.0769 | 0.2765 | 0.1613 |
| hybrid | 0.2706 | 0.1015 | 0.1412 | 0.3480 | 0.2568 |
| graph_local | 0.2588 | 0.0991 | 0.1373 | 0.3873 | 0.2613 |
| graph_global | 0.2000 | 0.0895 | 0.1191 | 0.4050 | 0.2138 |

### 6.2 Core generation + judge (`summary.json`, n=17)

| System | EM | BLEU | ROUGE-L | METEOR | BERTScore F1 | Judge Correctness | Judge Groundedness | Hallucination Risk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid | 0.0000 | 0.0095 | 0.1086 | 0.1315 | 0.6983 | 0.8588 | 0.8471 | 0.3059 |
| agentic | 0.0000 | 0.0092 | 0.1035 | 0.1304 | 0.6882 | 0.9412 | 0.8941 | 0.2353 |

Additional generation reports are also available for `graph_local` and `graph_global` in:

- `generation_graph_local.json`
- `generation_graph_global.json`

### 6.3 Multimodal retrieval (`multimodal_summary.json`, n=23)

Top retrieval systems by NDCG@K:

| System | NDCG@K | MRR |
|---|---:|---:|
| multimodal_dense | 0.1406 | 0.2167 |
| multimodal_ocr_crag | 0.1368 | 0.2007 |
| multimodal_hybrid | 0.1351 | 0.1862 |
| multimodal_vision_hybrid | 0.1351 | 0.1862 |

### 6.4 Multimodal generation + RAG (`multimodal_summary.json`, n=23)

| System | ROUGE-L | BERTScore F1 | Judge Correctness | Faithfulness | Context Precision | Context Recall | Answer Relevancy |
|---|---:|---:|---:|---:|---:|---:|---:|
| multimodal_hybrid | 0.1221 | 0.7054 | 0.9739 | 0.4961 | 0.1664 | 0.4643 | 0.1376 |
| multimodal_crag | 0.1361 | 0.7126 | 0.9217 | 0.4918 | 0.1664 | 0.4643 | 0.1365 |
| multimodal_ocr_hybrid | 0.1142 | 0.7011 | 0.9739 | 0.5015 | 0.1613 | 0.4292 | 0.1407 |
| multimodal_vision_hybrid | 0.1107 | 0.7006 | 0.9826 | 0.5697 | 0.1276 | 0.4445 | 0.1434 |

### 6.5 Optional adapter stage (`summary_hf_adapter_vs_base.json`, n=17)

| System | ROUGE-L | BERTScore F1 | Judge Correctness | Faithfulness | Answer Relevancy | Mean Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| hf_base_legal | 0.0997 | 0.6904 | 0.6941 | 0.4838 | 0.1152 | 16.3416 |
| hf_adapter_legal | 0.1022 | 0.6827 | 0.6824 | 0.4992 | 0.1165 | 27.2051 |

## 7. Practical Interpretation

1. Hybrid retrieval gives the highest F1@K in the core setup.
2. Dense and graph-local tie on NDCG@K in this run.
3. Graph-global shows highest MRR but lower NDCG than dense/hybrid.
4. Agentic routing improves judge correctness and lowers hallucination risk relative to hybrid generation.
5. In multimodal runs, OCR and vision augmentations improve different parts of the quality profile (faithfulness and judge dimensions vary by system).
6. Adapter integration is technically successful, but this run shows quality near parity with higher latency for adapter inference.

## 8. Documentation Handbook and Tutorials

- Master handbook: `docs/HANDBOOK.md`
- Chapter tutorials:
  - `docs/tutorials/01_setup_and_eda.md`
  - `docs/tutorials/02_naive_rag.md`
  - `docs/tutorials/03_graphrag_local_global.md`
  - `docs/tutorials/04_agentic_graphrag_evaluation.md`
  - `docs/tutorials/05_multimodal_rag_legal.md`
  - `docs/tutorials/06_multimodal_ocr_vision_rag.md`
  - `docs/tutorials/07_unsloth_peft_trl_legal_domain_adaptation.md`

PDF bundle:

- `docs/documentation.pdf`

## 9. Primary External References

Official sources used for definitions and implementation alignment:

- LexGLUE dataset card (SCOTUS/EUR-Lex task descriptions): https://huggingface.co/datasets/coastalcph/lex_glue
- Ollama API docs (`/api` and `/api/embed`): https://docs.ollama.com/api
- LangGraph graph API (`StateGraph`, `START`, `END`): https://docs.langchain.com/oss/python/langgraph/graph-api
- FAISS `IndexFlatIP` reference: https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexFlatIP.html
- TRL `SFTTrainer`: https://huggingface.co/docs/trl/v0.21.0/en/sft_trainer
- PEFT quicktour (`LoraConfig`, `get_peft_model`): https://huggingface.co/docs/peft/v0.6.1/en/quicktour
- Unsloth docs: https://unsloth.ai/docs
- RAG metric taxonomy reference (faithfulness/context precision/recall/relevancy): https://docs.ragas.io/en/v0.1.21/concepts/metrics/

<p align="center">Made with ❤️ by Ahmad Mujtaba</p>

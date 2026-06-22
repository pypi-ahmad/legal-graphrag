# Legal GraphRAG Handbook

This handbook is the end-to-end learning companion for the Legal GraphRAG project in this repository. It is grounded in:

- Actual code in `src/` and `scripts/`
- Executed notebook artifacts in `notebooks/*.executed.ipynb`
- Real evaluation outputs in `artifacts/eval_results/*.json`
- Real run manifests in `artifacts/run_manifests/*.json`

## Table of Contents

- [1. Project Foundations](#1-project-foundations)
- [2. Data and Legal Domain Setup](#2-data-and-legal-domain-setup)
- [3. System Architecture and Workflow](#3-system-architecture-and-workflow)
- [4. Technique Deep Dive](#4-technique-deep-dive)
- [5. Evaluation Framework](#5-evaluation-framework)
- [6. Real Run Analysis](#6-real-run-analysis)
- [7. Practical Deployment Guidance](#7-practical-deployment-guidance)
- [8. Tutorial Chapters](#8-tutorial-chapters)
- [9. External Sources](#9-external-sources)

## 1. Project Foundations

### What is this project?

A legal research RAG system that evolves from a naive dense baseline into a production-style pipeline with:

1. Hybrid retrieval
2. Graph-aware local/global retrieval
3. Agentic routing with fallback
4. Multimodal retrieval with OCR and vision augmentation
5. CRAG-style corrective routing
6. Optional PEFT-based legal adaptation (Unsloth + TRL)

### Why this project exists

Legal QA is retrieval-sensitive. Many failures in legal assistants come from:

- Missing the right authority chunk
- Mixing legal systems (US vs EU)
- Weak multi-hop retrieval across related documents
- Hallucination when context is thin

This project addresses those failure modes progressively, so each stage is teachable and measurable.

## 2. Data and Legal Domain Setup

### Definition

The project uses the LexGLUE benchmark (`coastalcph/lex_glue`) with two subsets:

- `scotus` (US Supreme Court opinions, single-label classification source)
- `eurlex` (EU legislation, multi-label EuroVoc concept source)

### Why this matters

SCOTUS and EUR-Lex have different legal structures and annotation regimes, which creates realistic retrieval diversity:

- SCOTUS: case-law style reasoning, issue-area categorization
- EUR-Lex: statute/regulation style texts, dense concept tagging

### How this appears in code

- Dataset config: `src/config.py` -> `DatasetConfig`
- Data load and subset handling: `src/ingest.py` -> `load_lexglue_subset`, `load_corpus`
- Label normalization maps:
  - `SCOTUS_LABEL_NAMES`
  - `EURLEX_LABEL_NAMES`

### Real corpus counts in artifacts

From `artifacts/documents.json` and `artifacts/chunks.pkl`:

- Documents: 300
  - SCOTUS: 220
  - EUR-Lex: 80
- Chunks: 2926
  - SCOTUS chunks: 2437
  - EUR-Lex chunks: 489

## 3. System Architecture and Workflow

## 3.1 High-level architecture

```mermaid
flowchart TD
  A[Load lex_glue scotus+eurlex] --> B[Chunk legal docs]
  B --> C[Embed chunks qwen3-embedding:4b]
  C --> D[FAISS IndexFlatIP]
  B --> E[Entity extraction granite4.1:8b]
  E --> F[Knowledge graph + communities]
  D --> G[Dense/BM25/Hybrid retrieval]
  F --> H[Graph local/global retrieval]
  G --> I[Agentic routing LangGraph]
  H --> I
  I --> J[Generation granite4.1:8b]
  J --> K[Evaluation metrics + LLM judge]
```

## 3.2 Strict orchestration workflow

`scripts/run_full_strict.py` executes stages in this order:

1. `pipeline::core`
2. `pipeline::multimodal`
3. `pipeline::train_adapter`
4. `pipeline::evaluate_adapter`
5. Notebook execution `01` to `07`

Each stage has retry policy and emits manifest records.

## 3.3 Code-level component map

| Component | Definition | Why used | Code reference |
|---|---|---|---|
| Ingestion | Load/clean/chunk legal docs | Build reusable retrieval units | `src/ingest.py` |
| Dense retrieval | Semantic nearest-neighbor retrieval | Baseline recall for paraphrased queries | `src/retriever.py::DenseRetriever` |
| Sparse retrieval | Token overlap ranking (BM25) | Strong lexical matching for legal terms | `src/retriever.py::BM25Retriever` |
| Hybrid retrieval | Weighted dense+sparse fusion | Better balance than either alone | `src/retriever.py::HybridRetriever` |
| Graph local search | Seed + neighborhood expansion | Multi-hop legal relation retrieval | `src/retriever.py::LocalGraphRetriever` |
| Graph global search | Community summary retrieval | Corpus-level synthesis questions | `src/retriever.py::GlobalGraphRetriever` |
| Agentic flow | State-machine retrieval control | Adaptive retrieval pathing per query | `src/agent.py` |
| Multimodal records | Text/table/diagram/OCR/vision records | Recover evidence from non-plain-text artifacts | `src/multimodal_builder.py`, `src/multimodal_ocr.py`, `src/multimodal_vision.py` |
| CRAG controller | Grade retrieval quality + corrective branch | Reduce weak-context generation failures | `src/multimodal_crag.py::MultimodalCRAG` |
| Evaluation | Retrieval + generation + judge + RAG metrics | Quantitative comparison across systems | `src/evaluator.py`, `src/multimodal_evaluator.py` |

## 4. Technique Deep Dive

## 4.1 Naive RAG

### What it is

Dense retrieval over chunk embeddings followed by grounded generation.

### Why it is used

It is the minimum viable baseline and reveals whether quality problems come from retrieval or generation.

### Code references

- Embedding/index: `src/embeddings.py`
- Retrieval: `DenseRetriever` in `src/retriever.py`
- Generation: `generate_answer` in `src/generator.py`

### Limitations solved by later stages

- Weak lexical exactness on statute/citation-heavy queries
- No explicit relational expansion
- Static retrieval path for all query types

## 4.2 Hybrid RAG

### What it is

Fusion of dense and BM25 scores via `hybrid_alpha` weighting.

### Why developed

Legal text benefits from both semantic similarity and exact-term matching.

### Code references

- Fusion implementation: `src/retriever.py::HybridRetriever.retrieve`
- Weight configuration: `src/config.py::RetrievalConfig.hybrid_alpha`

### Tradeoff

Better retrieval robustness, at cost of additional retrieval computation.

## 4.3 GraphRAG (local and global)

### What it is

Graph-augmented retrieval built from extracted legal entities and community summaries.

### Why developed

Legal reasoning often spans connected entities (cases, statutes, doctrines, jurisdictions).

### Code references

- Entity extraction + graph build: `src/graph_builder.py`
- Local expansion: `LocalGraphRetriever`
- Global summary retrieval: `GlobalGraphRetriever`

### Local vs global behavior

- Local: better for focused legal questions with nearby entity neighborhoods
- Global: better for synthesis and corpus-level trend/comparison questions

## 4.4 Agentic RAG

### What it is

A LangGraph state machine that routes query scope, grades chunks, and triggers fallback expansion.

### Why developed

One retrieval strategy is rarely optimal across all legal question types.

### Code references

- Graph assembly: `src/agent.py::build_agent`
- Scope routing: `_node_route_scope`
- Fallback condition: `_route_after_grade`

### Workflow

```mermaid
flowchart TD
  A[route_scope] -->|global| B[global_retrieve]
  A -->|local| C[dense_retrieve]
  C --> D[grade_chunks]
  D -->|enough useful| E[generate]
  D -->|insufficient| F[graph_expand]
  F --> E
  B --> E
```

## 4.5 CRAG (Corrective RAG)

### What it is

A controller that scores initial retrieval quality and branches into corrective retrieval when quality is low.

### Why developed

To reduce generation from low-value contexts and force evidence recovery before answering.

### Code references

- Controller: `src/multimodal_crag.py::MultimodalCRAG`
- Grading prompt and score thresholds:
  - `CRAG_GRADER_PROMPT`
  - `quality_threshold`

### Design tradeoff

Higher reliability under noisy retrieval, with extra judge calls and latency overhead.

## 4.6 Multimodal RAG (with OCR and vision)

### What it is

Unified retrieval over text chunks and derived legal assets (tables/diagrams), plus OCR and vision-added records.

### Why developed

Legal information frequently appears in structured/visual artifacts (distribution tables, relationship diagrams, summary charts).

### Code references

- Asset creation: `src/multimodal_builder.py`
- OCR path: `src/multimodal_ocr.py` (`ollama run glm-ocr` primary)
- Vision path: `src/multimodal_vision.py` (`qwen3.5:4b`)
- Multimodal retrievers: `src/multimodal_retriever.py`

### Multimodal record inventory from artifacts

- Base records: 2933 (`text` 2926 + `diagram` 4 + `table` 3)
- OCR records: 7
- Vision records: 7

## 4.7 Optional Unsloth + PEFT + TRL stage

### What it is

Parameter-efficient legal-domain adaptation using LoRA over an HF base model.

### Why it is optional

The default project goal is retrieval-first legal GraphRAG with local Ollama inference. Fine-tuning adds complexity and hardware/runtime coupling.

### Code references

- Data build: `src/finetune_data.py`
- Training orchestration: `src/finetune_trainer.py`
- Base vs adapter eval: `scripts/evaluate_legal_adapter.py`

### Real training manifest highlights

From `artifacts/finetune/adapter_qwen3_legal/training_manifest.json`:

- Backend: `unsloth`
- Train examples: 570
- Eval examples: 30
- Train loss: 3.2101
- Runtime: 30.4254 s

## 5. Evaluation Framework

## 5.1 Retrieval metrics

Implemented in `src/evaluator.py`:

- Precision@K
- Recall@K
- F1@K
- MRR
- NDCG@K

## 5.2 Generation metrics

Implemented in `src/evaluator.py`:

- Exact Match (EM)
- BLEU
- ROUGE-1 / ROUGE-2 / ROUGE-L
- METEOR
- BERTScore (P/R/F1)

## 5.3 LLM-as-a-Judge

Judge dimensions in `src/evaluator.py::JUDGE_PROMPT`:

- correctness
- relevance
- completeness
- groundedness
- hallucination_risk

Judge is normalized to `[0,1]` by dividing 1-5 score by 5.

## 5.4 RAG-specific metrics

Implemented in `src/multimodal_evaluator.py`:

- faithfulness
- context_precision
- context_recall
- answer_relevancy

These are lexical-overlap approximations in this codebase, not external RAGAS calls.

## 6. Real Run Analysis

## 6.1 Core systems (`summary.json`, n=17)

- Best F1@K: `hybrid` (0.1412)
- Best NDCG@K: `dense` and `graph_local` tie (0.2613)
- Best MRR: `graph_global` (0.405)
- Judge correctness improvement: `agentic` (0.9412) > `hybrid` (0.8588)

Interpretation:

- Retrieval gains do not always translate directly to lexical generation metrics.
- Agentic routing improved judge correctness and lowered hallucination risk in this run.

## 6.2 Multimodal systems (`multimodal_summary.json`, n=23)

- Best retrieval NDCG@K: `multimodal_dense` (0.1406)
- Best generation ROUGE-L: `multimodal_crag` (0.1361)
- Best judge correctness: `multimodal_vision_hybrid` (0.9826)
- Best faithfulness: `multimodal_vision_hybrid` (0.5697)

Interpretation:

- OCR and vision add complementary evidence pathways.
- CRAG improved lexical generation in this summary snapshot but not all RAG metrics simultaneously.

## 6.3 Adapter vs base (`summary_hf_adapter_vs_base.json`, n=17)

- ROUGE-L: adapter 0.1022 vs base 0.0997
- Judge correctness: adapter 0.6824 vs base 0.6941
- Mean latency: adapter 27.2051s vs base 16.3416s

Interpretation:

- Adapter integration is functionally validated.
- Quality delta is modest in this run; latency cost is material.

## 6.4 Manifest caveat

Latest strict full run failed at notebook `07` retry exhaustion, while core/multimodal/adapter script stages and notebooks `01-06` succeeded in that same manifest. This should be treated as an execution-orchestration caveat, not as absence of generated artifacts.

## 7. Practical Deployment Guidance

### When to use each variant

| Need | Recommended variant |
|---|---|
| Fast legal baseline | Hybrid RAG |
| Multi-hop legal relation reasoning | Graph local |
| Corpus-level synthesis | Graph global + agentic scope routing |
| Mixed text/table/diagram evidence | Multimodal hybrid |
| Retrieval quality is unstable | Multimodal CRAG |
| Domain-style adaptation | Optional Unsloth/PEFT/TRL stage |

### Key production lessons from this repository

1. Keep retrieval variants explicit and comparable with a shared eval set.
2. Track run manifests and metric JSONs separately; do not infer success from one source only.
3. Keep multimodal/OCR/vision paths additive so core legal search remains stable.
4. Treat adapter training as optional until retrieval quality is sufficiently strong and stable.

## 8. Tutorial Chapters

- `docs/tutorials/01_setup_and_eda.md`
- `docs/tutorials/02_naive_rag.md`
- `docs/tutorials/03_graphrag_local_global.md`
- `docs/tutorials/04_agentic_graphrag_evaluation.md`
- `docs/tutorials/05_multimodal_rag_legal.md`
- `docs/tutorials/06_multimodal_ocr_vision_rag.md`
- `docs/tutorials/07_unsloth_peft_trl_legal_domain_adaptation.md`

## 9. External Sources

- LexGLUE dataset card: https://huggingface.co/datasets/coastalcph/lex_glue
- Ollama API docs: https://docs.ollama.com/api
- LangGraph Graph API docs: https://docs.langchain.com/oss/python/langgraph/graph-api
- FAISS `IndexFlatIP` reference: https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexFlatIP.html
- TRL SFTTrainer docs: https://huggingface.co/docs/trl/v0.21.0/en/sft_trainer
- PEFT quicktour: https://huggingface.co/docs/peft/v0.6.1/en/quicktour
- Unsloth docs: https://unsloth.ai/docs
- RAG metric taxonomy reference: https://docs.ragas.io/en/v0.1.21/concepts/metrics/

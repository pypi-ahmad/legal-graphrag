# Zero to Hero Study Handbook: legal-graphrag

This handbook is built from static analysis of this repository's actual code and artifacts.

## Module 1: Foundations & Architecture

### What this project does

`legal-graphrag` is a script-first legal RAG system over real legal corpora from `coastalcph/lex_glue`:

- SCOTUS (`scotus`)
- EUR-Lex (`eurlex`)

It builds:

1. A text retrieval stack (dense, BM25, hybrid).
2. A legal knowledge graph (documents + entities + communities).
3. An agentic retrieval/generation path (LangGraph-based routing).
4. A multimodal extension (tables/diagrams + OCR + vision + CRAG).
5. An optional HF adapter fine-tuning/evaluation path (Unsloth/PEFT/TRL).

Primary use cases:

- Legal retrieval benchmarking across retrieval strategies.
- Grounded legal answer generation with local models.
- Comparing retrieval and generation quality through a repeatable evaluation suite.
- Studying GraphRAG and multimodal RAG patterns in one codebase.

### Core paradigms and patterns used here

1. Batch data pipeline
Definition: staged data transformation where each stage reads artifacts from previous stages and writes new artifacts.
Used in `scripts/run_pipeline.py` (`phase1_ingest` to `phase7_summary`) and `scripts/run_multimodal_pipeline.py` (9 phases).

2. Dataclass-driven domain modeling
Definition: typed Python dataclasses that define stable schema for important runtime objects.
Used in `src/ingest.py` (`Document`, `Chunk`), `src/retriever.py` (`RetrievedChunk`), `src/generator.py` (`GeneratedAnswer`), `src/multimodal_schema.py` (`MultimodalRecord`, `MultimodalRetrieved`), evaluation dataclasses in `src/evaluator.py` and `src/multimodal_evaluator.py`.

3. Retrieval-augmented generation (RAG)
Definition: retrieve context first, then generate answers constrained by retrieved evidence.
Used in `src/generator.py` with `build_context_block(...)` and `generate_answer(...)`.

4. Hybrid retrieval fusion
Definition: combine dense semantic scores and sparse lexical scores into one ranking.
Used in `src/retriever.py` (`HybridRetriever.retrieve`) and `src/multimodal_retriever.py` (`MultimodalHybridRetriever.retrieve`) using weighted normalized fusion.

5. GraphRAG
Definition: use graph structure for retrieval expansion/summarization.
Used in:
- `LocalGraphRetriever` (seed + neighbor expansion via entities).
- `GlobalGraphRetriever` (retrieve from community summaries).
- Graph build/summarization in `src/graph_builder.py`.

6. Agentic state machine
Definition: explicit state graph with conditional routing and fallback.
Used in `src/agent.py` with `StateGraph(AgentState)` and nodes:
`route_scope -> dense_retrieve/global_retrieve -> grade_chunks -> graph_expand -> generate`.

7. Corrective retrieval (CRAG) for multimodal
Definition: grade initial retrieval quality, then trigger corrective branch if quality is low.
Used in `src/multimodal_crag.py` (`MultimodalCRAG.retrieve_with_trace`).

8. Cache-first artifact reuse
Definition: load precomputed artifacts if present, otherwise build once and persist.
Used across index/graph/multimodal flows (`load_index_and_chunks`, `load_graph`, `load_multimodal_index`, OCR/vision manifest reuse).

### Architecture overview

High-level component groups:

- Configuration: `src/config.py`, `src/runtime.py`
- Data ingestion/chunking: `src/ingest.py`
- Embeddings/indexing: `src/embeddings.py`
- Graph extraction/build: `src/graph_builder.py`
- Retrieval: `src/retriever.py`
- Generation: `src/generator.py`
- Agent orchestration: `src/agent.py`
- Evaluation: `src/evaluator.py`
- Multimodal stack: `src/multimodal_*.py`
- Orchestration scripts: `scripts/*.py`

### Main flow diagram (text ASCII)

```text
                   +----------------------+
                   | src/config.py        |
                   | DEFAULT_CONFIG       |
                   +----------+-----------+
                              |
                              v
+--------------------+   +----------------------+   +----------------------+
| src/ingest.py      |-->| src/embeddings.py    |-->| src/retriever.py     |
| load_corpus        |   | embed_texts + FAISS  |   | dense/bm25/hybrid    |
| chunk_documents    |   | load/save index      |   | local/global graph   |
+---------+----------+   +----------+-----------+   +----------+-----------+
          |                         |                          |
          |                         v                          |
          |              +----------------------+             |
          +------------->| src/graph_builder.py |<------------+
                         | entities -> graph     |
                         | communities summaries |
                         +----------+-----------+
                                    |
                                    v
                         +----------------------+
                         | src/agent.py         |
                         | LangGraph routing    |
                         +----------+-----------+
                                    |
                                    v
                         +----------------------+
                         | src/generator.py     |
                         | generate_answer      |
                         +----------+-----------+
                                    |
                                    v
                         +----------------------+
                         | src/evaluator.py     |
                         | metrics + judge      |
                         +----------+-----------+
                                    |
                                    v
                         +----------------------+
                         | artifacts/eval_results|
                         | summary/report JSONs |
                         +----------------------+

Optional branch:
scripts/run_multimodal_pipeline.py
  -> multimodal assets/records/index
  -> OCR + vision records
  -> multimodal retrievers + CRAG
  -> multimodal reports/summary JSON

Optional branch:
scripts/train_legal_adapter.py + scripts/evaluate_legal_adapter.py
  -> adapter artifacts + HF base vs adapter summary
```

## Module 2: Repository Map

Focus first on these files and directories.

| File/Directory Path | Primary Responsibility | Key Classes/Functions | Important Configs/Variables |
|---|---|---|---|
| `pyproject.toml` | Python project metadata and dependencies | N/A | `[project].requires-python`, `dependencies`, optional extras `finetune`, `dev` |
| `src/config.py` | Central immutable configuration and paths | `PipelineConfig`, `DatasetConfig`, `ModelConfig`, `RetrievalConfig`, `seed_everything` | `DEFAULT_CONFIG`, `FAISS_DIR`, `GRAPH_DIR`, `EVAL_DIR`, `HF_HOME`, `HF_DATASETS_CACHE` |
| `src/runtime.py` | Runtime flags shared across scripts | `strict_runtime_enabled`, `full_run_id` | `LEGAL_GRAPHRAG_STRICT_RUNTIME`, `LEGAL_GRAPHRAG_FULL_RUN_ID` |
| `src/ingest.py` | Dataset load, text cleaning, chunking | `Document`, `Chunk`, `load_corpus`, `load_lexglue_subset`, `chunk_documents` | `SCOTUS_LABEL_NAMES`, `EURLEX_LABEL_NAMES` |
| `src/ollama_client.py` | Resilient Ollama chat/embed wrappers | `chat_with_retry`, `embed_with_retry` | `OLLAMA_TIMEOUT_SECONDS`, `OLLAMA_MAX_RETRIES`, `OLLAMA_HOST`, `OLLAMA_EMBED_*` |
| `src/embeddings.py` | Embedding generation, FAISS build/load/save | `embed_texts`, `embed_query`, `build_faiss_index`, `load_index_and_chunks` | `DEFAULT_MODEL`, `DEFAULT_DIM` |
| `src/graph_builder.py` | Entity extraction, graph build, community summaries | `extract_entities_for_corpus`, `build_knowledge_graph`, `detect_communities`, `summarise_communities` | `ENTITY_EXTRACTION_PROMPT`, `COMMUNITY_SUMMARY_PROMPT` |
| `src/retriever.py` | Core retriever implementations | `DenseRetriever`, `BM25Retriever`, `HybridRetriever`, `LocalGraphRetriever`, `GlobalGraphRetriever`, `RetrievedChunk` | `BM25_STOP_WORDS`, `RetrievalConfig.hybrid_alpha` |
| `src/generator.py` | RAG answer generation from retrieved chunks | `GeneratedAnswer`, `build_context_block`, `generate_answer` | `RAG_SYSTEM_PROMPT`, `RAG_USER_PROMPT` |
| `src/agent.py` | LangGraph-based agentic routing | `AgentState`, `build_agent`, `run_agent`, `run_agent_with_trace` | `_is_global_question`, `AgentConfig.min_useful_chunks` |
| `src/evaluator.py` | Retrieval/generation/judge metrics and report persistence | `evaluate_retrieval`, `evaluate_generation`, `save_report`, `SystemReport` | `JUDGE_PROMPT`, `EvalConfig.bertscore_model` |
| `scripts/build_eval_set.py` | Build base label-driven evaluation queries | `build_evaluation_set` | `SCOTUS_LABEL_QUERIES`, `EURLEX_LABEL_QUERIES` |
| `scripts/run_pipeline.py` | Main core pipeline entrypoint | `phase1_ingest` ... `phase7_summary`, `main` | `--generation-systems` |
| `src/multimodal_schema.py` | Canonical multimodal record/retrieval schema | `MultimodalRecord`, `MultimodalRetrieved` | fields `record_id`, `modality`, `content_text`, `metadata` |
| `src/multimodal_builder.py` | Build multimodal charts/tables/diagram and records | `build_multimodal_assets`, `build_multimodal_records` | `asset_id` formats (`chart::`, `table::`, `diagram::`) |
| `src/multimodal_index.py` | Multimodal embedding index build/load | `MultimodalIndexBundle`, `build_multimodal_index`, `load_multimodal_index` | files `multimodal_index.faiss`, `multimodal_embeddings.npy` |
| `src/multimodal_retriever.py` | Multimodal dense/sparse/hybrid retrieval | `MultimodalDenseRetriever`, `MultimodalSparseRetriever`, `MultimodalHybridRetriever` | `infer_legal_modality_bias`, `alpha` |
| `src/multimodal_crag.py` | Corrective multimodal retrieval controller | `MultimodalCRAG`, `RetrievalGrade`, `MultimodalCRAGTrace`, `build_default_multimodal_crag` | `quality_threshold`, `min_useful_hits`, `CRAG_GRADER_PROMPT` |
| `src/multimodal_ocr.py` | OCR enrichment path over multimodal assets | `build_ocr_records`, `run_glm_ocr_cli` | OCR model default `glm-ocr:latest`, `OCR_PROMPT` |
| `src/multimodal_vision.py` | Vision enrichment path over multimodal assets | `build_vision_records`, `run_vision_caption` | vision model default `qwen3.5:4b`, `VISION_PROMPT` |
| `src/multimodal_evaluator.py` | Multimodal retrieval/generation/RAG metrics | `evaluate_multimodal_system`, `MultimodalSystemReport` | `faithfulness_score`, `context_precision_score` |
| `scripts/run_multimodal_pipeline.py` | Main multimodal pipeline entrypoint | `main`, `_phase_build_multimodal_bundles`, `_evaluate_generation_systems` | flags `--generation-systems`, `--ocr-model`, `--vision-model`, `--skip-judge` |
| `scripts/run_full_strict.py` | Strict full-run orchestration with retries + manifest | `Stage`, `_build_stages`, `_run_stage_with_retry`, `main` | `--max-retries-per-stage`, `--skip-finetune`, `--skip-notebooks` |
| `src/finetune_data.py` | Build real-data SFT examples from chunks | `LegalSFTExample`, `build_legal_sft_examples`, `split_examples` | `LEGAL_CONTINUATION_PROMPT` |
| `src/finetune_trainer.py` | Optional adapter training stack | `train_legal_adapter`, `build_lora_config`, `build_sft_config` | `FineTuneConfig` fields (`lora_r`, `target_modules`, etc.) |
| `src/finetune_inference.py` | HF base/adapter loading and generation | `load_hf_base_generator`, `load_hf_adapter_generator`, `generate_hf_answer` | `HFGeneratorBundle` |
| `scripts/train_legal_adapter.py` | Optional fine-tuning entrypoint | `main` | flags `--output-dir`, `--base-model`, `--prepare-only` |
| `scripts/evaluate_legal_adapter.py` | Optional adapter-vs-base evaluation entrypoint | `main` | flags `--adapter-dir`, `--base-model`, `--skip-judge` |
| `artifacts/` | Runtime outputs and persisted state | N/A | `eval_results/*.json`, `graph/`, `faiss_index/`, `multimodal/`, `run_manifests/` |

## Module 3: Core Execution Flows

This project is batch-script oriented (not an HTTP API service). The main flows are orchestration flows.

### Flow A: Core pipeline (`scripts/run_pipeline.py`)

Entrypoint:

```python
if __name__ == "__main__":
    main()
```

#### Step-by-step

1. `phase1_ingest(cfg)`
- Calls `load_corpus(cfg.dataset)` and `chunk_documents(docs, cfg.chunking)`.
- Persists:
  - `artifacts/documents.json`
  - `artifacts/chunks.pkl`

2. `phase2_embed(chunks, cfg)`
- If `artifacts/faiss_index/legal_index.faiss` exists, loads it via `load_index_and_chunks(...)`.
- Else:
  - `embed_texts([chunk.text ...], model=cfg.models.embedding_model, ...)`
  - `build_faiss_index(matrix)`
  - `save_index_and_chunks(...)`

3. `phase3_graph(docs, cfg)`
- If `artifacts/graph/graph.pkl` exists, loads with `load_graph(...)`.
- Else:
  - `extract_entities_for_corpus(docs, cfg.models, GRAPH_DIR / "entities.json")`
  - `build_knowledge_graph(docs, entity_cache)`
  - `detect_communities(graph)`
  - `summarise_communities(graph, communities, cfg.models)`
  - `save_graph(...)`

4. `phase4_eval_set(docs, cfg)`
- Builds label-driven queries with `build_evaluation_set(...)`.
- Writes `artifacts/eval_results/eval_queries.json`.

5. `phase5_retrieval(...)`
- Instantiates retrievers:
  - `DenseRetriever`
  - `BM25Retriever`
  - `HybridRetriever`
  - `LocalGraphRetriever`
  - `GlobalGraphRetriever`
- Computes metrics per query:
  - `precision_at_k`, `recall_at_k`, `f1_at_k`, `mrr`, `ndcg_at_k`
- Saves retrieval reports `artifacts/eval_results/retrieval_<system>.json`.

6. `phase6_generation(...)`
- For each selected generation system:
  - Generates answers via retriever path (`generate_answer`) or agentic path (`run_agent`).
  - Evaluates generation with `evaluate_generation(...)` (rule-based + judge).
- Saves `generation_<system>.json`.

7. `phase7_summary(...)`
- Merges retrieval and generation summaries.
- Writes `artifacts/eval_results/summary.json`.

#### Key input/output shapes in Flow A

`Document.to_dict()` shape:

```json
{
  "doc_id": "scotus_00001",
  "source": "scotus",
  "text": "...",
  "labels": [2],
  "label_names": ["First Amendment"]
}
```

`Chunk.to_dict()` shape:

```json
{
  "chunk_id": "scotus_00001::chunk_00",
  "doc_id": "scotus_00001",
  "source": "scotus",
  "text": "...",
  "char_start": 0,
  "char_end": 800,
  "chunk_index": 0
}
```

`eval_queries.json` row shape (from `scripts/build_eval_set.py`):

```json
{
  "question": "...",
  "source": "scotus",
  "label": 2,
  "label_name": "First Amendment",
  "relevant_doc_ids": ["scotus_00197", "..."],
  "reference": "..."
}
```

`RetrievedChunk.to_dict()` shape:

```json
{
  "chunk_id": "...",
  "doc_id": "...",
  "source": "...",
  "text": "...",
  "score": 0.42,
  "retriever": "hybrid",
  "rank": 1,
  "graph_expanded": false,
  "entities": [],
  "doc_label_names": []
}
```

`summary.json` top-level shape:

```json
{
  "retrieval": { "dense": { "p_at_k": 0.2588, "...": "..." } },
  "generation": { "hybrid": { "rougeL": 0.1086, "...": "..." } }
}
```

### Flow B: Agentic query path (`src/agent.py`)

Agent compile path:

```python
graph = StateGraph(AgentState)
graph.add_node("route_scope", _node_route_scope)
graph.add_node("dense_retrieve", ...)
graph.add_node("grade_chunks", _node_grade_chunks)
graph.add_node("graph_expand", ...)
graph.add_node("global_retrieve", ...)
graph.add_node("generate", _node_generate)
```

Runtime behavior:

1. `_node_route_scope` decides `scope`:
- `global` when `_is_global_question(question)` finds markers like `"overall"`, `"across"`, `"trend"`, `"compare"`.
- otherwise `local`.

2. Global branch:
- `_node_global_retrieve` -> `GlobalGraphRetriever.retrieve(...)` -> `_node_generate`.

3. Local branch:
- `_node_dense_retrieve` -> `_node_grade_chunks`.
- If enough useful chunks (`AgentConfig.min_useful_chunks`), go direct to `_node_generate`.
- Else `_node_graph_expand` (LocalGraphRetriever) then `_node_generate`.

4. Output object:
- `run_agent(...)` returns `GeneratedAnswer`.
- `run_agent_with_trace(...)` returns `(GeneratedAnswer, trace_lines)`.

`AgentState` key fields:

- Inputs: `question`, `model_cfg`, `retrieval_cfg`, `agent_cfg`
- Routing state: `scope`, `candidate_chunks`, `graded_chunks`, `graph_chunks`, `global_chunks`, `final_chunks`
- Outputs: `answer`, `trace`

### Flow C: Multimodal pipeline (`scripts/run_multimodal_pipeline.py`)

Entrypoint CLI flags include:

- `--generation-systems`
- `--n-queries`
- `--k`
- `--max-text-records`
- `--max-asset-images`
- `--judge-model`
- `--ocr-model`
- `--vision-model`
- `--skip-judge`

9-phase sequence:

1. Load corpus/chunks.
2. Load or build text FAISS index.
3. Load or build legal graph.
4. Build multimodal assets and record families:
   - base records
   - OCR-augmented records
   - vision-augmented records
5. Build retrievers for each family (`dense`, `sparse`, `hybrid`, `crag`).
6. Build multimodal eval query set.
7. Evaluate retrieval.
8. Evaluate generation + judge + RAG metrics.
9. Save multimodal summary and CRAG traces.

#### Key multimodal shapes

`MultimodalRecord.to_dict()`:

```json
{
  "record_id": "text::scotus_00001::chunk_00",
  "modality": "text",
  "source_doc_id": "scotus_00001",
  "source_subset": "scotus",
  "content_text": "...",
  "asset_path": null,
  "metadata": { "chunk_index": 0 }
}
```

`MultimodalRetrieved.to_dict()`:

```json
{
  "chunk_id": "table::label_distribution",
  "doc_id": "corpus::all",
  "source": "mixed",
  "text": "...",
  "score": 0.61,
  "retriever": "multimodal_hybrid",
  "rank": 1,
  "modality": "table",
  "asset_path": ".../label_distribution.csv"
}
```

`multimodal_eval_queries.json` rows add:

- `preferred_modalities` (example: `["table", "text"]`)
- `query_type` (example: `"multimodal_table"` or `"base_legal_qa"`)

CRAG trace shape (`MultimodalCRAGTrace.to_dict()`):

```json
{
  "question": "...",
  "initial_hit_count": 24,
  "useful_hit_count": 1,
  "quality_score": 0.57,
  "decision": "corrective_retrieval",
  "steps": ["..."],
  "grades": [
    {
      "chunk_id": "...",
      "relevance": 4,
      "legal_specificity": 3,
      "groundedness": 4,
      "score": 0.7333,
      "reason": "..."
    }
  ]
}
```

### Flow D: Optional adapter train/eval

Training (`scripts/train_legal_adapter.py`):

1. Load corpus/chunks.
2. Build continuation-style SFT examples via `build_legal_sft_examples(...)`.
3. Split into train/eval via `split_examples(...)`.
4. Convert to HF datasets via `to_hf_dataset(...)`.
5. Save `dataset_manifest.json`.
6. Train adapter via `train_legal_adapter(...)` unless `--prepare-only`.

Evaluation (`scripts/evaluate_legal_adapter.py`):

1. Build/load retrieval index and hybrid retriever.
2. Load base HF model + adapter model.
3. Generate answers for same retrieval contexts.
4. Compute generation + RAG metrics.
5. Save:
   - `generation_hf_base_legal.json`
   - `generation_hf_adapter_legal.json`
   - `summary_hf_adapter_vs_base.json`

## Module 4: Setup & Run Guide

### 1) Prerequisites (clean machine)

- Linux environment (README references Ubuntu).
- Python `3.12.10` (exact pin in `pyproject.toml`).
- `uv`.
- Ollama installed and daemon running.

### 2) Install dependencies

```bash
uv venv --python 3.12.10
source .venv/bin/activate
uv sync
```

Optional extras:

```bash
uv sync --extra finetune
uv sync --extra docs
```

### 3) Pull required Ollama models

From project defaults in `src/config.py`:

- `qwen3-embedding:4b`
- `granite4.1:8b` (generator + judge)
- `glm-ocr:latest`
- `qwen3.5:4b`

Typical commands:

```bash
ollama pull qwen3-embedding:4b
ollama pull granite4.1:8b
ollama pull glm-ocr:latest
ollama pull qwen3.5:4b
```

### 4) Environment variables

#### Auto-set by code (`src/config.py`)

- `HF_HOME` -> `data/hf_cache`
- `HF_DATASETS_CACHE` -> `data/hf_cache/datasets`

#### Runtime flags (`src/runtime.py`)

- `LEGAL_GRAPHRAG_STRICT_RUNTIME`
- `LEGAL_GRAPHRAG_FULL_RUN_ID`

These are auto-populated by `scripts/run_full_strict.py` when used.

#### Ollama behavior controls (`src/ollama_client.py`)

- `OLLAMA_HOST`
- `OLLAMA_TIMEOUT_SECONDS`
- `OLLAMA_MAX_RETRIES`
- `OLLAMA_EMBED_TIMEOUT_SECONDS`
- `OLLAMA_EMBED_MAX_RETRIES`
- `OLLAMA_EMBED_CLI_TIMEOUT_SECONDS`
- `OLLAMA_RETRY_BASE_SECONDS`
- `OLLAMA_EMBED_PREFER_CLI`

No `.env` file is required by current code.

### 5) Typical command sequences

Build evaluation set only:

```bash
python scripts/build_eval_set.py --n-queries 25
```

Run core pipeline:

```bash
python scripts/run_pipeline.py
```

Run multimodal pipeline:

```bash
python scripts/run_multimodal_pipeline.py \
  --judge-model granite4.1:8b \
  --ocr-model glm-ocr:latest \
  --vision-model qwen3.5:4b
```

Run strict full orchestration:

```bash
python scripts/run_full_strict.py \
  --max-retries-per-stage 3
```

Optional adapter training:

```bash
python scripts/train_legal_adapter.py \
  --output-dir artifacts/finetune/adapter_qwen3_legal
```

Optional adapter evaluation:

```bash
python scripts/evaluate_legal_adapter.py \
  --adapter-dir artifacts/finetune/adapter_qwen3_legal
```

### 6) Migration/seeding notes

- There is no relational database and no migration framework in this repository.
- "Seeding" behavior is data/artifact creation on first run:
  - Hugging Face dataset download in `load_lexglue_subset(...)`.
  - FAISS index creation.
  - Graph/entity/community artifact creation.
  - Multimodal asset/index creation.

## Module 5: Study Plan & Practice Exercises

### Ordered study plan for a new learner

1. Read `src/config.py` and `src/runtime.py` first.
Goal: understand global defaults, paths, models, and runtime flags.

2. Read `src/ingest.py`.
Goal: understand `Document` and `Chunk` lifecycle and dataset label handling.

3. Read `src/embeddings.py` and `src/ollama_client.py`.
Goal: understand embedding retries, fallbacks, and FAISS persistence.

4. Read `src/graph_builder.py`.
Goal: understand entity extraction prompt contract, graph schema, community summaries.

5. Read `src/retriever.py`.
Goal: understand dense/BM25/hybrid/local/global retrieval differences.

6. Read `src/generator.py`, then `src/agent.py`.
Goal: understand how context is serialized and how agent routing chooses branches.

7. Read `src/evaluator.py`.
Goal: understand metrics contract and how report JSONs are produced.

8. Read `scripts/run_pipeline.py`.
Goal: connect all modules into the core runtime path.

9. Read multimodal modules:
`src/multimodal_schema.py`, `src/multimodal_builder.py`, `src/multimodal_index.py`, `src/multimodal_retriever.py`, `src/multimodal_crag.py`, `scripts/run_multimodal_pipeline.py`.
Goal: understand multimodal extension architecture.

10. Read optional fine-tune path:
`src/finetune_data.py`, `src/finetune_trainer.py`, `src/finetune_inference.py`, `scripts/train_legal_adapter.py`, `scripts/evaluate_legal_adapter.py`.

### Practice exercises (with solution outlines)

#### Exercise 1
Task: Trace exactly how one raw lex_glue row becomes one `Chunk`.

What to inspect:
- `load_lexglue_subset(...)`
- `_normalise_labels(...)`
- `_char_chunks(...)`
- `chunk_documents(...)`

Solution outline:
- Raw row text is cleaned by `clean_legal_text`.
- `doc_id` format is `<subset>_<idx:05d>`.
- Labels become `labels` + `label_names`.
- Chunk IDs become `<doc_id>::chunk_<idx:02d>`.

#### Exercise 2
Task: Explain how hybrid retrieval score is computed.

What to inspect:
- `HybridRetriever.retrieve(...)` in `src/retriever.py`.

Solution outline:
- Dense and BM25 candidate scores are min-max normalized separately.
- Fused score:
  `alpha * dense_norm + (1 - alpha) * bm25_norm`
- `alpha` comes from `RetrievalConfig.hybrid_alpha`.

#### Exercise 3
Task: Explain the difference between `LocalGraphRetriever` and `GlobalGraphRetriever`.

What to inspect:
- `LocalGraphRetriever.retrieve(...)`
- `GlobalGraphRetriever.retrieve(...)`

Solution outline:
- Local: starts from dense chunk seeds and expands to related docs via shared entity nodes.
- Global: embeds community summary texts and retrieves at community level (`chunk_id=community::<id>`).

#### Exercise 4
Task: For a query like "Compare legal trends across the corpus", predict agent route.

What to inspect:
- `_is_global_question(...)`
- `_route_after_scope(...)`

Solution outline:
- Contains marker `"across"`/`"compare"` -> scope `"global"`.
- Route: `route_scope -> global_retrieve -> generate`.

#### Exercise 5
Task: List all fields in `MultimodalRecord` and explain why `content_text` is required for every modality.

What to inspect:
- `src/multimodal_schema.py`
- `build_multimodal_records(...)`

Solution outline:
- Fields: `record_id`, `modality`, `source_doc_id`, `source_subset`, `content_text`, `asset_path`, `metadata`.
- `content_text` is the common representation used by embedding and sparse retrieval across modalities.

#### Exercise 6
Task: Explain CRAG's corrective trigger condition.

What to inspect:
- `_grade_hits(...)`
- `_quality_summary(...)`
- `retrieve_with_trace(...)` in `src/multimodal_crag.py`.

Solution outline:
- Grade top hits using LLM on `relevance`, `legal_specificity`, `groundedness`.
- If `useful_count < min_useful_hits` or `quality_score < quality_threshold`, branch to corrective retrieval.
- Corrective branch may add fallback multimodal hits and graph-text fallback hits.

#### Exercise 7
Task: Describe the exact JSON contract of one evaluation query row and one system summary row.

What to inspect:
- `scripts/build_eval_set.py` return structure.
- `phase7_summary(...)` in `scripts/run_pipeline.py`.
- `artifacts/eval_results/summary.json`.

Solution outline:
- Query row keys: `question`, `source`, `label`, `label_name`, `relevant_doc_ids`, `reference`.
- Summary row keys inside each system include `p_at_k`, `r_at_k`, `f1_at_k`, `rr`, `ndcg_at_k`, `n_queries` for retrieval.

#### Exercise 8
Task: Explain how strict mode alters failure behavior.

What to inspect:
- `strict_runtime_enabled()` in `src/runtime.py`
- Exception handling in `src/embeddings.py`, `src/graph_builder.py`, `src/generator.py`, `src/multimodal_ocr.py`, `src/multimodal_vision.py`.

Solution outline:
- In strict mode, many degraded fallbacks become hard failures (`RuntimeError`).
- `scripts/run_full_strict.py` sets `LEGAL_GRAPHRAG_STRICT_RUNTIME=1` for all child stages.

## Verification Checklist

Use this checklist to self-verify understanding:

- Can you explain how `scripts/run_pipeline.py` phases map to specific `src/` modules?
- Can you describe the data model differences among `Document`, `Chunk`, `RetrievedChunk`, and `MultimodalRecord`?
- Can you derive the hybrid retrieval score formula and identify the config field that controls it?
- Can you explain when the agent takes the global path versus local path?
- Can you explain how graph communities are detected and summarized?
- Can you explain where retrieval, generation, and judge metrics are computed and saved?
- Can you explain how multimodal record families (`base`, `ocr`, `vision`) are built and indexed?
- Can you explain CRAG's quality grading and corrective branch trigger?
- Can you list required runtime dependencies (Python, uv, Ollama, models) and optional extras?
- Can you point to the exact files that generate `summary.json`, `multimodal_summary.json`, and `summary_hf_adapter_vs_base.json`?

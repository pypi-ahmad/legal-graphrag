# Legal GraphRAG Architecture

This document explains the implementation architecture used in this repository.

## High-Level Pipeline

1. Ingest real legal documents from `coastalcph/lex_glue` (`scotus`, `eurlex`)
2. Clean + chunk legal text
3. Embed chunks with `qwen3-embedding:4b`
4. Build FAISS dense index
5. Extract entities with `granite4.1:8b`
6. Build heterogeneous legal knowledge graph
7. Detect graph communities + summarize them
8. Run retrieval/generation evaluation (rule-based + LLM judge)
9. (Optional advanced stage) train and evaluate legal adapters with Unsloth + PEFT + TRL

## Module Map

- `src/config.py`
  - Immutable configuration dataclasses
  - Paths, model names, retrieval/eval defaults

- `src/ingest.py`
  - Dataset loading from Hugging Face
  - SCOTUS/EUR-Lex label handling
  - Cleaning and chunking

- `src/embeddings.py`
  - Ollama embedding calls
  - Batch embedding + normalization
  - FAISS index build/load/save

- `src/graph_builder.py`
  - Entity extraction cache
  - Graph construction
  - Community detection and summarization

- `src/retriever.py`
  - Dense, BM25, Hybrid
  - LocalGraphRetriever (graph neighborhood expansion)
  - GlobalGraphRetriever (community summary retrieval)

- `src/generator.py`
  - Prompt templates
  - Grounded answer generation wrapper

- `src/agent.py`
  - LangGraph state machine
  - Scope routing (local/global)
  - Corrective fallback path

- `src/evaluator.py`
  - Retrieval metrics
  - Generation metrics
  - LLM-as-a-Judge scoring
  - JSON report persistence

- `src/finetune_data.py` (optional advanced stage)
  - Real-data legal SFT dataset builder (continuation-style)
  - Train/eval split helpers for adapter training

- `src/finetune_trainer.py` (optional advanced stage)
  - Unsloth model loading
  - PEFT LoRA attachment
  - TRL SFT training orchestration

- `src/finetune_inference.py` (optional advanced stage)
  - HF base and adapter model loading
  - Adapter evaluation generation helpers

## Retrieval Modes

### Dense
- Fast semantic baseline
- Weak at exact legal references in some cases

### BM25
- Strong lexical matching
- Weak on paraphrases and semantic drift

### Hybrid
- Dense + BM25 score fusion
- Better balanced retrieval behavior

### Graph Local
- Dense seeds + entity-neighborhood expansion
- Helps multi-hop legal relation queries

### Graph Global
- Retrieves community summaries
- Helps corpus-level synthesis questions

## Agentic Control Flow

LangGraph flow:
- `route_scope` -> decide local/global path
- local path: `dense_retrieve` -> `grade_chunks` -> (`generate` or `graph_expand` -> `generate`)
- global path: `global_retrieve` -> `generate`

This keeps retrieval adaptive per question type.

## Evaluation Contract

### Retrieval
- Precision@K
- Recall@K
- F1@K
- MRR
- NDCG@K

### Generation
- Exact Match
- BLEU
- ROUGE-1/2/L
- METEOR
- BERTScore

### LLM Judge
- correctness
- relevance
- completeness
- groundedness
- hallucination_risk

## Artifacts

- `artifacts/documents.json`
- `artifacts/chunks.pkl`
- `artifacts/faiss_index/`
- `artifacts/graph/entities.json`
- `artifacts/graph/graph.pkl`
- `artifacts/graph/community_summaries.json`
- `artifacts/eval_results/*.json`

Optional advanced-stage artifacts:
- `artifacts/finetune/<adapter_name>/dataset_manifest.json`
- `artifacts/finetune/<adapter_name>/training_manifest.json`
- `artifacts/eval_results/generation_hf_base_legal.json`
- `artifacts/eval_results/generation_hf_adapter_legal.json`
- `artifacts/eval_results/summary_hf_adapter_vs_base.json`

## Execution Status

This project has been executed end-to-end locally.
README, notebooks, and artifact manifests now contain real run outputs and interpretations.

## Additive Multimodal Layer

The architecture now includes a separate multimodal path that extends the
existing stack without replacing it:

1. Build multimodal legal assets from real corpus artifacts
   - label charts, source/label/community tables, entity relationship diagram
2. Convert multimodal artifacts into retrievable text surrogates
3. Add OCR enrichment with `ollama run glm-ocr` over asset images
4. Add vision enrichment with `qwen3.5:4b` over the same image assets
5. Index and retrieve across `text` + `table` + `diagram` + `ocr` + `vision` modalities
6. Apply CRAG quality grading and corrective branching
   - if initial retrieval quality is low, run corrective multimodal retrieval
   - optionally add graph-local text fallback context
7. Evaluate with:
   - Retrieval: Precision@K, Recall@K, F1@K, MRR, NDCG
   - Generation: EM, BLEU, ROUGE, METEOR, BERTScore
   - RAG: Faithfulness, Context Precision, Context Recall, Answer Relevancy
   - Judge: correctness, relevance, completeness, groundedness, hallucination_risk

### New modules

- `src/multimodal_builder.py`
- `src/multimodal_index.py`
- `src/multimodal_retriever.py`
- `src/multimodal_crag.py`
- `src/multimodal_evaluator.py`
- `src/multimodal_ocr.py`
- `src/multimodal_vision.py`
- `src/multimodal_asset_images.py`

## Optional Advanced Stage: Unsloth + PEFT + TRL

This stage is deliberately separate from the default pipeline.

### Purpose

- Improve generation behavior through legal-domain adaptation
- Keep retrieval pipeline fixed during comparison
- Preserve base project usability for users who do not want fine-tuning

### Workflow

1. Build legal SFT examples from real SCOTUS/EUR-Lex chunk text
2. Train LoRA adapter on a small Qwen3 HF model via Unsloth + TRL
3. Evaluate HF base vs adapter using identical hybrid retrieval context
4. Report generation metrics, judge metrics, and RAG metrics

### Scripts

- `scripts/train_legal_adapter.py`
- `scripts/evaluate_legal_adapter.py`

### Notebook

- `notebooks/07_unsloth_peft_trl_legal_domain_adaptation.ipynb`

### Dependencies

Install only when needed:

```bash
uv sync --extra finetune
```

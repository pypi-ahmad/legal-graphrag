# Tutorial 02: Naive Legal RAG Baseline

## What this technique is

Naive RAG in this project means:

1. Embed chunks with `qwen3-embedding:4b`
2. Retrieve top-k chunks by vector similarity
3. Generate answer with `granite4.1:8b` using retrieved context

## Why this technique is used

It is the baseline used to quantify gains from hybrid retrieval, graph augmentation, and agentic control.

## How it appears in code

- Embeddings + FAISS: `src/embeddings.py`
- Dense retrieval: `src/retriever.py::DenseRetriever`
- Prompted generation: `src/generator.py::generate_answer`
- Orchestration: `scripts/run_pipeline.py::phase2_embed`, `_answers_with_retriever`

## Architecture

```mermaid
flowchart LR
  A[Chunks] --> B[Embedding model]
  B --> C[FAISS index]
  Q[Question] --> D[DenseRetriever]
  C --> D
  D --> E[Top-k chunks]
  E --> F[granite4.1:8b answer generation]
```

## Design decisions in this project

1. FAISS exact inner-product index (`IndexFlatIP`) for deterministic behavior.
2. Normalized embeddings for stable similarity interpretation.
3. Bounded context prompt assembly in `build_context_block()` to avoid oversized prompts.

## Real outputs from artifacts

From `artifacts/eval_results/retrieval_dense.json`:

- Precision@K: 0.2588
- Recall@K: 0.0991
- F1@K: 0.1373
- MRR: 0.3873
- NDCG@K: 0.2613
- Queries: 17

Dense-generation equivalents are not emitted as a dedicated generation system in `summary.json`; hybrid/agentic are used for generation evaluation in core summaries.

## Practical interpretation

- Dense retrieval is competitive on ranking quality (NDCG), but may miss exact legal lexical anchors.
- This baseline is strong enough to justify additive retrieval strategies rather than replacing the full stack.

## Tradeoffs

- Strength: semantic generalization across paraphrases.
- Weakness: lower precision on exact legal phrase/citation matching compared to sparse signals.

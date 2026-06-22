# Tutorial 03: GraphRAG (Local + Global)

## What this technique is

GraphRAG augments vector retrieval with a legal entity graph.

- Local GraphRAG: dense seeds + entity-neighborhood expansion
- Global GraphRAG: retrieve community summaries for synthesis queries

## Why this technique was developed

Traditional dense/sparse retrieval ranks chunks independently. Legal reasoning often requires linked concepts across documents, such as doctrine + statute + jurisdiction.

## How it appears in code

- Entity extraction: `src/graph_builder.py::extract_entities_for_corpus`
- Graph build: `src/graph_builder.py::build_knowledge_graph`
- Community detection/summaries: `detect_communities`, `summarise_communities`
- Local retriever: `src/retriever.py::LocalGraphRetriever`
- Global retriever: `src/retriever.py::GlobalGraphRetriever`

## Graph workflow

```mermaid
flowchart TD
  A[Documents] --> B[Entity extraction]
  B --> C[doc:: and entity:: nodes]
  C --> D[contains + co_occurs edges]
  D --> E[Community detection]
  E --> F[Community summaries]
  Q[Question] --> G[Local or Global graph retrieval]
  D --> G
  F --> G
```

## Real graph artifacts in this run

From `artifacts/graph/graph.pkl` and `community_summaries.json`:

- Total nodes: 1429
- Document nodes: 300
- Entity nodes: 1129
- Total edges: 3841
- Communities summarized: 125

## Real retrieval outputs

From `artifacts/eval_results/summary.json`:

| System | Precision@K | Recall@K | F1@K | MRR | NDCG@K |
|---|---:|---:|---:|---:|---:|
| graph_local | 0.2588 | 0.0991 | 0.1373 | 0.3873 | 0.2613 |
| graph_global | 0.2000 | 0.0895 | 0.1191 | 0.4050 | 0.2138 |

## Local vs global interpretation

- Local graph mode matches dense/local neighborhood behavior and ties dense on NDCG in this run.
- Global mode has lower NDCG but highest MRR, indicating earlier first-relevant hits for some synthesis-style questions.

## Tradeoffs and limits

- Entity extraction adds runtime and dependency on LLM extraction quality.
- Community summaries are useful for global questions but can dilute precise legal fact retrieval.

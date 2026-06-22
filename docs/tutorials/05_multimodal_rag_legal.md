# Tutorial 05: Multimodal Legal RAG + CRAG

## What this technique is

Multimodal RAG extends retrieval beyond plain text chunks by indexing legal tables and relationship diagrams as retrievable records, then adding corrective control via CRAG.

## Why this technique was developed

Legal evidence is often distributed across textual discussion and structured artifacts (distribution tables, relationship diagrams, summary visuals). Text-only retrieval can miss these signals.

## How it appears in code

- Asset construction: `src/multimodal_builder.py::build_multimodal_assets`
- Multimodal record creation: `build_multimodal_records`
- Multimodal index: `src/multimodal_index.py`
- Retrievers: `src/multimodal_retriever.py`
- CRAG controller: `src/multimodal_crag.py::MultimodalCRAG`
- Evaluation: `src/multimodal_evaluator.py`

## Architecture and workflow

```mermaid
flowchart TD
  A[Text chunks] --> B[Base records]
  C[Legal tables/diagrams] --> B
  B --> D[Multimodal embedding + FAISS]
  Q[Question] --> E[Dense/Sparse/Hybrid multimodal retrieve]
  D --> E
  E --> F[CRAG grade quality]
  F -->|good| G[Generate]
  F -->|weak| H[Corrective retrieval + merge]
  H --> G
```

## Real multimodal inventory in artifacts

From multimodal manifests and records:

- Asset records: 7 (`diagram`: 4, `table`: 3)
- Base records: 2933 (`text`: 2926, `diagram`: 4, `table`: 3)

## Real retrieval outputs (`multimodal_summary.json`, n=23)

Selected systems:

| System | Precision@K | Recall@K | F1@K | MRR | NDCG@K |
|---|---:|---:|---:|---:|---:|
| multimodal_dense | 0.1391 | 0.0511 | 0.0711 | 0.2167 | 0.1406 |
| multimodal_hybrid | 0.1391 | 0.0478 | 0.0691 | 0.1862 | 0.1351 |
| multimodal_crag | 0.1391 | 0.0478 | 0.0691 | 0.1862 | 0.1351 |

## Real generation + RAG outputs (`multimodal_summary.json`)

| System | ROUGE-L | BERTScore F1 | Judge Correctness | Faithfulness | Context Precision |
|---|---:|---:|---:|---:|---:|
| multimodal_hybrid | 0.1221 | 0.7054 | 0.9739 | 0.4961 | 0.1664 |
| multimodal_crag | 0.1361 | 0.7126 | 0.9217 | 0.4918 | 0.1664 |

## Practical interpretation

- Multimodal retrieval in this run remains hard (NDCG is lower than core text retrieval).
- CRAG improved lexical generation metrics in this summary snapshot.
- RAG metrics show tradeoffs; no single multimodal variant dominates every quality dimension.

## Tradeoffs

- Benefits: broader evidence coverage.
- Costs: extra preprocessing/indexing complexity and additional failure modes from non-text artifacts.

# Tutorial 01: Setup, Legal Framing, and Corpus EDA

## What this stage is

This stage establishes the legal corpus, validates data health, and creates reusable artifacts (`documents.json`, `chunks.pkl`) for downstream retrieval stages.

## Why this stage is used

Without rigorous setup and exploratory checks, later retrieval/generation failures are hard to diagnose. This chapter ensures the project starts from verified real legal data.

## How it appears in code

- Dataset controls: `src/config.py::DatasetConfig`
- Ingestion and cleaning: `src/ingest.py::load_lexglue_subset`, `clean_legal_text`
- Chunking: `src/ingest.py::chunk_documents`
- Phase orchestration: `scripts/run_pipeline.py::phase1_ingest`

## Core concepts (zero-to-hero)

1. Legal corpus selection:
   - SCOTUS opinions (US case law style)
   - EUR-Lex legislation (EU statute/regulation style)
2. Text normalization:
   - Conservative whitespace/page-marker cleanup
   - Preserve legal semantics
3. Chunking design:
   - Character-window chunking (`chunk_size=800`, `overlap=100`)
   - Minimum chunk filter (`min_chunk_chars=80`)

## Real implementation walkthrough

### Data loading

`load_corpus()` pulls both configured subsets and applies deterministic shuffle + sampling via seed.

### Label handling

SCOTUS and EUR-Lex labels are normalized via separate maps:

- `SCOTUS_LABEL_NAMES`
- `EURLEX_LABEL_NAMES`

This keeps legal taxonomy readable in logs and downstream metadata.

### Chunking behavior

`_char_chunks()` yields overlapping character spans and `chunk_documents()` persists chunk metadata:

- `chunk_id`, `doc_id`, `source`
- `char_start`, `char_end`
- `chunk_index`

## Real outputs from artifacts

From `artifacts/documents.json` and `artifacts/chunks.pkl`:

- Documents: 300
  - SCOTUS: 220
  - EUR-Lex: 80
- Chunks: 2926
  - SCOTUS chunks: 2437
  - EUR-Lex chunks: 489

## Practical interpretation

1. The corpus is intentionally imbalanced toward SCOTUS in this run.
2. Chunk count is high enough to test ranking behavior, but small enough for local tutorial execution.
3. Overlap makes legal context continuity stronger, but can increase near-duplicate retrieval hits.

## Tradeoffs and limitations

- Character chunking is simple and reproducible, but not section-aware.
- Legal citation boundaries may split across chunk edges.
- Strongly domain-aware chunkers (section/heading-aware) may improve quality at added complexity.

## What to run

```bash
source .venv/bin/activate
python scripts/run_pipeline.py
```

The ingestion/chunking phase executes first and writes reusable artifacts for all later chapters.

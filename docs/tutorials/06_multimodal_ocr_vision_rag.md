# Tutorial 06: OCR + Vision Multimodal Legal RAG

## What this technique is

Two additive multimodal enrichments:

1. OCR enhancement using `ollama run glm-ocr`
2. Vision caption/analysis enhancement using `qwen3.5:4b`

Both produce additional retrievable records merged with base multimodal records.

## Why this technique is used

Some legal artifact information is image-dominant. OCR captures literal text in visuals; vision models capture structural/semantic cues when text extraction alone is insufficient.

## How it appears in code

### OCR path

- Command builder: `src/multimodal_ocr.py::build_glm_ocr_cli_command`
- CLI execution: `run_glm_ocr_cli` (`ollama run ...`)
- Record construction: `build_ocr_records`

### Vision path

- Vision inference: `src/multimodal_vision.py::run_vision_caption`
- Record construction: `build_vision_records`

### Pipeline integration

- `scripts/run_multimodal_pipeline.py::_phase_build_multimodal_bundles`
- Record set manifest: `artifacts/multimodal/manifests/multimodal_record_sets_manifest.json`

## Workflow diagram

```mermaid
flowchart LR
  A[Assets: tables/diagrams] --> B[Image assets]
  B --> C[OCR records via glm-ocr]
  B --> D[Vision records via qwen3.5]
  E[Base multimodal records] --> F[OCR-augmented set]
  E --> G[Vision-augmented set]
  C --> F
  D --> G
  F --> H[Retrieval + generation eval]
  G --> H
```

## Real artifact counts

From manifests:

- OCR assets processed: 7
- OCR records generated: 7
- Vision assets processed: 7
- Vision records generated: 7
- OCR total record set: 2940
- Vision total record set: 2940

## Real outputs (`multimodal_summary.json`, n=23)

| System | ROUGE-L | BERTScore F1 | Judge Correctness | Faithfulness | Context Precision | Context Recall | Answer Relevancy |
|---|---:|---:|---:|---:|---:|---:|---:|
| multimodal_ocr_hybrid | 0.1142 | 0.7011 | 0.9739 | 0.5015 | 0.1613 | 0.4292 | 0.1407 |
| multimodal_vision_hybrid | 0.1107 | 0.7006 | 0.9826 | 0.5697 | 0.1276 | 0.4445 | 0.1434 |

## Practical interpretation

- OCR path is strong for context precision in this run.
- Vision path leads on faithfulness and judge correctness in this run.
- Combined behavior is complementary rather than strictly competitive.

## Tradeoffs

- OCR is sensitive to render quality and diagram typography.
- Vision adds model variability and can be slower for image-heavy batches.

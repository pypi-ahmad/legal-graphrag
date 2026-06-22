# Tutorial 04: Agentic GraphRAG + Evaluation

## What this technique is

An agentic retrieval controller built with LangGraph that dynamically chooses local vs global behavior and applies fallback expansion when initial evidence is weak.

## Why this technique is used

Legal queries vary widely: some need focused citations, others require broad synthesis. A fixed retriever is not optimal for both.

## How it appears in code

- State schema and nodes: `src/agent.py::AgentState`, `_node_*`
- Graph compile: `src/agent.py::build_agent`
- Runtime invocation: `src/agent.py::run_agent`, `run_agent_with_trace`
- Evaluation pipeline: `scripts/run_pipeline.py::phase5_retrieval`, `phase6_generation`

## State-machine workflow

```mermaid
flowchart TD
  A[route_scope] -->|global| B[global_retrieve]
  A -->|local| C[dense_retrieve]
  C --> D[grade_chunks]
  D -->|enough useful| E[generate]
  D -->|insufficient useful| F[graph_expand]
  F --> E
  B --> E
```

## Evaluation definition (in this project)

### Retrieval metrics

- Precision@K
- Recall@K
- F1@K
- MRR
- NDCG@K

Implemented in `src/evaluator.py`.

### Generation metrics

- EM, BLEU, ROUGE-1/2/L, METEOR, BERTScore

Implemented in `src/evaluator.py::evaluate_generation`.

### LLM-as-a-Judge metrics

- correctness
- relevance
- completeness
- groundedness
- hallucination_risk

Defined by `JUDGE_PROMPT` in `src/evaluator.py`.

## Real outputs from artifacts

From `artifacts/eval_results/summary.json` (`n_queries=17`):

| System | ROUGE-L | BERTScore F1 | Judge Correctness | Judge Groundedness | Hallucination Risk |
|---|---:|---:|---:|---:|---:|
| hybrid | 0.1086 | 0.6983 | 0.8588 | 0.8471 | 0.3059 |
| agentic | 0.1035 | 0.6882 | 0.9412 | 0.8941 | 0.2353 |

## Interpretation

- Agentic routing improved judge-based correctness and groundedness in this run.
- Lexical overlap metrics are close, showing that judge-based reliability can diverge from lexical metrics.

## Limitations

- Chunk grading uses additional LLM calls, increasing latency and runtime sensitivity.
- Route heuristics are still keyword/heuristic guided, not learned policy optimization.

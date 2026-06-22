"""Agentic GraphRAG flow built with LangGraph.

The agent supports both local and global behavior:
- Global path: synthesis questions -> global community-summary retrieval
- Local path: dense retrieval -> relevance grading -> graph expansion fallback
"""

from __future__ import annotations

import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from loguru import logger

from src.config import AgentConfig, ModelConfig, RetrievalConfig
from src.generator import GeneratedAnswer, generate_answer
from src.ollama_client import chat_with_retry
from src.retriever import DenseRetriever, GlobalGraphRetriever, LocalGraphRetriever, RetrievedChunk
from src.runtime import strict_runtime_enabled


class AgentState(TypedDict, total=False):
    question: str
    model_cfg: ModelConfig
    retrieval_cfg: RetrievalConfig
    agent_cfg: AgentConfig

    scope: str
    candidate_chunks: list[RetrievedChunk]
    graded_chunks: list[RetrievedChunk]
    graph_chunks: list[RetrievedChunk]
    global_chunks: list[RetrievedChunk]
    final_chunks: list[RetrievedChunk]

    answer: str
    trace: list[str]


def _is_global_question(question: str) -> bool:
    """Heuristic global-question detector for synthesis-oriented prompts."""

    q = question.lower()
    global_markers = (
        "overall",
        "across",
        "synthes",
        "trend",
        "broad",
        "compare",
        "landscape",
        "what does the corpus",
        "summar",
    )
    return any(marker in q for marker in global_markers)


def _node_route_scope(state: AgentState) -> AgentState:
    question = state["question"]
    scope = "global" if _is_global_question(question) else "local"
    state["scope"] = scope
    state["trace"] = state.get("trace", []) + [f"[route_scope] scope={scope}"]
    return state


def _grader_prompt(question: str, passage: str) -> str:
    return f"""You are grading whether a legal passage helps answer a legal question.

Return JSON only:
{{"useful": true|false, "reason": "short reason"}}

Question: {question}
Passage: {passage}
"""


def _grade_passage(question: str, passage: str, model: str) -> tuple[bool, str]:
    """Grade one passage as useful/not useful via local LLM."""

    try:
        response = chat_with_retry(
            model=model,
            messages=[{"role": "user", "content": _grader_prompt(question, passage[:1_800])}],
            format="json",
            options={"temperature": 0, "num_predict": 100},
            timeout_seconds=5,
            max_retries=1,
            request_label="agent_chunk_grade",
        )
        parsed = json.loads(response["message"]["content"])
        useful = bool(parsed.get("useful", False))
        reason = str(parsed.get("reason", "")).strip()
        return useful, reason
    except Exception as exc:  # pragma: no cover
        if strict_runtime_enabled():
            raise RuntimeError(f"Agent chunk grading failed in strict mode: {exc!r}") from exc
        logger.warning("Chunk grading failed: {!r}. Defaulting to useful=True", exc)
        return True, "grader_failed_default_true"


def _node_dense_retrieve(state: AgentState, dense: DenseRetriever) -> AgentState:
    question = state["question"]
    k = state["retrieval_cfg"].candidate_pool
    candidates = dense.retrieve(question, k=k)
    state["candidate_chunks"] = candidates
    state["trace"] = state.get("trace", []) + [f"[dense_retrieve] candidates={len(candidates)}"]
    return state


def _node_grade_chunks(state: AgentState) -> AgentState:
    question = state["question"]
    model_name = state["model_cfg"].generator_model
    max_grade = state["agent_cfg"].max_chunks_to_grade

    candidates = state.get("candidate_chunks", [])
    useful_chunks: list[RetrievedChunk] = []

    for chunk in candidates[:max_grade]:
        useful, _ = _grade_passage(question, chunk.text, model_name)
        if useful:
            useful_chunks.append(chunk)

    state["graded_chunks"] = useful_chunks
    state["trace"] = state.get("trace", []) + [
        f"[grade_chunks] useful={len(useful_chunks)}/{min(max_grade, len(candidates))}"
    ]
    return state


def _node_graph_expand(state: AgentState, local: LocalGraphRetriever) -> AgentState:
    question = state["question"]
    k = state["retrieval_cfg"].default_top_k
    graph_chunks = local.retrieve(question, k=k)

    state["graph_chunks"] = graph_chunks
    state["trace"] = state.get("trace", []) + [f"[graph_expand] chunks={len(graph_chunks)}"]
    return state


def _node_global_retrieve(state: AgentState, global_retriever: GlobalGraphRetriever | None) -> AgentState:
    if global_retriever is None:
        state["global_chunks"] = []
        state["trace"] = state.get("trace", []) + ["[global_retrieve] skipped(no global retriever)"]
        return state

    question = state["question"]
    k = state["retrieval_cfg"].global_top_k
    global_chunks = global_retriever.retrieve(question, k=k)

    state["global_chunks"] = global_chunks
    state["trace"] = state.get("trace", []) + [f"[global_retrieve] chunks={len(global_chunks)}"]
    return state


def _node_generate(state: AgentState) -> AgentState:
    question = state["question"]
    model_cfg = state["model_cfg"]
    min_useful = state["agent_cfg"].min_useful_chunks

    if state.get("scope") == "global":
        final_chunks = state.get("global_chunks", [])
    else:
        graded = state.get("graded_chunks", [])
        if len(graded) >= min_useful:
            final_chunks = graded[: state["retrieval_cfg"].default_top_k]
        else:
            final_chunks = (graded + state.get("graph_chunks", []))[: state["retrieval_cfg"].default_top_k]
            if not final_chunks:
                final_chunks = state.get("candidate_chunks", [])[: state["retrieval_cfg"].default_top_k]

    generation = generate_answer(question, final_chunks, model_cfg)

    state["final_chunks"] = final_chunks
    state["answer"] = generation.answer
    state["trace"] = state.get("trace", []) + [
        f"[generate] chunks={len(final_chunks)} answer_words={len(generation.answer.split())}"
    ]
    return state


def _route_after_scope(state: AgentState) -> str:
    return "global_retrieve" if state.get("scope") == "global" else "dense_retrieve"


def _route_after_grade(state: AgentState) -> str:
    min_useful = state["agent_cfg"].min_useful_chunks
    useful_count = len(state.get("graded_chunks", []))
    return "generate" if useful_count >= min_useful else "graph_expand"


def build_agent(
    dense: DenseRetriever,
    local: LocalGraphRetriever,
    global_retriever: GlobalGraphRetriever | None,
    model_cfg: ModelConfig,
    retrieval_cfg: RetrievalConfig,
    agent_cfg: AgentConfig,
):
    """Compile and return a runnable LangGraph agent."""

    graph = StateGraph(AgentState)

    graph.add_node("route_scope", _node_route_scope)
    graph.add_node("dense_retrieve", lambda state: _node_dense_retrieve(state, dense))
    graph.add_node("grade_chunks", _node_grade_chunks)
    graph.add_node("graph_expand", lambda state: _node_graph_expand(state, local))
    graph.add_node("global_retrieve", lambda state: _node_global_retrieve(state, global_retriever))
    graph.add_node("generate", _node_generate)

    graph.add_edge(START, "route_scope")
    graph.add_conditional_edges(
        "route_scope",
        _route_after_scope,
        {
            "dense_retrieve": "dense_retrieve",
            "global_retrieve": "global_retrieve",
        },
    )

    graph.add_edge("dense_retrieve", "grade_chunks")
    graph.add_conditional_edges(
        "grade_chunks",
        _route_after_grade,
        {
            "generate": "generate",
            "graph_expand": "graph_expand",
        },
    )
    graph.add_edge("graph_expand", "generate")
    graph.add_edge("global_retrieve", "generate")
    graph.add_edge("generate", END)

    compiled = graph.compile()
    compiled._default_model_cfg = model_cfg  # type: ignore[attr-defined]
    compiled._default_retrieval_cfg = retrieval_cfg  # type: ignore[attr-defined]
    compiled._default_agent_cfg = agent_cfg  # type: ignore[attr-defined]
    return compiled


def run_agent(
    agent,
    question: str,
    model_cfg: ModelConfig,
    retrieval_cfg: RetrievalConfig,
    agent_cfg: AgentConfig,
) -> GeneratedAnswer:
    """Run compiled agent and return a `GeneratedAnswer` object."""

    input_state: AgentState = {
        "question": question,
        "model_cfg": model_cfg,
        "retrieval_cfg": retrieval_cfg,
        "agent_cfg": agent_cfg,
        "trace": [],
    }
    output_state = agent.invoke(input_state)

    return GeneratedAnswer(
        question=question,
        answer=output_state.get("answer", ""),
        context_chunks=output_state.get("final_chunks", []),
        model=model_cfg.generator_model,
        elapsed_seconds=0.0,
    )


def run_agent_with_trace(
    agent,
    question: str,
    model_cfg: ModelConfig,
    retrieval_cfg: RetrievalConfig,
    agent_cfg: AgentConfig,
) -> tuple[GeneratedAnswer, list[str]]:
    """Run compiled agent and return answer + trace for tutorial inspection."""

    input_state: AgentState = {
        "question": question,
        "model_cfg": model_cfg,
        "retrieval_cfg": retrieval_cfg,
        "agent_cfg": agent_cfg,
        "trace": [],
    }
    output_state = agent.invoke(input_state)

    answer = GeneratedAnswer(
        question=question,
        answer=output_state.get("answer", ""),
        context_chunks=output_state.get("final_chunks", []),
        model=model_cfg.generator_model,
        elapsed_seconds=0.0,
    )
    return answer, output_state.get("trace", [])

"""Answer generation utilities for Legal GraphRAG."""

from __future__ import annotations

import time
from dataclasses import dataclass

from loguru import logger

from src.config import ModelConfig
from src.ollama_client import chat_with_retry
from src.retriever import RetrievedChunk
from src.runtime import strict_runtime_enabled


RAG_SYSTEM_PROMPT = """\
You are a careful legal research assistant.
You must answer questions using ONLY the provided context chunks.

Rules:
1. If context is insufficient, explicitly say so.
2. Do not fabricate cases, statutes, article numbers, or holdings.
3. Keep US (SCOTUS) and EU (EUR-Lex) legal systems distinct.
4. End with a `Sources:` line listing cited chunk indices like [1], [3].
"""


RAG_USER_PROMPT = """\
Context:
{context}

Question: {question}

Answer:
"""


@dataclass
class GeneratedAnswer:
    """Generation result container."""

    question: str
    answer: str
    context_chunks: list[RetrievedChunk]
    model: str
    elapsed_seconds: float

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "context_chunks": [chunk.to_dict() for chunk in self.context_chunks],
            "model": self.model,
            "elapsed_seconds": self.elapsed_seconds,
        }


def build_context_block(chunks: list[RetrievedChunk], max_chars: int = 4_800) -> str:
    """Serialize retrieved chunks into a bounded context string."""

    blocks: list[str] = []
    used_chars = 0

    for idx, chunk in enumerate(chunks, start=1):
        header = f"[{idx}] source={chunk.source} doc={chunk.doc_id} score={chunk.score:.4f}"
        body = f"{header}\n{chunk.text}"

        if used_chars + len(body) > max_chars:
            remaining = max_chars - used_chars
            if remaining < 160:
                break
            body = body[:remaining] + " ..."

        blocks.append(body)
        used_chars += len(body)

    return "\n\n---\n\n".join(blocks)


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    cfg: ModelConfig,
    max_context_chars: int = 4_800,
) -> GeneratedAnswer:
    """Generate a grounded answer with local Ollama model."""

    if chunks:
        context = build_context_block(chunks, max_chars=max_context_chars)
    else:
        context = "(No context retrieved.)"

    prompt = RAG_USER_PROMPT.format(context=context, question=question)
    t0 = time.time()

    try:
        response = chat_with_retry(
            model=cfg.generator_model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={
                "temperature": cfg.generation_temperature,
                "num_predict": cfg.generation_max_tokens,
            },
            request_label="generate_answer",
        )
        answer = response["message"]["content"].strip()
    except Exception as exc:  # pragma: no cover - runtime dependent
        if strict_runtime_enabled():
            raise RuntimeError(
                f"Generation failed in strict mode for model={cfg.generator_model}: {exc!r}"
            ) from exc
        logger.warning("Generation failed with model {}: {!r}", cfg.generator_model, exc)
        fallback = "Model generation failed due local timeout; returning retrieval-grounded fallback."
        source_suffix = "Sources: " + ", ".join(f"[{idx}]" for idx in range(1, min(len(chunks), 3) + 1))
        answer = f"{fallback}\n\n{source_suffix}"
    elapsed = time.time() - t0
    logger.debug("Generated answer in {:.2f}s", elapsed)

    return GeneratedAnswer(
        question=question,
        answer=answer,
        context_chunks=chunks,
        model=cfg.generator_model,
        elapsed_seconds=elapsed,
    )

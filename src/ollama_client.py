"""Resilient Ollama client helpers with bounded timeouts and retries.

Ollama's Python client defaults to `timeout=None`, which can hang indefinitely
on slow/failed local model calls. These wrappers enforce finite request
timeouts and retry transient failures.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from typing import Any

import ollama
from loguru import logger

from src.runtime import strict_runtime_enabled

DEFAULT_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
DEFAULT_MAX_RETRIES = int(os.getenv("OLLAMA_MAX_RETRIES", "3"))
DEFAULT_EMBED_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_EMBED_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
DEFAULT_EMBED_MAX_RETRIES = int(os.getenv("OLLAMA_EMBED_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
DEFAULT_EMBED_CLI_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_EMBED_CLI_TIMEOUT_SECONDS", "60"))
DEFAULT_BACKOFF_BASE_SECONDS = float(os.getenv("OLLAMA_RETRY_BASE_SECONDS", "1.5"))
PREFER_CLI_EMBED = os.getenv("OLLAMA_EMBED_PREFER_CLI", "0").strip().lower() in {"1", "true", "yes", "y"}


def _extended_timeout(base_timeout_seconds: float) -> float:
    """Compute one final long-timeout attempt for overloaded local models."""

    return max(base_timeout_seconds * 3.0, 300.0)


def _new_client(timeout_seconds: float | None = None) -> ollama.Client:
    """Create a per-call Ollama client with explicit timeout."""

    timeout = float(timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    host = os.getenv("OLLAMA_HOST")
    if host:
        return ollama.Client(host=host, timeout=timeout)
    return ollama.Client(timeout=timeout)


def _backoff_sleep(attempt_index: int) -> None:
    delay = DEFAULT_BACKOFF_BASE_SECONDS * (2 ** attempt_index)
    time.sleep(delay)


def _parse_cli_vector(stdout: str) -> list[float]:
    """Parse vector output from `ollama run <embedding-model> <text>`."""

    text = stdout.strip()
    if not text:
        raise ValueError("CLI embedding output was empty")

    candidates = [text]
    candidates.extend(line.strip() for line in text.splitlines() if line.strip())

    parsed: Any = None
    for candidate in reversed(candidates):
        try:
            parsed = json.loads(candidate)
            break
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(candidate)
                break
            except (ValueError, SyntaxError):
                continue

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Failed to parse embedding vector from CLI output")

    return [float(value) for value in parsed]


def _embed_via_cli(
    *,
    model: str,
    input: str | Sequence[str],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Embedding fallback using `ollama run` CLI."""

    texts = [input] if isinstance(input, str) else list(input)
    vectors: list[list[float]] = []

    for text in texts:
        result = subprocess.run(
            ["ollama", "run", model, text],
            check=False,
            capture_output=True,
            text=True,
            timeout=int(timeout_seconds),
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"CLI embedding failed for model={model} returncode={result.returncode}: {result.stderr.strip()}"
            )
        vectors.append(_parse_cli_vector(result.stdout))

    return {"embeddings": vectors}


def chat_with_retry(
    *,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Any] | None = None,
    stream: bool = False,
    think: bool | str | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    format: str | dict[str, Any] | None = None,
    options: Mapping[str, Any] | None = None,
    keep_alive: float | str | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    request_label: str = "chat",
) -> Any:
    """Call `ollama.chat` via explicit-timeout client with retries."""

    retries = max(1, int(max_retries or DEFAULT_MAX_RETRIES))
    base_timeout = float(timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    last_error: Exception | None = None

    for attempt in range(retries):
        try:
            client = _new_client(timeout_seconds=base_timeout)
            return client.chat(
                model=model,
                messages=messages,
                tools=tools,
                stream=stream,
                think=think,
                logprobs=logprobs,
                top_logprobs=top_logprobs,
                format=format,
                options=options,
                keep_alive=keep_alive,
            )
        except Exception as exc:  # pragma: no cover - runtime/network dependent
            last_error = exc
            if attempt == retries - 1:
                break
            logger.warning(
                "Ollama {} failed for model={} (attempt {}/{}): {!r}",
                request_label,
                model,
                attempt + 1,
                retries,
                exc,
            )
            _backoff_sleep(attempt)

    raise RuntimeError(
        f"Ollama {request_label} failed after {retries} attempts for model={model}: {last_error!r}"
    )


def embed_with_retry(
    *,
    model: str,
    input: str | Sequence[str],
    truncate: bool | None = None,
    options: Mapping[str, Any] | None = None,
    keep_alive: float | str | None = None,
    dimensions: int | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
) -> Any:
    """Call `ollama.embed` via explicit-timeout client with retries."""

    strict_runtime = strict_runtime_enabled()
    retries = max(1, int(max_retries if max_retries is not None else DEFAULT_EMBED_MAX_RETRIES))
    base_timeout = float(timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    last_error: Exception | None = None

    if PREFER_CLI_EMBED:
        try:
            cli_timeout = max(DEFAULT_EMBED_CLI_TIMEOUT_SECONDS, 1.0)
            logger.info("Using preferred CLI embedding path for model={} (timeout={}s)", model, cli_timeout)
            return _embed_via_cli(model=model, input=input, timeout_seconds=cli_timeout)
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise RuntimeError(f"Preferred CLI embedding failed for model={model}: {exc!r}") from exc

    for attempt in range(retries):
        try:
            client = _new_client(timeout_seconds=base_timeout)
            return client.embed(
                model=model,
                input=input,
                truncate=truncate,
                options=options,
                keep_alive=keep_alive,
                dimensions=dimensions,
            )
        except Exception as exc:  # pragma: no cover - runtime/network dependent
            last_error = exc
            if attempt == retries - 1:
                break
            logger.warning(
                "Ollama embed failed for model={} (attempt {}/{}): {!r}",
                model,
                attempt + 1,
                retries,
                exc,
            )
            _backoff_sleep(attempt)

    if strict_runtime:
        raise RuntimeError(
            f"Ollama embed failed after {retries} attempts in strict mode for model={model}: {last_error!r}"
        )

    # Fast CLI fallback for cases where embed API is unreliable but model is available.
    try:
        cli_timeout = max(DEFAULT_EMBED_CLI_TIMEOUT_SECONDS, 1.0)
        logger.warning("Falling back to CLI embedding for model={} (timeout={}s)", model, cli_timeout)
        return _embed_via_cli(model=model, input=input, timeout_seconds=cli_timeout)
    except Exception as exc:  # pragma: no cover - runtime dependent
        last_error = exc

    raise RuntimeError(f"Ollama embed failed after {retries} attempts for model={model}: {last_error!r}")

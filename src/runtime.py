"""Runtime flags shared across scripts and modules."""

from __future__ import annotations

import os

STRICT_RUNTIME_ENV = "LEGAL_GRAPHRAG_STRICT_RUNTIME"
FULL_RUN_ID_ENV = "LEGAL_GRAPHRAG_FULL_RUN_ID"


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse an environment variable into bool with conservative defaults."""

    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def strict_runtime_enabled() -> bool:
    """Return whether strict runtime mode is active."""

    return _env_bool(STRICT_RUNTIME_ENV, default=False)


def full_run_id() -> str:
    """Return current full-run id (empty string when not set)."""

    return os.getenv(FULL_RUN_ID_ENV, "").strip()

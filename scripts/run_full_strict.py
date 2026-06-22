"""Run the full Legal GraphRAG project in strict mode with per-stage retries.

This orchestration script is intended for portfolio-grade, end-to-end runs:
- clean generated artifacts (optional)
- run core + multimodal + adapter stages
- execute tutorial notebooks
- retry each stage until success (or configured retry cap)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, DEFAULT_CONFIG, FIGURES_DIR, NOTEBOOKS_DIR  # noqa: E402
from src.runtime import FULL_RUN_ID_ENV, STRICT_RUNTIME_ENV  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Stage:
    """One runnable stage in the full strict orchestration."""

    name: str
    command: list[str]


def _ensure_clean_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def _clean_outputs() -> None:
    """Remove generated artifacts to guarantee a fresh end-to-end rerun."""

    logger.info("Cleaning generated outputs before strict run")

    _ensure_clean_path(ARTIFACTS_DIR / "eval_results")
    _ensure_clean_path(ARTIFACTS_DIR / "faiss_index")
    _ensure_clean_path(ARTIFACTS_DIR / "graph")
    _ensure_clean_path(ARTIFACTS_DIR / "multimodal")

    adapter_out = Path(DEFAULT_CONFIG.fine_tune.output_dir)
    if not adapter_out.is_absolute():
        adapter_out = PROJECT_ROOT / adapter_out
    _ensure_clean_path(adapter_out)

    for loose_file in (ARTIFACTS_DIR / "documents.json", ARTIFACTS_DIR / "chunks.pkl"):
        if loose_file.exists():
            loose_file.unlink()

    for executed_nb in NOTEBOOKS_DIR.glob("*.executed.ipynb"):
        executed_nb.unlink()

    for figure in FIGURES_DIR.glob("*.png"):
        figure.unlink()


def _parse_ollama_models(raw: str) -> set[str]:
    rows = [line.strip() for line in raw.splitlines() if line.strip()]
    if not rows:
        return set()
    model_rows = rows[1:] if "NAME" in rows[0].upper() else rows
    names = {row.split()[0] for row in model_rows if row}
    return names


def _ensure_ollama_models() -> None:
    """Fail fast when required local Ollama models are missing."""

    logger.info("Validating local Ollama model availability")
    result = subprocess.run(
        ["ollama", "list"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"`ollama list` failed: {result.stderr.strip()}")

    available = _parse_ollama_models(result.stdout)
    required = {
        DEFAULT_CONFIG.models.embedding_model,
        DEFAULT_CONFIG.models.generator_model,
        DEFAULT_CONFIG.models.judge_model,
        DEFAULT_CONFIG.models.ocr_model,
        DEFAULT_CONFIG.models.vision_model,
    }

    missing: list[str] = []
    for model in sorted(required):
        if model in available:
            continue
        # accept any local tag for same base name (e.g., foo:latest vs foo:custom)
        base = model.split(":", 1)[0]
        if any(item.split(":", 1)[0] == base for item in available):
            continue
        missing.append(model)

    if missing:
        raise RuntimeError(
            "Missing required Ollama models: "
            + ", ".join(missing)
            + ". Pull them before rerunning full strict pipeline."
        )


def _nb_stage(notebook_name: str) -> Stage:
    input_path = NOTEBOOKS_DIR / notebook_name
    output_name = f"{Path(notebook_name).stem}.executed.ipynb"
    return Stage(
        name=f"notebook::{notebook_name}",
        command=[
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(input_path),
            "--output",
            output_name,
            "--ExecutePreprocessor.timeout=-1",
            "--ExecutePreprocessor.kernel_name=python3",
        ],
    )


def _build_stages(skip_finetune: bool, skip_notebooks: bool) -> list[Stage]:
    ft_output = Path(DEFAULT_CONFIG.fine_tune.output_dir)
    if not ft_output.is_absolute():
        ft_output = (PROJECT_ROOT / ft_output).resolve()

    stages: list[Stage] = [
        Stage(
            name="pipeline::core",
            command=[sys.executable, "scripts/run_pipeline.py"],
        ),
        Stage(
            name="pipeline::multimodal",
            command=[
                sys.executable,
                "scripts/run_multimodal_pipeline.py",
                "--judge-model",
                DEFAULT_CONFIG.models.judge_model,
                "--ocr-model",
                DEFAULT_CONFIG.models.ocr_model,
                "--vision-model",
                DEFAULT_CONFIG.models.vision_model,
            ],
        ),
    ]

    if not skip_finetune:
        stages.append(
            Stage(
                name="pipeline::train_adapter",
                command=[
                    sys.executable,
                    "scripts/train_legal_adapter.py",
                    "--base-model",
                    DEFAULT_CONFIG.fine_tune.base_model,
                    "--output-dir",
                    str(ft_output),
                ],
            )
        )
        stages.append(
            Stage(
                name="pipeline::evaluate_adapter",
                command=[
                    sys.executable,
                    "scripts/evaluate_legal_adapter.py",
                    "--adapter-dir",
                    str(ft_output),
                    "--base-model",
                    DEFAULT_CONFIG.fine_tune.base_model,
                    "--k",
                    str(DEFAULT_CONFIG.evaluation.k),
                    "--n-queries",
                    str(DEFAULT_CONFIG.evaluation.n_queries),
                ],
            )
        )

    if not skip_notebooks:
        stages.extend(
            [
                _nb_stage("01_setup_and_eda.ipynb"),
                _nb_stage("02_naive_rag.ipynb"),
                _nb_stage("03_graphrag_local_global.ipynb"),
                _nb_stage("04_agentic_graphrag_evaluation.ipynb"),
                _nb_stage("05_multimodal_rag_legal.ipynb"),
                _nb_stage("06_multimodal_ocr_vision_rag.ipynb"),
                _nb_stage("07_unsloth_peft_trl_legal_domain_adaptation.ipynb"),
            ]
        )

    return stages


def _run_stage_with_retry(
    stage: Stage,
    *,
    env: dict[str, str],
    max_retries_per_stage: int,
) -> dict[str, object]:
    attempts = 0
    started = datetime.now(UTC)
    while True:
        attempts += 1
        logger.info(
            "Starting stage={} attempt={} command={}",
            stage.name,
            attempts,
            " ".join(stage.command),
        )
        attempt_t0 = time.time()
        result = subprocess.run(stage.command, cwd=PROJECT_ROOT, env=env, check=False)
        elapsed = time.time() - attempt_t0

        if result.returncode == 0:
            logger.info("Stage {} succeeded in {:.1f}s after {} attempt(s)", stage.name, elapsed, attempts)
            return {
                "name": stage.name,
                "attempts": attempts,
                "status": "success",
                "exit_code": 0,
                "started_at": started.isoformat(),
                "completed_at": datetime.now(UTC).isoformat(),
                "elapsed_seconds_last_attempt": round(elapsed, 3),
            }

        logger.warning(
            "Stage {} failed (attempt {}, exit_code={}, elapsed={:.1f}s)",
            stage.name,
            attempts,
            result.returncode,
            elapsed,
        )

        if max_retries_per_stage > 0 and attempts >= max_retries_per_stage:
            raise RuntimeError(
                f"Stage {stage.name} exhausted retry budget ({max_retries_per_stage}) with exit code {result.returncode}"
            )

        sleep_seconds = min(60, 5 * attempts)
        logger.info("Retrying stage {} after {}s", stage.name, sleep_seconds)
        time.sleep(sleep_seconds)


def _manifest_path(run_id: str) -> Path:
    out = ARTIFACTS_DIR / "run_manifests"
    out.mkdir(parents=True, exist_ok=True)
    return out / f"full_strict_run_{run_id}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Legal GraphRAG strict end-to-end pipeline")
    parser.add_argument("--no-clean", action="store_true", help="Skip cleaning generated artifacts before execution")
    parser.add_argument(
        "--max-retries-per-stage",
        type=int,
        default=0,
        help="0 means infinite retries; otherwise stop after N attempts per stage",
    )
    parser.add_argument("--skip-finetune", action="store_true", help="Skip optional adapter train/eval stages")
    parser.add_argument("--skip-notebooks", action="store_true", help="Skip notebook execution stages")
    args = parser.parse_args()

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    env = os.environ.copy()
    env[STRICT_RUNTIME_ENV] = "1"
    env[FULL_RUN_ID_ENV] = run_id

    if not args.no_clean:
        _clean_outputs()

    _ensure_ollama_models()
    stages = _build_stages(skip_finetune=args.skip_finetune, skip_notebooks=args.skip_notebooks)
    manifest = {
        "run_id": run_id,
        "strict_runtime": True,
        "started_at": datetime.now(UTC).isoformat(),
        "max_retries_per_stage": args.max_retries_per_stage,
        "cleaned_outputs": not args.no_clean,
        "skip_finetune": bool(args.skip_finetune),
        "skip_notebooks": bool(args.skip_notebooks),
        "stages": [],
        "config_snapshot": {
            "embedding_model": DEFAULT_CONFIG.models.embedding_model,
            "generator_model": DEFAULT_CONFIG.models.generator_model,
            "judge_model": DEFAULT_CONFIG.models.judge_model,
            "ocr_model": DEFAULT_CONFIG.models.ocr_model,
            "vision_model": DEFAULT_CONFIG.models.vision_model,
            "finetune_base_model": DEFAULT_CONFIG.fine_tune.base_model,
            "eval_k": DEFAULT_CONFIG.evaluation.k,
            "eval_n_queries": DEFAULT_CONFIG.evaluation.n_queries,
        },
    }
    manifest_path = _manifest_path(run_id)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    try:
        for stage in stages:
            row = _run_stage_with_retry(
                stage,
                env=env,
                max_retries_per_stage=max(0, args.max_retries_per_stage),
            )
            manifest["stages"].append(row)
            manifest_path.write_text(json.dumps(manifest, indent=2))
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2))
        raise

    manifest["status"] = "success"
    manifest["finished_at"] = datetime.now(UTC).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("Full strict run completed. Manifest: {}", manifest_path)


if __name__ == "__main__":
    main()

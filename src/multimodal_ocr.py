"""OCR enrichment for legal multimodal RAG using `ollama run glm-ocr`.

This module is CLI-first by design:
- Primary path: subprocess call to `ollama run glm-ocr ...`
- Fallback path: optional `ollama.chat(..., images=[...])` call
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from src.multimodal_asset_images import collect_image_assets
from src.multimodal_schema import MultimodalRecord
from src.ollama_client import chat_with_retry
from src.runtime import strict_runtime_enabled


OCR_PROMPT = """\
Extract all readable text from this legal chart/table/diagram image.
Keep exact legal terms, citations, numbers, and article labels.
Return plain text only.
"""


def build_glm_ocr_cli_command(
    image_path: Path,
    *,
    model: str,
    prompt: str = OCR_PROMPT,
) -> list[str]:
    """Build a validated `ollama run` command for OCR."""

    normalized_prompt = f"{prompt.strip()}\n{image_path}"
    return ["ollama", "run", model, normalized_prompt]


def _normalise_ocr_text(raw: str) -> str:
    """Normalize OCR output, handling accidental JSON wrappers."""

    text = raw.strip()
    if not text:
        return ""

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for key in ("text", "content", "ocr_text", "result"):
                if key in parsed and isinstance(parsed[key], str):
                    return parsed[key].strip()
    except json.JSONDecodeError:
        pass
    return text


def run_glm_ocr_cli(
    image_path: Path,
    *,
    model: str = "glm-ocr:latest",
    prompt: str = OCR_PROMPT,
    timeout_seconds: int = 180,
    use_chat_fallback: bool = True,
) -> dict[str, Any]:
    """Run OCR for one image using `ollama run`.

    Returns:
        Dict with keys: ``ok``, ``text``, ``raw_output``, ``command``, and optional ``error``.
    """

    strict_runtime = strict_runtime_enabled()
    effective_chat_fallback = use_chat_fallback and not strict_runtime
    command = build_glm_ocr_cli_command(image_path, model=model, prompt=prompt)
    pretty_command = " ".join(shlex.quote(part) for part in command)

    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except Exception as exc:
        if effective_chat_fallback:
            return _run_glm_ocr_chat_fallback(
                image_path=image_path,
                model=model,
                prompt=prompt,
                command=pretty_command,
                cli_error=f"{type(exc).__name__}: {exc}",
            )
        return {
            "ok": False,
            "text": "",
            "raw_output": "",
            "command": pretty_command,
            "error": f"{type(exc).__name__}: {exc}",
            "method": "cli",
        }

    output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    text = _normalise_ocr_text(result.stdout or "")
    if result.returncode == 0 and text:
        return {
            "ok": True,
            "text": text,
            "raw_output": output.strip(),
            "command": pretty_command,
            "method": "cli",
        }

    if effective_chat_fallback:
        return _run_glm_ocr_chat_fallback(
            image_path=image_path,
            model=model,
            prompt=prompt,
            command=pretty_command,
            cli_error=f"returncode={result.returncode}",
        )

    return {
        "ok": False,
        "text": "",
        "raw_output": output.strip(),
        "command": pretty_command,
        "error": f"CLI OCR failed with return code {result.returncode}",
        "method": "cli",
    }


def _run_glm_ocr_chat_fallback(
    *,
    image_path: Path,
    model: str,
    prompt: str,
    command: str,
    cli_error: str,
) -> dict[str, Any]:
    """Fallback OCR path using Ollama Python chat API."""

    try:
        response = chat_with_retry(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt.strip(),
                    "images": [str(image_path)],
                }
            ],
            options={"temperature": 0},
            request_label="glm_ocr_chat_fallback",
        )
        text = _normalise_ocr_text(response["message"]["content"])
        if text:
            return {
                "ok": True,
                "text": text,
                "raw_output": text,
                "command": command,
                "method": "chat_fallback",
                "fallback_reason": cli_error,
            }
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "raw_output": "",
            "command": command,
            "method": "chat_fallback",
            "error": f"{cli_error}; fallback={type(exc).__name__}: {exc}",
        }

    return {
        "ok": False,
        "text": "",
        "raw_output": "",
        "command": command,
        "method": "chat_fallback",
        "error": f"{cli_error}; fallback returned empty content",
    }


def build_ocr_records(
    *,
    assets_manifest: dict[str, Any],
    output_root: Path,
    ocr_model: str = "glm-ocr:latest",
    prompt: str = OCR_PROMPT,
    max_assets: int | None = None,
    ocr_runner: Callable[..., dict[str, Any]] | None = None,
) -> tuple[list[MultimodalRecord], dict[str, Any]]:
    """Build OCR-derived multimodal records from image-compatible assets."""

    runner = ocr_runner or run_glm_ocr_cli
    ocr_root = output_root / "ocr"
    output_dir = ocr_root / "outputs"
    manifest_dir = output_root / "manifests"
    records_dir = output_root / "records"
    manifest_path = manifest_dir / "multimodal_ocr_manifest.json"
    records_path = records_dir / "multimodal_ocr_records.json"
    for path in (ocr_root, output_dir, manifest_dir, records_dir):
        path.mkdir(parents=True, exist_ok=True)

    image_assets = collect_image_assets(assets_manifest, output_root=ocr_root)
    if max_assets is not None:
        image_assets = image_assets[:max_assets]

    if manifest_path.exists() and records_path.exists() and max_assets is None:
        try:
            cached_manifest = json.loads(manifest_path.read_text())
            cached_rows = json.loads(records_path.read_text())
            model_match = str(cached_manifest.get("ocr_model", "")) == str(ocr_model)
            prompt_match = str(cached_manifest.get("prompt", "")).strip() == prompt.strip()
            asset_count_match = int(cached_manifest.get("n_assets_processed", -1)) == len(image_assets)
            if model_match and prompt_match and asset_count_match:
                cached_records = [
                    MultimodalRecord(
                        record_id=str(row["record_id"]),
                        modality=str(row["modality"]),
                        source_doc_id=str(row["source_doc_id"]),
                        source_subset=str(row["source_subset"]),
                        content_text=str(row["content_text"]),
                        asset_path=row.get("asset_path"),
                        metadata=dict(row.get("metadata", {})),
                    )
                    for row in cached_rows
                ]
                logger.info(
                    "Reusing cached OCR records (n_records={}) from {}",
                    len(cached_records),
                    records_path,
                )
                return cached_records, cached_manifest
        except Exception as exc:  # pragma: no cover - cache may be partial/corrupt
            logger.warning("OCR cache reuse failed; rebuilding records: {!r}", exc)

    rows: list[dict[str, Any]] = []
    records: list[MultimodalRecord] = []

    for item in image_assets:
        asset_id = str(item["asset_id"])
        image_path = Path(item["image_path"])
        ocr_result = runner(image_path=image_path, model=ocr_model, prompt=prompt)

        text = str(ocr_result.get("text", "")).strip()
        output_file = output_dir / f"{asset_id.replace('::', '__')}.txt"
        output_file.write_text(text or "", encoding="utf-8")

        rows.append(
            {
                "asset_id": asset_id,
                "image_path": str(image_path),
                "output_text_path": str(output_file),
                "ok": bool(ocr_result.get("ok", False)),
                "method": str(ocr_result.get("method", "cli")),
                "command": str(ocr_result.get("command", "")),
                "error": ocr_result.get("error"),
            }
        )

        if strict_runtime_enabled() and not bool(ocr_result.get("ok", False)):
            raise RuntimeError(
                f"OCR failed in strict mode for asset={asset_id}: {ocr_result.get('error') or 'unknown error'}"
            )

        if not text:
            if strict_runtime_enabled():
                raise RuntimeError(f"OCR returned empty output in strict mode for asset={asset_id}")
            logger.warning("OCR output empty for asset {}", asset_id)
            continue

        records.append(
            MultimodalRecord(
                record_id=f"ocr::{asset_id}",
                modality="ocr",
                source_doc_id=str(item["source_doc_id"]),
                source_subset=str(item["source_subset"]),
                content_text=(
                    f"OCR extraction for legal asset {asset_id}.\n"
                    f"Original modality: {item['modality']}.\n"
                    f"OCR text:\n{text}"
                ),
                asset_path=str(image_path),
                metadata={
                    "asset_id": asset_id,
                    "ocr_model": ocr_model,
                    "ocr_method": ocr_result.get("method", "cli"),
                    "image_path": str(image_path),
                    "source_asset_path": str(item["asset_path"]),
                },
            )
        )

    manifest = {
        "ocr_model": ocr_model,
        "prompt": prompt.strip(),
        "n_assets_processed": len(image_assets),
        "n_records": len(records),
        "rows": rows,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    records_path.write_text(json.dumps([record.to_dict() for record in records], indent=2))

    logger.info("Built {} OCR multimodal records -> {}", len(records), records_path)
    return records, manifest

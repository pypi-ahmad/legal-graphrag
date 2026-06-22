"""Vision enrichment for legal multimodal RAG using qwen3.5 vision model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from src.multimodal_asset_images import collect_image_assets
from src.multimodal_schema import MultimodalRecord
from src.ollama_client import chat_with_retry
from src.runtime import strict_runtime_enabled


VISION_PROMPT = """\
You are a legal research assistant analyzing a legal artifact image.
Describe:
1) key visible legal entities/labels/citations
2) quantitative trends if present
3) relationships or structure visible in the image

Return concise plain text suitable for retrieval context.
"""


def run_vision_caption(
    image_path: Path,
    *,
    model: str = "qwen3.5:4b",
    prompt: str = VISION_PROMPT,
    max_attempts: int = 4,
) -> dict[str, Any]:
    """Run vision model captioning/analysis for one image."""

    strict_runtime = strict_runtime_enabled()
    attempts = max(1, int(max_attempts))
    errors: list[str] = []
    prompts = [
        prompt.strip(),
        (
            f"{prompt.strip()}\n"
            "If the image is hard to parse, return the clearest visible legal labels and structure in 2-4 lines."
        ),
    ]

    for attempt in range(attempts):
        active_prompt = prompts[min(attempt, len(prompts) - 1)]
        try:
            response = chat_with_retry(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": active_prompt,
                        "images": [str(image_path)],
                    }
                ],
                options={"temperature": 0.05},
                keep_alive="30m",
                timeout_seconds=120,
                max_retries=1,
                request_label=f"vision_caption_attempt_{attempt + 1}",
            )
            text = str(response["message"]["content"]).strip()
            if text:
                return {"ok": True, "text": text, "attempt": attempt + 1}
            errors.append("empty_response")
        except Exception as exc:  # pragma: no cover - runtime dependent
            errors.append(f"{type(exc).__name__}: {exc}")

        if attempt < attempts - 1:
            time.sleep(min(6.0, 1.5 * (attempt + 1)))

    if strict_runtime:
        last_error = errors[-1] if errors else "unknown_error"
        raise RuntimeError(
            "Vision caption failed in strict mode after "
            f"{attempts} attempts for image={image_path.name}: {last_error}"
        )

    return {"ok": False, "text": "", "error": "; ".join(errors) if errors else "unknown_error"}


def build_vision_records(
    *,
    assets_manifest: dict[str, Any],
    output_root: Path,
    vision_model: str = "qwen3.5:4b",
    prompt: str = VISION_PROMPT,
    max_assets: int | None = None,
    vision_runner: Callable[..., dict[str, Any]] | None = None,
) -> tuple[list[MultimodalRecord], dict[str, Any]]:
    """Build vision-derived multimodal records from image-compatible assets."""

    runner = vision_runner or run_vision_caption
    vision_root = output_root / "vision"
    output_dir = vision_root / "outputs"
    manifest_dir = output_root / "manifests"
    records_dir = output_root / "records"
    manifest_path = manifest_dir / "multimodal_vision_manifest.json"
    records_path = records_dir / "multimodal_vision_records.json"
    for path in (vision_root, output_dir, manifest_dir, records_dir):
        path.mkdir(parents=True, exist_ok=True)

    image_assets = collect_image_assets(assets_manifest, output_root=vision_root)
    if max_assets is not None:
        image_assets = image_assets[:max_assets]

    if manifest_path.exists() and records_path.exists() and max_assets is None:
        try:
            cached_manifest = json.loads(manifest_path.read_text())
            cached_rows = json.loads(records_path.read_text())
            model_match = str(cached_manifest.get("vision_model", "")) == str(vision_model)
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
                    "Reusing cached vision records (n_records={}) from {}",
                    len(cached_records),
                    records_path,
                )
                return cached_records, cached_manifest
        except Exception as exc:  # pragma: no cover - cache may be partial/corrupt
            logger.warning("Vision cache reuse failed; rebuilding records: {!r}", exc)

    rows: list[dict[str, Any]] = []
    records: list[MultimodalRecord] = []

    for item in image_assets:
        asset_id = str(item["asset_id"])
        image_path = Path(item["image_path"])
        vision_result = runner(image_path=image_path, model=vision_model, prompt=prompt)

        text = str(vision_result.get("text", "")).strip()
        output_file = output_dir / f"{asset_id.replace('::', '__')}.txt"
        output_file.write_text(text or "", encoding="utf-8")

        rows.append(
            {
                "asset_id": asset_id,
                "image_path": str(image_path),
                "output_text_path": str(output_file),
                "ok": bool(vision_result.get("ok", False)),
                "error": vision_result.get("error"),
            }
        )

        if not text:
            if strict_runtime_enabled():
                raise RuntimeError(f"Vision output empty in strict mode for asset={asset_id}")
            logger.warning("Vision output empty for asset {}", asset_id)
            continue

        records.append(
            MultimodalRecord(
                record_id=f"vision::{asset_id}",
                modality="vision",
                source_doc_id=str(item["source_doc_id"]),
                source_subset=str(item["source_subset"]),
                content_text=(
                    f"Vision analysis for legal asset {asset_id}.\n"
                    f"Original modality: {item['modality']}.\n"
                    f"Vision interpretation:\n{text}"
                ),
                asset_path=str(image_path),
                metadata={
                    "asset_id": asset_id,
                    "vision_model": vision_model,
                    "image_path": str(image_path),
                    "source_asset_path": str(item["asset_path"]),
                },
            )
        )

    manifest = {
        "vision_model": vision_model,
        "prompt": prompt.strip(),
        "n_assets_processed": len(image_assets),
        "n_records": len(records),
        "rows": rows,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    records_path.write_text(json.dumps([record.to_dict() for record in records], indent=2))

    logger.info("Built {} vision multimodal records -> {}", len(records), records_path)
    return records, manifest

"""Asset-to-image helpers for OCR and vision multimodal pipelines.

The multimodal tutorial generates a mix of PNG diagrams/charts and CSV tables.
OCR and vision models require image inputs, so CSV tables are rendered to PNG.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _safe_stem(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_").lower() or "asset"


def render_csv_to_image(
    csv_path: Path,
    output_path: Path,
    *,
    max_rows: int = 24,
    max_cols: int = 8,
) -> Path:
    """Render a CSV table into a PNG image for OCR/vision ingestion."""

    frame = pd.read_csv(csv_path)
    frame = frame.iloc[:max_rows, :max_cols].copy()
    frame = frame.fillna("")

    n_rows = max(len(frame), 1)
    fig_height = min(18.0, max(2.6, 0.42 * (n_rows + 2)))
    fig_width = min(20.0, max(6.0, 1.8 * max(len(frame.columns), 2)))

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    table = ax.table(
        cellText=frame.astype(str).values,
        colLabels=[str(col) for col in frame.columns],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _build_image_path(
    asset_id: str,
    asset_path: Path,
    render_dir: Path,
) -> Path:
    stem = _safe_stem(asset_id or asset_path.stem)
    return render_dir / f"{stem}.png"


def resolve_asset_to_image(
    asset_id: str,
    asset_path: Path,
    render_dir: Path,
) -> Path | None:
    """Resolve any multimodal asset path to an image path.

    - Existing image assets are passed through unchanged.
    - CSV tables are rendered to PNG under ``render_dir``.
    - Unsupported file types return ``None``.
    """

    ext = asset_path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return asset_path
    if ext == ".csv":
        image_path = _build_image_path(asset_id, asset_path, render_dir)
        return render_csv_to_image(asset_path, image_path)
    return None


def collect_image_assets(
    assets_manifest: dict[str, Any],
    *,
    output_root: Path,
) -> list[dict[str, Any]]:
    """Collect image-compatible multimodal assets for OCR/vision stages."""

    render_dir = output_root / "rendered_images"
    render_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for asset in assets_manifest.get("records", []):
        raw_path = asset.get("asset_path")
        if not raw_path:
            continue

        asset_path = Path(raw_path)
        if not asset_path.exists():
            logger.warning("Asset path does not exist, skipping image conversion: {}", asset_path)
            continue

        image_path = resolve_asset_to_image(
            asset_id=str(asset.get("asset_id", asset_path.stem)),
            asset_path=asset_path,
            render_dir=render_dir,
        )
        if image_path is None:
            continue

        rows.append(
            {
                "asset_id": str(asset.get("asset_id", asset_path.stem)),
                "asset_path": str(asset_path),
                "image_path": str(image_path),
                "source_doc_id": str(asset.get("source_doc_id", "corpus::all")),
                "source_subset": str(asset.get("source_subset", "mixed")),
                "modality": str(asset.get("modality", "diagram")),
                "content_text": str(asset.get("content_text", "")),
                "metadata": dict(asset.get("metadata", {})),
            }
        )

    logger.info("Prepared {} image assets for OCR/vision pipelines", len(rows))
    return rows

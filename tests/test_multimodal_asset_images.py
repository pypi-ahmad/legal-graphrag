"""Unit tests for multimodal asset-to-image conversion helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.multimodal_asset_images import collect_image_assets, resolve_asset_to_image


def test_resolve_asset_to_image_passthrough_for_png(tmp_path: Path):
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"fakepng")

    out = resolve_asset_to_image("chart::1", image_path, tmp_path / "rendered")
    assert out == image_path


def test_resolve_asset_to_image_renders_csv(tmp_path: Path):
    csv_path = tmp_path / "table.csv"
    pd.DataFrame({"col_a": [1, 2], "col_b": ["x", "y"]}).to_csv(csv_path, index=False)

    out = resolve_asset_to_image("table::sample", csv_path, tmp_path / "rendered")
    assert out is not None
    assert out.suffix == ".png"
    assert out.exists()


def test_collect_image_assets_handles_csv_and_png(tmp_path: Path):
    png_path = tmp_path / "asset1.png"
    png_path.write_bytes(b"fakepng")

    csv_path = tmp_path / "asset2.csv"
    pd.DataFrame({"a": [10, 20]}).to_csv(csv_path, index=False)

    manifest = {
        "records": [
            {
                "asset_id": "diagram::1",
                "asset_path": str(png_path),
                "source_doc_id": "doc1",
                "source_subset": "mixed",
                "modality": "diagram",
                "content_text": "diagram text",
            },
            {
                "asset_id": "table::1",
                "asset_path": str(csv_path),
                "source_doc_id": "doc2",
                "source_subset": "mixed",
                "modality": "table",
                "content_text": "table text",
            },
        ]
    }

    rows = collect_image_assets(manifest, output_root=tmp_path / "ocr")
    assert len(rows) == 2
    assert rows[0]["image_path"].endswith(".png")
    assert rows[1]["image_path"].endswith(".png")

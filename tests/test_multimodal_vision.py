"""Unit tests for qwen3.5 vision multimodal integration."""

from __future__ import annotations

from pathlib import Path

from src.multimodal_vision import build_vision_records


def test_build_vision_records_with_stub_runner(tmp_path: Path):
    image_path = tmp_path / "diagram.png"
    image_path.write_bytes(b"fakepng")

    manifest = {
        "records": [
            {
                "asset_id": "diagram::legal_relationship",
                "asset_path": str(image_path),
                "source_doc_id": "corpus::all",
                "source_subset": "mixed",
                "modality": "diagram",
                "content_text": "relationship diagram description",
            }
        ]
    }

    def stub_vision(*, image_path, model, prompt):
        del image_path, model, prompt
        return {
            "ok": True,
            "text": "The diagram links due process doctrine with several SCOTUS documents.",
        }

    records, vision_manifest = build_vision_records(
        assets_manifest=manifest,
        output_root=tmp_path / "multimodal",
        vision_model="qwen3.5:4b",
        vision_runner=stub_vision,
    )

    assert len(records) == 1
    assert records[0].modality == "vision"
    assert "due process doctrine" in records[0].content_text.lower()
    assert vision_manifest["n_records"] == 1

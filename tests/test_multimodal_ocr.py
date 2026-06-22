"""Unit tests for glm-ocr multimodal integration."""

from __future__ import annotations

from pathlib import Path

from src.multimodal_ocr import build_glm_ocr_cli_command, build_ocr_records


def test_build_glm_ocr_cli_command_includes_model_and_image():
    cmd = build_glm_ocr_cli_command(
        Path("/tmp/legal_chart.png"),
        model="glm-ocr:latest",
        prompt="Extract text.",
    )
    assert cmd[0:3] == ["ollama", "run", "glm-ocr:latest"]
    assert "/tmp/legal_chart.png" in cmd[3]


def test_build_ocr_records_with_stub_runner(tmp_path: Path):
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"fakepng")

    manifest = {
        "records": [
            {
                "asset_id": "chart::scotus",
                "asset_path": str(image_path),
                "source_doc_id": "corpus::all",
                "source_subset": "scotus",
                "modality": "diagram",
                "content_text": "chart description",
            }
        ]
    }

    def stub_runner(*, image_path, model, prompt):
        del image_path, model, prompt
        return {
            "ok": True,
            "text": "Civil Rights: 20; Due Process: 10",
            "raw_output": "Civil Rights: 20; Due Process: 10",
            "command": "ollama run glm-ocr:latest ...",
            "method": "cli",
        }

    records, ocr_manifest = build_ocr_records(
        assets_manifest=manifest,
        output_root=tmp_path / "multimodal",
        ocr_model="glm-ocr:latest",
        ocr_runner=stub_runner,
    )

    assert len(records) == 1
    assert records[0].modality == "ocr"
    assert "Civil Rights" in records[0].content_text
    assert ocr_manifest["n_records"] == 1

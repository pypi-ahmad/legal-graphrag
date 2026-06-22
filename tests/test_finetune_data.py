"""Unit tests for legal SFT data builders."""

from __future__ import annotations

from src.finetune_data import build_legal_sft_examples, split_examples, to_hf_dataset
from src.ingest import Chunk


def _chunk(chunk_id: str, source: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("::")[0],
        source=source,
        text=text,
        char_start=0,
        char_end=len(text),
        chunk_index=0,
    )


def test_build_legal_sft_examples_from_realistic_chunks():
    text = (
        "The Court considered whether due process protections applied in this matter. "
        "It reviewed the procedural history and statutory obligations. "
        "The judgment emphasized constitutional safeguards and fair notice. "
        "Accordingly, the case was remanded for further proceedings."
    )
    chunks = [
        _chunk("scotus_00001::chunk_00", "scotus", text),
        _chunk("eurlex_00001::chunk_00", "eurlex", text),
    ]

    examples = build_legal_sft_examples(chunks, max_examples=10, min_chunk_chars=120, seed=7)
    assert len(examples) == 2
    assert all(example.prompt for example in examples)
    assert all(example.completion for example in examples)
    assert all(len(example.to_messages()) == 2 for example in examples)


def test_split_examples_and_hf_conversion():
    text = (
        "This directive concerns consumer protection in digital contracts. "
        "Member States shall ensure transparent terms and clear remedies. "
        "The competent authorities may impose proportionate sanctions."
    )
    chunks = [_chunk(f"eurlex_{idx:05d}::chunk_00", "eurlex", text) for idx in range(8)]
    examples = build_legal_sft_examples(chunks, max_examples=8, min_chunk_chars=80, seed=42)
    train_rows, eval_rows = split_examples(examples, train_ratio=0.75, seed=42)
    assert len(train_rows) + len(eval_rows) == len(examples)
    assert len(train_rows) >= len(eval_rows)

    dataset = to_hf_dataset(train_rows)
    assert len(dataset) == len(train_rows)
    assert "messages" in dataset.column_names

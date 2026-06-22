"""
tests/test_ingest.py — Unit tests for the data loader and chunker.

Run:  python -m pytest tests/ -v
"""
from __future__ import annotations

import pytest

from src.config import DEFAULT_CONFIG, ChunkingConfig
from src.ingest import Chunk, Document, clean_legal_text, _char_chunks


# ── Text cleaning ──────────────────────────────────────────────────────────

def test_clean_strips_whitespace():
    assert clean_legal_text("  hello   world  ") == "hello world"


def test_clean_removes_page_numbers():
    assert "[Page 12]" not in clean_legal_text("foo [Page 12] bar")


def test_clean_preserves_case():
    # Capitalisation is meaningful in legal text
    assert clean_legal_text("The Court held that") == "The Court held that"


def test_clean_handles_empty():
    assert clean_legal_text("   ") == ""


# ── Chunking ──────────────────────────────────────────────────────────────

def test_char_chunks_basic():
    chunks = list(_char_chunks("a" * 1000, size=400, overlap=50))
    assert len(chunks) >= 2
    for start, end, text in chunks:
        assert end > start
        assert text


def test_char_chunks_drops_tiny_tails():
    chunks = list(_char_chunks("a" * 1000, size=900, overlap=50))
    # 1000 - 900 = 100 chars left, which is >= 50 -> kept
    assert len(chunks) == 2


def test_char_chunks_overlap_is_correct():
    # 250 chars, step=80, so chunks at [0,100), [80,180), [160,250)
    text = "a" * 250
    chunks = list(_char_chunks(text, size=100, overlap=20))
    assert chunks[0] == (0, 100, text[0:100])
    assert chunks[1] == (80, 180, text[80:180])
    assert chunks[2] == (160, 250, text[160:250])


def test_char_chunks_short_text():
    chunks = list(_char_chunks("short", size=100, overlap=10))
    assert len(chunks) == 1
    assert chunks[0] == (0, 5, "short")


def test_char_chunks_rejects_bad_overlap():
    with pytest.raises(ValueError):
        list(_char_chunks("text", size=10, overlap=10))
    with pytest.raises(ValueError):
        list(_char_chunks("text", size=10, overlap=20))


def test_char_chunks_rejects_zero_size():
    with pytest.raises(ValueError):
        list(_char_chunks("text", size=0, overlap=0))


# ── Data classes ──────────────────────────────────────────────────────────

def test_document_to_dict():
    d = Document(doc_id="x", source="scotus", text="t", labels=[1], label_names=["A"])
    dd = d.to_dict()
    assert dd["doc_id"] == "x"
    assert dd["labels"] == [1]
    assert dd["label_names"] == ["A"]


def test_chunk_to_dict():
    c = Chunk(
        chunk_id="x::chunk_0", doc_id="x", source="scotus",
        text="t", char_start=0, char_end=1, chunk_index=0,
    )
    cd = c.to_dict()
    assert cd["doc_id"] == "x"
    assert cd["chunk_index"] == 0

"""Dataset builders for optional legal adapter fine-tuning.

This module intentionally uses only real corpus text from lex_glue chunks.
No synthetic QA labels are generated. We build continuation-style
instruction examples to adapt legal-domain fluency.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from datasets import Dataset

from src.ingest import Chunk


LEGAL_CONTINUATION_PROMPT = """\
You are adapting to legal-domain writing style.
Continue the passage faithfully and coherently.
Do not invent facts beyond the passage trajectory.

Passage prefix:
{prefix}

Continuation:
"""


@dataclass(frozen=True)
class LegalSFTExample:
    """One legal continuation example for SFT."""

    example_id: str
    source_subset: str
    doc_id: str
    chunk_id: str
    prompt: str
    completion: str

    def to_messages(self) -> list[dict[str, str]]:
        """Return conversational format accepted by TRL SFTTrainer."""

        return [
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": self.completion},
        ]

    def to_record(self) -> dict:
        """Serialize to dict for Hugging Face Dataset."""

        return {
            "example_id": self.example_id,
            "source_subset": self.source_subset,
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "prompt": self.prompt,
            "completion": self.completion,
            "messages": self.to_messages(),
        }


def _sentence_split(text: str) -> list[str]:
    """Split text into coarse legal sentences."""

    pieces = re.split(r"(?<=[\.\!\?;:])\s+", text.strip())
    return [piece.strip() for piece in pieces if piece and piece.strip()]


def _prefix_suffix(text: str) -> tuple[str, str] | None:
    """Create a prefix/suffix pair from one chunk."""

    sentences = _sentence_split(text)
    if len(sentences) >= 4:
        cut = max(2, int(len(sentences) * 0.65))
        prefix = " ".join(sentences[:cut]).strip()
        suffix = " ".join(sentences[cut:]).strip()
    else:
        cut_char = int(len(text) * 0.65)
        prefix = text[:cut_char].strip()
        suffix = text[cut_char:].strip()

    # Keep strong minimums for long chunks, but relax for shorter legal chunks
    # so unit tests and low-length edge cases still produce valid examples.
    if len(text) >= 320:
        min_prefix, min_suffix = 120, 80
    else:
        min_prefix = max(40, int(len(text) * 0.25))
        min_suffix = max(30, int(len(text) * 0.20))

    if len(prefix) < min_prefix or len(suffix) < min_suffix:
        return None
    return prefix, suffix


def build_legal_sft_examples(
    chunks: list[Chunk],
    *,
    max_examples: int,
    min_chunk_chars: int = 220,
    seed: int = 42,
) -> list[LegalSFTExample]:
    """Build continuation-style SFT examples from real legal chunks.

    Args:
        chunks: Corpus chunks from SCOTUS + EUR-Lex.
        max_examples: Maximum number of examples to produce.
        min_chunk_chars: Minimum chunk length to be eligible.
        seed: Sampling seed.

    Returns:
        Deterministically sampled SFT examples.
    """

    eligible = [chunk for chunk in chunks if len(chunk.text.strip()) >= min_chunk_chars]
    rng = random.Random(seed)
    rng.shuffle(eligible)

    rows: list[LegalSFTExample] = []
    for idx, chunk in enumerate(eligible, start=1):
        ps = _prefix_suffix(chunk.text)
        if ps is None:
            continue

        prefix, suffix = ps
        prompt = LEGAL_CONTINUATION_PROMPT.format(prefix=prefix)
        rows.append(
            LegalSFTExample(
                example_id=f"sft_{idx:06d}",
                source_subset=chunk.source,
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                prompt=prompt,
                completion=suffix,
            )
        )
        if len(rows) >= max_examples:
            break

    return rows


def split_examples(
    examples: list[LegalSFTExample],
    *,
    train_ratio: float = 0.95,
    seed: int = 42,
) -> tuple[list[LegalSFTExample], list[LegalSFTExample]]:
    """Split examples into train/eval with deterministic shuffling."""

    if not 0.5 <= train_ratio < 1.0:
        raise ValueError("`train_ratio` must be in [0.5, 1.0)")

    rows = list(examples)
    rng = random.Random(seed)
    rng.shuffle(rows)
    split_idx = int(len(rows) * train_ratio)
    return rows[:split_idx], rows[split_idx:]


def to_hf_dataset(examples: list[LegalSFTExample]) -> Dataset:
    """Convert SFT examples to Hugging Face Dataset."""

    return Dataset.from_list([example.to_record() for example in examples])

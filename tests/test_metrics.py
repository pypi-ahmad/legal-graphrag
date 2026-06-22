"""
tests/test_metrics.py — Unit tests for the retrieval and generation metrics.

Run:  python -m pytest tests/ -v
"""
from __future__ import annotations

import math

import pytest

from src.evaluator import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    mrr,
    ndcg_at_k,
    exact_match,
)


# ── Precision@K ──────────────────────────────────────────────────────────────

def test_precision_at_k_perfect():
    assert precision_at_k(["a", "b"], ["a", "b"], k=2) == 1.0


def test_precision_at_k_partial():
    assert precision_at_k(["a", "x"], ["a", "b"], k=2) == 0.5


def test_precision_at_k_zero():
    assert precision_at_k(["x", "y"], ["a", "b"], k=2) == 0.0


def test_precision_at_k_handles_k_zero():
    assert precision_at_k(["a"], ["a"], k=0) == 0.0


def test_precision_at_k_ignores_beyond_k():
    # only first k counted
    assert precision_at_k(["a", "b", "c"], ["a", "b", "c"], k=2) == 1.0


# ── Recall@K ────────────────────────────────────────────────────────────────

def test_recall_at_k_perfect():
    assert recall_at_k(["a", "b", "c"], ["a"], k=3) == 1.0


def test_recall_at_k_partial():
    assert recall_at_k(["a", "x"], ["a", "b"], k=2) == 0.5


def test_recall_at_k_empty_relevant():
    assert recall_at_k(["a", "b"], [], k=2) == 0.0


# ── F1@K ───────────────────────────────────────────────────────────────────

def test_f1_at_k_balanced():
    # 1 hit out of 2 retrieved, 1 out of 2 relevant -> p=0.5, r=0.5, f1=0.5
    assert f1_at_k(["a", "x"], ["a", "b"], k=2) == pytest.approx(0.5)


def test_f1_at_k_zero_when_no_overlap():
    assert f1_at_k(["x"], ["a"], k=1) == 0.0


# ── MRR ────────────────────────────────────────────────────────────────────

def test_mrr_first_rank():
    assert mrr(["a", "b"], ["a", "c"]) == 1.0


def test_mrr_second_rank():
    assert mrr(["x", "a"], ["a", "c"]) == pytest.approx(0.5)


def test_mrr_no_hit():
    assert mrr(["x", "y"], ["a", "b"]) == 0.0


# ── NDCG@K ─────────────────────────────────────────────────────────────────

def test_ndcg_perfect():
    # All relevant docs at the top
    assert ndcg_at_k(["a", "b"], ["a", "b"], k=2) == pytest.approx(1.0)


def test_ndcg_zero():
    assert ndcg_at_k(["x", "y"], ["a", "b"], k=2) == 0.0


def test_ndcg_position_sensitive():
    # Relevant doc at rank 2 vs rank 1 — should be lower
    high = ndcg_at_k(["a", "x"], ["a"], k=2)
    low = ndcg_at_k(["x", "a"], ["a"], k=2)
    assert high > low


def test_ndcg_k_equals_zero_returns_zero():
    # Degenerate case: k=0, no docs
    assert ndcg_at_k([], ["a"], k=0) == 0.0


# ── Exact Match ─────────────────────────────────────────────────────────────

def test_exact_match_true():
    assert exact_match("The Court held X", "the court held X") == 1.0


def test_exact_match_false():
    assert exact_match("The Court held X", "The Court held Y") == 0.0


def test_exact_match_strips_punct():
    assert exact_match("Brown v. Board!", "brown v board") == 1.0

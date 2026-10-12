"""
Tests for the paired within-subject tests that carry the S2 C8d verdict.

The claim these support is "the EMG-clean and EMG-dirty halves do / do not
differ", on 10 subjects who each supply both halves. Getting the exactness
claim right matters: the report states the p-value is exact rather than
sampled, and that has to be true.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.paired import (  # noqa: E402
    MAX_EXHAUSTIVE, equivalence_note, paired_comparison, sign_flip_test,
)


# ── exactness ───────────────────────────────────────────────────────────────

def test_ten_subjects_is_exhaustive_with_1024_assignments():
    """The headline claim: 10 subjects -> 2^10 sign vectors, enumerated."""
    r = sign_flip_test(np.arange(1.0, 11.0))
    assert r["exhaustive"] is True
    assert r["n_assignments"] == 1024


def test_beyond_the_limit_falls_back_to_sampling_and_says_so():
    r = sign_flip_test(np.random.default_rng(0).normal(size=MAX_EXHAUSTIVE + 1),
                       n_perm=2000)
    assert r["exhaustive"] is False
    assert r["n_assignments"] == 2000


def test_null_distribution_is_symmetric_about_zero():
    """Sign-flipping is symmetric, so the null mean must be 0 by construction."""
    r = sign_flip_test([0.3, -0.1, 0.05, 0.2, -0.4])
    assert r["null_mean"] == pytest.approx(0.0, abs=1e-12)
    assert r["null_q025"] == pytest.approx(-r["null_q975"], abs=1e-12)


def test_smallest_attainable_p_is_two_over_2n():
    """
    With all differences the same sign, only the all-+1 and all--1 assignments
    are as extreme as observed, so the exact two-sided p is 2/2^n. For n=10
    that is 2/1024 = 0.001953 — the floor this design can reach. Worth pinning:
    it tells us the test CAN reach significance at n=10, which a reader will
    reasonably wonder about.
    """
    r = sign_flip_test([0.05] * 10)
    assert r["p"] == pytest.approx(2 / 1024)


def test_all_zero_differences_give_p_one():
    r = sign_flip_test([0.0] * 8)
    assert r["p"] == pytest.approx(1.0)


def test_one_sided_alternatives_are_half_the_two_sided_when_consistent():
    d = [0.05] * 10
    assert sign_flip_test(d, alternative="greater")["p"] == pytest.approx(1 / 1024)
    assert sign_flip_test(d, alternative="less")["p"] == pytest.approx(1.0)


# ── the paired wrapper ──────────────────────────────────────────────────────

def test_misaligned_vectors_raise_rather_than_truncate():
    """A silent zip() would compare different subjects and still emit a p."""
    with pytest.raises(ValueError):
        paired_comparison([0.3, 0.4, 0.5], [0.3, 0.4])


def test_identical_vectors_give_no_difference_and_support_equivalence():
    v = [0.30, 0.35, 0.28, 0.41, 0.33, 0.29, 0.38, 0.31, 0.36, 0.27]
    r = paired_comparison(v, v, labels=("clean", "dirty"))
    assert r["mean_diff"] == pytest.approx(0.0)
    assert r["sign_flip"]["p"] == pytest.approx(1.0)
    assert "equivalence" in equivalence_note(r)


def test_large_consistent_gap_is_detected_and_directed():
    clean = [0.26, 0.25, 0.27, 0.24, 0.26, 0.25, 0.28, 0.24, 0.26, 0.25]
    dirty = [0.36, 0.35, 0.37, 0.34, 0.36, 0.35, 0.38, 0.34, 0.36, 0.35]
    r = paired_comparison(clean, dirty, labels=("clean", "dirty"))
    assert r["mean_diff"] == pytest.approx(-0.10, abs=1e-9)
    assert r["sign_flip"]["p"] == pytest.approx(2 / 1024)
    assert r["n_negative"] == 10
    assert "dirty > clean" in equivalence_note(r)


def test_wide_ci_is_reported_inconclusive_not_equivalent():
    rng = np.random.default_rng(3)
    clean = 0.30 + rng.normal(0, 0.09, 10)
    dirty = 0.30 + rng.normal(0, 0.09, 10)
    r = paired_comparison(clean, dirty, labels=("clean", "dirty"))
    note = equivalence_note(r, rope=0.005)
    assert "inconclusive" in note


def test_ci_brackets_the_mean_difference():
    clean = [0.34, 0.31, 0.29, 0.38, 0.33, 0.30, 0.35, 0.32, 0.36, 0.28]
    dirty = [0.30, 0.29, 0.31, 0.33, 0.30, 0.28, 0.32, 0.30, 0.31, 0.27]
    r = paired_comparison(clean, dirty, labels=("clean", "dirty"))
    assert r["diff_ci95_lo"] <= r["mean_diff"] <= r["diff_ci95_hi"]
    assert r["n"] == 10
    assert len(r["per_subject_diff"]) == 10

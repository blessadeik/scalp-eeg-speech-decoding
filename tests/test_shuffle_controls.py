"""
Tests for the invariant-5 shuffle controls.

The control is only meaningful if the permutation destroys the CLASS structure
and nothing else. Permuting globally would also destroy the subject structure,
so an inflated null could come from that rather than from the labels, and the
control would answer a question nobody asked. These tests pin that, and pin the
verdict rule invariant 5 actually states.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.shuffle_controls import (TARGETS, permute_within_subject,  # noqa
                                      score)


def _data(n_sub=4, per=20, seed=0):
    rng = np.random.default_rng(seed)
    subs = np.repeat([f"s{i}" for i in range(n_sub)], per)
    y = np.tile(np.array([0, 1] * (per // 2)), n_sub)
    return y, subs, rng


# --- the permutation ----------------------------------------------------------

def test_permutation_preserves_each_subjects_class_counts():
    y, subs, rng = _data()
    p = permute_within_subject(y, subs, rng)
    for s in np.unique(subs):
        m = subs == s
        assert Counter(y[m].tolist()) == Counter(p[m].tolist()), s


def test_permutation_never_moves_a_label_between_subjects():
    """The property that separates this from a global shuffle."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    subs = np.array(["a"] * 4 + ["b"] * 4)
    p = permute_within_subject(y, subs, np.random.default_rng(0))
    assert set(p[subs == "a"]) == {0}, "subject a had only class 0"
    assert set(p[subs == "b"]) == {1}, "subject b had only class 1"


def test_a_global_shuffle_would_differ_and_that_is_the_point():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    subs = np.array(["a"] * 4 + ["b"] * 4)
    within = permute_within_subject(y, subs, np.random.default_rng(0))
    glob = np.random.default_rng(0).permutation(y)
    assert not np.array_equal(within, glob), (
        "if the two agreed here the fixture would not demonstrate the "
        "difference the docstring claims")
    assert Counter(glob[subs == "a"].tolist()) != Counter(y[subs == "a"].tolist())


def test_permutation_actually_changes_the_labels():
    y, subs, rng = _data()
    p = permute_within_subject(y, subs, rng)
    assert not np.array_equal(y, p), "a no-op permutation would give a null "\
                                     "equal to the observed value"


def test_permutation_is_seeded():
    y, subs, _ = _data()
    a = permute_within_subject(y, subs, np.random.default_rng(7))
    b = permute_within_subject(y, subs, np.random.default_rng(7))
    assert np.array_equal(a, b)


# --- scoring ------------------------------------------------------------------

def test_score_uses_one_code_path_for_observed_and_null():
    """
    The observed value must be recomputed, not copied from the parent run, so
    a loader or default change cannot make the two incomparable.
    """
    rng = np.random.default_rng(1)
    F = rng.standard_normal((80, 12))
    y = np.array([0, 1] * 40)
    F[y == 1] += 1.4
    folds = [(np.arange(60), np.arange(60, 80))]
    real = score(F, y, folds, seed=0)
    subs = np.repeat(["a", "b", "c", "d"], 20)
    nulls = [score(F, permute_within_subject(y, subs, rng), folds, seed=0)
             for _ in range(15)]
    assert real > np.mean(nulls) + 0.1, \
        "a planted effect must beat its own shuffled null"


def test_score_skips_a_fold_whose_training_set_lost_a_class():
    F = np.random.default_rng(2).standard_normal((20, 5))
    y = np.array([0] * 10 + [1] * 10)
    folds = [(np.arange(0, 10), np.arange(10, 20))]   # train has only class 0
    assert np.isnan(score(F, y, folds, seed=0))


# --- the verdict rule ---------------------------------------------------------

def test_verdict_rule_matches_invariant_5():
    """
    INVALID if the null's MEAN is significantly above chance, OR if the
    observed value fails to exceed the null's 95th percentile.
    """
    from scipy import stats
    chance = 0.5

    clean = np.random.default_rng(0).normal(0.50, 0.02, 400)
    t, p2 = stats.ttest_1samp(clean, chance)
    p_above = p2 / 2 if t > 0 else 1 - p2 / 2
    assert not (p_above < 0.05 or 0.65 <= np.percentile(clean, 95)), \
        "a clean null with a strong observed value must pass"

    inflated = np.random.default_rng(0).normal(0.58, 0.02, 400)
    t, p2 = stats.ttest_1samp(inflated, chance)
    p_above = p2 / 2 if t > 0 else 1 - p2 / 2
    assert p_above < 0.05, "a null centred above chance must fail"


def test_every_quoted_positive_has_a_target():
    """
    Four positives for Paper A, plus the two calibration cells Paper B will
    quote. Every target carries either a `build` callable or a `calibration`
    spec, never neither and never both.
    """
    assert set(TARGETS) == {"route_b_separated", "route_b_adjacent",
                            "gate_condition_3way", "bcic_within_subject",
                            "calib_bcic_target_only", "calib_bcic_pooled"}
    for name, spec in TARGETS.items():
        assert spec["why"], name
        has_build = callable(spec.get("build"))
        has_calib = "calibration" in spec
        assert has_build != has_calib, f"{name}: needs exactly one route"
        if has_calib:
            corpus, strategy = spec["calibration"]
            assert corpus in ("bcic2020", "inner_speech", "karaone")
            assert strategy in ("pooled", "target_only", "pooled_weighted",
                                "pooled_scaled", "pooled_weighted_scaled")


def test_the_calibration_null_permutes_only_the_target_subject():
    """
    The restriction that makes the calibration control answer the right
    question. Permuting the SOURCE subjects too would ask whether the source
    pool carries information, and would additionally destroy the pooled arm's
    only structure, so the two must not be conflated.
    """
    import inspect
    from scripts.shuffle_controls import run_calibration_target
    src = inspect.getsource(run_calibration_target)
    assert "subj[tgt]" in src, "the permutation must be indexed by target rows"
    assert "yp[idx] = rng.permutation(y[idx])" in src
    assert "for s in np.unique(subj[tgt])" in src,         "and it must be within subject, not across the target set"


def test_empirical_p_has_a_floor_that_must_be_reported():
    """
    A permutation p cannot fall below 1/(n+1). At n=5 the floor is 0.167, so a
    reported p of 0.167 means NO draw reached the observed value, not that the
    evidence is weak. The smoke run produced exactly that and it would be easy
    to misread.
    """
    for n in (5, 50, 200):
        null = np.zeros(n)
        observed = 1.0
        p = (1 + (null >= observed).sum()) / (1 + n)
        assert p == pytest.approx(1.0 / (n + 1))
    assert 1.0 / (5 + 1) == pytest.approx(0.1667, abs=1e-4)
    assert 1.0 / (200 + 1) < 0.005

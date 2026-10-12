"""
The group-level permutation test (item 1.20) and pooled metrics (item 1.19).

WHY THESE ARE TESTED RATHER THAN TRUSTED. Both go straight into Table 3, the
content table the paper's central claim rests on, and both are easy to get
subtly wrong in ways that produce plausible numbers. A permutation p-value that
can reach exactly zero is wrong. A macro-F1 averaged over folds instead of
computed from the pooled confusion matrix is wrong by an amount that depends on
how the classes fall across folds, which is invisible by inspection.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.stats import (  # noqa: E402
    group_test, pooled_metrics_from_folds, sign_flip_permutation,
)


# ── the permutation test ────────────────────────────────────────────────────

def test_exhaustive_below_the_cap_and_sampled_above_it():
    """At these subject counts the null is enumerated, so p is exact. The
    function must say which it did rather than leave a reader guessing."""
    r = sign_flip_permutation([0.3] * 12, 0.25)
    assert r["exact"] is True and r["n_perm"] == 2 ** 12
    r2 = sign_flip_permutation([0.3] * 25, 0.25, max_exact=20, n_perm=5000)
    assert r2["exact"] is False and r2["n_perm"] == 5000


def test_p_can_never_be_exactly_zero():
    """The observed sign assignment is itself one of the permutations, so the
    +1 correction is required and a p of 0 would be a reporting error.

    With every departure equal and positive, exactly ONE of the 2^n assignments
    attains the observed mean, so the attainable floor at n = 10 is
    (1 + 1) / (1024 + 1), not 1 / 1025. Both the numerator and the denominator
    carry the +1.
    """
    r = sign_flip_permutation([1.0] * 10, 0.25)
    assert r["p"] > 0
    assert r["p"] == pytest.approx(2.0 / (2 ** 10 + 1), rel=1e-9)


def test_all_at_chance_and_all_below_chance_give_p_one():
    assert sign_flip_permutation([0.25] * 10, 0.25)["p"] == pytest.approx(1.0)
    assert sign_flip_permutation([0.20] * 10, 0.25)["p"] == pytest.approx(1.0)


def test_it_is_one_sided():
    """A uniformly negative departure must not be significant. A two-sided test
    would flag it, and would flag a decoder performing BELOW chance as a
    finding."""
    assert sign_flip_permutation([0.10] * 10, 0.25)["p"] > 0.9


def test_null_is_centred_on_zero():
    r = sign_flip_permutation([0.31, 0.22, 0.28, 0.19, 0.27, 0.33, 0.21], 0.25)
    assert abs(r["null_mean"]) < 1e-12


def test_it_agrees_with_wilcoxon_on_a_real_pattern():
    """Not identical to Wilcoxon by construction: this conditions on the
    magnitudes and Wilcoxon ranks them. They should nonetheless land close on
    real data, and a large divergence means one of them is misapplied."""
    accs = [0.33, 0.33, 0.26, 0.22, 0.26, 0.30, 0.25, 0.29, 0.24, 0.22]
    p_perm = sign_flip_permutation(accs, 0.25)["p"]
    p_wilcox = group_test(accs, 0.25)["wilcoxon_p"]
    assert abs(p_perm - p_wilcox) < 0.05
    assert p_perm > 0.05 and p_wilcox > 0.05      # this cell is NOT significant


def test_a_subject_exactly_at_chance_is_retained_not_dropped():
    """It contributes |d| = 0 under every sign assignment. Dropping it would
    shrink n and make the test look more powerful than it is."""
    assert sign_flip_permutation([0.30, 0.30, 0.25], 0.25)["n"] == 3


def test_empty_input_does_not_raise():
    r = sign_flip_permutation([], 0.25)
    assert r["n"] == 0 and np.isnan(r["p"])


# ── pooled metrics ──────────────────────────────────────────────────────────

def _run(folds):
    return {"folds": folds}


def test_confusion_matrices_are_summed_per_subject_not_averaged():
    """Two folds of one subject, each perfect on a different single class.
    Averaging fold macro-F1 gives a value from two degenerate matrices;
    summing first gives the balanced 2-class matrix the subject actually has.
    """
    r = _run([
        {"fold_id": "sub-01/blk0", "confusion": [[10, 0], [10, 0]]},
        {"fold_id": "sub-01/blk1", "confusion": [[0, 10], [0, 10]]},
    ])
    m = pooled_metrics_from_folds(r)
    assert len(m["accuracy"]) == 1                       # one SUBJECT, not two
    assert m["accuracy"][0] == pytest.approx(0.5)
    assert m["balanced_accuracy"][0] == pytest.approx(0.5)


def test_balanced_accuracy_exposes_a_majority_class_decoder():
    """The case the referee asked about: 90/10 imbalance, predict the majority
    always. Accuracy flatters it at 0.9; balanced accuracy reports 0.5."""
    m = pooled_metrics_from_folds(_run([
        {"fold_id": "s1", "confusion": [[90, 0], [10, 0]]}]))
    assert m["accuracy"][0] == pytest.approx(0.9)
    assert m["balanced_accuracy"][0] == pytest.approx(0.5)
    assert m["macro_f1"][0] < 0.5


def test_perfect_and_chance_matrices():
    perfect = pooled_metrics_from_folds(_run([
        {"fold_id": "s1", "confusion": [[10, 0], [0, 10]]}]))
    assert perfect["accuracy"][0] == pytest.approx(1.0)
    assert perfect["macro_f1"][0] == pytest.approx(1.0)
    chance = pooled_metrics_from_folds(_run([
        {"fold_id": "s1", "confusion": [[5, 5], [5, 5]]}]))
    assert chance["balanced_accuracy"][0] == pytest.approx(0.5)


def test_a_degenerate_matrix_is_skipped_not_averaged_in():
    """One logged run carries a single pooled fold whose counts all sit in one
    TRUE row. Balanced accuracy and macro-F1 from it are meaningless, so the
    subject is dropped rather than contributing a misleading value."""
    m = pooled_metrics_from_folds(_run([
        {"fold_id": "pooled", "confusion": [[1000, 0, 0], [0, 0, 0], [0, 0, 0]]}]))
    assert m["accuracy"] == [] and m["macro_f1"] == []


def test_missing_confusion_is_tolerated():
    m = pooled_metrics_from_folds(_run([{"fold_id": "s1", "accuracy": 0.5}]))
    assert m["accuracy"] == []


def test_it_reproduces_the_loggers_own_macro_f1():
    """The strongest check available: the logger already wrote macro_f1 per
    fold. On a single-fold subject the pooled value must equal it exactly."""
    conf = [[7, 2, 1], [1, 6, 3], [2, 2, 6]]
    M = np.asarray(conf, dtype=float)
    sup, pred, tp = M.sum(1), M.sum(0), np.diag(M)
    rec, prec = tp / sup, tp / pred
    expected = float((2 * prec * rec / (prec + rec)).mean())
    m = pooled_metrics_from_folds(_run([{"fold_id": "s1", "confusion": conf}]))
    assert m["macro_f1"][0] == pytest.approx(expected)

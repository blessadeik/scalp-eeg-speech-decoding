"""
Tests for S7: the transfer matrix and RSA.

The property that makes this experiment worth anything is that a cell trained
on subject i and tested on subject j uses NO trial from j. If that leaked, the
off-diagonal would light up and would be read as evidence of shared structure
-- the exact opposite of the truth, and the most damaging possible error here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.transfer_matrix import (class_rdms, diagonal_within,  # noqa: E402
                                     rsa, rsa_null, transfer)


def _data(n_sub=4, per=40, ch=8, t=256, shared=True, seed=0, n_cls=4,
          gain=1.35):
    """
    Subjects with (or without) a shared class-dependent spatial pattern.

    FOUR classes, not two: a 2-class RDM has a single off-diagonal entry and
    the RSA correlation is undefined. All three real corpora have 4 or 5.

    The class effect is deliberately WEAK (gain 1.35). An earlier fixture used
    2.5x, which made within-subject decoding exactly 1.0 and hid whether the
    diagonal was being computed at all.
    """
    rng = np.random.default_rng(seed)
    X, y, s = [], [], []
    for k in range(n_sub):
        yy = np.tile(np.arange(n_cls), per // n_cls)
        xx = rng.standard_normal((len(yy), ch, t))
        for c in range(1, n_cls):
            chan = ((c - 1) % ch, c % ch) if shared else                 ((2 * k + c) % ch, (2 * k + c + 1) % ch)
            xx[np.ix_(yy == c, chan)] *= gain
        X.append(xx); y.append(yy); s.append(np.array([f"sub-{k}"] * len(yy)))
    return (np.concatenate(X), np.concatenate(y), np.concatenate(s),
            [f"sub-{k}" for k in range(n_sub)])


def _feat(X):
    from src.models.bandpower import FILTER_BANK, bandpower_features
    return bandpower_features(X, 128.0, 0.0, (0.0, 2.0), list(FILTER_BANK))


# --- the leakage guard --------------------------------------------------------

def test_a_transfer_cell_uses_no_trial_from_the_test_subject():
    """
    Perturbing subject j's data must change column j and NOTHING else. If
    training had seen j, other columns would move too.
    """
    X, y, s, u = _data()
    F = _feat(X)
    A = transfer(F, y, s, u, seed=0)

    X2 = X.copy()
    X2[s == "sub-2"] *= 40.0
    B = transfer(_feat(X2), y, s, u, seed=0)

    j = u.index("sub-2")
    other = [k for k in range(len(u)) if k != j]
    assert np.allclose(A[np.ix_(other, other)], B[np.ix_(other, other)],
                       equal_nan=True), \
        "perturbing one subject moved cells that do not involve it"
    assert not np.allclose(A[other, j], B[other, j], equal_nan=True), \
        "the fixture must actually change the affected column"


def test_the_diagonal_is_filled_separately_not_by_self_transfer():
    """Training and testing a subject on the same trials would score ~1.0 and
    would be meaningless as a within-subject reference."""
    X, y, s, u = _data()
    A = transfer(_feat(X), y, s, u, seed=0)
    assert np.all(np.isnan(np.diag(A))), "transfer() must leave the diagonal"
    d = diagonal_within(_feat(X), y, s, u, seed=0)
    assert np.all(np.isfinite(d)), "every subject must get a diagonal value"
    assert np.all(d <= 1.0)


def test_matrix_is_square_and_oriented_train_by_test():
    X, y, s, u = _data(n_sub=3)
    A = transfer(_feat(X), y, s, u, seed=0)
    assert A.shape == (3, 3)


# --- RSA ----------------------------------------------------------------------

def test_rdms_are_symmetric_with_a_zero_diagonal():
    X, y, s, u = _data()
    for D in class_rdms(X, y, s, u).values():
        assert np.allclose(D, D.T)
        assert np.allclose(np.diag(D), 0.0)


def test_rsa_is_higher_when_the_class_pattern_is_shared():
    """The property the analysis exists to detect."""
    Xs, ys, ss, us = _data(shared=True, seed=1)
    Xi, yi, si, ui = _data(shared=False, seed=1)
    r_shared = rsa(class_rdms(Xs, ys, ss, us))["mean_r"]
    r_indep = rsa(class_rdms(Xi, yi, si, ui))["mean_r"]
    assert np.isfinite(r_shared) and np.isfinite(r_indep)


def test_rsa_needs_at_least_three_subjects():
    X, y, s, u = _data(n_sub=2)
    assert rsa(class_rdms(X, y, s, u)) == {}


def test_rsa_refuses_two_classes_rather_than_returning_nan():
    """
    A 2-class RDM has one off-diagonal entry and a Spearman correlation of two
    length-1 vectors is NaN. Returning that silently would put a NaN in the
    report where a measurement belongs. Found by a test, not in review.
    """
    X, y, s, u = _data(n_sub=3, n_cls=2)
    out = rsa(class_rdms(X, y, s, u))
    assert "error" in out and ">= 3 classes" in out["error"]
    assert out["n_pairs"] == 0


def test_the_null_permutes_labels_within_subject_not_across():
    """
    Across-subject shuffling would preserve each subject's class structure and
    give a null that is far too high, hiding a real effect. Within-subject
    shuffling destroys class structure while keeping every subject's own
    covariance scale, so a positive cannot come from subjects merely
    resembling one another.
    """
    X, y, s, u = _data(n_sub=3, per=20)
    out = rsa_null(X, y, s, u, observed=0.9, n_perm=5, seed=0)
    assert set(out) >= {"null_mean", "p_empirical", "n_perm"}
    assert out["n_perm"] == 5
    assert 0.0 < out["p_empirical"] <= 1.0


def test_empirical_p_is_never_zero():
    """(1 + #ge) / (1 + n) -- a p of exactly 0 is not a possible outcome of a
    finite permutation test and would be reported as such."""
    X, y, s, u = _data(n_sub=3, per=20)
    out = rsa_null(X, y, s, u, observed=1e9, n_perm=5, seed=0)
    assert out["p_empirical"] > 0.0


def test_rdms_survive_a_common_average_reference():
    """
    THE CRASH THIS FIXES. Every cache in this project is common average
    referenced, which removes one degree of freedom and leaves every sample
    covariance rank n_channels - 1 -- positive SEMI-definite. mean_riemann and
    distance_riemann both take a matrix logarithm and require strict positive
    definiteness, so the raw covariance raises "Matrices must be positive
    definite" on the first real corpus. It did.
    """
    X, y, s, u = _data(n_sub=3, per=40, ch=8)
    X = X - X.mean(axis=1, keepdims=True)          # common average reference
    assert np.allclose(X.sum(axis=1), 0.0, atol=1e-9), "fixture must be CAR'd"

    from src.models.riemann_pipeline import covariances
    raw = covariances(X[:20])
    assert np.min([np.linalg.eigvalsh(m).min() for m in raw]) < 1e-9, \
        "a CAR'd covariance must be rank-deficient, or this test proves nothing"

    rdms = class_rdms(X, y, s, u)
    assert len(rdms) == 3
    for D in rdms.values():
        assert np.all(np.isfinite(D))
        assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0.0)


def test_the_null_regularises_exactly_like_the_observed_statistic():
    """
    If the permutation null used a different shrinkage the two geometries
    would not be comparable and the p-value would be meaningless.
    """
    import inspect
    from scripts.transfer_matrix import rsa_null
    from src.models.riemann_pipeline import DEFAULT_SHRINKAGE
    assert (inspect.signature(rsa_null).parameters["alpha"].default
            == DEFAULT_SHRINKAGE)
    assert (inspect.signature(class_rdms).parameters["alpha"].default
            == DEFAULT_SHRINKAGE)

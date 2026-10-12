"""
Tests for the S9 Riemannian rebuild.

Two properties carry the stage. The congruence identity is what makes the grid
affordable, and it is FALSE for a shrunk covariance -- a bug that was live in
the first draft of this module and produced a silently different feature. And
nothing fitted may ever see a test trial: projection, re-centring reference and
classifier are all estimated on training rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.bandpower import FILTER_BANK  # noqa: E402
from src.models.riemann_pipeline import (DEFAULT_SHRINKAGE,  # noqa: E402
                                         FILTER_BANK_6, GRID, covariances,
                                         pca_projection, recenter,
                                         reduce_cov, riemann_reference,
                                         roi_projection, shrink, tangent_dim)


def _X(n=40, ch=12, t=300, seed=0):
    return np.random.default_rng(seed).standard_normal((n, ch, t))


# --- the identity the whole module rests on -----------------------------------

def test_congruence_is_exact_for_the_sample_covariance():
    X = _X()
    C = covariances(X)                                  # scm by default
    W = pca_projection(C[:30], 4)
    Xp = np.einsum("ij,njt->nit", W, X)
    assert np.allclose(reduce_cov(C, W, alpha=0.0), covariances(Xp),
                       rtol=1e-6, atol=1e-8)


def test_congruence_is_NOT_exact_for_a_shrunk_covariance():
    """
    The bug this pins. OAS chooses its coefficient from the dimension and
    eigenvalue spread of the matrix it is handed, so reducing an OAS covariance
    is not the OAS covariance of the reduced signal. The first draft of this
    module used estimator="oas" and would have fed the grid a feature that is
    neither one thing nor the other.
    """
    X = _X()
    C_oas = covariances(X, estimator="oas")
    W = pca_projection(C_oas[:30], 4)
    Xp = np.einsum("ij,njt->nit", W, X)
    assert not np.allclose(reduce_cov(C_oas, W, alpha=0.0),
                           covariances(Xp, estimator="oas"), atol=1e-3)


def test_default_estimator_is_scm_precisely_because_of_that():
    X = _X()
    assert np.allclose(covariances(X), covariances(X, estimator="scm"))


# --- reductions ---------------------------------------------------------------

def test_roi_projection_selects_exactly_the_named_channels():
    W = roi_projection([1, 3, 5], 8)
    assert W.shape == (3, 8)
    X = _X(ch=8)
    assert np.allclose(np.einsum("ij,njt->nit", W, X), X[:, [1, 3, 5], :])


def test_pca_projection_is_orthonormal_and_ordered_by_variance():
    C = covariances(_X())
    W = pca_projection(C, 5)
    assert W.shape == (5, 12)
    assert np.allclose(W @ W.T, np.eye(5), atol=1e-8)
    var = np.einsum("ij,jk,ik->i", W, C.mean(axis=0), W)
    assert np.all(np.diff(var) <= 1e-8), "components must descend in variance"


def test_pca_projection_uses_training_covariances_only():
    """Perturbing rows outside the slice handed in must not move the result."""
    C = covariances(_X())
    a = pca_projection(C[:30], 4)
    C2 = C.copy()
    C2[30:] *= 50.0
    assert np.allclose(a, pca_projection(C2[:30], 4))


# --- shrinkage and SPD --------------------------------------------------------

def test_shrink_preserves_trace_and_moves_toward_identity():
    C = covariances(_X())
    S = shrink(C, 0.3)
    assert np.allclose(np.trace(C, axis1=1, axis2=2),
                       np.trace(S, axis1=1, axis2=2), rtol=1e-8)
    off = lambda M: np.abs(M - np.eye(M.shape[-1]) * M).sum()  # noqa: E731
    assert off(S[0]) < off(C[0])


@pytest.mark.parametrize("k", [2, 4, 8])
def test_reduced_covariances_are_positive_definite(k):
    C = covariances(_X(n=6, ch=12, t=20))          # deliberately rank-deficient
    W = pca_projection(C, k)
    R = reduce_cov(C, W)
    assert all(np.linalg.eigvalsh(m).min() > 0 for m in R), \
        "MDM and TangentSpace both require strictly positive definite input"


# --- re-centring --------------------------------------------------------------

def test_recentring_puts_the_reference_at_the_identity():
    C = covariances(_X())
    R = recenter(C, riemann_reference(C[:30]))
    assert np.allclose(riemann_reference(R[:30]), np.eye(12), atol=1e-6)


def test_recentring_reference_comes_from_training_rows_only():
    C = covariances(_X())
    ref = riemann_reference(C[:30])
    C2 = C.copy()
    C2[30:] *= 7.0
    assert np.allclose(ref, riemann_reference(C2[:30]))


# --- the grid -----------------------------------------------------------------

def test_filter_bank_matches_the_band_power_path_it_is_compared_against():
    assert tuple(FILTER_BANK_6) == tuple(FILTER_BANK)


def test_q0_reproduces_the_legacy_configuration():
    """Q0 must be the straw man, or the rebuild is not measured against it."""
    q0 = GRID["Q0_legacy_ts_full"]
    assert (q0.clf, q0.reduction, q0.bands, q0.recenter) == \
        ("ts_lr", "none", None, False)
    assert q0.dims(128, None, 4) == 8256, "the 128-channel tangent dimension"


def test_mdm_dimension_counts_one_spd_matrix_per_class():
    """
    An earlier version counted MDM as k*k, which is both wrong and flattering
    to it. MDM fits n_classes SPD matrices, each with k(k+1)/2 free parameters,
    and that is the count S9's < n_train/5 rule is about.
    """
    mdm = GRID["Q2_mdm_pca16"]
    assert mdm.n_reduced(62, None) == 16
    assert mdm.dims(62, None, 4) == 4 * 136
    assert mdm.dims(62, None, 5) == 5 * 136
    assert mdm.dims(62, None, 4) != 16 * 16, "the old, wrong arithmetic"
    assert GRID["Q5_ts_pca16"].dims(62, None, 4) == 136,         "a tangent-space model fits one coefficient per feature, not per class"
    assert GRID["Q4_fgmdm_pca16"].dims(62, None, 4) == 4 * 136 + 136,         "FgMDM carries a geodesic filter on top of the class means"


def test_tangent_dim_matches_the_documented_arithmetic():
    assert tangent_dim(128) == 8256
    assert tangent_dim(16) == 136
    assert tangent_dim(8, 6) == 216


@pytest.mark.parametrize("name", list(GRID))
def test_every_config_runs_and_returns_one_prediction_per_test_trial(name):
    X, y = _X(), np.array([0, 1, 2, 3] * 10)
    X[y == 0, :4, :] *= 2.2                       # a planted spatial effect
    C = covariances(X)
    tr, te = np.arange(30), np.arange(30, 40)
    pred = GRID[name].fit_predict(C, X, 128.0, y, tr, te, [0, 1, 2, 3, 4, 5],
                                  12, seed=0)
    assert pred.shape == (10,)
    assert set(np.unique(pred)) <= set(np.unique(y))


def test_mdm_refuses_a_filter_bank_rather_than_silently_using_one_band():
    from src.models.riemann_pipeline import RiemannConfig
    bad = RiemannConfig("bad", "mdm", "pca", n_comp=4, bands=FILTER_BANK_6)
    C, y = covariances(_X()), np.array([0, 1] * 20)
    with pytest.raises(ValueError, match="centroid distance"):
        bad.fit_predict(C, _X(), 128.0, y, np.arange(30), np.arange(30, 40),
                        None, 12, seed=0)


def test_roi_config_raises_when_no_roi_is_available():
    C, y = covariances(_X()), np.array([0, 1] * 20)
    with pytest.raises(ValueError, match="needs an ROI"):
        GRID["Q6_mdm_roi"].fit_predict(C, _X(), 128.0, y, np.arange(30),
                                       np.arange(30, 40), None, 12, seed=0)


def test_no_test_trial_influences_any_fitted_quantity():
    """
    End to end: perturb only the tail of the test set. Predictions for the
    untouched test trials must not move -- if the projection, the re-centring
    reference or the classifier had seen test rows, they would.
    """
    X, y = _X(), np.array([0, 1, 2, 3] * 10)
    X[y == 0, :4, :] *= 2.2
    tr, te = np.arange(30), np.arange(30, 40)
    for name in ("Q2_mdm_pca16", "Q3_mdm_pca16_rc", "Q5_ts_pca16"):
        C = covariances(X)
        a = GRID[name].fit_predict(C, X, 128.0, y, tr, te, None, 12, seed=0)
        X2 = X.copy()
        X2[35:] *= 30.0
        b = GRID[name].fit_predict(covariances(X2), X2, 128.0, y, tr, te,
                                   None, 12, seed=0)
        assert np.array_equal(a[:5], b[:5]), f"{name} leaked test information"

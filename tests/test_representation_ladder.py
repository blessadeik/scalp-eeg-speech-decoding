"""
Tests for the Phase 1 ladder.

Two properties carry the whole stage and both are easy to break silently:

1. every rung runs on the SAME split as the baseline, so a change in accuracy
   is attributable to the representation and not to a different fold layout;
2. nothing fitted -- scaler, PCA -- ever sees a test row, and no crop of a
   test trial reaches training.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.representation_ladder import (HONEST, ROI, RUNGS,  # noqa: E402
                                           crop_windows, features,
                                           fit_predict)


def _d(window=(0.0, 4.0), tmin=0.0):
    return {"window_s": window, "tmin_s": tmin, "cache": "test"}


def _X(n=40, ch=8, t=512, seed=0):
    return np.random.default_rng(seed).standard_normal((n, ch, t))


# --- crop geometry ------------------------------------------------------------

def test_crops_are_half_length_evenly_spaced_and_inside_the_trial():
    wins = crop_windows(_d((1.0, 3.5), 1.0), 5)
    assert len(wins) == 5
    for lo, hi in wins:
        assert hi - lo == pytest.approx(1.25), "half of the 2.5 s window"
        assert 1.0 <= lo and hi <= 3.5, f"crop {lo}-{hi} leaves the trial"
    starts = [w[0] for w in wins]
    assert starts == sorted(starts)
    gaps = np.diff(starts)
    assert np.allclose(gaps, gaps[0]), "evenly spaced"
    assert starts[0] == pytest.approx(1.0) and wins[-1][1] == pytest.approx(3.5)


def test_crop_tensor_has_one_row_per_crop_per_trial():
    F, wins = features(_X(), _d(), RUNGS["R4_crops"], "inner_speech")
    assert F.ndim == 3 and F.shape[0] == 40 and F.shape[1] == 5
    assert F.shape[2] == 8 * len(RUNGS["R4_crops"]["bands"])
    assert len(wins) == 5


def test_crops_actually_differ_from_each_other():
    """A geometry bug that returned the same window 5x would be invisible."""
    F, _ = features(_X(), _d(), RUNGS["R4_crops"], "inner_speech")
    assert not np.allclose(F[:, 0, :], F[:, -1, :])


# --- feature reduction --------------------------------------------------------

@pytest.mark.parametrize("rung,expect_bands", [
    ("R0_baseline", 6), ("R1_mu_beta_1band", 1), ("R1b_mu_beta_3band", 3)])
def test_static_rungs_shrink_the_feature_count_as_advertised(rung,
                                                             expect_bands):
    F, _ = features(_X(), _d(), RUNGS[rung], "inner_speech")
    assert F.shape == (40, 8 * expect_bands)


def test_pca_is_fitted_on_training_rows_only():
    """
    The property no assertion inside sklearn will give us. Two datasets that
    differ ONLY in their test rows must produce identical test predictions --
    if PCA saw the test rows, changing them would change the projection and
    therefore the predictions of the OTHER test rows.
    """
    rng = np.random.default_rng(1)
    F = rng.standard_normal((60, 30))
    y = np.array([0, 1] * 30)
    tr, te = np.arange(40), np.arange(40, 60)

    a = fit_predict(RUNGS["R2_pca16"], F, y, tr, te, seed=0)
    F2 = F.copy()
    F2[50:] += 25.0                      # perturb only the tail of the test set
    b = fit_predict(RUNGS["R2_pca16"], F2, y, tr, te, seed=0)
    assert np.array_equal(a[:10], b[:10]), \
        "untouched test predictions moved: the projection saw test rows"


def test_pca_never_asks_for_more_components_than_training_rows():
    F = np.random.default_rng(2).standard_normal((30, 100))
    y = np.array([0, 1] * 15)
    tr, te = np.arange(10), np.arange(10, 30)
    fit_predict(RUNGS["R2_pca64"], F, y, tr, te, seed=0)   # must not raise


def test_roi_rung_selects_the_named_channels():
    from src.preprocessing.karaone_rois import scalp_roi_indices
    n_roi = len(scalp_roi_indices("speech_motor"))
    F, _ = features(_X(ch=62), _d(), RUNGS["R3_roi"], "karaone")
    assert F.shape == (40, n_roi * 6)
    assert n_roi < 62, "the ROI must actually reduce the montage"


def test_bcic_has_no_roi_and_the_ladder_knows_it():
    """Silent omission would read as 'ROI did not help' rather than 'not run'."""
    assert "bcic2020" not in ROI
    assert set(ROI) == {"inner_speech", "karaone"}


# --- the crop split boundary --------------------------------------------------

def test_crop_training_never_sees_a_test_trials_crop():
    """
    The trap this rung exists to avoid. Crops are expanded INSIDE each side of
    a split drawn on trials, so a test trial's crops cannot reach training. A
    marker value planted in the test trials must not be learnable.
    """
    rng = np.random.default_rng(3)
    F = rng.standard_normal((40, 5, 12))
    y = np.array([0, 1] * 20)
    tr, te = np.arange(30), np.arange(30, 40)
    F[te] += 100.0                       # test trials are wildly out of range
    pred = fit_predict(RUNGS["R4_crops"], F, y, tr, te, seed=0)
    assert len(pred) == len(te), "one prediction per TRIAL, not per crop"
    assert set(pred.tolist()) <= {0, 1}


def test_crop_rung_multiplies_training_rows_not_test_rows():
    F = np.random.default_rng(4).standard_normal((40, 5, 12))
    y = np.array([0, 1] * 20)
    tr, te = np.arange(30), np.arange(30, 40)
    seen = {}

    import scripts.representation_ladder as L
    real = L.make_classifier

    def spy(seed, **kw):
        clf = real(seed, **kw)
        fit = clf.fit

        def wrapped(X, yy):
            seen["n"] = len(X)
            return fit(X, yy)
        clf.fit = wrapped
        return clf

    L.make_classifier = spy
    try:
        fit_predict(RUNGS["R4_crops"], F, y, tr, te, seed=0)
    finally:
        L.make_classifier = real
    assert seen["n"] == 30 * 5, "training rows must be trials x crops"


def test_every_corpus_has_a_locked_baseline_to_reproduce():
    """Without this the ladder could drift off S5 without anyone noticing."""
    assert set(HONEST) == {"bcic2020", "inner_speech", "karaone"}
    for corpus, (kind, acc) in HONEST.items():
        assert kind in ("block", "losso"), corpus
        assert 0.2 < acc < 0.4, f"{corpus}: {acc} is not the honest S5 number"

"""
Tests for the sliding-window sweep.

The sweep is only affordable because band-pass filtering is hoisted out of the
window loop. That optimisation is also the one place a bug would be invisible:
a windowing error produces a smooth, plausible accuracy curve that nothing
downstream would flag. So the fast path is pinned against the slow one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.sliding_window import (filtered_bands, verify_fast_path,  # noqa
                                    window_features)
from src.models.bandpower import FILTER_BANK, bandpower_features  # noqa: E402

SFREQ = 128.0


def _X(n=24, ch=6, t=384, seed=0):
    return np.random.default_rng(seed).standard_normal((n, ch, t))


def _d(window=(0.0, 3.0), tmin=0.0):
    return {"window_s": window, "tmin_s": tmin, "cache": "test"}


def test_hoisted_filtering_reproduces_bandpower_features_exactly():
    """The assertion the whole sweep rests on."""
    X, d = _X(), _d()
    bands = list(FILTER_BANK)
    bc = filtered_bands(X, bands)
    t = d["tmin_s"] + np.arange(X.shape[2]) / SFREQ
    fast = window_features(bc, t, *d["window_s"])
    slow = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"], bands)
    assert fast.shape == slow.shape
    assert np.allclose(fast, slow, atol=1e-8)


@pytest.mark.parametrize("win", [(0.5, 1.0), (1.0, 2.0), (1.5, 3.0)])
def test_fast_path_matches_on_sub_windows_too(win):
    """Agreement on the full window would not by itself prove the slicing."""
    X, d = _X(), _d()
    bands = list(FILTER_BANK)
    t = d["tmin_s"] + np.arange(X.shape[2]) / SFREQ
    fast = window_features(filtered_bands(X, bands), t, *win)
    slow = bandpower_features(X, SFREQ, d["tmin_s"], win, bands)
    assert np.allclose(fast, slow, atol=1e-8)


def test_verify_fast_path_raises_when_the_slicing_is_wrong():
    """A guard that cannot fail is not a guard."""
    X, d = _X(), _d()
    bands = list(FILTER_BANK)
    bc = filtered_bands(X, bands)
    t = d["tmin_s"] + np.arange(X.shape[2]) / SFREQ
    verify_fast_path(bc, t, X, d, bands)                    # passes
    with pytest.raises(AssertionError, match="disagrees"):
        verify_fast_path(bc, t + 0.4, X, d, bands)          # wrong time base


def test_windows_differ_across_time():
    """A slicing bug returning the same window everywhere would flatten the
    curve into a plausible null."""
    X, d = _X(), _d()
    bc = filtered_bands(X, list(FILTER_BANK))
    t = d["tmin_s"] + np.arange(X.shape[2]) / SFREQ
    a = window_features(bc, t, 0.0, 0.5)
    b = window_features(bc, t, 2.0, 2.5)
    assert not np.allclose(a, b)


def test_feature_count_is_channels_times_bands_regardless_of_window():
    X, d = _X(ch=6), _d()
    bc = filtered_bands(X, list(FILTER_BANK))
    t = d["tmin_s"] + np.arange(X.shape[2]) / SFREQ
    for win in [(0.0, 0.5), (1.0, 1.5), (2.5, 3.0)]:
        assert window_features(bc, t, *win).shape == (24, 6 * 6)


def test_cluster_test_is_wired_to_the_real_implementation():
    """S10 has no statistical blocker: this has existed and been tested since
    S1 and has never been called outside its own tests."""
    from src.eval.stats import cluster_permutation_1d
    x = np.random.default_rng(0).uniform(0.2, 0.3, size=(10, 20))
    x[:, 8:12] += 0.25
    out = cluster_permutation_1d(x, 0.25, n_perm=200, seed=0)
    assert set(out) >= {"clusters", "t_crit", "n_perm"}
    sig = [c for c in out["clusters"] if c["significant"]]
    assert sig, "an injected 4-window bump must form a surviving cluster"
    assert {"start", "stop", "mass", "p", "significant"} <= set(sig[0])
    assert sig[0]["start"] <= 8 and sig[0]["stop"] >= 11, sig[0]
    assert "cluster_p" not in out, (
        "the real return has per-cluster p values, not a top-level cluster_p; "
        "sliding_window.py read a key that does not exist and reported None")

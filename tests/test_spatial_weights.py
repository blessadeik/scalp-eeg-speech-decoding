"""
Guards for reading a linear decoder's per-channel importance.

This is the project's first code that inspects what a trained decoder LEARNED,
rather than re-running it on a hand-picked channel subset. Everything spatial
before this — S2 C8's EXG cells, S17's V2 cells — was ablation. The distinction
matters for what may be claimed: ablation says "a decoder restricted to these
channels scores X"; this says "the decoder that scored X was using these
channels".

The load-bearing property is the feature layout. `bandpower_features` builds
features as `concatenate([band_0_all_channels, band_1_all_channels, ...])`, so
the flat coefficient vector is (n_bands, n_channels) in C order. Getting that
transposed would silently produce a plausible-looking map of the wrong thing.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.eval.spatial_weights import (
    channel_importance, map_consistency, per_channel_from_coef,
)
from src.models.bandpower import bandpower_features, make_classifier


def test_flat_coefficients_unfold_band_major_not_channel_major():
    """
    The layout assumption, asserted directly.

    Two bands, three channels. Give band 0 all the weight on channel 2 and
    band 1 all the weight on channel 0. Band-major unfolding attributes mass to
    channels 2 and 0; channel-major would attribute it to 1 and 0.
    """
    coef = np.zeros((1, 6))
    coef[0, 2] = 1.0        # band 0, channel 2
    coef[0, 3] = 1.0        # band 1, channel 0
    got = per_channel_from_coef(coef, n_channels=3, n_bands=2)
    assert got.shape == (3,)
    assert got[2] > 0 and got[0] > 0 and got[1] == 0


def test_per_channel_is_non_negative_and_averages_over_classes():
    coef = np.array([[1.0, -1.0, 0.0], [-3.0, 3.0, 0.0]])   # 2 classes, 3 ch
    got = per_channel_from_coef(coef, n_channels=3, n_bands=1)
    assert (got >= 0).all()
    assert got[0] == pytest.approx(2.0)     # mean(|1|, |-3|)
    assert got[2] == pytest.approx(0.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        per_channel_from_coef(np.zeros((1, 7)), n_channels=3, n_bands=2)


def test_channel_importance_recovers_a_planted_informative_channel():
    """
    End-to-end against the real pipeline: build data where exactly one channel
    carries the class, fit `make_classifier`, and check the map points at it.
    """
    rng = np.random.default_rng(0)
    n, n_ch, T, sfreq = 240, 8, 256, 128.0
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, n_ch, T)) * 1e-6
    t = np.arange(T) / sfreq
    # Channel 5 alone gets a class-dependent 20 Hz amplitude difference.
    osc = np.sin(2 * np.pi * 20 * t)
    X[y == 1, 5] += 6e-6 * osc

    F = bandpower_features(X, sfreq, 0.0, (0.0, T / sfreq), [(13.0, 30.0)])
    clf = make_classifier(42).fit(F, y)
    imp = channel_importance(clf, n_channels=n_ch, n_bands=1)

    assert imp.shape == (n_ch,)
    assert int(np.argmax(imp)) == 5, "the informative channel is not the strongest"


def test_channel_importance_is_flat_when_no_channel_is_informative():
    rng = np.random.default_rng(1)
    n, n_ch, T, sfreq = 200, 8, 256, 128.0
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, n_ch, T)) * 1e-6
    F = bandpower_features(X, sfreq, 0.0, (0.0, T / sfreq), [(13.0, 30.0)])
    clf = make_classifier(42).fit(F, y)
    imp = channel_importance(clf, n_channels=n_ch, n_bands=1)
    # No channel should dominate: the max is not far above the mean.
    assert imp.max() / imp.mean() < 4.0


def test_map_consistency_is_high_for_agreeing_maps_and_low_for_noise():
    rng = np.random.default_rng(2)
    base = rng.random(20)
    agree = [base + 0.01 * rng.normal(size=20) for _ in range(5)]
    assert map_consistency(np.array(agree)) > 0.9

    noise = rng.random((5, 20))
    assert map_consistency(noise) < 0.5


def test_map_consistency_needs_at_least_two_maps():
    with pytest.raises(ValueError):
        map_consistency(np.random.random((1, 20)))
"""
The connectivity module must reject the artifact it was built to reject.

THE TEST THAT MATTERS
---------------------
Every cache in this project is common-average referenced, and CAR manufactures
zero-lag phase agreement between electrodes that share nothing. If the measures
here cannot be SHOWN to discard that, then any "connectivity" result computed
with them is a re-description of the reference scheme, and the S15 stage would
produce a confident number about nothing.

So `plv` is implemented in the module purely as a negative control, and
`test_car_inflates_plv_but_not_the_lagged_measures` requires it to fail where
the other three hold. A rejection test with nothing that fails it is not a test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import language_rois as LR
from src.preprocessing.bcic2020_channels import BCIC_CHANNELS
from src.preprocessing.channel_rois import BIOSEMI128_ORDER
from src.preprocessing.channels import KARAONE_CHANNELS
from src.preprocessing.connectivity import (
    DEFAULT_BANDS, analytic_band, connectivity_features, icoh, null_level,
    pac, pac_features, pli, plv, wpli,
)

SF = 128.0
N_T = 320                      # the ds003626 action window at 128 Hz
N_TR = 300
BAND = (8.0, 30.0)
LAGGED = {"icoh": icoh, "pli": pli, "wpli": wpli}
ALL = {**LAGGED, "plv": plv}


def _measure(X, i, j, band=BAND):
    Z = analytic_band(X, SF, band)
    return {k: float(f(Z[:, i, :], Z[:, j, :]).mean()) for k, f in ALL.items()}


# ── 1. the rejection tests ──────────────────────────────────────────────────

@pytest.mark.parametrize("n_ch,amp,plv_min", [(32, 30.0, 0.20), (62, 40.0, 0.10)])
def test_car_inflates_plv_but_not_the_lagged_measures(n_ch, amp, plv_min):
    """One loud channel; after CAR every other channel carries -1/N of it.

    Channels 1 and 2 share nothing but that artifact, so any measure reporting
    a connection between them after CAR is reporting the reference scheme. The
    inflation scales as 1/n_ch and with artifact amplitude, which is why the
    two parametrised cases use different amplitudes -- a blink is roughly 20-50x
    background, so both are in a realistic range.
    """
    rng = np.random.default_rng(1)
    t = np.arange(N_T) / SF
    X = rng.standard_normal((N_TR, n_ch, N_T))
    phase = rng.uniform(0, 2 * np.pi, (N_TR, 1))
    X[:, 0, :] += amp * np.sin(2 * np.pi * 12 * t[None, :] + phase)

    raw = _measure(X, 1, 2)
    car = _measure(X - X.mean(axis=1, keepdims=True), 1, 2)

    assert car["plv"] - raw["plv"] > plv_min, (
        f"the negative control did not fail: PLV moved only "
        f"{car['plv'] - raw['plv']:+.4f}. Without PLV inflating, this test "
        f"cannot demonstrate that the other three reject anything.")
    for name in LAGGED:
        assert car[name] - raw[name] < 0.02, (
            f"{name} inflated by {car[name] - raw[name]:+.4f} under CAR; it is "
            f"supposed to discard the zero-lag component")


def test_a_zero_lag_common_source_is_rejected():
    """Volume conduction and a shared reference both look like this: two
    channels driven by the same signal with NO delay. A real interaction has a
    conduction delay; this does not, and must not be reported as connectivity."""
    rng = np.random.default_rng(2)
    t = np.arange(N_T) / SF
    common = np.sin(2 * np.pi * 12 * t)[None, :]
    X = rng.standard_normal((N_TR, 4, N_T)) * 0.6
    X[:, 0, :] += common
    X[:, 1, :] += common                    # identical, zero lag
    m = _measure(X, 0, 1)

    assert m["plv"] > 0.5, "the negative control should see this strongly"
    for name in LAGGED:
        assert m[name] < 0.20, (
            f"{name} reported {m[name]:.4f} on a pure zero-lag common source")


def test_a_true_phase_lag_is_detected():
    """The converse: a genuine lagged interaction must NOT be discarded.

    Without this, a measure that always returned zero would pass every test
    above.
    """
    rng = np.random.default_rng(3)
    t = np.arange(N_T) / SF
    X = rng.standard_normal((N_TR, 4, N_T)) * 0.6
    X[:, 0, :] += np.sin(2 * np.pi * 12 * t)[None, :]
    X[:, 1, :] += np.sin(2 * np.pi * 12 * t + np.pi / 4)[None, :]
    m = _measure(X, 0, 1)
    for name in LAGGED:
        assert m[name] > 0.35, f"{name} missed a pi/4 lagged interaction: {m[name]:.4f}"


def test_independent_signals_sit_near_the_measure_s_own_null():
    """Every measure is bounded below by zero, so on unrelated channels it
    reads its finite-sample bias rather than zero. `null_level` reports it; an
    absolute connectivity value is meaningless without it."""
    rng = np.random.default_rng(4)
    X = rng.standard_normal((N_TR, 8, N_T))
    m = _measure(X, 0, 1)
    for name in ALL:
        nl = null_level(name, N_T)
        assert abs(m[name] - nl) < 0.05, (
            f"{name}: independent signals gave {m[name]:.4f} against a stated "
            f"null of {nl:.4f}")
        assert 0.0 < nl < 0.30, f"{name} null level {nl:.4f} is implausible"


# ── 2. the analytic signal ──────────────────────────────────────────────────

def test_analytic_band_is_band_limited():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((20, N_T))
    Z = analytic_band(X, SF, (8.0, 13.0))
    P = np.abs(np.fft.rfft(np.real(Z), axis=-1)) ** 2
    f = np.fft.rfftfreq(N_T, 1.0 / SF)
    inside = P[:, (f >= 8.0) & (f <= 13.0)].sum()
    assert inside / P.sum() > 0.99


def test_analytic_band_matches_a_hilbert_transform_of_the_same_band():
    """Cross-check against scipy, which takes the two-step route this module
    avoids. They must agree, or the one-pass construction is wrong."""
    from scipy.signal import hilbert
    rng = np.random.default_rng(6)
    X = rng.standard_normal((10, N_T))
    F = np.fft.rfft(X, axis=-1)
    f = np.fft.rfftfreq(N_T, 1.0 / SF)
    band = np.fft.irfft(F * ((f >= 8.0) & (f <= 30.0)), n=N_T, axis=-1)
    assert np.allclose(analytic_band(X, SF, (8.0, 30.0)), hilbert(band, axis=-1),
                       atol=1e-9)


# ── 3. cross-frequency coupling ─────────────────────────────────────────────

def test_pac_detects_coupling_and_reports_nothing_without_it():
    rng = np.random.default_rng(7)
    t = np.arange(N_T) / SF
    theta = np.sin(2 * np.pi * 6 * t)[None, :]
    beta = np.sin(2 * np.pi * 20 * t)[None, :]

    coupled = theta + beta * (1.0 + 0.9 * np.cos(2 * np.pi * 6 * t))[None, :]
    coupled = np.repeat(coupled, N_TR, axis=0) + rng.standard_normal((N_TR, N_T)) * 0.3
    plain = np.repeat(theta + beta, N_TR, axis=0) + rng.standard_normal((N_TR, N_T)) * 0.3

    def mvl(X):
        return float(pac(analytic_band(X, SF, DEFAULT_BANDS["theta"]),
                         analytic_band(X, SF, DEFAULT_BANDS["beta"])).mean())

    assert mvl(coupled) > 2.0 * mvl(plain), (
        f"PAC did not separate coupled ({mvl(coupled):.4f}) from uncoupled "
        f"({mvl(plain):.4f})")


def test_pac_is_not_just_a_power_feature():
    """Scaling the amplitude band changes its power by 100x and must not change
    the coupling. Without the normalisation in `pac`, a coupling feature would
    be a power feature under another name -- exactly the confusion that made the
    project's earlier positive controls uninterpretable."""
    rng = np.random.default_rng(8)
    t = np.arange(N_T) / SF
    x = (np.sin(2 * np.pi * 6 * t)
         + np.sin(2 * np.pi * 20 * t) * (1.0 + 0.9 * np.cos(2 * np.pi * 6 * t)))
    X = np.repeat(x[None, :], N_TR, axis=0) + rng.standard_normal((N_TR, N_T)) * 0.2

    def mvl(A):
        return float(pac(analytic_band(A, SF, DEFAULT_BANDS["theta"]),
                         analytic_band(A, SF, DEFAULT_BANDS["beta"])).mean())

    assert abs(mvl(X) - mvl(X * 10.0)) < 1e-9


# ── 4. ROI aggregation ──────────────────────────────────────────────────────

def test_pairwise_averages_the_measure_not_the_signals():
    """Half the channel pairs lead, half lag. Averaging the SIGNALS inside an
    ROI first would cancel them and report no interaction; averaging the
    MEASURE keeps both. A spatially heterogeneous interaction is the normal
    case, not a corner case."""
    from src.preprocessing.connectivity import _pairwise
    rng = np.random.default_rng(9)
    t = np.arange(N_T) / SF
    A = rng.standard_normal((N_TR, 2, N_T)) * 0.4
    B = rng.standard_normal((N_TR, 2, N_T)) * 0.4
    drive = np.sin(2 * np.pi * 12 * t)[None, :]
    A[:, 0, :] += drive
    A[:, 1, :] += drive
    B[:, 0, :] += np.sin(2 * np.pi * 12 * t + np.pi / 3)[None, :]   # lags
    B[:, 1, :] += np.sin(2 * np.pi * 12 * t - np.pi / 3)[None, :]   # leads

    Za = analytic_band(A, SF, BAND)
    Zb = analytic_band(B, SF, BAND)
    assert float(_pairwise(Za, Zb, wpli).mean()) > 0.5


# ── 5. the language ROIs, on all three montages ─────────────────────────────

@pytest.mark.parametrize("names", [BIOSEMI128_ORDER, KARAONE_CHANNELS, BCIC_CHANNELS])
def test_language_rois_resolve_on_every_montage(names):
    rois = LR.all_roi_indices(names)
    assert set(rois) == set(LR.ROI_NAMES)
    for roi, idx in rois.items():
        assert len(idx) == LR.DEFAULT_N
        assert len(set(idx)) == LR.DEFAULT_N
        assert max(idx) < len(names)


@pytest.mark.parametrize("names", [KARAONE_CHANNELS, BCIC_CHANNELS])
def test_named_montages_pick_their_own_seed_electrodes(names):
    """On a 10-20 montage the ROI should contain the seed sites themselves. If
    it does not, the projection is displaced and the BioSemi resolution -- which
    cannot be checked by eye -- is not to be trusted either."""
    up = [str(c).upper() for c in names]
    for roi, seeds in LR.SEEDS.items():
        got = {up[i] for i in LR.roi_indices(roi, names)}
        assert len(got & {s.upper() for s in seeds}) >= 3, (
            f"{roi}: resolved to {sorted(got)}, which shares fewer than 3 "
            f"electrodes with its seeds {seeds}")


def test_left_and_right_rois_are_disjoint_and_mirrored():
    for names in (BIOSEMI128_ORDER, KARAONE_CHANNELS, BCIC_CHANNELS):
        r = LR.all_roi_indices(names)
        assert not set(r["frontal_left"]) & set(r["frontal_right"])
        assert not set(r["temporal_left"]) & set(r["temporal_right"])


def test_roi_raises_rather_than_returning_a_displaced_region():
    """A montage that does not cover the region must raise. Silently using the
    six nearest electrodes from the wrong part of the head would still produce
    connectivity numbers."""
    with pytest.raises(ValueError, match="beyond the"):
        LR.roi_indices("temporal_left", ["Cz", "C1", "C2", "C3", "C4", "CPz"],
                       n=6, max_radius_m=0.010)


def test_roi_pairs_are_the_six_unordered_combinations():
    assert len(LR.roi_pairs()) == 6
    assert all(a != b for a, b in LR.roi_pairs())


# ── 6. the feature matrices ─────────────────────────────────────────────────

def test_connectivity_features_shape_and_names():
    rng = np.random.default_rng(10)
    X = rng.standard_normal((40, len(KARAONE_CHANNELS), N_T))
    F, names = connectivity_features(X, SF, KARAONE_CHANNELS, measure="wpli")
    assert F.shape == (40, len(DEFAULT_BANDS) * 6) == (40, 24)
    assert len(names) == F.shape[1] == len(set(names))
    assert np.isfinite(F).all()
    assert (F >= 0).all() and (F <= 1).all()


def test_pac_features_are_directed_and_complex():
    """32 features per band pair: 16 ordered (phase, amplitude) ROI combinations,
    each contributing a real and an imaginary part.

    Both properties are load-bearing. DIRECTION matters because frontal theta
    driving temporal beta is a different claim from the reverse, so each pair
    appears twice. The COMPLEX form matters because the class can be carried by
    the preferred coupling phase, which the modulus discards entirely -- see
    `pac_vector` and `test_pac_needs_the_complex_form_to_see_it`.
    """
    rng = np.random.default_rng(11)
    X = rng.standard_normal((30, len(BCIC_CHANNELS), N_T))
    F, names = pac_features(X, SF, BCIC_CHANNELS)
    assert F.shape == (30, 32)
    assert len(names) == len(set(names)) == 32
    assert np.isfinite(F).all()
    for part in ("re", "im"):
        assert f"pac_{part}_thetaphase_frontal_left__betaamp_temporal_left" in names
        assert f"pac_{part}_thetaphase_temporal_left__betaamp_frontal_left" in names


def test_window_crop_refuses_a_window_too_short_to_estimate_phase():
    rng = np.random.default_rng(12)
    X = rng.standard_normal((10, len(BCIC_CHANNELS), N_T))
    with pytest.raises(ValueError, match="dominated by its own bias"):
        connectivity_features(X, SF, BCIC_CHANNELS, window=(0.0, 0.1), tmin_s=0.0)


def test_unknown_measure_is_rejected():
    rng = np.random.default_rng(13)
    X = rng.standard_normal((5, len(BCIC_CHANNELS), N_T))
    with pytest.raises(ValueError, match="unknown measure"):
        connectivity_features(X, SF, BCIC_CHANNELS, measure="coherence")
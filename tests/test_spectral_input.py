"""
Tests for src/preprocessing/spectral_input.py — written before the module.

R1 tests a falsifiable prediction made by the S2-SYN mechanism account: EEGNet
is blind to band-power effects because its ELU -> AvgPool readout averages a
zero-mean oscillation to ~0 regardless of amplitude. If that account is
complete, feeding EEGNet POSITIVE-VALUED log power instead of zero-mean voltage
should cure the blindness with the architecture untouched.

For the experiment to mean anything, four properties of the representation must
hold, and each is asserted here rather than assumed:

  1. SHAPE IDENTITY. The transform returns exactly the input shape (N, C, T),
     float32, finite. EEGNet must receive the same tensor geometry as the
     voltage runs — a changed T would change the flatten size and the model,
     and the experiment would no longer vary one thing.
  2. AMPLITUDE IS PRESERVED UNDER TIME-AVERAGING. The whole point: the time
     MEAN of the representation must separate two amplitude classes that the
     time mean of the raw voltage cannot. This is the mechanism prediction in
     miniature, testable without training anything.
  3. BAND SELECTIVITY. Energy outside the analysis band must not reach the
     representation — otherwise the injected 8-30 Hz effect is diluted by
     broadband structure and a null is uninterpretable.
  4. PER-TRIAL PURITY. The transform of trial i must not depend on any other
     trial. A representation with cross-trial statistics would be a new leakage
     surface, and every split-integrity guarantee upstream assumes none exists.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.spectral_input import (   # noqa: E402
    FILTER_BANK_6, log_power_representation, multiband_representation,
)

SFREQ = 128.0
T = 321                      # the action cache's epoch length
RNG = np.random.default_rng(7)


def _sine(freq_hz: float, amp: float, n_trials: int = 8, n_ch: int = 4,
          phase_rng=None) -> np.ndarray:
    t = np.arange(T) / SFREQ
    phase_rng = phase_rng or RNG
    out = np.empty((n_trials, n_ch, T), dtype=np.float32)
    for i in range(n_trials):
        for c in range(n_ch):
            out[i, c] = amp * np.sin(2 * np.pi * freq_hz * t
                                     + phase_rng.uniform(0, 2 * np.pi))
    return out


# ── 1. shape identity ───────────────────────────────────────────────────────

def test_shape_dtype_finite():
    X = RNG.normal(0, 1e-6, size=(5, 3, T)).astype(np.float32)
    P = log_power_representation(X, SFREQ, band=(8.0, 30.0))
    assert P.shape == X.shape
    assert P.dtype == np.float32
    assert np.isfinite(P).all()


def test_silent_channel_is_finite():
    # Real caches contain flat channels; log of zero power must not be -inf.
    X = RNG.normal(0, 1e-6, size=(3, 2, T)).astype(np.float32)
    X[:, 1] = 0.0
    P = log_power_representation(X, SFREQ, band=(8.0, 30.0))
    assert np.isfinite(P).all()


# ── 2. amplitude survives time-averaging ────────────────────────────────────

def test_time_mean_separates_amplitude_classes_where_voltage_does_not():
    """The mechanism prediction in miniature.

    Two classes differ only in the amplitude of a 15 Hz oscillation (random
    phase per trial/channel). The time mean of the raw voltage is ~0 for both
    classes — that is what blinds an average-pool. The time mean of the log
    power representation must separate them cleanly.
    """
    lo = _sine(15.0, amp=1e-6, n_trials=20)
    hi = _sine(15.0, amp=2e-6, n_trials=20)

    v_lo, v_hi = lo.mean(axis=2), hi.mean(axis=2)          # voltage time-means
    p_lo = log_power_representation(lo, SFREQ, (8.0, 30.0)).mean(axis=2)
    p_hi = log_power_representation(hi, SFREQ, (8.0, 30.0)).mean(axis=2)

    # Voltage means: class gap indistinguishable from within-class spread.
    v_gap = abs(v_hi.mean() - v_lo.mean())
    v_spread = max(v_lo.std(), v_hi.std(), 1e-30)
    assert v_gap < 2 * v_spread

    # Log-power means: gap of ~2*log(2) per doubling, far above spread.
    p_gap = p_hi.mean() - p_lo.mean()
    p_spread = max(p_lo.std(), p_hi.std(), 1e-12)
    assert p_gap > 5 * p_spread
    assert p_gap == pytest.approx(2 * np.log(2), rel=0.15)


def test_desync_direction():
    # A power DROP (the injected effect's sign) lowers the representation.
    base = _sine(12.0, amp=1e-6, n_trials=10)
    desync = _sine(12.0, amp=0.2e-6, n_trials=10)
    d = (log_power_representation(desync, SFREQ, (8.0, 30.0)).mean()
         - log_power_representation(base, SFREQ, (8.0, 30.0)).mean())
    assert d < -1.0


# ── 3. band selectivity ─────────────────────────────────────────────────────

def test_out_of_band_energy_is_excluded():
    inband = _sine(15.0, amp=1e-6)
    outband = _sine(4.0, amp=1e-6)          # same amplitude, below the band
    p_in = log_power_representation(inband, SFREQ, (8.0, 30.0)).mean()
    p_out = log_power_representation(outband, SFREQ, (8.0, 30.0)).mean()
    assert p_in - p_out > 5.0               # orders of magnitude in log space


# ── 4. per-trial purity ─────────────────────────────────────────────────────

def test_transform_is_per_trial():
    X = RNG.normal(0, 1e-6, size=(6, 3, T)).astype(np.float32)
    full = log_power_representation(X, SFREQ, (8.0, 30.0))
    solo = log_power_representation(X[2:3], SFREQ, (8.0, 30.0))
    np.testing.assert_array_equal(full[2:3], solo)


def test_transform_is_deterministic():
    X = RNG.normal(0, 1e-6, size=(4, 2, T)).astype(np.float32)
    a = log_power_representation(X, SFREQ, (8.0, 30.0))
    b = log_power_representation(X.copy(), SFREQ, (8.0, 30.0))
    np.testing.assert_array_equal(a, b)


def test_input_is_not_mutated():
    X = RNG.normal(0, 1e-6, size=(4, 2, T)).astype(np.float32)
    ref = X.copy()
    log_power_representation(X, SFREQ, (8.0, 30.0))
    np.testing.assert_array_equal(X, ref)


# ── multi-band stacking ─────────────────────────────────────────────────────

def test_multiband_shape_and_order():
    """(N, C, T) -> (N, 6C, T), band-major: rows [b*C:(b+1)*C] are band b."""
    X = RNG.normal(0, 1e-6, size=(3, 4, T)).astype(np.float32)
    M = multiband_representation(X, SFREQ, bands=FILTER_BANK_6)
    assert M.shape == (3, 6 * 4, T)
    assert np.isfinite(M).all()

    # Band-major layout: the block for band b equals the single-band transform.
    for b_i, band in enumerate(FILTER_BANK_6):
        np.testing.assert_array_equal(
            M[:, b_i * 4:(b_i + 1) * 4],
            log_power_representation(X, SFREQ, band))


def test_multiband_bands_differ():
    # An 15 Hz tone must light the 13-20 Hz block, not the 1-4 Hz block.
    X = _sine(15.0, amp=1e-6, n_trials=3, n_ch=4)
    M = multiband_representation(X, SFREQ, bands=FILTER_BANK_6)
    C = 4
    block = {band: M[:, i * C:(i + 1) * C].mean()
             for i, band in enumerate(FILTER_BANK_6)}
    assert block[(13.0, 20.0)] - block[(1.0, 4.0)] > 5.0

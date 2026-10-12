"""
Assertions for the S2 C1 / C3 / C4 Route B controls.

Written before the controls themselves. Each test pins down one thing that,
if wrong, would make a control read as passing when it had not run:

  C1  the per-band decode must use THAT band's columns and no others. The
      feature matrix is band-major, so an off-by-one in the slice silently
      reports the 8-13 Hz result under the 4-8 Hz heading.
  C3  the drift preprocessing must actually remove low-frequency content and
      must leave the mid bands alone. A no-op would read as "the result
      survived drift removal".
  C4  the shifted REST window must stay inside the clearing segment. A window
      that runs past the segment boundary would contain the stimulus period,
      which is the very thing the control exists to control for.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.bandpower import FILTER_BANK, bandpower_features  # noqa: E402
from src.preprocessing.drift import detrend_highpass               # noqa: E402
from src.preprocessing.windows import (                            # noqa: E402
    WindowSpec, WindowTooShort, window_bounds,
)

SFREQ = 128.0


def _toy(n_trials=6, n_ch=4, n_times=512, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_trials, n_ch, n_times)).astype(np.float32)


# ── C1 ──────────────────────────────────────────────────────────────────────

def test_band_slice_matches_single_band_features():
    """Band i's columns of the full bank equal the features of band i alone."""
    X = _toy()
    n_ch = X.shape[1]
    full = bandpower_features(X, SFREQ, 0.0, (0.0, 4.0), list(FILTER_BANK))
    assert full.shape[1] == n_ch * len(FILTER_BANK)
    for i, band in enumerate(FILTER_BANK):
        alone = bandpower_features(X, SFREQ, 0.0, (0.0, 4.0), [band])
        sl = full[:, i * n_ch:(i + 1) * n_ch]
        assert np.allclose(sl, alone), f"band {band} slice != band-alone features"


def test_band_slice_is_not_translation_invariant():
    """Guard the guard: adjacent band slices must actually differ."""
    X = _toy()
    n_ch = X.shape[1]
    full = bandpower_features(X, SFREQ, 0.0, (0.0, 4.0), list(FILTER_BANK))
    for i in range(len(FILTER_BANK) - 1):
        a = full[:, i * n_ch:(i + 1) * n_ch]
        b = full[:, (i + 1) * n_ch:(i + 2) * n_ch]
        assert not np.allclose(a, b)


# ── C3 ──────────────────────────────────────────────────────────────────────

def test_detrend_highpass_kills_ramp_and_keeps_alpha():
    """A linear ramp plus a 10 Hz sine must come back as (almost) the sine."""
    t = np.arange(512) / SFREQ
    ramp = 50.0 * t                       # slow drift, the thing being removed
    alpha = np.sin(2 * np.pi * 10.0 * t)  # 8-13 Hz, the thing being kept
    X = (ramp + alpha)[None, None, :].astype(np.float64)
    pure = alpha[None, None, :].astype(np.float64)

    out = detrend_highpass(X, SFREQ, hp_hz=4.0)

    def power(sig, band):
        return float((bandpower_features(sig, SFREQ, 0.0, (0.0, 4.0), [band]))[0, 0])

    # 1-4 Hz power must fall by orders of magnitude.
    assert power(out, (1.0, 4.0)) < power(X, (1.0, 4.0)) - 4.0   # log units

    # The 8-13 Hz reference is the PURE sine, not ramp+sine: an untapered
    # linear trend is not periodic in the window, so its spectral leakage
    # dominates every band. Measured here, the ramp puts 3.23 log units into
    # 8-13 Hz against the sine's own -0.69. Recovering -0.69 is the point --
    # this preprocessing is what lets a mid-band feature mean mid-band power.
    assert abs(power(out, (8.0, 13.0)) - power(pure, (8.0, 13.0))) < 0.05


def test_detrend_highpass_is_not_a_noop():
    X = _toy()
    out = detrend_highpass(X, SFREQ, hp_hz=4.0)
    assert out.shape == X.shape
    assert np.isfinite(out).all()
    assert not np.allclose(out, X)


# ── C4 ──────────────────────────────────────────────────────────────────────

def test_window_onset_reproduces_the_cached_extraction():
    """`onset` must give exactly what build_route_b_cache.py took."""
    lo, hi = window_bounds(WindowSpec("onset", 0.0), seg=(1000, 6000), win=512)
    assert (lo, hi) == (1000, 1512)


def test_window_offset_ends_at_the_segment_boundary():
    """The shifted REST window must END at the stimulus onset, not overrun it."""
    seg = (1000, 6000)          # 5000 samples of clearing
    lo, hi = window_bounds(WindowSpec("offset", 0.0), seg=seg, win=512)
    assert hi == seg[1]
    assert lo >= seg[0]


@pytest.mark.parametrize("mode", ["onset", "offset"])
def test_window_never_leaves_the_segment(mode):
    seg = (1000, 6000)
    lo, hi = window_bounds(WindowSpec(mode, 0.0), seg=seg, win=512)
    assert seg[0] <= lo < hi <= seg[1]


def test_window_raises_when_the_segment_is_too_short():
    """Silently shrinking the window would change what is being compared."""
    with pytest.raises(WindowTooShort):
        window_bounds(WindowSpec("onset", 0.0), seg=(1000, 1400), win=512)


def test_allow_overrun_reproduces_the_cache_defect():
    """
    build_route_b_cache.py bounds the window against the RECORDING length only,
    never the segment offset, so a segment shorter than the window is silently
    overrun into the next trial phase. Exactly one segment in KaraOne is
    affected (MM09 clearing[34], 3.350 s against a 4 s window), and the anchor
    cell has to reproduce it or it is not reproducing the cache.
    """
    seg = (1000, 1400)                      # 400 samples, shorter than 512
    lo, hi = window_bounds(WindowSpec("onset", 0.0), seg=seg, win=512,
                           allow_overrun=True)
    assert (lo, hi) == (1000, 1512)         # runs 112 samples past seg[1]
    assert hi > seg[1]


def test_allow_overrun_never_moves_the_window_start():
    """Overrun extends the end; it must not silently shift the onset."""
    for seg in [(1000, 1400), (1000, 6000)]:
        lo, _ = window_bounds(WindowSpec("onset", 0.0), seg=seg, win=512,
                              allow_overrun=True)
        assert lo == seg[0]


def test_allow_overrun_is_rejected_for_the_offset_anchor():
    """
    An offset-anchored window exists to sit flush against the segment END.
    Letting it overrun would run it past that boundary into the stimulus --
    destroying the one property the time-shift cells depend on.
    """
    with pytest.raises(ValueError):
        window_bounds(WindowSpec("offset", 0.0), seg=(1000, 1400), win=512,
                      allow_overrun=True)


def test_window_pad_shifts_inward_and_still_fits():
    seg = (1000, 6000)
    lo, hi = window_bounds(WindowSpec("onset", 1000), seg=seg, win=512)
    assert (lo, hi) == (2000, 2512)
    with pytest.raises(WindowTooShort):
        window_bounds(WindowSpec("onset", 4600), seg=seg, win=512)

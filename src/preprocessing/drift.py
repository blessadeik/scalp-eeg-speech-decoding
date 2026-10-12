"""
Drift removal for the S2 C3 control: per-segment linear detrend + high-pass.

WHY IT IS SEPARATE FROM THE CACHE PREPROCESSING
-----------------------------------------------
The Route B cache is already band-passed 1-45 Hz, so it retains everything
between 1 and 4 Hz. That is the band in which a slow baseline step -- the
signature the channel audit measured on the `EMG` channel, 12.3x below 4 Hz
against 1.11-1.20x across 13-50 Hz -- lives. C3 asks whether the scalp result
survives when that band is removed at the preprocessing level rather than
merely excluded from the features, which is the same question C1 asks from the
feature side. Two routes to one answer; they should agree.

The detrend is applied per trial per channel, which is what "per-segment"
means here: each cached epoch is one continuously-recorded segment.
"""
from __future__ import annotations

import numpy as np

__all__ = ["detrend_highpass"]


def detrend_highpass(X: np.ndarray, sfreq: float, hp_hz: float = 4.0,
                     taper_hz: float = 0.0) -> np.ndarray:
    """
    (n_trials, n_channels, n_times) -> same shape, drift removed.

    Linear detrend per trial per channel, then a zero-phase high-pass at
    `hp_hz` applied by tapered rFFT masking -- the same masking used by
    `src.synthetic.injection.band_component`, so the high-pass and the
    band-power features share one filter definition and cannot disagree about
    where a band edge sits.

    A linear detrend alone would leave curved drift; a high-pass alone would
    ring on the large end-point discontinuity a trend creates. Both, in this
    order, is the standard pairing.
    """
    from src.synthetic.injection import band_mask

    if X.ndim != 3:
        raise ValueError(f"expected (trials, channels, samples), got {X.shape}")

    Xd = np.asarray(X, dtype=np.float64)
    n = Xd.shape[-1]

    # Linear detrend, per trial per channel, in closed form.
    t = np.arange(n, dtype=np.float64)
    t = (t - t.mean()) / (t.std() or 1.0)
    slope = (Xd * t).mean(axis=-1, keepdims=True) / (t * t).mean()
    Xd = Xd - slope * t - Xd.mean(axis=-1, keepdims=True)

    f = np.fft.rfftfreq(n, d=1.0 / sfreq)
    F = np.fft.rfft(Xd, axis=-1)
    # Nyquist as the upper edge: this is a high-pass, not a band-pass.
    return np.fft.irfft(F * band_mask(f, (hp_hz, sfreq / 2.0), taper_hz),
                        n=n, axis=-1)

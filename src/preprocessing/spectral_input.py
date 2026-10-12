"""
Spectral input representations for R1 — change what the array CONTAINS, not the model.

WHY THIS EXISTS
---------------
S2-SYN measured EEGNet at chance on an injected 8-30 Hz desynchronization at
every effect size up to k=0.8, while a log-band-power logistic regression
reached 0.9807 on the identical trials, and ShallowConvNet showed that swapping
only the readout (ELU -> AvgPool for square -> mean-pool -> log) recovers the
effect. The stated mechanism: average pooling is linear, the mean of a
zero-mean oscillation is ~0 whatever its amplitude, so amplitude information
must survive on the ELU's weak compressive curvature alone.

That account makes a falsifiable prediction, and this module is the apparatus
for testing it: if the input is already POSITIVE-VALUED log power rather than
zero-mean voltage, averaging preserves amplitude and the blindness should
disappear WITHOUT touching the architecture. R1 feeds these representations to
a completely unmodified EEGNet — same layers, same hyperparameters, same
(N, 1, C, T) input shape, same splits, same seed.

DESIGN CONSTRAINTS, each load-bearing
-------------------------------------
- Output shape == input shape (N, C, T). A changed T would change EEGNet's
  flatten size and therefore the model, and the experiment would no longer
  vary one thing.
- Band extraction uses `band_component` from src/synthetic/injection.py — the
  same rFFT brick-wall operator that BUILT the injected effect, so the
  representation's band definition matches the injection's exactly. A separate
  IIR/FIR path would re-introduce the short-segment filter trap documented
  there and make any mismatch a confound.
- Strictly per-trial: no statistic crosses trials, so the transform adds no
  leakage surface and every split-integrity guarantee upstream holds unchanged.
- The log floor is a fixed constant, not data-derived, for the same reason.
- The trainer's per-trial per-channel z-score is applied downstream by
  scripts/train.py::run_fold exactly as for voltage input, so normalization is
  not a confound between the representations.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from src.synthetic.injection import band_component

# The six-band filter bank from docs/RESCUE_PLAN_v2.md 3.3, duplicated by value
# from src.models.bandpower.FILTER_BANK so a change there cannot silently move
# this experiment's bands.
FILTER_BANK_6: Tuple[Tuple[float, float], ...] = (
    (1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 20.0), (20.0, 30.0), (30.0, 45.0),
)

# Floor under the power before the log. Fixed and absolute (the caches are in
# volts; real in-band power is ~1e-12 V^2), never data-derived — a data-derived
# floor would be a cross-trial statistic. It exists only to keep log() finite
# on an all-zero channel; the downstream per-trial z-score removes the scale.
LOG_EPS = 1e-30

# Short-time integration window for the power estimate. 250 ms at 8 Hz is two
# cycles of the band's lowest component — long enough to be a power estimate,
# short enough to preserve the injected envelope's 1.5 s time course.
SMOOTH_S = 0.25


def log_power_representation(X: np.ndarray, sfreq: float,
                             band: Tuple[float, float] = (8.0, 30.0),
                             smooth_s: float = SMOOTH_S) -> np.ndarray:
    """(N, C, T) voltage -> (N, C, T) log sliding-window in-band power.

    Pipeline: rFFT band mask (identical operator to the injection) -> analytic
    signal (Hilbert) -> squared magnitude = instantaneous power -> moving
    average over `smooth_s` (short-time power, T preserved) -> log.

    Purely per-trial and deterministic. float32 out, matching the cache dtype.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import hilbert

    Xb = band_component(np.asarray(X), sfreq, band)      # float64, (N, C, T)
    p = np.abs(hilbert(Xb, axis=-1)) ** 2
    size = max(int(round(smooth_s * sfreq)), 1)
    p = uniform_filter1d(p, size=size, axis=-1, mode="nearest")
    return np.log(np.maximum(p, LOG_EPS)).astype(np.float32)


def multiband_representation(X: np.ndarray, sfreq: float,
                             bands: Sequence[Tuple[float, float]] = FILTER_BANK_6,
                             smooth_s: float = SMOOTH_S) -> np.ndarray:
    """(N, C, T) voltage -> (N, len(bands)*C, T), band-major.

    Rows [b*C:(b+1)*C] are `log_power_representation` for bands[b], so EEGNet's
    depthwise spatial convolution mixes channel-by-band — the filter-bank-CSP
    flavoured secondary cell of R1.
    """
    return np.concatenate(
        [log_power_representation(X, sfreq, b, smooth_s) for b in bands], axis=1)

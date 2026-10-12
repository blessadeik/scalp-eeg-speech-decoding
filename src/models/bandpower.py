"""
The band-power reference decoder — an instrument, not a proposed model.

WHY IT EXISTS
-------------
The S2-SYN synthetic sweep found EEGNet at chance on an injected 8-30 Hz
desynchronization at every effect size tested. That could mean the effect was
not really there, or that the model cannot use it. A decoder whose features ARE
band power settles which, because it is the simplest thing that can see the
effect if the effect is present:

    log mean in-band power per channel per band, over a time window
      -> StandardScaler (fitted on TRAIN ROWS ONLY)
      -> multinomial logistic regression, L2

On the injected arrays it rose monotonically from chance at k=0 to 0.9807
within-subject at k=0.8, so the effect is present and EEGNet is what failed.

The same instrument has a second use, which is why this lives in src/ rather
than inside the sweep driver: every EEGNet null in this project on oscillatory
content bounds only what EEGNet can represent. Re-running those nulls with a
decoder that provably CAN see band-power effects is what turns "we found
nothing" into "a decoder that detects a 0.54 uV desynchronization also finds
nothing here".

It is deliberately minimal. It performs no model selection, so it has no
validation set and no opportunity to select on test; it is fitted once on the
training rows and scored once. `C` is fixed at 0.1 rather than swept for the
same reason — a swept C would need a nested loop to stay honest, and the point
of the instrument is that there is nothing in it to tune.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from src.synthetic.injection import band_component

# The filter bank from docs/RESCUE_PLAN_v2.md 3.3, used wherever the question is
# "is there band-power structure anywhere" rather than "is the injected 8-30 Hz
# effect detectable".
FILTER_BANK: Tuple[Tuple[float, float], ...] = (
    (1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 20.0), (20.0, 30.0), (30.0, 45.0),
)


def bandpower_features(
    X: np.ndarray,
    sfreq: float,
    tmin_s: float,
    window_s: Tuple[float, float],
    bands: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """
    (n_trials, n_channels * n_bands) log mean in-band power over `window_s`.

    `window_s` is in absolute epoch time, matching `tmin_s`. The log is what
    makes a multiplicative amplitude difference additive, and therefore linearly
    readable; without it a linear classifier sees power differences that scale
    with each channel's own resting amplitude.
    """
    t = tmin_s + np.arange(X.shape[2]) / sfreq
    win = (t >= window_s[0]) & (t <= window_s[1])
    if not win.any():
        raise ValueError(f"window {window_s} is empty for tmin={tmin_s}, "
                         f"sfreq={sfreq}, n_times={X.shape[2]}")
    feats = [np.log(np.maximum((band_component(X, sfreq, b)[:, :, win] ** 2)
                               .mean(axis=2), 1e-30))
             for b in bands]
    return np.concatenate(feats, axis=1) if len(feats) > 1 else feats[0]


def make_classifier(seed: int, C: float = 0.1):
    """StandardScaler -> L2 multinomial logistic regression. Fit on train only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, C=C, random_state=seed),
    )

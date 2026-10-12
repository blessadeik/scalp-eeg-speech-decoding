"""
What a linear decoder learned about channels.

WHY THIS IS NEW
---------------
Every spatial claim in this project so far came from ABLATION: re-run the
decoder on a hand-picked channel subset and compare accuracies. That is how S2
C8 indicted ds003626 (two lip electrodes at 0.6708 against 128 scalp channels)
and how S17 indicted KaraOne. Ablation answers "a decoder restricted to these
channels scores X".

It does not answer "the decoder that scored X was using these channels", and for
BCIC2020-3 that second question is the one that matters: the corpus has 64 scalp
electrodes and no EOG/EMG/EKG at all, so there is no artifact channel to ablate
onto. The S18 muscular verdict there rests on the frequency profile alone.

The information to answer it has been thrown away in every fold of every run.
`src/models/bandpower.py::make_classifier` is
`StandardScaler -> LogisticRegression`, and that LR's `coef_` maps 1:1 onto
`n_classes x (n_bands * n_channels)`. It is fitted, predicted from, and
discarded. This module keeps it.

WHY THE COEFFICIENTS ARE COMPARABLE ACROSS CHANNELS
---------------------------------------------------
Because a `StandardScaler` precedes the LR, every feature is unit-variance
before the weights are learned, so a larger |coefficient| means a larger
contribution rather than merely a larger-amplitude channel. Without that the
comparison would be meaningless and this module would not be worth writing.

THE CAVEAT THAT MUST TRAVEL WITH ANY MAP FROM HERE
--------------------------------------------------
These are BACKWARD-model weights. Haufe et al. (2014, NeuroImage 87:96-110)
showed that a discriminative model's weights are not directly interpretable as
source locations: a large weight can mark a channel used to CANCEL noise rather
than one carrying signal. The forward-model transform A = Cov(X) W fixes this
for the general case.

For the question asked here that objection is weaker than usual but not absent,
and the honest framing is comparative: the same decoder, same subjects, same
splits, is fitted on 8-30 Hz and on 62-100 Hz, and only the DIFFERENCE between
the two maps is read. A cancellation artifact would have to move between bands
in the specific direction predicted by the muscular account to mislead us. Say
this wherever a map is reported.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["per_channel_from_coef", "channel_importance", "map_consistency"]


def per_channel_from_coef(coef: np.ndarray, n_channels: int,
                          n_bands: int) -> np.ndarray:
    """
    Fold an LR coefficient matrix down to one non-negative importance per channel.

    `coef` is (n_classes, n_bands * n_channels). The feature layout is
    BAND-MAJOR, because `bandpower_features` builds
    `concatenate([band_0_all_channels, band_1_all_channels, ...], axis=1)` --
    so reshaping to (n_bands, n_channels) is correct and (n_channels, n_bands)
    would silently produce a plausible map of the wrong thing.

    Averaging |coef| over classes and bands is deliberate: the question is
    "which channels does this decoder use", not "which channel favours the word
    Hello", and a signed average would cancel a channel that separates two
    classes in opposite directions.
    """
    coef = np.atleast_2d(np.asarray(coef, dtype=float))
    expected = n_bands * n_channels
    if coef.shape[1] != expected:
        raise ValueError(
            f"coef has {coef.shape[1]} features but n_bands*n_channels = "
            f"{n_bands}*{n_channels} = {expected}")
    per_class = np.abs(coef).reshape(coef.shape[0], n_bands, n_channels)
    return per_class.mean(axis=(0, 1))


def channel_importance(fitted_pipeline, n_channels: int,
                       n_bands: int) -> np.ndarray:
    """
    Per-channel importance from a fitted `make_classifier` pipeline.

    Reaches through the sklearn Pipeline rather than assuming a step name, so it
    keeps working if the pipeline gains a step.
    """
    lr = None
    steps = getattr(fitted_pipeline, "named_steps", None)
    if steps is not None:
        for step in steps.values():
            if hasattr(step, "coef_"):
                lr = step
    elif hasattr(fitted_pipeline, "coef_"):
        lr = fitted_pipeline
    if lr is None:
        raise TypeError("no fitted step with coef_ in this pipeline; "
                        "channel_importance only handles linear decoders")
    return per_channel_from_coef(lr.coef_, n_channels, n_bands)


def map_consistency(maps: np.ndarray) -> float:
    """
    Mean pairwise Pearson correlation between per-subject importance maps.

    THE GATE, not a decoration. A spatial map that differs between people is
    noise, however clean its centre of mass looks, and reading a centre of mass
    off an inconsistent set is how a single subject's artifact becomes a claim
    about anatomy. Compute this BEFORE interpreting any location.

    `maps` is (n_subjects, n_channels).
    """
    maps = np.asarray(maps, dtype=float)
    if maps.ndim != 2 or maps.shape[0] < 2:
        raise ValueError("need at least two per-subject maps, shaped "
                         "(n_subjects, n_channels)")
    c = np.corrcoef(maps)
    iu = np.triu_indices_from(c, k=1)
    vals = c[iu]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else float("nan")
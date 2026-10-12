"""
Channel registry and spatial ROIs for BCI Competition 2020 Track 3.

WHY A THIRD REGISTRY
--------------------
This project already has two: `channel_rois.py` for ds003626's BioSemi 128 (named
A1-D32, so its ROIs had to be derived geometrically and frozen) and
`channels.py` + `karaone_rois.py` for KaraOne's 68 (named 10-20, UPPERCASE).
Neither describes this montage:

    * mixed case -- `Fp1`, `CPz`, `Cz` -- so KaraOne's exact-match lookups all
      raise KeyError against it;
    * **no FCz at all**, which KaraOne's SPEECH_MOTOR strip requires;
    * no CB1/CB2 (Neuroscan-specific, KaraOne only);
    * but it does carry FT9/FT10, TP9/TP10, PO9/PO10 -- the inferior temporal
      and mastoid sites that a peripheral ROI most wants, and which neither
      other montage has.

The order below is the EDF's own, verified identical in all 45 `channels.tsv`
files and against the EDF header itself (`tests/test_bcic2020_channels.py`).
This matters because `build_bcic2020` saves only `X`, `y` and `session`: the
names live in `BcicRun.ch_names` at load time and are discarded, so nothing
downstream would otherwise know which column is which electrode. That is exactly
the gap that let a non-cortical channel sit unexamined inside the KaraOne Route B
cache (see `channels.py`).

Unlike KaraOne, **every one of these 64 channels is scalp EEG** -- there is no
EOG, EMG or EKG channel. So the artifact-channel decoder that settled S2 C8 (two
lip electrodes at 0.6708 against 128 scalp channels) cannot be run here, and the
spatial map computed from a decoder's own weights is the substitute.

THE TWO ROIs, AND WHAT THEY ARE FOR
-----------------------------------
S18 found imagined-phrase decoding on this dataset rising monotonically with
frequency and peaking at 62-100 Hz, which is the myogenic spectral signature
rather than the mu/beta one (Muthukumaraswamy 2013, Front Hum Neurosci 7:138:
muscle bandwidth ~20-300 Hz overlaps entirely with high-frequency neural
activity). That verdict rests on spectrum alone. The discriminator that spectrum
cannot supply is LOCATION:

    CENTRAL_STRIP    FC/C/CP, over speech-motor cortex. Where genuine high-gamma
                     speech coding would sit if this were neural.
    TEMPORAL_CHAIN   T7/T8, FT7-10, TP7-10, plus F7/F8. Over temporalis,
                     masseter and the neck musculature. Where cranial EMG sits.

`theta` -- the spherical angle from the vertex -- is the same quantity
`channel_rois.py` uses to split ds003626, so the two datasets are described by
one geometric idea rather than two.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["BCIC_CHANNELS", "CENTRAL_STRIP", "TEMPORAL_CHAIN", "ROIS",
           "channel_indices", "channel_theta", "roi_mass", "weighted_mean_theta"]

# The EDF's own order. Identical in all 45 channels.tsv and in the EDF header.
BCIC_CHANNELS: Tuple[str, ...] = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8", "TP9", "CP5", "CP1", "CP2", "CP6", "TP10",
    "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7",
    "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6", "FT9", "FT7", "FC3", "FC4",
    "FT8", "FT10", "C5", "C1", "C2", "C6", "TP7", "CP3", "CPz", "CP4", "TP8",
    "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
)

# Over speech-motor cortex. Note there is no FCz on this cap.
CENTRAL_STRIP: Tuple[str, ...] = (
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
)

# Over temporalis, masseter and neck. FT9/FT10 and TP9/TP10 are the most
# inferior sites on the cap (theta ~115-121 deg) and sit closest to muscle.
TEMPORAL_CHAIN: Tuple[str, ...] = (
    "F7", "F8", "FT9", "FT7", "FT8", "FT10",
    "T7", "T8", "TP9", "TP7", "TP8", "TP10",
)

ROIS: Dict[str, Tuple[str, ...]] = {
    "central": CENTRAL_STRIP,
    "temporal": TEMPORAL_CHAIN,
}


def channel_indices(names: Sequence[str]) -> List[int]:
    """
    Positions of `names` within the cached channel axis, in registry order.

    Raises on an unknown name rather than dropping it -- a quietly shrunken
    channel set changes what a spatial claim is about while still producing a
    number.
    """
    lookup = {c: i for i, c in enumerate(BCIC_CHANNELS)}
    missing = [c for c in names if c not in lookup]
    if missing:
        raise KeyError(f"not BCIC2020-3 channels: {missing}")
    return sorted(lookup[c] for c in names)


_THETA: Dict[str, float] = {}


def channel_theta() -> Dict[str, float]:
    """
    Spherical angle from the vertex, in degrees, per channel.

    0 deg is Cz; the inferior temporal ring reaches ~121 deg. Positions come
    from MNE's `standard_1005` montage, which covers all 64 of these names
    exactly (checked in the test, not assumed).
    """
    if _THETA:
        return dict(_THETA)
    import mne
    m = mne.channels.make_standard_montage("standard_1005")
    pos = m.get_positions()["ch_pos"]
    missing = [c for c in BCIC_CHANNELS if c not in pos]
    if missing:
        raise KeyError(f"standard_1005 does not define {missing}")
    for c in BCIC_CHANNELS:
        p = np.asarray(pos[c], dtype=float)
        _THETA[c] = float(np.degrees(np.arccos(p[2] / np.linalg.norm(p))))
    return dict(_THETA)


def _check(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float).ravel()
    if w.shape[0] != len(BCIC_CHANNELS):
        raise ValueError(
            f"expected {len(BCIC_CHANNELS)} per-channel weights, got {w.shape[0]}")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative importances (use |coef|)")
    return w


def roi_mass(weights: np.ndarray) -> Dict[str, float]:
    """
    Fraction of total weight mass falling in each ROI.

    Reported alongside the centre of mass because the two fail differently: a
    map can have a peripheral mean theta because of one extreme electrode while
    most of its mass is central, and the fraction catches that.
    """
    w = _check(weights)
    total = w.sum()
    if total <= 0:
        return {k: float("nan") for k in ROIS}
    return {name: float(w[channel_indices(roi)].sum() / total)
            for name, roi in ROIS.items()}


def weighted_mean_theta(weights: np.ndarray) -> float:
    """
    Centre of mass of |weight| in channel space, expressed as mean theta.

    Higher = the decoder's information is more peripheral/inferior. This is the
    number `verify_breakthrough` Gate 4(a) asks for, computed for a linear
    decoder's coefficients rather than for EEGNet's spatial filters.
    """
    w = _check(weights)
    if w.sum() <= 0:
        return float("nan")
    th = channel_theta()
    return float(np.average([th[c] for c in BCIC_CHANNELS], weights=w))
"""
Channel registry and subset selection for the KaraOne caches.

Why this exists
---------------
The KaraOne caches store X, y and session but NOT channel names, so nothing
downstream can say which column is which electrode. That gap is what allowed a
non-cortical channel to sit inside the Route B cache unexamined. The order below
was reconstructed by replaying the exact pick used by
scripts/build_route_b_cache.py and scripts/build_cache.py --

    mne.pick_types(raw.info, eeg=True, stim=False, misc=False, eog=False)

-- against every locally available .cnt (MM12, MM14, MM15, MM16, MM18, MM20,
MM21). All seven produced an IDENTICAL 68-name order, and the same order appears
in the BIDS export (which additionally carries `Trigger`, dropped by the pick).
Verified 2026-07-31.

The 62 / 6 split
----------------
KaraOne is documented as 62 EEG channels. The recording carries 68. The six
extras are NOT cortical:

    M1, M2    mastoid electrodes -- reference sites, not cortical recording
    VEO, HEO  vertical / horizontal electro-oculogram -- eye movement
    EKG       electrocardiogram -- cardiac
    EMG       electromyogram

`mne.pick_types(eeg=True)` sweeps all six up because the .cnt header types them
as `eeg`, which is a property of the file, not of the electrode.

The re-reference argument
-------------------------
The caches were built with a common average reference computed over all 68
channels. A CAR is a subtraction of the channel mean, so ANY signal on ANY
channel is spread into every other channel at -1/68 of its amplitude. Selecting
a channel subset therefore does NOT remove that contribution -- it is already
baked into the stored values.

Re-referencing the subset to its own mean removes it exactly:

    stored_i = orig_i - mean_68(orig)
    stored_i - mean_S(stored) = orig_i - mean_S(orig)

The mean_68 term cancels, so the result is identical to having built the cache
from the subset alone. Hence `rereference=True` is the correct setting whenever
a subset is taken to EXCLUDE the influence of the dropped channels, and
`rereference=False` answers the different question of what a naive channel
selection would have given.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

__all__ = ["KARAONE_CHANNELS", "KARAONE_NONSCALP", "KARAONE_SCALP",
           "channel_indices", "select_channels", "SUBSETS"]

KARAONE_CHANNELS: Tuple[str, ...] = (
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2",
    "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
    "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "M1", "TP7",
    "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "M2", "P7", "P5",
    "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POZ",
    "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2", "VEO", "HEO", "EKG",
    "EMG",
)

# Not cortical. M1/M2 are on the head but are reference sites, so they are
# excluded from "scalp EEG" in the sense the manuscript uses the term.
KARAONE_NONSCALP: Tuple[str, ...] = ("M1", "M2", "VEO", "HEO", "EKG", "EMG")
KARAONE_SCALP: Tuple[str, ...] = tuple(
    c for c in KARAONE_CHANNELS if c not in set(KARAONE_NONSCALP))

SUBSETS = {
    "all": KARAONE_CHANNELS,
    "scalp": KARAONE_SCALP,
    "nonscalp": KARAONE_NONSCALP,
    "emg": ("EMG",),
    "noemg": tuple(c for c in KARAONE_CHANNELS if c != "EMG"),
}


def channel_indices(names: Sequence[str]) -> List[int]:
    """Positions of `names` within the cached channel axis, in cache order."""
    lookup = {c: i for i, c in enumerate(KARAONE_CHANNELS)}
    missing = [c for c in names if c not in lookup]
    if missing:
        raise KeyError(f"not KaraOne channels: {missing}")
    return sorted(lookup[c] for c in names)


def select_channels(X: np.ndarray, subset: str, *, rereference: bool
                    ) -> Tuple[np.ndarray, List[str]]:
    """
    Slice the channel axis of X, optionally re-referencing to the subset mean.

    Parameters
    ----------
    X : (n_trials, n_channels, n_samples). n_channels must be 68 -- this
        registry describes the KaraOne caches only, and a silent mismatch would
        mislabel every channel.
    subset : a key of SUBSETS.
    rereference : subtract the subset's own channel mean. See the module
        docstring -- this is what actually removes the dropped channels'
        contribution, rather than merely hiding those columns.

    Returns (X_subset, channel_names).
    """
    if subset not in SUBSETS:
        raise KeyError(f"unknown subset {subset!r}; known: {sorted(SUBSETS)}")
    if X.ndim != 3:
        raise ValueError(f"expected (trials, channels, samples), got {X.shape}")
    if X.shape[1] != len(KARAONE_CHANNELS):
        raise ValueError(
            f"channel registry describes {len(KARAONE_CHANNELS)} KaraOne "
            f"channels but X has {X.shape[1]}. Refusing to guess an alignment "
            f"-- this registry does not describe that cache.")

    idx = channel_indices(SUBSETS[subset])
    out = X[:, idx, :]
    if rereference:
        if len(idx) < 2:
            raise ValueError(
                f"cannot re-reference a {len(idx)}-channel subset to its own "
                f"mean: the result is identically zero.")
        out = out - out.mean(axis=1, keepdims=True)
    return out, [KARAONE_CHANNELS[i] for i in idx]

"""
Channel ROIs for the S17 artifact battery, on the KaraOne 10-20 layout.

Why this is a separate module from channel_rois.py
--------------------------------------------------
`src/preprocessing/channel_rois.py` describes ds003626's BioSemi 128 cap, whose
electrodes are named A1-D32 and carry no anatomy, so its ROIs had to be DERIVED
from montage geometry and then frozen. Those lists must not be regenerated (a
float boundary once silently changed the sensorimotor cap by 16 electrodes).

KaraOne needs none of that. Its 62 scalp channels carry standard 10-20 names, so
the ROIs below are simply read off the montage. Keeping them here leaves the
frozen BioSemi lists untouched.

The two scalp ROIs
------------------
SPEECH_MOTOR (21 ch)
    The frontocentral-central-centroparietal strip: FC*, C*, CP*. This is where
    the sensorimotor mu/beta generators and the ventral precentral speech-motor
    cortex project, so it is where a NEURAL speech-production signal must be
    largest. T7/T8 and FT7/FT8 are deliberately EXCLUDED despite being part of
    the "central" rows: they sit directly over the temporalis muscle, which is
    exactly the confound this battery is trying to separate out.

PERIPHERAL_TEMPORAL (22 ch)
    The outer rim: frontopolar, inferior frontal, the temporal chain and the
    occipital/cerebellar ring. These sit nearest the temporalis, masseter and
    neck musculature and the eyes, so this is where jaw/lip/tongue EMG and
    ocular artifact are largest and cortical speech-motor signal is smallest.

The 19 channels in neither ROI (the F*, P* and PO* mid-rows) are the
intermediate belt, excluded so the contrast is between clearly-cortical and
clearly-peripheral sites rather than a partition of everything.

21 vs 22 channels, which matters
--------------------------------
EEGNet's spatial convolution scales its capacity with channel count, so an
unmatched comparison confounds anatomy with capacity. The C8b control on
ds003626 had to carry that caveat (40 central vs 52 peripheral) because the
BioSemi montage falls in discrete shells that admit no equal split. KaraOne's
named montage does, and a one-channel difference removes the caveat: whichever
ROI wins here, the result is about location and not about model size.

The artifact ROIs
-----------------
KaraOne records four non-cortical channels alongside the 62 scalp electrodes
(plus the M1/M2 mastoid reference sites). Two of them are the controls this
project has never been able to run:

    EMG        a DEDICATED electromyogram channel. ds003626 had nothing
               equivalent — S2 C8 had to fall back on EXG7/8, periocular
               electrodes the authors happened to place near the mouth. An
               EMG-only decoder at or above the scalp result settles the
               question on its own.
    VEO, HEO   vertical / horizontal electro-oculogram.

A NOTE ON THE REFERENCE, which changes how these are read
---------------------------------------------------------
The caches were built with a common average reference over all 68 channels, so
every stored channel is `orig_i - mean_68(orig)`. Slicing columns does not undo
that. For a MULTI-channel subset the fix is exact — re-reference the subset to
its own mean and the mean_68 term cancels (see channels.py) — and that is what
the scalp ROIs use.

For a one- or two-channel artifact ROI it is not available: re-referencing a
single channel to itself gives identically zero, and re-referencing VEO+HEO to
their pair mean leaves one degree of freedom instead of two. Those ROIs are
therefore read UNREFERENCED, and what they contain is `orig_EMG - mean_68`,
i.e. essentially the whole EMG channel (its own contribution to mean_68 is
1/68) minus a faint copy of the scalp average. That biases the artifact
decoders UPWARD, which is the safe direction for an artifact control: it can
only make muscle easier to detect, never harder, so a null from one of these
cells is trustworthy and a positive is an upper bound.
"""
from __future__ import annotations

from typing import Dict, List

from src.preprocessing.channels import KARAONE_CHANNELS, KARAONE_SCALP

__all__ = ["SPEECH_MOTOR", "PERIPHERAL_TEMPORAL", "EMG_ONLY", "OCULAR",
           "ROIS", "SCALP_ROIS", "ARTIFACT_ROIS", "scalp_roi_indices",
           "cache_roi_indices"]

# Frontocentral / central / centroparietal strip. FT7, FT8, T7, T8 excluded —
# see the module docstring.
SPEECH_MOTOR: List[str] = [
    "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
]

# The outer rim: frontopolar, inferior frontal, the temporal chain, occipital.
PERIPHERAL_TEMPORAL: List[str] = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8",
    "FT7", "FT8", "T7", "T8", "TP7", "TP8",
    "P7", "P8", "PO7", "PO8", "CB1", "CB2", "O1", "OZ", "O2",
]

EMG_ONLY: List[str] = ["EMG"]
OCULAR: List[str] = ["VEO", "HEO"]

SCALP_ROIS = ("speech_motor", "peripheral_temporal")
ARTIFACT_ROIS = ("emg", "ocular")

ROIS: Dict[str, List[str]] = {
    "speech_motor": SPEECH_MOTOR,
    "peripheral_temporal": PERIPHERAL_TEMPORAL,
    "emg": EMG_ONLY,
    "ocular": OCULAR,
}


def _indices(roi: str, axis: "tuple[str, ...] | List[str]", axis_name: str) -> List[int]:
    if roi not in ROIS:
        raise KeyError(f"unknown ROI {roi!r}; have {sorted(ROIS)}")
    lookup = {c: i for i, c in enumerate(axis)}
    missing = [c for c in ROIS[roi] if c not in lookup]
    if missing:
        # Raise rather than return a smaller subset. A quietly shrunken ROI
        # changes what the control tests while still producing a number, which
        # is the failure mode this whole module exists to prevent.
        raise KeyError(
            f"ROI {roi!r}: {len(missing)} channel(s) absent from the {axis_name} "
            f"axis, e.g. {sorted(missing)[:5]}")
    return sorted(lookup[c] for c in ROIS[roi])


def scalp_roi_indices(roi: str) -> List[int]:
    """
    Positions of a scalp ROI within the 62-channel SCALP axis.

    Use this AFTER `select_channels(X, "scalp", rereference=True)`, which is the
    array these indices describe. Applying them to the raw 68-channel cache axis
    would shift every position — M1 sits at index 32, in the middle of the
    montage, so the error is not even a constant offset.
    """
    return _indices(roi, KARAONE_SCALP, "62-channel scalp")


def cache_roi_indices(roi: str) -> List[int]:
    """Positions of an ROI within the 68-channel cache axis, as stored."""
    return _indices(roi, KARAONE_CHANNELS, "68-channel cache")

"""
Channel subsets for the S2 C8b control, on the ds003626 BioSemi 128 layout.

The problem this solves
-----------------------
BioSemi's 128-channel cap names electrodes A1-A32, B1-B32, C1-C32, D1-D32.
Those names carry no anatomy, so a subset cannot be hand-listed from 10-20
labels. We therefore derive the subsets GEOMETRICALLY from MNE's standard
`biosemi128` montage and then freeze the resulting lists in this file, so the
subsets are reproducible without re-deriving them and reviewable by eye.

`theta` below is the spherical angle from the vertex (A1 = Cz, theta = 0),
i.e. how far down the head an electrode sits. It runs 0-115 degrees.

The two subsets
---------------
CENTRAL_SENSORIMOTOR (40 channels, theta <= 46 deg)
    A vertex-centred cap spanning left-to-right through the central strip.
    Justification: speech motor cortex (ventral precentral/postcentral) and
    the sensorimotor mu/beta generators sit under this cap; it is where a
    NEURAL speech-production signal must be largest.

PERIPHERAL_TEMPORAL (52 channels, theta >= 80 deg)
    The outer ring — inferior temporal, frontopolar and occipital rim.
    Justification: these electrodes sit nearest the temporalis, masseter and
    neck musculature and the eyes, so they are where jaw/lip/tongue EMG and
    ocular artifact are largest and cortical speech-motor signal is smallest.

The two sets are disjoint. They are NOT matched in channel count, because the
montage's electrodes fall in discrete concentric shells (1, 5, 8, 10, 16, 16,
20, 20, 20, 7, 5 channels at theta = 0, 11, 23, 34, 46, 57, 69, 80, 92, 103,
115 deg) and no pair of complete shell-unions has equal size. Splitting a
shell to force a match would mean choosing 8 of 20 equivalent electrodes
arbitrarily, so we keep whole shells and accept the imbalance.

The imbalance runs in the SAFE direction and this is what licenses the C8b
inference. EEGNet's spatial convolution scales its capacity with channel
count, so the 52-channel peripheral set is the ADVANTAGED one. If central (40)
still beats peripheral (52), the anatomical conclusion holds a fortiori. Only
the reverse outcome — peripheral beating central — would be confounded by
capacity, and that outcome requires a follow-up with a subsampled peripheral
set before it can be interpreted.

The 36 channels with 46 < theta < 80 belong to neither set. They are the
intermediate belt, excluded so the contrast is between clearly-cortical and
clearly-peripheral sites rather than a partition of everything.

EXG_CHANNELS is the 8-electrode periocular/chin/mastoid set, which lives in a
separate `*_exg-epo.fif` file and contains no cortical signal at all. An
EXG-only decoder above its significance threshold settles C8 on its own.

Regenerate with `python -m src.preprocessing.channel_rois --regenerate`.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

# theta <= 46 deg from vertex. Vertex-centred sensorimotor cap.
CENTRAL_SENSORIMOTOR: List[str] = [
    "A1", "A2", "A3", "A4", "A5", "A6", "A19", "A32",
    "B1", "B2", "B3", "B18", "B19", "B20", "B21", "B22", "B31", "B32",
    "C1", "C2", "C3", "C11", "C12", "C21", "C22", "C23", "C24", "C25",
    "D1", "D2", "D3", "D12", "D13", "D14", "D15", "D16", "D17", "D18",
    "D19", "D28",
]

# theta >= 80 deg from vertex. Inferior/peripheral rim.
PERIPHERAL_TEMPORAL: List[str] = [
    "A9", "A10", "A11", "A12", "A13", "A14", "A15", "A16",
    "A22", "A23", "A24", "A25", "A26", "A27", "A28", "A29",
    "B6", "B7", "B8", "B9", "B10", "B11", "B12", "B14", "B15",
    "B25", "B26", "B27", "B28",
    "C6", "C7", "C8", "C9", "C15", "C16", "C17", "C18",
    "C28", "C29", "C30", "C31",
    "D6", "D7", "D8", "D9", "D22", "D23", "D24", "D25", "D30", "D31", "D32",
]

EXG_CHANNELS: List[str] = [f"EXG{i}" for i in range(1, 9)]

# ds003626's 8 external electrodes, per Nieto et al. (2022) Sci Data 9:52.
# Placement is documented and it matters enormously here, because the four
# class labels are DIRECTIONS (up/down/right/left) cued by ARROWS:
#
#   EXG1, EXG2  left and right ear lobe        — reference, no neural activity
#   EXG3, EXG4  left and right temple          — HORIZONTAL eye movement
#   EXG5, EXG6  above/below the eye            — VERTICAL eye movement (blinks)
#   EXG7, EXG8  superior/inferior right        — MOUTH movement (the authors'
#               orbicularis oris                 own EMG-control channels)
#
# Horizontal EOG separates left from right and vertical EOG separates up from
# down, so the two together span the entire 4-class label set without any
# cortical involvement at all. Splitting the EXG block along these lines is
# what distinguishes an OCULAR account of a high EXG-only accuracy from an
# ARTICULATORY one, and EXG1+EXG2 give a built-in negative control: earlobe
# references should decode at chance whatever the truth is.
EXG_REFERENCE: List[str] = ["EXG1", "EXG2"]
EXG_EOG_HORIZONTAL: List[str] = ["EXG3", "EXG4"]
EXG_EOG_VERTICAL: List[str] = ["EXG5", "EXG6"]
EXG_EOG: List[str] = EXG_EOG_HORIZONTAL + EXG_EOG_VERTICAL
EXG_ORIS: List[str] = ["EXG7", "EXG8"]

# The 128 EEG channels in the order the cache stores them (BioSemi A1..D32).
BIOSEMI128_ORDER: List[str] = [
    f"{block}{i}" for block in "ABCD" for i in range(1, 33)
]

ROIS: Dict[str, List[str]] = {
    "central_sensorimotor": CENTRAL_SENSORIMOTOR,
    "peripheral_temporal": PERIPHERAL_TEMPORAL,
    "exg_only": EXG_CHANNELS,
    "exg_reference": EXG_REFERENCE,
    "exg_eog": EXG_EOG,
    "exg_eog_horizontal": EXG_EOG_HORIZONTAL,
    "exg_eog_vertical": EXG_EOG_VERTICAL,
    "exg_oris": EXG_ORIS,
}


def roi_indices(roi: str, ch_names: Sequence[str] = BIOSEMI128_ORDER) -> List[int]:
    """
    Positions of an ROI's channels within `ch_names`, in `ch_names` order.

    Raises if any ROI channel is missing rather than silently returning a
    smaller subset — a quietly shrunken ROI would change what the control
    tests while still producing a number.
    """
    if roi not in ROIS:
        raise KeyError(f"unknown ROI {roi!r}; have {sorted(ROIS)}")
    wanted = set(ROIS[roi])
    idx = [i for i, c in enumerate(ch_names) if c in wanted]
    found = {ch_names[i] for i in idx}
    missing = wanted - found
    if missing:
        raise ValueError(
            f"ROI {roi!r}: {len(missing)} channel(s) absent from the supplied "
            f"channel list, e.g. {sorted(missing)[:5]}")
    return idx


# Both cut points fall exactly ON a montage shell — 16 channels at theta = 46
# deg, 20 at theta = 80 deg — so whether the shell is kept comes down to the
# last bit of np.arccos, which is not portable across BLAS/libm builds. On
# macOS the 46 deg shell lands at or just under 46.0 and is kept; on Windows it
# computes 46.000000000000014, and `theta <= 46.0` drops all 16, shrinking the
# sensorimotor cap from 40 channels to 24. That would invert the capacity
# argument above — central would become the SMALLER set — and silently change
# which electrodes the C8b control tests.
#
# The tolerance resolves it in the intended direction: shells are ~11 deg
# apart, so 1e-6 cannot reach a neighbouring shell, and tests/test_channel_rois
# asserts exactly that. The FROZEN LISTS ARE UNCHANGED — this only makes the
# re-derivation reproduce them on any platform.
_SHELL_TOL_DEG = 1e-6


def _derive(theta_central: float = 46.0, theta_peripheral: float = 80.0):
    """Re-derive the lists from the montage. Used by --regenerate and by tests."""
    import numpy as np
    import mne

    m = mne.channels.make_standard_montage("biosemi128")
    pos = m.get_positions()["ch_pos"]
    names = list(m.ch_names)
    P = np.array([pos[c] for c in names])
    theta = np.degrees(np.arccos(P[:, 2] / np.linalg.norm(P, axis=1)))
    central = sorted((names[i] for i in range(len(names))
                      if theta[i] <= theta_central + _SHELL_TOL_DEG), key=_natkey)
    periph = sorted((names[i] for i in range(len(names))
                     if theta[i] >= theta_peripheral - _SHELL_TOL_DEG), key=_natkey)
    return central, periph, dict(zip(names, theta))


def _natkey(c: str):
    return (c[0], int(c[1:]))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true")
    a = ap.parse_args()
    central, periph, theta = _derive()
    print(f"central ({len(central)}): {central}")
    print(f"peripheral ({len(periph)}): {periph}")
    if not a.regenerate:
        print(f"\nmatches frozen lists: "
              f"central={central == sorted(CENTRAL_SENSORIMOTOR, key=_natkey)} "
              f"peripheral={periph == sorted(PERIPHERAL_TEMPORAL, key=_natkey)}")

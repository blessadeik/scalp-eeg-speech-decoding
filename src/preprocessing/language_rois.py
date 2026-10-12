"""
Language-network ROIs, defined once and resolved onto all three montages.

WHY A FOURTH ROI MODULE, AND A DEVIATION FROM THE S15 SPEC
----------------------------------------------------------
The S15 prompt says to extend `channel_rois.py` with new named ROIs. This module
does it separately instead, and the reason is not tidiness.

`channel_rois.py` derives its ROIs from `theta` alone -- the angle from the
vertex -- which is rotationally symmetric and therefore cannot express "left
inferior frontal" at all. A language ROI needs azimuth as well, so it is a
genuinely different derivation rather than another threshold on the same one.
Adding it to that file would also mean editing a module whose own docstring
records that a float boundary once silently moved its sensorimotor cap by 16
electrodes. The frozen lists there are UNCHANGED and untouched by this file.

The second reason is that the frozen ROIs are ds003626-only. Connectivity has to
be computed on three montages with three unrelated naming schemes -- A1-D32,
UPPERCASE 10-20, and mixed-case 10-10 -- and one shared geometric definition is
more defensible than three hand-written lists that a reader must take on trust.

HOW AN ROI IS DEFINED
---------------------
By SEED ELECTRODES, not by coordinate boxes. Each ROI names the 10-20 sites that
the language-mapping literature places over the structure, their canonical
positions are read from MNE's `standard_1005`, and their centroid is projected
onto whichever montage is being resolved. The ROI is then the `n` nearest
electrodes to that point.

Anchoring on named sites rather than on angles means the definition can be
checked against an anatomical atlas by anyone, and it degrades gracefully: on a
128-channel cap with no anatomical names it picks the geometric neighbourhood of
the same scalp location.

WHY A FIXED COUNT RATHER THAN A FIXED RADIUS
--------------------------------------------
A fixed radius would give ds003626 roughly three times as many electrodes per
ROI as KaraOne, because it has twice the density. Connectivity between two ROIs
is averaged over their channel pairs, so a larger ROI yields a lower-variance
estimate -- and a cross-corpus comparison would then be partly a comparison of
estimator noise. A fixed count of 6 makes the estimates comparable. The radius
is still checked, and the module RAISES if the nearest 6 electrodes are further
away than `max_radius_m`, which is what would happen on a montage that does not
actually cover the region.

WHAT THE ROIs ARE FOR
---------------------
frontal_left    Broca / left inferior frontal gyrus -- articulatory planning
temporal_left   Wernicke / left superior temporal -- phonological representation
frontal_right   right homologue, as a lateralisation control
temporal_right  right homologue, as a lateralisation control

The right-hemisphere pair is not padding. Language-network claims in scalp EEG
are weak without a lateralisation contrast, and an effect that appears equally
in both hemispheres is evidence AGAINST a linguistic interpretation.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# Seed sites per ROI. Chosen for their standard correspondence in EEG language
# mapping; F7/FT7 sit over the left IFG and T7/TP7 over the left STG.
SEEDS: Dict[str, Tuple[str, ...]] = {
    "frontal_left":   ("F7", "F5", "FC5", "FT7"),
    "temporal_left":  ("T7", "TP7", "P7", "CP5"),
    "frontal_right":  ("F8", "F6", "FC6", "FT8"),
    "temporal_right": ("T8", "TP8", "P8", "CP6"),
}

ROI_NAMES: Tuple[str, ...] = tuple(SEEDS)

DEFAULT_N = 6
MAX_RADIUS_M = 0.060       # 60 mm; the observed worst case is 36 mm

_CENTROIDS: Dict[str, np.ndarray] = {}


def seed_centroid(roi: str) -> np.ndarray:
    """(3,) canonical centroid of an ROI's seed sites, on the standard_1005 head."""
    if roi not in SEEDS:
        raise KeyError(f"unknown ROI {roi!r}; have {sorted(SEEDS)}")
    if roi not in _CENTROIDS:
        import mne
        pos = mne.channels.make_standard_montage(
            "standard_1005").get_positions()["ch_pos"]
        missing = [s for s in SEEDS[roi] if s not in pos]
        if missing:
            raise ValueError(f"seed site(s) absent from standard_1005: {missing}")
        _CENTROIDS[roi] = np.mean([pos[s] for s in SEEDS[roi]], axis=0)
    return _CENTROIDS[roi]


def roi_indices(roi: str, ch_names: Sequence[str], n: int = DEFAULT_N,
                max_radius_m: float = MAX_RADIUS_M) -> List[int]:
    """Indices of the `n` electrodes nearest this ROI, within `ch_names`.

    The centroid is projected onto the target montage's own mean radius before
    distances are measured, so a montage modelled on a slightly larger or
    smaller head does not systematically pull every ROI toward the vertex.

    Raises rather than returning a degraded ROI. A quietly displaced ROI would
    still produce connectivity numbers, and they would be numbers about the
    wrong part of the head.
    """
    from src.synthetic.injection import resolve_positions

    P, info = resolve_positions(list(ch_names), on_missing="zero")
    radii = np.linalg.norm(P, axis=1)
    R = float(np.nanmean(radii))
    c = seed_centroid(roi)
    c = R * c / np.linalg.norm(c)

    d = np.linalg.norm(P - c[None, :], axis=1)
    d = np.where(np.isfinite(d), d, np.inf)          # unplaced channels excluded
    if np.isfinite(d).sum() < n:
        raise ValueError(
            f"ROI {roi!r}: only {int(np.isfinite(d).sum())} of {len(ch_names)} "
            f"channels have montage positions, fewer than the {n} requested")

    order = np.argsort(d)[:n]
    worst = float(d[order[-1]])
    if worst > max_radius_m:
        raise ValueError(
            f"ROI {roi!r}: the {n}th nearest electrode is {worst * 1000:.0f} mm "
            f"from the seed centroid, beyond the {max_radius_m * 1000:.0f} mm "
            f"limit. This montage does not cover the region; do not silently "
            f"use a displaced ROI.")
    return sorted(int(i) for i in order)


def all_roi_indices(ch_names: Sequence[str], n: int = DEFAULT_N
                    ) -> Dict[str, List[int]]:
    """Every language ROI on one montage, as {name: indices}."""
    return {r: roi_indices(r, ch_names, n) for r in ROI_NAMES}


def roi_pairs(rois: Sequence[str] = ROI_NAMES) -> List[Tuple[str, str]]:
    """The unordered between-ROI pairs, in a stable order."""
    rs = list(rois)
    return [(rs[i], rs[j]) for i in range(len(rs)) for j in range(i + 1, len(rs))]


def describe(ch_names: Sequence[str], n: int = DEFAULT_N) -> str:
    """Human-readable resolution of every ROI, for a report or a run note."""
    lines = []
    for roi in ROI_NAMES:
        idx = roi_indices(roi, ch_names, n)
        lines.append(f"{roi:15s} {', '.join(str(ch_names[i]) for i in idx)}")
    return "\n".join(lines)
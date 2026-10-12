"""
Guards for the S17 KaraOne channel ROIs.

The C8b control on ds003626 nearly produced a wrong answer because a float
comparison silently shrank the sensorimotor cap from 40 channels to 24 (see the
tolerance note in src/preprocessing/channel_rois.py). These ROIs are hand-listed
from 10-20 names rather than derived geometrically, so that particular failure
cannot recur — but a typo, a duplicate, or an ROI drifting to include a
non-scalp channel would change what the control tests while still producing a
number. These assertions are cheap; rediscovering the problem is not.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.channels import KARAONE_CHANNELS, KARAONE_SCALP
from src.preprocessing.karaone_rois import (
    ARTIFACT_ROIS, PERIPHERAL_TEMPORAL, ROIS, SPEECH_MOTOR,
    scalp_roi_indices,
)


def test_every_roi_channel_is_a_real_karaone_channel():
    for name, chans in ROIS.items():
        unknown = [c for c in chans if c not in KARAONE_CHANNELS]
        assert not unknown, f"ROI {name!r} names non-KaraOne channels: {unknown}"


def test_no_roi_repeats_a_channel():
    for name, chans in ROIS.items():
        assert len(set(chans)) == len(chans), f"ROI {name!r} has duplicates"


def test_scalp_rois_contain_only_scalp_channels():
    """
    The whole point of the central-vs-peripheral contrast is that BOTH sides are
    cortical recording sites. A non-scalp channel leaking into either one would
    turn the comparison into a comparison with an artifact channel.
    """
    scalp = set(KARAONE_SCALP)
    for name in ("speech_motor", "peripheral_temporal"):
        stray = [c for c in ROIS[name] if c not in scalp]
        assert not stray, f"ROI {name!r} contains non-scalp channels: {stray}"


def test_the_two_scalp_rois_are_disjoint():
    assert not (set(SPEECH_MOTOR) & set(PERIPHERAL_TEMPORAL))


def test_scalp_rois_are_near_matched_in_size():
    """
    EEGNet's spatial convolution scales its capacity with channel count, so a
    large size mismatch would confound the anatomical comparison with a capacity
    one — the caveat that C8b on ds003626 had to carry (40 vs 52). KaraOne's
    10-20 layout allows a near match, and keeping it is what removes that
    caveat here. A drift of more than two channels means the lists were edited
    without re-checking the balance.
    """
    assert abs(len(SPEECH_MOTOR) - len(PERIPHERAL_TEMPORAL)) <= 2


def test_artifact_rois_contain_no_scalp_channel():
    scalp = set(KARAONE_SCALP)
    for name in ARTIFACT_ROIS:
        stray = [c for c in ROIS[name] if c in scalp]
        assert not stray, f"artifact ROI {name!r} contains scalp channels: {stray}"


def test_emg_roi_is_the_single_dedicated_emg_channel():
    assert ROIS["emg"] == ["EMG"]


def test_scalp_roi_indices_index_the_62_channel_scalp_axis():
    """
    scalp_roi_indices must index a 62-channel SCALP array, not the 68-channel
    cache. Handing it 68 channels would silently return positions shifted by
    however many non-scalp channels sort earlier — M1 sits at index 32, in the
    middle of the montage, so the shift is not even a constant offset.
    """
    idx = scalp_roi_indices("speech_motor")
    assert [KARAONE_SCALP[i] for i in idx] == sorted(
        SPEECH_MOTOR, key=KARAONE_SCALP.index)
    assert max(idx) < len(KARAONE_SCALP)


def test_scalp_roi_indices_rejects_an_artifact_roi():
    """An artifact ROI has no positions on the scalp axis; asking must raise."""
    with pytest.raises(KeyError):
        scalp_roi_indices("emg")


def test_scalp_roi_indices_slice_the_right_columns():
    X = np.arange(len(KARAONE_SCALP), dtype=float)[None, :, None]
    idx = scalp_roi_indices("peripheral_temporal")
    got = X[:, idx, :].ravel().astype(int).tolist()
    assert got == sorted(KARAONE_SCALP.index(c) for c in PERIPHERAL_TEMPORAL)


def test_unknown_roi_raises_rather_than_returning_empty():
    with pytest.raises(KeyError):
        scalp_roi_indices("no_such_roi")

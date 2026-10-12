"""
The C8b channel subsets must be reproducible, disjoint and capacity-matched.

The conclusion C8b draws is "central beats peripheral, therefore the signal is
cortical rather than muscular". That inference only holds if the two subsets
differ in ANATOMY and nothing else — in particular not in channel count, since
EEGNet's spatial convolution scales with it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.channel_rois import (  # noqa: E402
    BIOSEMI128_ORDER, CENTRAL_SENSORIMOTOR, EXG_CHANNELS, EXG_EOG,
    EXG_EOG_HORIZONTAL, EXG_EOG_VERTICAL, EXG_ORIS, EXG_REFERENCE,
    PERIPHERAL_TEMPORAL, ROIS, _derive, _natkey, roi_indices,
)


def test_subset_sizes_and_direction_of_the_imbalance():
    """
    The sets are whole montage shells, so they are not equal in size. What
    must hold is the DIRECTION: peripheral must be the larger, i.e. the
    capacity-advantaged set, so that 'central beats peripheral' is a
    conservative conclusion rather than a confounded one.
    """
    assert len(CENTRAL_SENSORIMOTOR) == 40
    assert len(PERIPHERAL_TEMPORAL) == 52
    assert len(PERIPHERAL_TEMPORAL) > len(CENTRAL_SENSORIMOTOR)


def test_subsets_are_disjoint():
    assert not (set(CENTRAL_SENSORIMOTOR) & set(PERIPHERAL_TEMPORAL))


def test_no_duplicates_and_all_valid_channels():
    for name, chans in (("central", CENTRAL_SENSORIMOTOR),
                        ("peripheral", PERIPHERAL_TEMPORAL)):
        assert len(set(chans)) == len(chans), f"{name} has duplicates"
        unknown = set(chans) - set(BIOSEMI128_ORDER)
        assert not unknown, f"{name} has non-BioSemi channels: {unknown}"


def test_cache_channel_order_is_the_biosemi_order():
    assert len(BIOSEMI128_ORDER) == 128
    assert BIOSEMI128_ORDER[0] == "A1"
    assert BIOSEMI128_ORDER[32] == "B1"
    assert BIOSEMI128_ORDER[-1] == "D32"


def test_central_cap_contains_the_vertex():
    """A1 is Cz. A sensorimotor cap that excludes the vertex is not one."""
    assert "A1" in CENTRAL_SENSORIMOTOR
    assert "A1" not in PERIPHERAL_TEMPORAL


def test_frozen_lists_match_the_montage_derivation():
    """
    The frozen lists must be exactly what the geometry produces. If MNE's
    biosemi128 montage ever changes, this fails loudly instead of letting the
    control silently test a different set of electrodes.
    """
    central, periph, _ = _derive()
    assert central == sorted(CENTRAL_SENSORIMOTOR, key=_natkey)
    assert periph == sorted(PERIPHERAL_TEMPORAL, key=_natkey)


# ── the boundary shells ─────────────────────────────────────────────────────
# The montage's electrodes sit in discrete shells, and BOTH cut points fall
# exactly ON a shell: 16 channels at theta = 46 deg and 20 at theta = 80 deg.
# Whether `theta <= 46.0` accepts that shell therefore depends on the last bit
# of np.arccos, which is not portable. On macOS the 46 deg shell computes at or
# just below 46.0 and is kept; on Windows it computes 46.000000000000014 and a
# strict comparison drops all 16, silently shrinking the sensorimotor cap from
# 40 channels to 24 and inverting the capacity argument that licenses the C8b
# inference. These tests pin the intent — whole shells, on any platform.

def test_derivation_returns_whole_shells_on_any_platform():
    central, periph, _ = _derive()
    assert len(central) == 40, (
        f"central came out {len(central)}; the 16-channel shell sitting exactly "
        f"on the 46 deg cut was dropped by a floating-point comparison")
    assert len(periph) == 52, f"peripheral came out {len(periph)}"


def test_channels_exactly_on_each_cut_are_included():
    """A1 is the vertex; A5 sits exactly on 46 deg; A22 exactly on 80 deg."""
    central, periph, theta = _derive()
    assert abs(theta["A5"] - 46.0) < 1e-6, "A5 is meant to sit on the 46 deg cut"
    assert abs(theta["A22"] - 80.0) < 1e-6, "A22 is meant to sit on the 80 deg cut"
    assert "A5" in central, "the 46 deg shell belongs to the central cap"
    assert "A22" in periph, "the 80 deg shell belongs to the peripheral ring"


def test_the_tolerance_cannot_reach_a_neighbouring_shell():
    """
    Shells are ~11 deg apart, so the tolerance is safe by four orders of
    magnitude. Tightening the cut by a hair must drop exactly the boundary
    shell and nothing else — proof the tolerance is not masking a real change.
    """
    central_at_46, _, _ = _derive()
    central_below, _, _ = _derive(theta_central=45.0)
    assert len(central_at_46) == 40
    assert len(central_below) == 24, (
        "moving the cut below 46 deg should drop exactly the 16-channel shell")
    assert set(central_below) < set(central_at_46)


def test_roi_indices_are_positions_into_the_cache_axis():
    idx = roi_indices("central_sensorimotor")
    assert len(idx) == 40
    assert idx == sorted(idx), "indices must be in channel-axis order"
    assert all(0 <= i < 128 for i in idx)
    assert {BIOSEMI128_ORDER[i] for i in idx} == set(CENTRAL_SENSORIMOTOR)


def test_roi_indices_raise_on_missing_channels():
    """A silently shrunken ROI still yields a number, which is the danger."""
    with pytest.raises(ValueError):
        roi_indices("central_sensorimotor", ch_names=BIOSEMI128_ORDER[:10])
    with pytest.raises(KeyError):
        roi_indices("no_such_roi")


def test_exg_is_eight_channels_and_separate_from_eeg():
    assert EXG_CHANNELS == [f"EXG{i}" for i in range(1, 9)]
    assert not (set(EXG_CHANNELS) & set(BIOSEMI128_ORDER))
    assert set(ROIS) == {
        "central_sensorimotor", "peripheral_temporal", "exg_only",
        "exg_reference", "exg_eog", "exg_eog_horizontal", "exg_eog_vertical",
        "exg_oris"}


def test_exg_subsets_partition_the_block_by_documented_placement():
    """
    Per Nieto et al. (2022): EXG1-2 earlobe reference, EXG3-4 horizontal EOG,
    EXG5-6 vertical EOG, EXG7-8 orbicularis oris. The four pairs must be
    disjoint and together cover all 8 — a subset that silently overlapped
    another would make the C8e attribution meaningless.
    """
    pairs = [EXG_REFERENCE, EXG_EOG_HORIZONTAL, EXG_EOG_VERTICAL, EXG_ORIS]
    for p in pairs:
        assert len(p) == 2
    union = [c for p in pairs for c in p]
    assert len(union) == len(set(union)) == 8
    assert set(union) == set(EXG_CHANNELS)
    assert EXG_EOG == EXG_EOG_HORIZONTAL + EXG_EOG_VERTICAL
    # the authors' EMG-control channels, from lib/EMG_Control.py
    assert EXG_ORIS == ["EXG7", "EXG8"]


def test_exg_roi_indices_address_the_exg_channel_axis():
    """EXG subsets index into the 8-channel EXG cache, not the 128-ch EEG one."""
    assert roi_indices("exg_oris", EXG_CHANNELS) == [6, 7]
    assert roi_indices("exg_reference", EXG_CHANNELS) == [0, 1]
    assert roi_indices("exg_eog", EXG_CHANNELS) == [2, 3, 4, 5]

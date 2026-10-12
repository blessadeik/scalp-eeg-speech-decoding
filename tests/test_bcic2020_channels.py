"""
Guards for the BCIC2020-3 channel registry.

The caches store X, y and session but NOT channel names — the same gap that let a
non-cortical channel sit unexamined inside the KaraOne Route B cache for months
(see src/preprocessing/channels.py). This registry is the only thing that says
which column of a BCIC2020-3 cache is which electrode, so a silent drift in it
would mislabel every spatial result computed downstream.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.preprocessing.bcic2020_channels import (
    BCIC_CHANNELS, CENTRAL_STRIP, TEMPORAL_CHAIN, channel_indices,
    channel_theta, roi_mass,
)

RAW = Path("data/raw/bcic2020_3")


def test_registry_is_64_channels_with_no_duplicates():
    assert len(BCIC_CHANNELS) == 64
    assert len(set(BCIC_CHANNELS)) == 64


def test_registry_matches_the_dataset_on_disk():
    """The frozen order must equal what every channels.tsv says, in order."""
    import csv
    files = sorted(RAW.glob("sub-*/eeg/*_channels.tsv"))
    if not files:
        pytest.skip("BCIC2020-3 not downloaded")
    for f in files:
        with open(f, newline="", encoding="utf-8-sig") as fh:
            names = tuple(r["name"] for r in csv.DictReader(fh, delimiter="\t"))
        assert names == BCIC_CHANNELS, f"{f.name} disagrees with the registry"


def test_registry_matches_the_edf_channel_order():
    """channels.tsv could agree with itself and still not match the signal."""
    import mne
    mne.set_log_level("ERROR")
    edfs = sorted(RAW.glob("sub-*/eeg/*_eeg.edf"))
    if not edfs:
        pytest.skip("BCIC2020-3 not downloaded")
    raw = mne.io.read_raw_edf(edfs[0], preload=False, verbose=False)
    assert tuple(raw.ch_names) == BCIC_CHANNELS


def test_this_montage_is_not_karaone_or_biosemi():
    """
    Documents why a third registry exists rather than reusing one of the two.

    KaraOne is UPPERCASE and has CB1/CB2 and FPZ; this has none of those, has no
    FCz at all, and adds the inferior sites (FT9/FT10, TP9/TP10, PO9/PO10) a
    peripheral ROI most wants.
    """
    assert "FCz" not in BCIC_CHANNELS and "FCZ" not in BCIC_CHANNELS
    assert "CB1" not in BCIC_CHANNELS and "CB2" not in BCIC_CHANNELS
    assert "Fp1" in BCIC_CHANNELS and "FP1" not in BCIC_CHANNELS   # mixed case
    for c in ("FT9", "FT10", "TP9", "TP10", "PO9", "PO10"):
        assert c in BCIC_CHANNELS


def test_channel_indices_are_positions_in_registry_order():
    idx = channel_indices(["Cz", "Fp1"])
    assert [BCIC_CHANNELS[i] for i in idx] == ["Fp1", "Cz"]   # sorted by position


def test_unknown_channel_raises_rather_than_being_dropped():
    with pytest.raises(KeyError):
        channel_indices(["Cz", "NotAnElectrode"])


def test_theta_is_zero_at_the_vertex_and_large_at_the_rim():
    """
    theta = spherical angle from the vertex, the same quantity
    src/preprocessing/channel_rois.py uses to separate central from peripheral
    on ds003626. Cz is the vertex; the inferior temporal ring is furthest.
    """
    th = channel_theta()
    assert set(th) == set(BCIC_CHANNELS)
    assert th["Cz"] < 10
    for c in ("FT9", "FT10", "TP9", "TP10"):
        assert th[c] > 100, f"{c} should sit on the inferior rim"
    assert th["Cz"] < th["C3"] < th["T7"]


def test_the_two_rois_are_disjoint_and_non_empty():
    assert set(CENTRAL_STRIP) & set(TEMPORAL_CHAIN) == set()
    assert len(CENTRAL_STRIP) >= 10 and len(TEMPORAL_CHAIN) >= 8


def test_rois_contain_only_real_channels():
    for name, roi in (("central", CENTRAL_STRIP), ("temporal", TEMPORAL_CHAIN)):
        unknown = [c for c in roi if c not in BCIC_CHANNELS]
        assert not unknown, f"{name} ROI names non-BCIC channels: {unknown}"


def test_the_temporal_chain_really_is_more_peripheral_than_the_central_strip():
    """If this fails the ROIs are mislabelled and every spatial reading inverts."""
    th = channel_theta()
    assert (np.mean([th[c] for c in TEMPORAL_CHAIN])
            > np.mean([th[c] for c in CENTRAL_STRIP]) + 30)


def test_roi_mass_is_a_normalised_fraction():
    w = np.ones(64)
    m = roi_mass(w)
    assert 0.0 <= m["central"] <= 1.0 and 0.0 <= m["temporal"] <= 1.0
    # Uniform weights: mass fraction is just the channel-count fraction.
    assert m["central"] == pytest.approx(len(CENTRAL_STRIP) / 64)
    assert m["temporal"] == pytest.approx(len(TEMPORAL_CHAIN) / 64)


def test_roi_mass_follows_the_weights():
    w = np.zeros(64)
    for c in TEMPORAL_CHAIN:
        w[BCIC_CHANNELS.index(c)] = 1.0
    m = roi_mass(w)
    assert m["temporal"] == pytest.approx(1.0)
    assert m["central"] == pytest.approx(0.0)


def test_roi_mass_rejects_the_wrong_length():
    with pytest.raises(ValueError):
        roi_mass(np.ones(62))
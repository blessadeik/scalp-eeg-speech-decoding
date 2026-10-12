"""Channel registry / subset selection — written before the feature is wired
into the trainer, per the working agreement in PROTOCOL.md."""
from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.channels import (
    KARAONE_CHANNELS, KARAONE_NONSCALP, KARAONE_SCALP, SUBSETS,
    channel_indices, select_channels,
)


def test_registry_shape_matches_the_caches():
    assert len(KARAONE_CHANNELS) == 68
    assert len(set(KARAONE_CHANNELS)) == 68
    assert len(KARAONE_SCALP) == 62      # the documented KaraOne EEG count
    assert len(KARAONE_NONSCALP) == 6


def test_scalp_and_nonscalp_partition_the_registry():
    assert set(KARAONE_SCALP) | set(KARAONE_NONSCALP) == set(KARAONE_CHANNELS)
    assert set(KARAONE_SCALP) & set(KARAONE_NONSCALP) == set()


def test_the_six_extras_are_named_and_are_not_cortical():
    assert set(KARAONE_NONSCALP) == {"M1", "M2", "VEO", "HEO", "EKG", "EMG"}


def test_indices_are_in_cache_order():
    idx = channel_indices(["EMG", "FP1"])
    assert idx == sorted(idx)
    assert idx[0] == 0 and idx[-1] == 67


def test_all_subset_is_a_no_op():
    X = np.random.default_rng(0).normal(size=(5, 68, 32))
    out, names = select_channels(X, "all", rereference=False)
    assert np.array_equal(out, X)
    assert names == list(KARAONE_CHANNELS)


def test_rereferencing_zeroes_the_channel_sum():
    X = np.random.default_rng(1).normal(size=(4, 68, 16))
    out, _ = select_channels(X, "scalp", rereference=True)
    assert out.shape[1] == 62
    assert np.abs(out.sum(axis=1)).max() < 1e-10


def test_rereference_removes_the_dropped_channels_exactly():
    """The claim the Route B audit rests on.

    Building a cache from a subset and CAR-ing it must equal taking the
    68-channel CAR-ed cache, slicing, and re-CAR-ing. If this fails, a
    scalp-only decode is not actually free of the dropped channels.
    """
    rng = np.random.default_rng(2)
    orig = rng.normal(size=(6, 68, 24))
    orig[:, 67, :] += 500.0            # a huge artifact on EMG

    stored = orig - orig.mean(axis=1, keepdims=True)          # cache-time CAR
    got, _ = select_channels(stored, "scalp", rereference=True)

    idx = channel_indices(KARAONE_SCALP)
    want = orig[:, idx, :] - orig[:, idx, :].mean(axis=1, keepdims=True)
    assert np.allclose(got, want, atol=1e-9)


def test_selection_without_rereferencing_does_NOT_remove_them():
    # The counterpart of the test above, and the reason both runs are needed:
    # dropping the columns leaves the CAR spill behind.
    rng = np.random.default_rng(3)
    orig = rng.normal(size=(6, 68, 24))
    orig[:, 67, :] += 500.0
    stored = orig - orig.mean(axis=1, keepdims=True)
    naive, _ = select_channels(stored, "scalp", rereference=False)
    idx = channel_indices(KARAONE_SCALP)
    want = orig[:, idx, :] - orig[:, idx, :].mean(axis=1, keepdims=True)
    assert not np.allclose(naive, want, atol=1e-3)


def test_wrong_channel_count_raises_rather_than_mislabelling():
    X = np.zeros((2, 128, 10))          # a ds003626 cache
    with pytest.raises(ValueError, match="Refusing to guess"):
        select_channels(X, "scalp", rereference=False)


def test_single_channel_subset_cannot_be_rereferenced():
    X = np.zeros((2, 68, 10))
    with pytest.raises(ValueError, match="identically zero"):
        select_channels(X, "emg", rereference=True)
    out, names = select_channels(X, "emg", rereference=False)
    assert names == ["EMG"] and out.shape[1] == 1


def test_every_subset_key_resolves():
    X = np.random.default_rng(4).normal(size=(3, 68, 8))
    for key in SUBSETS:
        out, names = select_channels(X, key, rereference=False)
        assert out.shape[1] == len(names) == len(SUBSETS[key])

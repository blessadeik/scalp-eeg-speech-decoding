"""
Tests for the Route B time-shift and drift controls.

Two things would silently invalidate this stage. A trial contributes BOTH a
rest and a speech example, so if they land on opposite sides of a split the
model has seen adjacent seconds of the same recording. And the arrays are
stored rest-block then speech-block, so any split by ROW POSITION selects all
rest and no speech, which is how a first attempt at the drift control would
fail while still producing a plausible number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.route_b_time_controls import (CONTRASTS, WIN,  # noqa: E402
                                           half_mask, loso_folds)


def _toy(n_sub=3, per=8):
    """Rest block then speech block, matching the cache's real layout."""
    sub, tid, y = [], [], []
    for s in range(n_sub):
        for lab in (0, 1):
            sub += [f"MM{s:02d}"] * per
            tid += list(range(per))
            y += [lab] * per
    return np.array(sub), np.array(tid), np.array(y)


def test_the_layout_this_guards_against_is_real():
    """Row position is perfectly confounded with class in this cache."""
    sub, tid, y = _toy()
    rows = np.flatnonzero(sub == "MM00")
    first_by_position = rows[:len(rows) // 2]
    assert set(y[first_by_position]) == {0}, (
        "splitting by row position selects rest only; that is why half_mask "
        "splits on trial id instead")


def test_half_mask_splits_on_acquisition_order_and_keeps_both_classes():
    sub, tid, y = _toy()
    rows = np.flatnonzero(sub == "MM00")
    early = half_mask(tid, sub, rows, first=True)
    late = half_mask(tid, sub, rows, first=False)
    assert set(y[early]) == {0, 1}, "each half must contain both classes"
    assert set(y[late]) == {0, 1}
    assert not (set(early.tolist()) & set(late.tolist()))
    assert tid[early].max() <= tid[late].min()


def test_the_two_halves_partition_the_subject():
    sub, tid, y = _toy()
    rows = np.flatnonzero(sub == "MM01")
    early = half_mask(tid, sub, rows, first=True)
    late = half_mask(tid, sub, rows, first=False)
    assert sorted(np.concatenate([early, late]).tolist()) == sorted(rows.tolist())


def test_half_mask_is_computed_per_subject_not_globally():
    """A global median would put whole subjects on one side."""
    sub = np.array(["A"] * 8 + ["B"] * 8)
    tid = np.array(list(range(8)) + list(range(100, 108)))
    rows = np.arange(16)
    early = half_mask(tid, sub, rows, first=True)
    assert set(sub[early]) == {"A", "B"}, "both subjects must contribute"


def test_loso_folds_never_share_a_subject():
    sub, tid, y = _toy()
    for s, tr, te in loso_folds(sub):
        assert set(sub[tr]) & set(sub[te]) == set()
        assert set(sub[te]) == {s}


def test_a_trial_id_never_straddles_a_loso_fold():
    """
    The leakage that matters: a trial's rest and its speech are adjacent
    seconds of one recording. LOSO makes this structurally impossible, and the
    run asserts it anyway because the drift arms re-slice within subject.
    """
    sub, tid, y = _toy()
    for s, tr, te in loso_folds(sub):
        shared = (set(zip(sub[tr].tolist(), tid[tr].tolist()))
                  & set(zip(sub[te].tolist(), tid[te].tolist())))
        assert not shared


# --- the contrast design ------------------------------------------------------

def test_the_adjacent_contrast_really_is_closer_in_time():
    """
    The whole argument. Latencies from the cache manifest:
      clearing_onset_2  -5.0 to -3.0     clearing_offset_2  -2.0 to 0.0
      thinking_onset_2  +2.0 to +4.0     thinking_offset_2  +5.0 to +7.0
    """
    lat = {"clearing_onset_2": (-5.0, -3.0), "clearing_offset_2": (-2.0, 0.0),
           "thinking_onset_2": (2.0, 4.0), "thinking_offset_2": (5.0, 7.0)}
    gaps = {n: lat[sk][0] - lat[rk][1] for n, (rk, sk, _) in CONTRASTS.items()}
    assert gaps["separated"] == pytest.approx(5.0)
    assert gaps["adjacent"] == pytest.approx(2.0)
    assert gaps["adjacent"] < gaps["separated"], \
        "the time-matched arm must actually reduce the elapsed-time gap"


def test_every_contrast_pairs_a_rest_window_with_a_speech_window():
    for name, (rk, sk, why) in CONTRASTS.items():
        assert rk.startswith("clearing"), name
        assert sk.startswith("thinking"), name
        assert why, f"{name} must record what it controls"


def test_window_length_matches_the_two_second_variants():
    assert WIN == 2.0
    for _, (rk, sk, _) in CONTRASTS.items():
        assert rk.endswith("_2") and sk.endswith("_2"), \
            "mixing 2 s and 4 s variants would compare different bandwidths"


# --- the loader, against the REAL cache ---------------------------------------
# The tests above exercised the split logic with toy arrays and all passed while
# load_variant was broken: it read `z[key]` where the cache stores
# `X_<key>`. A unit test that never touches the real file cannot catch a
# schema mismatch, so these read the actual npz.

REAL = Path.home() / "eeg_cache" / "karaone_route_b_timeshift_128.0hz_1.0-45.0"
needs_cache = pytest.mark.skipif(not REAL.exists(),
                                 reason="timeshift cache not present")


@needs_cache
def test_every_variant_the_contrasts_name_exists_in_the_cache():
    npz = sorted(REAL.glob("sub-*.npz"))[0]
    with np.load(npz, allow_pickle=True) as z:
        keys = set(z.keys())
    for name, (rk, sk, _) in CONTRASTS.items():
        for k in (rk, sk):
            assert f"X_{k}" in keys, f"{name}: X_{k} missing from {npz.name}"
            assert f"ids_{k}" in keys, f"{name}: ids_{k} missing"


@needs_cache
def test_load_variant_returns_aligned_arrays():
    from scripts.route_b_time_controls import load_variant
    X, y, sub, tid, man = load_variant("clearing_offset_2", "thinking_onset_2")
    assert len(X) == len(y) == len(sub) == len(tid)
    assert set(np.unique(y)) == {0, 1}
    assert (y == 0).sum() == (y == 1).sum(), "rest and speech must be balanced"
    assert X.ndim == 3 and X.shape[2] == int(WIN * 128), \
        "a 2 s window at 128 Hz is 256 samples"
    assert len(set(sub.tolist())) >= 10


@needs_cache
def test_each_trial_id_appears_once_per_class_per_subject():
    """The pairing the trial-id grouping depends on."""
    from scripts.route_b_time_controls import load_variant
    _, y, sub, tid, _ = load_variant("clearing_offset_2", "thinking_onset_2")
    s = sub[0]
    m = sub == s
    assert sorted(tid[m & (y == 0)].tolist()) == sorted(tid[m & (y == 1)].tolist())


@needs_cache
def test_a_wrong_variant_name_fails_loudly_and_names_what_exists():
    from scripts.route_b_time_controls import load_variant
    with pytest.raises(KeyError, match="available"):
        load_variant("clearing_not_a_variant", "thinking_onset_2")

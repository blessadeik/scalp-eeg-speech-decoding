"""
ds003626 has shipped TWO different class encodings in events.dat col1.

The v1.0.0 derivatives — the ones every run in result_logs/ was produced from,
and the ones docs/DATASETS.md section 1.2 documents — code the four direction
words as 1,2,3,4. A later OpenNeuro release codes them 0,1,2,3. The loader
filtered on `classes=(1,2,3,4)`, so against the newer release it silently
dropped class 0 entirely and kept exactly 75% of every condition: 846 instead
of 1128, 1677 instead of 2236, 1707 instead of 2276. Nothing raised. The caches
built, the manifests looked plausible, and the task quietly became 3-class.

Everything downstream assumes the 1-based convention — the `cond*10 + class`
label encoding, CLASS_NAMES, prompt derivation, `y-1`/`y-11` direction
recovery, and the frozen split hashes in result_logs/s0_legacy_splits.json.
So the fix normalises on read rather than changing the convention.

Written before the feature, per the working agreement in PROTOCOL.md.
"""
from __future__ import annotations

import glob
import pickle
from pathlib import Path

import numpy as np
import pytest

from src.dataio.inner_speech_derivatives_loader import (
    DEFAULT_DERIV,
    normalize_class_codes,
)

# docs/DATASETS.md section 1.1, and independently reproduced from the download
# on 2026-08-18: condition totals over all 10 subjects x 3 sessions.
EXPECTED_PER_CONDITION = {0: 1128, 1: 2236, 2: 2276}
EXPECTED_TOTAL = 5640


# ── the pure normaliser ─────────────────────────────────────────────────────

def test_one_based_codes_pass_through_unchanged():
    cls = np.array([1, 2, 3, 4, 1, 4])
    assert normalize_class_codes(cls).tolist() == [1, 2, 3, 4, 1, 4]


def test_zero_based_codes_are_shifted_to_the_one_based_convention():
    cls = np.array([0, 1, 2, 3, 0, 3])
    assert normalize_class_codes(cls).tolist() == [1, 2, 3, 4, 1, 4]


def test_the_shift_preserves_class_identity_not_just_the_count():
    """
    The failure this guards against is a shift that keeps 4 classes but permutes
    which word each code means, which would silently relabel every trial.
    Under 0-based coding, code 0 is the FIRST class and must become 1.
    """
    zero_based = np.array([0, 1, 2, 3])
    one_based = np.array([1, 2, 3, 4])
    assert normalize_class_codes(zero_based).tolist() == one_based.tolist()
    assert normalize_class_codes(one_based).tolist() == one_based.tolist()


def test_an_unrecognised_encoding_raises_rather_than_guessing():
    """A third encoding must stop the build, not be silently coerced."""
    with pytest.raises(ValueError):
        normalize_class_codes(np.array([1, 2, 3, 4, 5]))
    with pytest.raises(ValueError):
        normalize_class_codes(np.array([0, 1, 2, 3, 4]))
    with pytest.raises(ValueError):
        normalize_class_codes(np.array([7, 8, 9, 10]))


def test_an_empty_class_column_raises():
    with pytest.raises(ValueError):
        normalize_class_codes(np.array([], dtype=int))


def test_the_normaliser_does_not_mutate_its_input():
    cls = np.array([0, 1, 2, 3])
    normalize_class_codes(cls)
    assert cls.tolist() == [0, 1, 2, 3]


# ── against the real derivatives, whichever release is on this machine ──────

def _event_files() -> list[Path]:
    return sorted(Path(p) for p in
                  glob.glob(str(DEFAULT_DERIV / "sub-*" / "ses-*" / "*_events.dat")))


def _require_derivatives() -> list[Path]:
    files = _event_files()
    if not files:
        pytest.skip("ds003626 derivatives not present on this machine")
    return files


def test_every_session_normalises_to_the_four_documented_classes():
    for p in _require_derivatives():
        ev = np.asarray(pickle.load(open(p, "rb")))
        cls = normalize_class_codes(ev[:, 1].astype(int))
        assert set(cls.tolist()) == {1, 2, 3, 4}, f"{p.name}: {set(cls.tolist())}"


def test_no_trial_is_lost_to_the_class_filter():
    """
    The regression itself: filtering normalised codes on (1,2,3,4) must keep
    EVERY row. Any loss means the encoding was misread.
    """
    kept = total = 0
    for p in _require_derivatives():
        ev = np.asarray(pickle.load(open(p, "rb")))
        cls = normalize_class_codes(ev[:, 1].astype(int))
        total += len(cls)
        kept += int(np.isin(cls, (1, 2, 3, 4)).sum())
    assert total == EXPECTED_TOTAL, f"expected {EXPECTED_TOTAL} rows, found {total}"
    assert kept == total, f"class filter dropped {total - kept} of {total} trials"


def test_condition_totals_match_the_documented_counts():
    per_cond = {0: 0, 1: 0, 2: 0}
    for p in _require_derivatives():
        ev = np.asarray(pickle.load(open(p, "rb")))
        cls = normalize_class_codes(ev[:, 1].astype(int))
        cond = ev[:, 2].astype(int)
        keep = np.isin(cls, (1, 2, 3, 4))
        for c in per_cond:
            per_cond[c] += int(((cond == c) & keep).sum())
    assert per_cond == EXPECTED_PER_CONDITION


def test_classes_stay_balanced_within_every_condition():
    """
    docs/DATASETS.md section 1.6: 282 / 559 / 569 per class for conditions
    0 / 1 / 2. An off-by-one that dropped a class would also break balance.
    """
    counts = {0: {}, 1: {}, 2: {}}
    for p in _require_derivatives():
        ev = np.asarray(pickle.load(open(p, "rb")))
        cls = normalize_class_codes(ev[:, 1].astype(int))
        cond = ev[:, 2].astype(int)
        for c in counts:
            for k in (1, 2, 3, 4):
                counts[c][k] = counts[c].get(k, 0) + int(((cond == c) & (cls == k)).sum())
    assert counts[0] == {1: 282, 2: 282, 3: 282, 4: 282}
    assert counts[1] == {1: 559, 2: 559, 3: 559, 4: 559}
    assert counts[2] == {1: 569, 2: 569, 3: 569, 4: 569}

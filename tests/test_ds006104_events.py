"""
S18 — the ds006104 events layer, which is where this dataset's traps live.

Three of them, each found in the metadata before a single EDF was decoded:

1. The linguistic label is NOT on the stimulus row. `place`, `manner`, `voicing`
   and `category` are `n/a` on all 14,630 stimulus rows and populated only on
   the TMS row that precedes each one. A loader that reads labels off the
   stimulus row gets nothing at all.
2. Every trial carries TMS, fired a median 50 ms before the stimulus, and the
   TMS TARGET is confounded with two of the obvious contrasts: vowels receive
   0% lip/tongue stimulation and fricatives receive 0%. Decoding consonant-vs-
   vowel or stop-vs-fricative here would be decoding whether motor cortex was
   stimulated. Those axes are refused rather than offered.
3. 48 of the events files contain NUL bytes and crash csv.reader outright.
"""
from __future__ import annotations

import pytest

from src.dataio.ds006104_events import (
    CONFOUNDED_AXES, LABEL_AXES, TrialEvent, load_events, tms_balance,
)

pytestmark = pytest.mark.skipif(
    not __import__("pathlib").Path(
        "data/raw/ds006104/participants.tsv").exists(),
    reason="ds006104 metadata not present")

SUB = "data/raw/ds006104/sub-S01/ses-02/eeg/sub-S01_ses-02_task-phonemes_events.tsv"


def test_nul_bytes_do_not_crash_the_reader():
    """48 files contain them; a bare csv.reader raises _csv.Error: line contains NUL."""
    assert load_events(SUB)


def test_every_stimulus_is_joined_to_its_preceding_tms_row():
    ev = load_events(SUB)
    assert ev, "no trials parsed"
    assert all(e.tms_target for e in ev), "a trial lost its TMS join"
    # The join is positional, so it must be asserted, never assumed.
    assert all(e.tms_onset < e.onset for e in ev)


def test_labels_come_from_the_tms_row_not_the_stimulus_row():
    ev = load_events(SUB)
    # `place` is n/a on every stimulus row in the whole dataset; if the loader
    # read it from there, every trial would be unlabelled.
    assert any(e.place for e in ev), "place never populated — reading the wrong row"


def test_phoneme_identity_comes_from_the_stimulus_row():
    ev = load_events(SUB)
    assert any(e.phoneme1 for e in ev)


def test_tms_lag_is_positive_and_small():
    ev = load_events(SUB)
    lags = [e.onset - e.tms_onset for e in ev]
    assert min(lags) > 0
    assert min(lags) >= 0.04, "a TMS pulse at or after stimulus onset"


def test_confounded_axes_are_refused_not_returned():
    """C/V and stop/fricative are perfectly confounded with TMS target."""
    assert "category" in CONFOUNDED_AXES
    assert "manner" in CONFOUNDED_AXES
    for axis in CONFOUNDED_AXES:
        with pytest.raises(ValueError, match="confounded"):
            LABEL_AXES[axis]("anything")


def test_place_is_an_offered_axis():
    assert "place" in LABEL_AXES and "place" not in CONFOUNDED_AXES
    assert LABEL_AXES["place"]("bilabial") == "bilabial"
    assert LABEL_AXES["place"]("vowels") is None   # excluded from the contrast


def test_tms_balance_reports_the_active_control_split():
    ev = load_events(SUB)
    bal = tms_balance(ev, "place")
    assert set(bal) <= {"bilabial", "alveolar"}
    for v in bal.values():
        assert 0.0 <= v["frac_active"] <= 1.0
        assert v["n"] > 0

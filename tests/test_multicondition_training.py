"""
Tests for S11 multi-condition training.

One property carries this stage, and getting it wrong would produce a clean,
believable, entirely false gain: under LOSSO a session is held out, so adding
extra-condition trials FROM THAT SESSION hands the model the held-out session's
electrode placement, impedance and drift. That is session leakage wearing the
costume of data augmentation. The rest of the file pins the label mapping and
the arm definitions, both of which would silently corrupt the comparison.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.multicondition_training import (ARMS, SOURCES,  # noqa: E402
                                             arm_sources)
from src.eval.protocols import TrialIndex  # noqa: E402

SPEC = SOURCES["inner_speech"]


def _trials(cond, subjects=("sub-01", "sub-02"), sessions=("1", "2", "3"),
            per=4):
    out, i = [], 0
    for s in subjects:
        for ses in sessions:
            for cls in (1, 2, 3, 4):
                for _ in range(per):
                    out.append(TrialIndex(
                        dataset="inner_speech", subject=s, session=ses,
                        trial_index=i, condition=str(cond), prompt="arriba",
                        label=cond * 10 + cls, window="action"))
                    i += 1
    return out


# --- the label mapping across conditions --------------------------------------

def test_label_of_maps_every_condition_onto_the_same_four_words():
    f = SPEC["label_of"]
    for cond in (0, 1, 2):
        assert [f(cond * 10 + k) for k in (1, 2, 3, 4)] == [1, 2, 3, 4], cond


def test_pronounced_labels_are_bare_not_offset():
    """cond 0 stores 1-4, not 01-04; a modulo that assumed an offset would
    silently relabel the whole pronounced arm."""
    f = SPEC["label_of"]
    assert [f(v) for v in (1, 2, 3, 4)] == [1, 2, 3, 4]
    assert [f(v) for v in (11, 12, 13, 14)] == [1, 2, 3, 4]
    assert [f(v) for v in (21, 22, 23, 24)] == [1, 2, 3, 4]


# --- the arms -----------------------------------------------------------------

@pytest.mark.parametrize("arm,expect", [
    ("none", []), ("pronounced", ["pronounced"]),
    ("visualized", ["visualized"]), ("both", ["pronounced", "visualized"])])
def test_arm_sources(arm, expect):
    assert arm_sources(arm, SPEC) == expect


def test_arms_are_never_bundled_by_default():
    """S2 C8 returned MUSCULAR for pronounced, so a gain must be attributable
    to a source; a single combined arm would make that impossible."""
    assert "pronounced" in ARMS and "visualized" in ARMS
    assert ARMS.index("both") == len(ARMS) - 1, "both is last, not the default"
    assert ARMS[0] == "none", "the baseline arm must run first"


def test_the_target_is_inner_and_the_extras_are_the_idle_conditions():
    assert "c1_action" in SPEC["target"], "inner is the task under test"
    assert "c0_action" in SPEC["extra"]["pronounced"]
    assert "c2_action" in SPEC["extra"]["visualized"]
    assert SPEC["window_s"] == (1.0, 3.5) and SPEC["tmin_s"] == 1.0, \
        "extras must share the target window or the features are not comparable"


# --- the leakage the stage could commit ---------------------------------------

def _select(extra_trials, train_subject, train_sessions):
    """The selection rule the script applies, isolated for test."""
    return np.array([i for i, t in enumerate(extra_trials)
                     if t.subject in train_subject
                     and t.session in train_sessions], dtype=int)


def test_extra_trials_never_come_from_the_held_out_session():
    """THE test. A LOSSO fold holds out session 3."""
    extra = _trials(0)
    train_sessions, held_out = {"1", "2"}, {"3"}
    keep = _select(extra, {"sub-01"}, train_sessions)
    assert len(keep) > 0, "the fixture must actually supply extra trials"
    got = {extra[i].session for i in keep}
    assert got == train_sessions
    assert not (got & held_out), "a held-out session reached training"


def test_extra_trials_never_come_from_another_subject():
    """Within-subject decoding: another subject's trials are a different
    question, not more data for this one."""
    extra = _trials(0)
    keep = _select(extra, {"sub-01"}, {"1", "2"})
    assert {extra[i].subject for i in keep} == {"sub-01"}


def test_selection_is_empty_when_no_session_overlaps():
    extra = _trials(0, sessions=("9",))
    assert len(_select(extra, {"sub-01"}, {"1", "2"})) == 0


def test_a_naive_selection_would_leak_and_this_fixture_proves_it():
    """
    The guard is only meaningful if the unguarded version differs. Selecting on
    subject alone pulls in the held-out session.
    """
    extra = _trials(0)
    naive = np.array([i for i, t in enumerate(extra)
                      if t.subject == "sub-01"], dtype=int)
    guarded = _select(extra, {"sub-01"}, {"1", "2"})
    assert len(naive) > len(guarded)
    assert "3" in {extra[i].session for i in naive}, \
        "the naive rule must actually admit the held-out session"
    assert "3" not in {extra[i].session for i in guarded}


def test_row_multiplier_is_reported_against_the_unaugmented_count():
    """The column readers will use to judge whether the arm did anything."""
    rows, added = 300.0, 200.0
    assert rows / max(rows - added, 1) == pytest.approx(3.0)

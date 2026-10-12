"""
S8 — the calibration-cost curve. Tests for the parts that can silently lie.

WHAT THIS STAGE CLAIMS
----------------------
"A new user needs N labelled trials to reach accuracy X." That is a deployment
claim, and it is the only constructive number this project can offer against a
cross-subject null. It is also the easiest curve in the literature to draw
wrongly, in three specific ways:

1. **The threshold moves.** Calibration trials come OUT of the target subject's
   test set, so the test set shrinks as n grows and the binomial significance
   threshold RISES. A curve drawn against a fixed threshold shows accuracy
   climbing past a bar that is itself climbing faster. `docs/ANALYSIS_PLAN`
   flags this as the subtle trap a reviewer will check.

2. **n=0 must be plain LOSO.** If it is not, the curve does not start where the
   cross-subject result ended and the whole thing is measuring something else.

3. **Calibration trials must never be scored.** They are in train by design;
   if any leaked into test the curve would rise for free.

These tests attack all three, plus the arithmetic of the grid capping.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.eval import protocols as P
from src.eval.protocols import TrialIndex, assert_split_valid, subset
from src.eval.stats import binom_sig_threshold


def T(subject, trial_index, label, session="0"):
    return TrialIndex(dataset="d", subject=subject, session=session,
                      trial_index=trial_index, condition="inner",
                      prompt=f"p{label}", label=label, window="action",
                      row=trial_index)


def pool(n_subjects=10, per_class=10, n_classes=4):
    """
    Ten subjects, not six. `GroupShuffleSplit(test_size=0.2)` over five
    training subjects yields a SINGLE validation subject and trips the
    val-span guard in `assert_split_valid` — which is the guard working, but it
    would mask the leak each test is actually aiming at. `test_protocols.py`
    records the same trap.
    """
    out, row = [], 0
    for s in range(n_subjects):
        for c in range(n_classes):
            for _ in range(per_class):
                out.append(T(f"sub-{s:02d}", row, c))
                row += 1
    return out


# ── 1. n = 0 is plain LOSO ──────────────────────────────────────────────────

def test_zero_calibration_reproduces_loso_exactly():
    """
    The anchor of the whole curve. If this drifts, every point after it is
    measured against a different baseline than the LOSO number it is meant to
    extend.
    """
    trials = pool()
    sc = [(sorted(tr.tolist()), sorted(te.tolist()))
          for tr, _, te, _ in P.sc_loso(trials, n_per_class=0)]
    lo = [(sorted(tr.tolist()), sorted(te.tolist()))
          for tr, _, te, _ in P.loso(trials)]
    assert sc == lo


def test_zero_calibration_uses_no_target_labels():
    for _, _, _, m in P.sc_loso(pool(), n_per_class=0):
        assert m["uses_target_labels"] is False
        assert m["n_calibration_trials"] == 0


# ── 2. calibration trials never reach test ──────────────────────────────────

@pytest.mark.parametrize("n", [1, 2, 5])
def test_calibration_trials_are_in_train_and_never_in_test(n):
    trials = pool()
    for tr, va, te, m in P.sc_loso(trials, n_per_class=n):
        sub = m["test_subject"]
        target_in_train = [i for i in tr if trials[i].subject == sub]
        assert len(target_in_train) == n * 4 == m["n_calibration_trials"]
        assert not (set(target_in_train) & set(te.tolist()))
        # and the guard agrees
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.SC_LOSO)


def test_target_never_enters_validation():
    """Calibration may enter TRAIN. It must never enter the SELECTION set."""
    trials = pool()
    for _, va, _, m in P.sc_loso(trials, n_per_class=3):
        assert m["test_subject"] not in {trials[i].subject for i in va}


def test_calibration_is_class_balanced():
    trials = pool()
    for tr, _, _, m in P.sc_loso(trials, n_per_class=3):
        sub = m["test_subject"]
        got = [trials[i].label for i in tr if trials[i].subject == sub]
        assert sorted(np.bincount(got, minlength=4).tolist()) == [3, 3, 3, 3]


# ── 3. the shrinking test set, and the RISING threshold ─────────────────────

def test_test_set_shrinks_as_calibration_grows():
    trials = pool(per_class=10)
    sizes = {}
    for n in (0, 2, 4):
        sizes[n] = [len(te) for _, _, te, _ in P.sc_loso(trials, n_per_class=n)]
    assert all(s == 40 for s in sizes[0])
    assert all(s == 32 for s in sizes[2])
    assert all(s == 24 for s in sizes[4])


def test_threshold_rises_with_calibration():
    """
    THE TRAP. A fixed threshold would let the curve clear a bar that is
    actually moving away from it. Assert the direction explicitly so a future
    change that pins the threshold fails here.
    """
    trials = pool(per_class=10)
    thr = []
    for n in (0, 2, 4):
        te_n = next(len(te) for _, _, te, _ in P.sc_loso(trials, n_per_class=n))
        thr.append(binom_sig_threshold(te_n, 4))
    assert thr[0] < thr[1] < thr[2], \
        f"threshold must RISE as the test set shrinks, got {thr}"


# ── 4. the draw axis ────────────────────────────────────────────────────────

def test_different_draws_pick_different_calibration_trials():
    trials = pool()
    a = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, draw=0)]
    b = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, draw=1)]
    assert a != b, "draws must differ, or repeating them measures nothing"


def test_a_draw_is_reproducible():
    trials = pool()
    a = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, draw=7)]
    b = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, draw=7)]
    assert a == b


def test_draw_index_does_not_change_the_zero_point():
    """n=0 has nothing to draw, so every draw must be the same split."""
    trials = pool()
    a = [sorted(te.tolist()) for _, _, te, _ in
         P.sc_loso(trials, n_per_class=0, draw=0)]
    b = [sorted(te.tolist()) for _, _, te, _ in
         P.sc_loso(trials, n_per_class=0, draw=9)]
    assert a == b


# ── 5. asking for more than exists ──────────────────────────────────────────

def test_raises_when_n_exceeds_available_trials():
    trials = pool(per_class=10)
    with pytest.raises(ValueError, match="fewer than"):
        list(P.sc_loso(trials, n_per_class=11))


def test_prefix_calibration_takes_the_earliest_trials():
    """
    The deployment mode. A clinic calibrates at the START of a session and
    decodes for the rest of it; sampling from throughout the session instead
    interleaves train and test in time and measures a within-subject learning
    curve, not a calibration cost.
    """
    trials = pool(per_class=10)
    for tr, _, te, m in P.sc_loso(trials, n_per_class=3, calibration="prefix"):
        sub = m["test_subject"]
        assert m["calibration"] == "prefix"
        cal = [trials[i] for i in tr if trials[i].subject == sub]
        tst = [trials[i] for i in te]
        for cls in {t.label for t in cal}:
            latest_cal = max(t.trial_index for t in cal if t.label == cls)
            earliest_te = min(t.trial_index for t in tst if t.label == cls)
            assert latest_cal < earliest_te, (
                f"class {cls}: a calibration trial at {latest_cal} comes after "
                f"a test trial at {earliest_te} — that is not a prefix")


def test_prefix_ignores_the_draw_index():
    """The prefix is deterministic, so repeating draws must change nothing."""
    trials = pool()
    a = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, draw=0, calibration="prefix")]
    b = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, draw=9, calibration="prefix")]
    assert a == b


def test_prefix_and_random_select_different_trials():
    """If they agreed, the deployment mode would measure nothing new."""
    trials = pool()
    r = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, calibration="random")]
    p = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, calibration="prefix")]
    assert r != p


def test_random_is_the_default_so_logged_runs_do_not_shift():
    trials = pool()
    a = [sorted(tr.tolist()) for tr, _, _, _ in P.sc_loso(trials, n_per_class=3)]
    b = [sorted(tr.tolist()) for tr, _, _, _ in
         P.sc_loso(trials, n_per_class=3, calibration="random")]
    assert a == b


def test_unknown_calibration_mode_raises():
    with pytest.raises(ValueError, match="calibration must be"):
        list(P.sc_loso(pool(), n_per_class=3, calibration="first_half"))


def test_n_at_half_the_pool_still_leaves_a_test_set():
    """
    The grid cap. n must never exceed half a class's trials, or the remainder
    is too small for the recomputed threshold to mean anything.
    """
    trials = pool(per_class=10)
    for _, _, te, _ in P.sc_loso(trials, n_per_class=5):
        assert len(te) == 20
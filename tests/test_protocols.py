"""
S0 STEP 2 — assert_split_valid must RAISE, for every protocol, on every axis
it claims to protect.

The tests are written as attacks: each one constructs a split that is leaky in
exactly one way and asserts the guard catches it. A guard that has never been
shown to fire is not a guard.
"""
from __future__ import annotations

import pytest

from src.eval import protocols as P
from src.eval.protocols import (
    SplitError, TrialIndex, assert_split_valid, split_hash, subset,
    valid_prompt_holdouts,
)


def T(subject="sub-01", session="1", trial_index=0, condition="inner",
      prompt="arriba", label=11, dataset="ds003626", window="action", row=-1):
    return TrialIndex(dataset=dataset, subject=subject, session=session,
                      trial_index=trial_index, condition=condition,
                      prompt=prompt, label=label, window=window, row=row)


def make_pool(subjects=tuple(f"sub-{i:02d}" for i in range(1, 11)),
              sessions=("1", "2", "3"), prompts=("arriba", "abajo"),
              per_cell=5, condition="inner"):
    """
    A synthetic but structurally faithful ds003626-shaped trial pool.

    Ten subjects, not four, because GroupShuffleSplit(test_size=0.2) over three
    training subjects yields a single validation subject and trips the val-span
    guard — which is the guard doing its job, but it would mask the defect each
    test is actually aiming at.
    """
    trials, i = [], 0
    for s in subjects:
        for ses in sessions:
            for p in prompts:
                for _ in range(per_cell):
                    trials.append(T(subject=s, session=ses, trial_index=i,
                                    condition=condition, prompt=p,
                                    label=11 + prompts.index(p), row=len(trials)))
                    i += 1
    return trials


# ── uid overlap: the base case for every protocol ───────────────────────────

@pytest.mark.parametrize("protocol", [
    P.LOSO, P.LOSSO, P.WITHIN_SUBJECT_KFOLD, P.WITHIN_SESSION,
    P.LOCO, P.LOPO, P.LOSO_X_LOCO, P.LOSO_X_LOPO,
])
def test_uid_in_train_and_test_raises(protocol):
    a = T(trial_index=1)
    b = T(trial_index=2, prompt="abajo", label=12)
    c = T(trial_index=3, subject="sub-02")
    d = T(trial_index=4, subject="sub-03", prompt="abajo", label=12)
    with pytest.raises(SplitError, match="appear in both train and test"):
        assert_split_valid([a, b], [c, d], [a], protocol)


@pytest.mark.parametrize("protocol", [P.LOSO, P.LOSSO, P.WITHIN_SESSION])
def test_uid_in_train_and_val_raises(protocol):
    a = T(trial_index=1)
    b = T(trial_index=2, prompt="abajo", label=12)
    with pytest.raises(SplitError, match="train and val"):
        assert_split_valid([a, b], [a], [b], protocol)


def test_duplicate_uid_within_one_set_raises():
    a = T(trial_index=1)
    with pytest.raises(SplitError, match="duplicate uids"):
        assert_split_valid([a, a], [T(trial_index=2)], [T(trial_index=3)], P.LOSO)


# ── subject axis ────────────────────────────────────────────────────────────

def test_loso_test_subject_appearing_in_train_raises():
    tr = [T(subject="sub-01", trial_index=1), T(subject="sub-02", trial_index=2)]
    va = [T(subject="sub-03", trial_index=3), T(subject="sub-04", trial_index=4)]
    te = [T(subject="sub-01", trial_index=9)]
    with pytest.raises(SplitError, match=r"sub-01.*both"):
        assert_split_valid(tr, va, te, P.LOSO)


def test_loso_test_subject_appearing_in_val_raises():
    tr = [T(subject="sub-02", trial_index=1)]
    va = [T(subject="sub-03", trial_index=2), T(subject="sub-01", trial_index=3)]
    te = [T(subject="sub-01", trial_index=9)]
    with pytest.raises(SplitError):
        assert_split_valid(tr, va, te, P.LOSO)


def test_loso_val_spanning_one_subject_raises():
    # GroupShuffleSplit(test_size=0.2) over 9 subjects yields about 2, and
    # nothing checked that it had not yielded 1. This is that check.
    tr = [T(subject="sub-02", trial_index=1), T(subject="sub-03", trial_index=2)]
    va = [T(subject="sub-04", trial_index=3), T(subject="sub-04", trial_index=4)]
    te = [T(subject="sub-01", trial_index=9)]
    with pytest.raises(SplitError, match="only 1 subject"):
        assert_split_valid(tr, va, te, P.LOSO)


def test_sc_loso_allows_target_in_train_but_not_in_val():
    # The one protocol where target labels may be used — but calibration trials
    # enter TRAIN, never the set that selects the model.
    tr = [T(subject="sub-02", trial_index=1), T(subject="sub-01", trial_index=2)]
    va = [T(subject="sub-03", trial_index=3), T(subject="sub-04", trial_index=4)]
    te = [T(subject="sub-01", trial_index=9)]
    assert_split_valid(tr, va, te, P.SC_LOSO)

    va_bad = [T(subject="sub-03", trial_index=3), T(subject="sub-01", trial_index=5)]
    with pytest.raises(SplitError, match="appear in val"):
        assert_split_valid(tr, va_bad, te, P.SC_LOSO)


# ── session axis ────────────────────────────────────────────────────────────

def test_losso_test_session_appearing_in_train_raises():
    tr = [T(session="1", trial_index=1), T(session="2", trial_index=2)]
    va = [T(session="2", trial_index=3)]
    te = [T(session="1", trial_index=9)]
    with pytest.raises(SplitError, match="sub-01\\|1"):
        assert_split_valid(tr, va, te, P.LOSSO)


# ── condition axis ──────────────────────────────────────────────────────────

def test_leave_one_condition_out_with_condition_overlap_raises():
    tr = [T(condition="inner", trial_index=1),
          T(condition="visualized", trial_index=2, prompt="abajo", label=12)]
    va = [T(condition="inner", trial_index=3, prompt="abajo", label=12)]
    te = [T(condition="visualized", trial_index=9)]
    with pytest.raises(SplitError, match="visualized"):
        assert_split_valid(tr, va, te, P.LOCO)


# ── prompt axis ─────────────────────────────────────────────────────────────

def test_leave_one_prompt_out_with_prompt_overlap_raises():
    tr = [T(prompt="arriba", trial_index=1, label=0),
          T(prompt="abajo", trial_index=2, label=1)]
    va = [T(prompt="arriba", trial_index=3, label=0)]
    te = [T(prompt="abajo", trial_index=9, label=1),
          T(prompt="derecha", trial_index=10, label=0)]
    with pytest.raises(SplitError, match="has seen the prompt"):
        assert_split_valid(tr, va, te, P.LOPO)


def test_leave_one_prompt_out_single_class_test_set_raises():
    tr = [T(prompt="arriba", trial_index=1, label=0),
          T(prompt="abajo", trial_index=2, label=1)]
    va = [T(prompt="arriba", trial_index=3, label=0)]
    te = [T(prompt="derecha", trial_index=9, label=0)]
    with pytest.raises(SplitError, match="single class"):
        assert_split_valid(tr, va, te, P.LOPO)


# ── class coverage and empty sets ───────────────────────────────────────────

def test_class_in_test_absent_from_train_raises():
    tr = [T(subject="sub-02", trial_index=1, label=11)]
    va = [T(subject="sub-03", trial_index=2, label=11),
          T(subject="sub-04", trial_index=3, label=11)]
    te = [T(subject="sub-01", trial_index=9, label=12, prompt="abajo")]
    with pytest.raises(SplitError, match="appear in test but not in train"):
        assert_split_valid(tr, va, te, P.LOSO)


def test_empty_val_raises_unless_explicitly_waived():
    tr = [T(subject="sub-02", trial_index=1)]
    te = [T(subject="sub-01", trial_index=9)]
    with pytest.raises(SplitError, match="val set is empty"):
        assert_split_valid(tr, [], te, P.LOSO)
    # train_riemann.py performs no model selection at all, so it passes an
    # empty val set honestly rather than carving one it will never read.
    assert_split_valid(tr, [], te, P.LOSO, require_val=False)


def test_empty_train_or_test_raises():
    with pytest.raises(SplitError, match="train set is empty"):
        assert_split_valid([], [T()], [T(trial_index=2)], P.LOSO)
    with pytest.raises(SplitError, match="test set is empty"):
        assert_split_valid([T()], [T(trial_index=2)], [], P.LOSO)


# ── the generators produce valid splits ─────────────────────────────────────

def test_loso_generator_produces_valid_splits():
    trials = make_pool()
    folds = list(P.loso(trials))
    assert len(folds) == 10
    for tr, va, te, meta in folds:
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.LOSO)
        assert meta["protocol"] == P.LOSO
        assert {trials[i].subject for i in te} == {meta["test_subject"]}


def test_losso_generator_produces_valid_splits_and_three_folds_per_subject():
    trials = make_pool()
    folds = list(P.losso(trials))
    assert len(folds) == 10 * 3
    for tr, va, te, meta in folds:
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.LOSSO)


def test_losso_raises_on_a_single_session_dataset():
    trials = make_pool(sessions=("0",))
    with pytest.raises(ValueError, match="single-session dataset"):
        list(P.losso(trials))


def test_within_session_never_pools_sessions():
    trials = make_pool()
    for tr, va, te, meta in P.within_session(trials, k=2, val_frac=0.4):
        keys = {trials[i].subject_session for i in list(tr) + list(va) + list(te)}
        assert len(keys) == 1, f"within_session mixed {keys}"
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.WITHIN_SESSION)


def test_within_subject_kfold_is_session_leaky_by_design():
    # Documented, not accidental: S5 reports it beside losso() and the
    # difference between the two IS the session-leakage measurement.
    trials = make_pool()
    tr, va, te, meta = next(iter(P.within_subject_kfold(trials, k=3)))
    assert meta["session_leaky"] is True
    pooled = {trials[i].session for i in list(tr) + list(te)}
    assert len(pooled) > 1


def test_sc_loso_calibration_trials_never_appear_in_test():
    trials = make_pool()
    for tr, va, te, meta in P.sc_loso(trials, n_per_class=2):
        target = meta["test_subject"]
        calib = [i for i in tr if trials[i].subject == target]
        assert len(calib) == meta["n_calibration_trials"] == 4
        assert not (set(calib) & set(te))
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.SC_LOSO)


def test_sc_loso_with_zero_calibration_is_plain_loso():
    trials = make_pool()
    sc = [(sorted(tr), sorted(te)) for tr, _, te, _ in P.sc_loso(trials, n_per_class=0)]
    lo = [(sorted(tr), sorted(te)) for tr, _, te, _ in P.loso(trials)]
    assert sc == lo


def test_loso_x_condition_holds_out_subject_and_condition_together():
    trials = (make_pool(condition="inner")
              + make_pool(condition="visualized", per_cell=3))
    folds = list(P.loso_x_condition(trials, "visualized"))
    assert folds
    for tr, va, te, meta in folds:
        assert {trials[i].condition for i in te} == {"visualized"}
        assert "visualized" not in {trials[i].condition for i in list(tr) + list(va)}
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.LOSO_X_LOCO)


def test_leave_one_prompt_out_rejects_a_one_sided_holdout():
    trials = make_pool(prompts=("arriba", "abajo", "derecha", "izquierda"))
    # +/- vertical: a two-class view over four prompts
    lm = {"arriba": 1, "abajo": 1, "derecha": 0, "izquierda": 0}
    label_fn = lambda t: lm[t.prompt]
    with pytest.raises(ValueError, match="single-class test set"):
        list(P.leave_one_prompt_out(trials, ["arriba"], label_fn))
    # one from each side is fine
    folds = list(P.leave_one_prompt_out(trials, ["arriba", "derecha"], label_fn))
    assert len(folds) == 1


# ── enumeration ─────────────────────────────────────────────────────────────

def test_valid_prompt_holdouts_pairs_one_from_each_side():
    lm = {"/m/": 1, "/n/": 1, "gnaw": 1, "knew": 1,
          "pat": 0, "pot": 0, "/iy/": 0}
    combos = valid_prompt_holdouts(lm)
    assert len(combos) == 4 * 3
    for combo in combos:
        assert len({lm[p] for p in combo}) == 2, f"{combo} is one-sided"
    assert len(set(combos)) == len(combos)


def test_valid_prompt_holdouts_refuses_to_empty_a_class():
    assert valid_prompt_holdouts({"a": 1, "b": 0}) == []


# ── hashing ─────────────────────────────────────────────────────────────────

def test_split_hash_is_order_independent_but_membership_sensitive():
    a, b, c = T(trial_index=1), T(trial_index=2), T(trial_index=3)
    assert split_hash([a, b], [c], []) == split_hash([b, a], [c], [])
    assert split_hash([a, b], [c], []) != split_hash([a, c], [b], [])
    assert split_hash([a, b], [c], []) != split_hash([a], [b, c], [])


def test_split_hash_is_64_hex_chars():
    h = split_hash([T()], [T(trial_index=2)], [T(trial_index=3)])
    assert len(h) == 64 and set(h) <= set("0123456789abcdef")

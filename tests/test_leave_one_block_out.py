"""
S5 — leave_one_block_out, the within-subject ceiling for SINGLE-SESSION corpora.

WHY THIS PROTOCOL EXISTS
------------------------
`losso()` is the honest within-subject ceiling for a multi-session corpus: it
holds out a whole session, so trials sharing electrode placement, impedance and
drift never straddle the split. BCIC2020-3 and KaraOne have ONE session per
subject, so `losso()` raises on them by design — and its error message directs
the caller to "the contiguous-block split S5 specifies", which had never been
written.

The substitute is to split each subject's trials into contiguous blocks by
acquisition order and hold one out. It does not control electrode placement,
which is fixed within a session, but it does control **within-session drift**:
impedance change, arousal, fatigue and slow DC drift all vary monotonically
through a recording, so a random k-fold lets a decoder exploit "which part of
the session is this" while a block split does not.

The distinction matters for this project specifically. S18 measured
4-repetition run-order clusters in BCIC2020-3, and BCIC2020-3 is where the one
unresolved within-subject positive lives. A ceiling for it that pools blocks is
optimistic in exactly the way that matters.

Tests are written as attacks, following `tests/test_protocols.py`.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.eval import protocols as P
from src.eval.protocols import SplitError, TrialIndex, assert_split_valid, subset


def T(subject="sub-01", session="0", trial_index=0, label=0, row=-1):
    return TrialIndex(dataset="bcic2020", subject=subject, session=session,
                      trial_index=trial_index, condition="imagined",
                      prompt=f"p{label}", label=label, window="action", row=row)


def pool(n_subjects=3, n_trials=60, n_classes=4):
    """Single-session, trial_index ascending — a BCIC2020-3-shaped pool."""
    out, row = [], 0
    for s in range(n_subjects):
        for i in range(n_trials):
            out.append(T(subject=f"sub-{s:02d}", trial_index=i,
                         label=i % n_classes, row=row))
            row += 1
    return out


# ── shape ───────────────────────────────────────────────────────────────────

def test_yields_n_blocks_per_subject():
    trials = pool(n_subjects=3, n_trials=60)
    folds = list(P.leave_one_block_out(trials, n_blocks=3))
    assert len(folds) == 9                       # 3 subjects x 3 blocks
    assert {m["protocol"] for _, _, _, m in folds} == {P.LEAVE_ONE_BLOCK_OUT}


def test_every_trial_is_tested_exactly_once_per_subject():
    trials = pool(n_subjects=2, n_trials=60)
    seen = []
    for _, _, te, _ in P.leave_one_block_out(trials, n_blocks=3):
        seen += list(te)
    assert sorted(seen) == list(range(len(trials))), \
        "a block split must partition each subject's trials, not sample them"


def test_test_block_is_contiguous_in_trial_index():
    """The whole point: the held-out block is a CONTIGUOUS run of the session."""
    trials = pool(n_subjects=1, n_trials=60)
    for _, _, te, _ in P.leave_one_block_out(trials, n_blocks=3):
        idx = sorted(trials[i].trial_index for i in te)
        assert idx == list(range(idx[0], idx[0] + len(idx))), \
            f"held-out block is not contiguous: {idx[:5]}..{idx[-5:]}"


def test_train_and_test_never_share_a_subject_session_boundary():
    """Train may share the subject (it is within-subject) but never the block."""
    trials = pool(n_subjects=2, n_trials=60)
    for tr, va, te, meta in P.leave_one_block_out(trials, n_blocks=3):
        te_sub = {trials[i].subject for i in te}
        assert len(te_sub) == 1
        assert te_sub == {meta["test_subject"]}
        # train/val are drawn ONLY from the same subject
        assert {trials[i].subject for i in np.concatenate([tr, va])} == te_sub


# ── the attacks ─────────────────────────────────────────────────────────────

def test_no_trial_appears_in_two_sets():
    trials = pool(n_subjects=2, n_trials=60)
    for tr, va, te, _ in P.leave_one_block_out(trials, n_blocks=3):
        assert not (set(tr) & set(te))
        assert not (set(va) & set(te))
        assert not (set(tr) & set(va))


def test_assert_split_valid_accepts_every_fold():
    """The guard must pass a correctly-built split, or it protects nothing."""
    trials = pool(n_subjects=3, n_trials=60)
    for tr, va, te, _ in P.leave_one_block_out(trials, n_blocks=3):
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.LEAVE_ONE_BLOCK_OUT)


def test_assert_split_valid_raises_on_a_leaked_block():
    """Move one test trial into train — the guard must fire."""
    trials = pool(n_subjects=2, n_trials=60)
    tr, va, te, _ = next(iter(P.leave_one_block_out(trials, n_blocks=3)))
    leaked = np.append(tr, te[0])
    with pytest.raises(SplitError):
        assert_split_valid(subset(trials, leaked), subset(trials, va),
                           subset(trials, te), P.LEAVE_ONE_BLOCK_OUT)


def test_raises_when_a_subject_has_too_few_trials():
    """Fewer trials than blocks cannot be split — raise, never yield empties."""
    trials = [T(subject="sub-00", trial_index=i, label=i % 2, row=i)
              for i in range(2)]
    with pytest.raises(ValueError, match="blocks"):
        list(P.leave_one_block_out(trials, n_blocks=3))


def test_raises_on_multi_session_input():
    """
    A multi-session corpus must use losso(), which is strictly stronger.
    Silently block-splitting ds003626 would report a session-leaky number under
    a name that implies drift control.
    """
    trials = [T(subject="sub-00", session=s, trial_index=i, label=i % 2)
              for s in ("1", "2") for i in range(30)]
    with pytest.raises(ValueError, match="losso"):
        list(P.leave_one_block_out(trials, n_blocks=3))


def test_multi_session_allowed_only_with_the_explicit_flag():
    """
    The BCIC2020-3 case: `session` is the competition's 300/50/50 partition,
    not a recording day, so leave-one-session-out trains on 100 trials for the
    fold supplying 300 of the 400 test trials. The flag permits a BALANCED
    block split alongside it — it does not make the block split a session
    control, which is why it must be asked for by name.
    """
    trials = [T(subject="sub-00", session=s, trial_index=i, label=i % 2, row=i)
              for s, lo, hi in (("0", 0, 30), ("1", 30, 35), ("2", 35, 40))
              for i in range(lo, hi)]
    with pytest.raises(ValueError, match="ignore_session_boundaries"):
        list(P.leave_one_block_out(trials, n_blocks=3))

    folds = list(P.leave_one_block_out(trials, n_blocks=3,
                                       ignore_session_boundaries=True))
    assert len(folds) == 3
    sizes = sorted(len(te) for _, _, te, _ in folds)
    # The whole point of the flag: BALANCED folds. Session-out would give
    # 30/5/5 here; blocks give 14/13/13.
    assert max(sizes) - min(sizes) <= 1, \
        f"blocks should be near-equal, got {sizes}"
    seen = sorted(i for _, _, te, _ in folds for i in te)
    assert seen == list(range(len(trials)))


def test_flag_does_not_disable_the_other_guards():
    """The escape hatch must not become a way past the trial-count check."""
    trials = [T(subject="sub-00", session=s, trial_index=i, label=i % 2)
              for s, i in (("0", 0), ("1", 1))]
    with pytest.raises(ValueError, match="blocks"):
        list(P.leave_one_block_out(trials, n_blocks=3,
                                   ignore_session_boundaries=True))


# ── the reason it is not just k-fold ─────────────────────────────────────────

def test_blocks_differ_from_stratified_kfold():
    """
    A contiguous block split must NOT reproduce within_subject_kfold's folds.

    If it did, it would control nothing that the k-fold does not already, and
    the whole protocol would be decorative.
    """
    trials = pool(n_subjects=1, n_trials=60)
    blk = {frozenset(te) for _, _, te, _ in
           P.leave_one_block_out(trials, n_blocks=3)}
    kf = {frozenset(te) for _, _, te, _ in
          P.within_subject_kfold(trials, k=3)}
    assert blk != kf
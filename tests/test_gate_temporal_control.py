"""
Tests for the boundary/drift geometry.

The whole design rests on one property: the boundary cell and its drift control
must have IDENTICAL geometry -- same class sizes, same window widths, same
temporal spacing -- differing only in whether condition changes across the
split. If the geometries differ, the comparison measures the difference in
geometry rather than the presence of condition information, and the verdict is
worthless.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.gate_temporal_control import (BOUNDARIES, boundary_rows,  # noqa
                                           drift_block, drift_break_rows,
                                           drift_rows, eligible, run_length,
                                           session_blocks)
from src.eval.protocols import TrialIndex  # noqa: E402


def _session(sub="sub-01", ses="1", sizes=(40, 80, 80)):
    """The real ds003626 layout: contiguous blocks, pronounced then inner."""
    trials, i = [], 0
    for cond, n in enumerate(sizes):
        for _ in range(n):
            trials.append(TrialIndex(
                dataset="inner_speech", subject=sub, session=ses,
                trial_index=i, condition=str(cond), prompt="arriba",
                label=cond * 10 + 1, window="action"))
            i += 1
    return trials


def test_blocks_are_recovered_in_acquisition_order():
    blocks = session_blocks(_session())
    per = blocks[("sub-01", "1")]
    assert [len(per[c]) for c in (0, 1, 2)] == [40, 80, 80]
    for c in (0, 1, 2):
        assert per[c] == sorted(per[c]), "block rows must stay ordered"
    assert max(per[0]) < min(per[1]) < max(per[1]) < min(per[2])


@pytest.mark.parametrize("w", [40, 20, 10, 5])
def test_boundary_and_drift_have_identical_geometry(w):
    """The property the whole comparison depends on."""
    blocks = session_blocks(_session())
    br, bl, _ = boundary_rows(blocks, 1, 2, w)
    dr, dl, _ = drift_rows(blocks, 1, w)

    assert len(br) == len(dr) == 2 * w
    assert Counter(bl.tolist()) == Counter(dl.tolist()) == {0: w, 1: w}
    # same spacing between the two class centroids
    assert (np.mean(br[bl == 1]) - np.mean(br[bl == 0])
            == pytest.approx(np.mean(dr[dl == 1]) - np.mean(dr[dl == 0])))


@pytest.mark.parametrize("w", [40, 20, 10, 5])
def test_boundary_trials_straddle_the_block_join(w):
    """Last w of the earlier block, first w of the later -- adjacent in time."""
    blocks = session_blocks(_session())
    per = blocks[("sub-01", "1")]
    rows, lab, _ = boundary_rows(blocks, 1, 2, w)
    assert set(rows[lab == 0].tolist()) == set(per[1][-w:])
    assert set(rows[lab == 1].tolist()) == set(per[2][:w])
    # adjacency: the join is a single step
    assert min(rows[lab == 1]) - max(rows[lab == 0]) == 1


def test_drift_control_holds_condition_constant():
    blocks = session_blocks(_session())
    trials = _session()
    rows, _, _ = drift_rows(blocks, 1, 20)
    assert {trials[i].label // 10 for i in rows} == {1}, \
        "the drift control must contain exactly one condition"


def test_shrinking_w_shrinks_elapsed_separation():
    """The mechanism the test relies on: less w, less time between classes."""
    blocks = session_blocks(_session())
    seps = []
    for w in (40, 20, 10, 5):
        rows, lab, _ = boundary_rows(blocks, 1, 2, w)
        seps.append(np.mean(rows[lab == 1]) - np.mean(rows[lab == 0]))
    assert seps == sorted(seps, reverse=True), seps
    assert seps[0] / seps[-1] == pytest.approx(8.0)


def test_the_measured_half_length_session_still_fits_every_width():
    """
    The real short session is `sub-01 ses-3 (n=100): pron [0-19] inner [20-59]
    vis [60-99]` -- 40 inner and 40 visualized, so it satisfies w=40 exactly
    and contributes to every width. Pinned because a wrong guess here would
    silently halve the sample at the widest cell.
    """
    trials = _session("sub-01", "1") + _session("sub-01", "3", (20, 40, 40))
    blocks = session_blocks(trials)
    for w in (40, 20, 10, 5):
        rows, _, skipped = boundary_rows(blocks, 1, 2, w)
        assert skipped == 0, f"w={w} should not skip the half-length session"
        assert len(rows) == 4 * w, f"w={w}: both sessions must contribute"


def test_a_genuinely_short_block_is_skipped_not_truncated():
    """
    Truncating to a narrower window would break the geometry match against the
    drift control, so a block that cannot supply w trials must be dropped.
    """
    trials = _session("sub-01", "1") + _session("sub-01", "9", (20, 30, 30))
    blocks = session_blocks(trials)
    rows, _, skipped = boundary_rows(blocks, 1, 2, 40)
    assert skipped == 1
    assert len(rows) == 80, "only the full-length session contributes"
    assert {trials[i].session for i in rows} == {"1"}


def test_drift_control_skips_when_block_cannot_hold_two_windows():
    """A drift control needs 2w trials in one block; a boundary needs only w."""
    blocks = session_blocks(_session("sub-01", "1", (40, 40, 40)))
    _, _, b_skip = boundary_rows(blocks, 1, 2, 40)
    _, _, d_skip = drift_rows(blocks, 1, 40)
    assert b_skip == 0, "40 inner trials satisfy a w=40 boundary cell"
    assert d_skip == 1, "but cannot supply two disjoint w=40 windows"


def test_both_boundaries_are_adjacent_block_pairs():
    """A non-adjacent pair would reintroduce the elapsed-time gap."""
    for name, (lo, hi) in BOUNDARIES.items():
        assert hi == lo + 1, f"{name} skips a block"


# --- the two defects the first live run exposed -------------------------------

def test_losso_needs_two_sessions_so_short_subjects_are_dropped_whole():
    """
    BUG 1, found by running it. The per-session skip left sub-03 -- whose two
    deviant sessions run 1:1:3 and 1:3:1 (docs/DATASETS.md 1.6) -- with a
    single eligible session, and `losso` raises on a single-session subject
    rather than silently producing a fold. eligible() must drop such a subject
    entirely and name it.
    """
    trials = (_session("sub-01", "1") + _session("sub-01", "2")
              + _session("sub-03", "1", (40, 40, 120))      # 1:1:3
              + _session("sub-03", "3", (40, 120, 40)))     # 1:3:1
    blocks = session_blocks(trials)
    cells, _, dropped = eligible(blocks, 1, 2, 1, w=40)

    assert dropped == ["sub-03"], dropped
    assert {c[0] for c in cells} == {"sub-01"}
    assert all(sum(1 for c in cells if c[0] == s) >= 2
               for s in {c[0] for c in cells}), "LOSSO needs >= 2 sessions"


def test_both_cells_run_on_the_identical_session_set():
    """
    BUG 2, the subtler one. If the boundary and drift cells skip different
    sessions, the comparison contrasts two different samples of subjects and
    sessions -- which is precisely the confound the matched geometry exists to
    remove. Both must be restricted to one eligibility set.
    """
    trials = (_session("sub-01", "1") + _session("sub-01", "2")
              + _session("sub-02", "1") + _session("sub-02", "2")
              + _session("sub-03", "1", (40, 40, 120)))     # drift-ineligible
    blocks = session_blocks(trials)
    cells, _, _ = eligible(blocks, 1, 2, 1, w=40)

    br, bl, _ = boundary_rows(blocks, 1, 2, 40, cells)
    dr, dl, _ = drift_rows(blocks, 1, 40, cells)
    assert len(br) == len(dr)
    assert ({trials[i].subject for i in br}
            == {trials[i].subject for i in dr} == {"sub-01", "sub-02"})
    assert ({(trials[i].subject, trials[i].session) for i in br}
            == {(trials[i].subject, trials[i].session) for i in dr})

    # sub-03 has 40 inner trials: enough for a w=40 boundary, not for a
    # w=40 drift control. Unrestricted, the two cells would disagree.
    br_free, _, _ = boundary_rows(blocks, 1, 2, 40)
    dr_free, _, _ = drift_rows(blocks, 1, 40)
    assert len(br_free) != len(dr_free), \
        "this fixture must actually exercise the mismatch"


def test_drift_control_is_hosted_in_the_larger_block():
    """
    BUG 3, latent: pronounced runs once (40 trials) against inner's 80, and a
    drift control needs 2w from ONE block. Hosting pronounced|inner's control
    in pronounced would lose every width above 20 -- the narrow widths that
    carry the whole argument.
    """
    blocks = session_blocks(_session("sub-01", "1") + _session("sub-01", "2"))
    assert drift_block(blocks, 0, 1) == 1, "pronounced|inner -> host in inner"

    cells, _, _ = eligible(blocks, 0, 1, drift_block(blocks, 0, 1), w=40)
    assert len(cells) == 2, "w=40 survives when hosted in inner"
    assert eligible(blocks, 0, 1, 0, w=40)[0] == [], \
        "and would not survive hosted in pronounced"


@pytest.mark.parametrize("w", [40, 20, 10, 5])
def test_eligibility_preserves_the_geometry_match_at_every_width(w):
    trials = (_session("sub-01", "1") + _session("sub-01", "2")
              + _session("sub-02", "1") + _session("sub-02", "2")
              + _session("sub-02", "3", (20, 40, 40)))
    blocks = session_blocks(trials)
    for name, (lo, hi) in BOUNDARIES.items():
        dc = drift_block(blocks, lo, hi)
        cells, _, _ = eligible(blocks, lo, hi, dc, w)
        br, bl, _ = boundary_rows(blocks, lo, hi, w, cells)
        dr, dl, _ = drift_rows(blocks, dc, w, cells,
                               at_leading_edge=(dc == hi))
        assert len(br) == len(dr) == 2 * w * len(cells), name
        assert Counter(bl.tolist()) == Counter(dl.tolist()), name


# --- the confound the first live result exposed -------------------------------

def test_run_length_is_inferred_from_the_pronounced_block():
    """
    Paradigms_order=[1,2,2,3,3] runs pronounced exactly once, so its block IS
    one run. Verified against all 30 real sessions, including the three
    irregular ones, which all divide evenly.
    """
    for sizes, rl in [((40, 80, 80), 40), ((20, 40, 40), 20),
                      ((40, 40, 120), 40), ((20, 60, 20), 20),
                      ((28, 56, 56), 28)]:
        per = session_blocks(_session("sub-01", "1", sizes))[("sub-01", "1")]
        assert run_length(per) == rl, sizes
        for c in (1, 2):
            assert len(per[c]) % rl == 0, f"{sizes}: block {c} is not whole runs"


@pytest.mark.parametrize("w", [40, 20, 10, 5])
def test_run_break_control_straddles_the_within_block_run_join(w):
    blocks = session_blocks(_session())
    per = blocks[("sub-01", "1")]
    rows, lab, _ = drift_break_rows(blocks, 2, w)
    rl = run_length(per)                                   # 40
    assert set(rows[lab == 0].tolist()) == set(per[2][rl - w:rl])
    assert set(rows[lab == 1].tolist()) == set(per[2][rl:rl + w])
    assert min(rows[lab == 1]) - max(rows[lab == 0]) == 1, "must be adjacent"
    assert {i for i in rows} <= set(per[2]), "condition must be constant"


@pytest.mark.parametrize("w", [40, 20, 10, 5])
def test_all_three_cells_share_one_geometry(w):
    """boundary, in-run drift and run-break drift must be interchangeable
    except for what changes across the split."""
    blocks = session_blocks(_session("sub-01", "1") + _session("sub-01", "2"))
    cells, _, _ = eligible(blocks, 1, 2, 2, w)
    b, bl, _ = boundary_rows(blocks, 1, 2, w, cells)
    d, dl, _ = drift_rows(blocks, 2, w, cells, at_leading_edge=True)
    k, kl, _ = drift_break_rows(blocks, 2, w, cells)
    assert len(b) == len(d) == len(k) == 2 * w * len(cells)
    assert Counter(bl.tolist()) == Counter(dl.tolist()) == Counter(kl.tolist())
    for rows, lab in ((b, bl), (d, dl), (k, kl)):
        assert (np.mean(rows[lab == 1]) - np.mean(rows[lab == 0])
                == pytest.approx(w)), "same centroid spacing"


def test_the_in_run_control_does_not_cross_a_break_but_the_new_one_does():
    """
    The defect in one assertion. At w<=20 the in-run control sits entirely
    inside visualized run 1, so it cannot calibrate a run break -- which is
    exactly what the boundary crosses.
    """
    blocks = session_blocks(_session())
    per = blocks[("sub-01", "1")]
    rl = run_length(per)                                   # 40
    for w in (20, 10, 5):
        d, dlab, _ = drift_rows(blocks, 2, w, at_leading_edge=True)
        pos = [per[2].index(i) for i in d]
        assert max(pos) < rl, f"w={w}: in-run control must stay inside run 1"
        k, klab, _ = drift_break_rows(blocks, 2, w)
        kpos = [per[2].index(i) for i in k]
        assert min(kpos) < rl <= max(kpos), f"w={w}: break control must cross"


def test_eligibility_requires_a_real_run_break():
    """A one-run block has no internal break and cannot host the control."""
    blocks = session_blocks(_session("sub-01", "1", (40, 40, 120))
                            + _session("sub-01", "2", (40, 40, 120)))
    assert eligible(blocks, 1, 2, 1, w=40)[0] == [], \
        "inner is a single 40-trial run here: no break to control against"
    assert len(eligible(blocks, 1, 2, 2, w=40)[0]) == 2, \
        "visualized has 3 runs and can host it"

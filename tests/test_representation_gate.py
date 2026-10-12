"""
Tests for the Phase 0 gate's balancing subsampler.

The balance is not cosmetic. `inner_speech_c012_action_128.0hz_1.0-45.0` holds
1128 / 2236 / 2276 trials, so a majority-class predictor scores 0.4035 while
`binom_sig_threshold` is computed against a nominal chance of 1/3 = 0.3333.
Run unbalanced, the gate would report a "pass" that a constant predictor
achieves. These tests pin the property the gate depends on.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.representation_gate import TASKS, balance  # noqa: E402
from src.eval.protocols import TrialIndex  # noqa: E402


def _trials(spec):
    """spec: {(subject, session): {condition: count}} -> (trials, cond)."""
    out, cond, i = [], [], 0
    for (sub, ses), per in spec.items():
        for c, n in per.items():
            for _ in range(n):
                out.append(TrialIndex(
                    dataset="inner_speech", subject=sub, session=ses,
                    trial_index=i, condition=str(c), prompt="arriba",
                    label=c * 10 + 1, window="action"))
                cond.append(c)
                i += 1
    return out, np.array(cond)


def test_balances_within_every_subject_session_cell():
    """The 1:2:2 protocol ratio, three subjects, two sessions each."""
    trials, cond = _trials({(f"sub-{s:02d}", f"ses-{k}"): {0: 40, 1: 80, 2: 80}
                            for s in (1, 2, 3) for k in (1, 2)})
    keep = balance(trials, cond, np.random.default_rng(0))

    per_cell = {}
    for i in keep:
        per_cell.setdefault((trials[i].subject, trials[i].session),
                            Counter())[cond[i]] += 1
    assert len(per_cell) == 6
    for cell, counts in per_cell.items():
        assert set(counts) == {0, 1, 2}, cell
        assert len(set(counts.values())) == 1, f"{cell} unbalanced: {counts}"
        assert counts[0] == 40, cell


def test_majority_class_falls_to_chance_after_balancing():
    """The property the gate's threshold actually assumes."""
    trials, cond = _trials({("sub-01", "ses-1"): {0: 1128, 1: 2236, 2: 2276}})
    before = max(Counter(cond.tolist()).values()) / len(cond)
    assert before == pytest.approx(0.4035, abs=1e-3), \
        "the real cache ratio must reproduce the 0.4035 majority-class rate"

    kept = cond[balance(trials, cond, np.random.default_rng(0))]
    after = max(Counter(kept.tolist()).values()) / len(kept)
    assert after == pytest.approx(1 / 3, abs=1e-9)


def test_handles_the_two_deviant_sub03_sessions():
    """
    docs/DATASETS.md 1.6: sub-03 ses-01 runs 1:1:3 and ses-03 runs 1:3:1.
    Balancing per SUBJECT would leave a session-by-condition imbalance that
    LOSSO hands the classifier as a free cue; per SESSION does not.
    """
    trials, cond = _trials({("sub-03", "ses-1"): {0: 40, 1: 40, 2: 120},
                            ("sub-03", "ses-3"): {0: 40, 1: 120, 2: 40}})
    keep = balance(trials, cond, np.random.default_rng(0))
    per_cell = {}
    for i in keep:
        per_cell.setdefault(trials[i].session, Counter())[cond[i]] += 1
    for ses, counts in per_cell.items():
        assert set(counts.values()) == {40}, f"{ses}: {counts}"


def test_is_seeded_and_reproducible():
    trials, cond = _trials({("sub-01", "ses-1"): {0: 40, 1: 80, 2: 80}})
    a = balance(trials, cond, np.random.default_rng(42))
    b = balance(trials, cond, np.random.default_rng(42))
    c = balance(trials, cond, np.random.default_rng(7))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c), "different seeds must draw differently"


def test_returns_sorted_indices_so_trial_order_is_preserved():
    trials, cond = _trials({("sub-01", "ses-1"): {0: 40, 1: 80, 2: 80},
                            ("sub-02", "ses-1"): {0: 40, 1: 80, 2: 80}})
    keep = balance(trials, cond, np.random.default_rng(3))
    assert np.array_equal(keep, np.sort(keep))
    assert len(set(keep.tolist())) == len(keep), "no trial drawn twice"


@pytest.mark.parametrize("task,name", [
    ("condition_3way", "3-way"),
    ("pronounced_vs_covert", "pronounced vs covert"),
    ("inner_vs_visualized", "inner vs visualized"),
])
def test_every_task_is_balanced_when_balance_runs_on_the_task_label(task, name):
    """
    Balancing conditions ONCE is not enough, and this is the test that found
    it. Collapse three balanced conditions into `pronounced vs {inner,
    visualized}` and the result is 1:2 -- a majority-class predictor scores
    0.667 against the 0.500 chance `binom_sig_threshold` assumes. That is the
    1:2:2 cache defect one level down.

    The gate therefore calls balance() once PER TASK, on the task label. Every
    task must come out even.
    """
    trials, cond = _trials({(f"sub-{s:02d}", "ses-1"): {0: 40, 1: 40, 2: 40}
                            for s in (1, 2)})
    lab_all = np.array([TASKS[task]["fn"](c) for c in cond])
    rows = np.flatnonzero(lab_all >= 0)
    keep = balance([trials[i] for i in rows], lab_all[rows],
                   np.random.default_rng(0))
    counts = Counter(lab_all[rows][keep].tolist())

    assert len(counts) == len(TASKS[task]["names"]), name
    assert len(set(counts.values())) == 1, f"{name} unbalanced: {counts}"
    majority = max(counts.values()) / sum(counts.values())
    assert majority == pytest.approx(1 / len(TASKS[task]["names"])), \
        f"{name}: majority-class {majority:.4f} must equal the quoted chance"


def test_unbalanced_binary_collapse_is_what_we_are_defending_against():
    """The failure mode above, measured, so the defence is justified by number."""
    trials, cond = _trials({("sub-01", "ses-1"): {0: 40, 1: 40, 2: 40}})
    lab = np.array([TASKS["pronounced_vs_covert"]["fn"](c) for c in cond])
    naive = max(Counter(lab.tolist()).values()) / len(lab)
    assert naive == pytest.approx(2 / 3), \
        "a condition-only balance leaves pronounced-vs-covert at 0.667 " \
        "majority-class against a quoted chance of 0.500"

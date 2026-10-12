"""
S0 STEP 3 — tasks are views over caches, and the views must be well formed.
"""
from __future__ import annotations

import pytest

from configs.tasks import (
    KO_ALL, TASKS, TaskDefinition, apply_task, get_task, is_runnable,
)
from src.eval.protocols import TrialIndex, valid_prompt_holdouts


def test_every_registered_task_is_internally_consistent():
    for name, t in TASKS.items():
        assert t.name == name
        assert set(t.label_map.values()) == set(range(t.n_classes))
        assert len(t.class_names) == t.n_classes
        assert t.citation, f"{name} has no citation"


def test_karaone_phonological_tasks_partition_the_eleven_prompts():
    # Every prompt is assigned, except in C/V where the four words are
    # deliberately excluded rather than assigned — the authors define that
    # contrast as two vowel vs five consonant SYLLABLES.
    for name in ("karaone_nasal", "karaone_bilabial", "karaone_iy", "karaone_uw"):
        assert set(get_task(name).label_map) == set(KO_ALL), name
    cv = get_task("karaone_cv")
    assert set(cv.label_map) == {"/iy/", "/uw/", "/piy/", "/tiy/", "/diy/", "/m/", "/n/"}
    assert sum(v == 0 for v in cv.label_map.values()) == 2   # two vowels
    assert sum(v == 1 for v in cv.label_map.values()) == 5   # five consonants


def test_karaone_groupings_match_the_authors_definitions():
    pos = lambda n: {p for p, v in get_task(n).label_map.items() if v == 1}
    assert pos("karaone_nasal") == {"/m/", "/n/", "gnaw", "knew"}
    assert pos("karaone_bilabial") == {"/m/", "/piy/", "pat", "pot"}
    assert pos("karaone_iy") == {"/iy/", "/piy/", "/tiy/", "/diy/"}
    assert pos("karaone_uw") == {"/uw/", "knew"}


def test_ds003626_axis_is_vertical_versus_horizontal():
    t = get_task("ds003626_inner_axis")
    assert {p for p, v in t.label_map.items() if v == 1} == {"arriba", "abajo"}
    assert {p for p, v in t.label_map.items() if v == 0} == {"derecha", "izquierda"}


def test_pairwise_tasks_exclude_the_other_two_prompts():
    t = get_task("ds003626_inner_arriba_vs_abajo")
    assert set(t.label_map) == {"arriba", "abajo"}


def test_task_rejects_a_label_map_that_is_not_zero_based():
    with pytest.raises(ValueError, match="classes must be 0..n-1"):
        TaskDefinition(name="bad", cache_key="c", label_map={"a": 1, "b": 2},
                       n_classes=2)


# ── leave-one-prompt-out enumeration ────────────────────────────────────────

def test_every_karaone_binary_task_has_valid_holdout_combinations():
    for name in ("karaone_nasal", "karaone_bilabial", "karaone_iy",
                 "karaone_uw", "karaone_cv"):
        t = get_task(name)
        combos = valid_prompt_holdouts(t.label_map)
        assert combos, f"{name} has no valid leave-one-prompt-out combination"
        for combo in combos:
            classes = {t.label_map[p] for p in combo}
            assert classes == set(range(t.n_classes)), (
                f"{name}: hold-out {combo} does not cover every class, so the "
                f"test set cannot be scored")


def test_holdout_enumeration_counts_are_the_product_of_the_two_sides():
    # n_positive * n_negative, since one prompt is held out from each side.
    for name in ("karaone_nasal", "karaone_bilabial", "karaone_iy",
                 "karaone_uw", "karaone_cv"):
        t = get_task(name)
        n_pos = sum(v == 1 for v in t.label_map.values())
        n_neg = sum(v == 0 for v in t.label_map.values())
        assert len(valid_prompt_holdouts(t.label_map)) == n_pos * n_neg, name


# ── balancing ───────────────────────────────────────────────────────────────

def _pool(counts):
    """counts: {(subject, prompt): n}"""
    trials, i = [], 0
    for (sub, prompt), n in counts.items():
        for _ in range(n):
            trials.append(TrialIndex(
                dataset="karaone", subject=sub, session="0", trial_index=i,
                condition="imagined", prompt=prompt, label=0, window="w",
                row=len(trials)))
            i += 1
    return trials


def test_apply_task_balances_within_each_subject_not_globally():
    # sub-A is 10:2 and sub-B is 2:10. Globally the classes are already even,
    # so a global balancer would change nothing and leave both subjects at
    # 83/17 — which would make the per-subject binomial threshold wrong in
    # opposite directions for the two of them.
    t = get_task("ds003626_inner_updown")
    trials = _pool({("sub-A", "arriba"): 10, ("sub-A", "abajo"): 2,
                    ("sub-B", "arriba"): 2, ("sub-B", "abajo"): 10})
    rows, labels = apply_task(t, trials)
    per_cell = {}
    for r, lab in zip(rows, labels):
        per_cell[(trials[r].subject, lab)] = per_cell.get((trials[r].subject, lab), 0) + 1
    assert per_cell == {("sub-A", 0): 2, ("sub-A", 1): 2,
                        ("sub-B", 0): 2, ("sub-B", 1): 2}


def test_apply_task_is_deterministic():
    t = get_task("ds003626_inner_updown")
    trials = _pool({("sub-A", "arriba"): 9, ("sub-A", "abajo"): 4})
    assert apply_task(t, trials) == apply_task(t, trials)


def test_apply_task_drops_prompts_outside_the_label_map():
    t = get_task("ds003626_inner_updown")
    trials = _pool({("sub-A", "arriba"): 3, ("sub-A", "abajo"): 3,
                    ("sub-A", "derecha"): 3})
    rows, _ = apply_task(t, trials)
    assert {trials[r].prompt for r in rows} == {"arriba", "abajo"}


def test_apply_task_raises_when_no_prompt_matches():
    t = get_task("karaone_nasal")
    trials = _pool({("sub-A", "arriba"): 3})
    with pytest.raises(ValueError, match="no trial in this cache"):
        apply_task(t, trials)


def test_runnability_is_reported_not_discovered_mid_sweep():
    """is_runnable must track whether the cache is actually on disk.

    A task is defined whether or not its cache exists; the point of
    is_runnable is that a sweep can say so up front instead of failing
    partway through. Asserted against the filesystem rather than against a
    hardcoded list of which caches happened to exist when this was written --
    the original form asserted karaone_nasal was NOT runnable, which silently
    became a false statement the moment the 11-prompt cache was built
    (2026-07-31) and had to be corrected rather than trusted.
    """
    from scripts.build_cache import DEFAULT_CACHE

    checked = 0
    for name, task in TASKS.items():
        on_disk = (DEFAULT_CACHE / task.cache_key / "manifest.json").exists()
        assert is_runnable(task) == on_disk, (
            f"{name}: is_runnable={is_runnable(task)} but cache "
            f"{task.cache_key} on_disk={on_disk}")
        checked += 1
    assert checked > 0

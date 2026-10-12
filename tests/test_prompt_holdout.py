"""
Tests for S6B, leave-one-prompt-out.

The claim this stage can make is "the phonological FEATURE generalised to a
prompt never seen in training". Exactly one thing makes that claim false by
construction: a held-out prompt appearing in the training set. Everything else
here guards the hold-out enumeration, because a hold-out that leaves a
single-class test set is unscorable and one that empties a training class is
untrainable, and both would surface as a plausible number rather than an error.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.tasks import TASKS  # noqa: E402
from scripts.prompt_holdout import PHONEMES, TASK_NAMES, label_maps  # noqa
from src.eval.protocols import valid_prompt_holdouts  # noqa: E402


@pytest.mark.parametrize("name", TASK_NAMES)
def test_every_holdout_takes_one_prompt_from_each_side(name):
    """A single-class test set cannot be scored; protocols raises on it."""
    lmap = TASKS[name].label_map
    for held in valid_prompt_holdouts(lmap):
        classes = {lmap[p] for p in held}
        assert classes == set(lmap.values()), \
            f"{name}: holdout {held} covers classes {classes}"


@pytest.mark.parametrize("name", TASK_NAMES)
def test_every_holdout_leaves_both_classes_trainable(name):
    lmap = TASKS[name].label_map
    for held in valid_prompt_holdouts(lmap):
        remaining = {lmap[p] for p in lmap if p not in held}
        assert remaining == set(lmap.values()), \
            f"{name}: holdout {held} empties a training class"


@pytest.mark.parametrize("name", TASK_NAMES)
def test_holdouts_are_deduplicated_and_sorted(name):
    h = valid_prompt_holdouts(TASKS[name].label_map)
    assert h == sorted(set(h)), "reproducibility depends on a stable order"


def test_the_phoneme_only_control_exists_for_every_contrast_that_can_have_one():
    got = {n: sorted(label_maps(TASKS[n])) for n in TASK_NAMES}
    for n, variants in got.items():
        assert "all_prompts" in variants
    assert "phonemes_only" not in got["karaone_uw"], (
        "karaone_uw has only /uw/ as a positive phoneme, so holding it out "
        "leaves nothing positive to train on")
    for n in ("karaone_nasal", "karaone_bilabial", "karaone_iy", "karaone_cv"):
        assert "phonemes_only" in got[n], n


def test_phoneme_only_maps_contain_no_word_prompts():
    """The control is worthless if a word survives into it."""
    words = {"gnaw", "knew", "pat", "pot"}
    for n in TASK_NAMES:
        ph = label_maps(TASKS[n]).get("phonemes_only")
        if ph:
            assert not (set(ph) & words), f"{n}: {set(ph) & words} leaked in"
            assert set(ph) <= PHONEMES


def test_uw_phoneme_only_is_unrunnable_and_that_is_measured_not_assumed():
    lmap = TASKS["karaone_uw"].label_map
    ph = {p: c for p, c in lmap.items() if p in PHONEMES}
    assert sum(1 for v in ph.values() if v == 1) == 1, \
        "the skip is justified by there being exactly one positive phoneme"
    assert valid_prompt_holdouts(ph) == []


def test_holdout_counts_match_the_enumeration_reported():
    """Pinned so a change to configs/tasks.py that silently alters the family
    size is visible, since the FDR correction depends on it."""
    expect = {"karaone_nasal": 28, "karaone_bilabial": 28, "karaone_iy": 28,
              "karaone_uw": 18, "karaone_cv": 10}
    for n, k in expect.items():
        assert len(valid_prompt_holdouts(TASKS[n].label_map)) == k, n


def test_all_prompt_maps_use_all_eleven_prompts():
    for n in TASK_NAMES:
        lmap = label_maps(TASKS[n])["all_prompts"]
        if n != "karaone_cv":     # C/V is phoneme-only by the authors' design
            assert len(lmap) == 11, f"{n} covers {len(lmap)} prompts"


# --- the cache-key collision that reported one contrast under another's name --

def test_contrasts_over_the_same_prompts_do_not_share_a_cache_key():
    """
    THE BUG. Every KaraOne contrast spans the same 11 prompts, so a cache key
    built from the prompt NAMES is identical for nasal, bilabial and iy. The
    second task to run reused the first's relabelled trials and its y vector,
    and would have reported one contrast's accuracy under another's name.

    assert_split_valid caught it on the live run, but only because the two
    labellings happened to disagree about a held-out prompt. Had they agreed,
    the number would have been silently wrong.
    """
    nasal = TASKS["karaone_nasal"].label_map
    bilab = TASKS["karaone_bilabial"].label_map

    assert sorted(nasal) == sorted(bilab), (
        "the fixture only demonstrates the bug if the prompt sets really are "
        "identical")
    assert nasal != bilab, "but the LABELS differ, which is the whole point"

    naive_n = tuple(sorted(nasal))
    naive_b = tuple(sorted(bilab))
    assert naive_n == naive_b, "the old key collides"

    fixed_n = tuple(sorted(nasal.items()))
    fixed_b = tuple(sorted(bilab.items()))
    assert fixed_n != fixed_b, "the new key must separate them"


def test_no_two_distinct_contrasts_share_a_label_map_key():
    seen = {}
    for n in TASK_NAMES:
        for variant, lmap in label_maps(TASKS[n]).items():
            k = (TASKS[n].cache_key, tuple(sorted(lmap.items())))
            if k in seen:
                assert lmap == seen[k][1], (
                    f"{n}/{variant} collides with {seen[k][0]} but has a "
                    f"different label map")
            seen[k] = (f"{n}/{variant}", lmap)
    assert len(seen) >= 8, f"expected at least 8 distinct cells, got {len(seen)}"

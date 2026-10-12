"""
S0 STEP 1 — the cache must carry session, trial_index, prompt and emg_flag.

Written before the feature, per the working agreement in PROTOCOL.md. If these
cannot pass, TrialIndex is not ready and STEP 2 must not start.

The load is index-only (`load_X=False`) everywhere it can be: the .npz files
store each array separately, so skipping X turns a ~185 MB decompress into a
few hundred kilobytes and keeps the suite runnable in seconds.
"""
from __future__ import annotations

import pytest

from scripts.build_cache import DEFAULT_CACHE, load_cache
from src.dataio.inventory import (
    DS003626_CONDITIONS,
    DS003626_PROMPTS,
    KARAONE_PROMPTS,
    ROUTE_B_STATES,
)

DS_ACTION_INNER = "inner_speech_c1_action_128.0hz_1.0-45.0"
DS_ACTION_OVERT = "inner_speech_c0_action_128.0hz_1.0-45.0"
DS_CUE_OVERT = "inner_speech_c0_cue_128.0hz_1.0-45.0"
DS_ACTION_VIS = "inner_speech_c2_action_128.0hz_1.0-45.0"
DS_ACTION_ALL3 = "inner_speech_c012_action_128.0hz_1.0-45.0"
KARAONE_WORDS = "karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0"
KARAONE_IMAGINED_ALL = "karaone_imagined_all_t0.0-5.0_128.0hz_1.0-45.0"
KARAONE_SPOKEN_ALL = "karaone_spoken_all_t0.0-2.0_128.0hz_1.0-45.0"
KARAONE_ROUTE_B = "karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0"

DS003626_CACHES = [DS_ACTION_INNER, DS_ACTION_OVERT, DS_CUE_OVERT,
                   DS_ACTION_VIS, DS_ACTION_ALL3]
KARAONE_PROMPT_CACHES = [KARAONE_WORDS, KARAONE_IMAGINED_ALL, KARAONE_SPOKEN_ALL]
ALL_CACHES = DS003626_CACHES + KARAONE_PROMPT_CACHES + [KARAONE_ROUTE_B]


def _have(key: str) -> bool:
    return (DEFAULT_CACHE / key / "manifest.json").exists()


def _bundle(key: str):
    if not _have(key):
        pytest.skip(f"cache {key} not built on this machine")
    return load_cache(key, load_X=False)


# ── sessions ────────────────────────────────────────────────────────────────
# Risk 2 in docs/RECON_v2.md: the path of least resistance is session="0" for
# everything, which leaves every assertion in S0 passing while making S5's
# leave-one-session-out structurally impossible. These are the tests that catch
# that, so they are the reason this file exists.

@pytest.mark.parametrize("key", DS003626_CACHES)
def test_ds003626_every_subject_has_exactly_three_sessions(key):
    b = _bundle(key)
    by_sub: dict[str, set[str]] = {}
    for t in b.trials:
        by_sub.setdefault(t.subject, set()).add(t.session)
    assert len(by_sub) == 10, f"expected 10 subjects, got {sorted(by_sub)}"
    for sub, sessions in sorted(by_sub.items()):
        assert len(sessions) == 3, f"{sub} has sessions {sorted(sessions)}, expected 3"


# KaraOne is 14 subjects, one session each -- except the spoken cache, which is
# 13. sub-MM20's spoken events are corrupt at source: 40 of its 132 onsets carry
# TWO different prompts at the same sample, so 132 events collapse to 92 unique
# times and MNE refuses to epoch them. Its imagined events are clean. The trial
# is not recoverable -- nothing in the events file says which of the two
# colliding prompts was actually presented -- so the subject is dropped rather
# than repaired by guessing. See result_logs/karaone_segment_diagnostic.md 5.
KARAONE_N_SUBJECTS = {KARAONE_WORDS: 14, KARAONE_IMAGINED_ALL: 14,
                      KARAONE_SPOKEN_ALL: 13, KARAONE_ROUTE_B: 14}


@pytest.mark.parametrize("key", KARAONE_PROMPT_CACHES + [KARAONE_ROUTE_B])
def test_karaone_every_subject_has_exactly_one_session(key):
    b = _bundle(key)
    by_sub: dict[str, set[str]] = {}
    for t in b.trials:
        by_sub.setdefault(t.subject, set()).add(t.session)
    expected = KARAONE_N_SUBJECTS[key]
    assert len(by_sub) == expected, (
        f"expected {expected} subjects for {key}, got {sorted(by_sub)}")
    for sub, sessions in sorted(by_sub.items()):
        assert len(sessions) == 1, f"{sub} has sessions {sorted(sessions)}, expected 1"


def test_spoken_cache_is_missing_only_mm20_and_the_others_are_intact():
    """MM20's loss must stay visible and stay bounded to MM20.

    A silent 13-vs-14 would make any imagined-vs-spoken comparison unbalanced
    without anyone noticing, so the subject sets are compared explicitly rather
    than only counted.
    """
    im = {t.subject for t in _bundle(KARAONE_IMAGINED_ALL).trials}
    sp = {t.subject for t in _bundle(KARAONE_SPOKEN_ALL).trials}
    assert im - sp == {"sub-MM20"}, f"unexpected subjects missing from spoken: {im - sp}"
    assert sp - im == set()


# ── prompt ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("key", ALL_CACHES)
def test_every_trial_has_a_prompt_from_the_known_inventory(key):
    b = _bundle(key)
    if key.startswith("inner_speech"):
        inventory = set(DS003626_PROMPTS.values())
    elif key == KARAONE_ROUTE_B:
        inventory = set(ROUTE_B_STATES.values())
    else:
        inventory = set(KARAONE_PROMPTS)
    for t in b.trials:
        assert t.prompt, f"empty prompt on {t.uid}"
        assert t.prompt in inventory, f"{t.prompt!r} not in inventory for {key}"


def test_ds003626_prompts_are_the_spanish_stimuli_not_the_english_gloss():
    # docs/DATASETS.md 1.5: up/down/right/left is a gloss; the stimulus words
    # are Spanish. A split keyed on the gloss would still work, but the
    # manuscript's prompt axis has to name what was actually shown.
    b = _bundle(DS_ACTION_INNER)
    prompts = {t.prompt for t in b.trials}
    assert prompts == {"arriba", "abajo", "derecha", "izquierda"}


# ── condition names: the S0-PRE-A regression test ───────────────────────────

def test_condition_names_match_the_s0_pre_a_verdict():
    # cond 0 = PRONOUNCED, cond 1 = INNER, cond 2 = visualized. Our loader had
    # 0 and 1 transposed for the entire project. This is the guard against it
    # coming back. See docs/S0_PRE_A_VERDICT.md.
    assert DS003626_CONDITIONS[0] == "pronounced"
    assert DS003626_CONDITIONS[1] == "inner"
    assert DS003626_CONDITIONS[2] == "visualized"


def test_c2_cache_is_visualized():
    # The condition the dataset authors built as the control for the arrow-cue
    # confound: the same four directions with speech removed. If a decoder
    # transfers to it, it is decoding direction, not speech (S6B).
    vis = _bundle(DS_ACTION_VIS)
    assert {t.condition for t in vis.trials} == {"visualized"}
    assert len(vis.trials) == 2276


def test_c012_cache_holds_all_three_conditions_at_their_known_counts():
    b = _bundle(DS_ACTION_ALL3)
    counts: dict[str, int] = {}
    for t in b.trials:
        counts[t.condition] = counts.get(t.condition, 0) + 1
    # Paradigms_order=[1,2,2,3,3]: one pronounced run per session, two inner,
    # two visualized. The 1:2:2 ratio is what identifies the mapping.
    assert counts == {"pronounced": 1128, "inner": 2236, "visualized": 2276}
    assert len(b.trials) == 5640


def test_c0_cache_is_pronounced_and_c1_cache_is_inner():
    overt = _bundle(DS_ACTION_OVERT)
    inner = _bundle(DS_ACTION_INNER)
    assert {t.condition for t in overt.trials} == {"pronounced"}
    assert {t.condition for t in inner.trials} == {"inner"}
    # The 1:2 trial ratio is the protocol's own Paradigms_order=[1,2,2,3,3]:
    # one pronounced run per session, two inner. It is what identifies the
    # mapping independently of any name.
    assert len(overt.trials) == 1128
    assert len(inner.trials) == 2236


# ── uid integrity ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("key", ALL_CACHES)
def test_uids_are_unique(key):
    b = _bundle(key)
    uids = [t.uid for t in b.trials]
    assert len(set(uids)) == len(uids), (
        f"{len(uids) - len(set(uids))} duplicate uids in {key} — uid cannot "
        f"key a split"
    )


@pytest.mark.parametrize("key", ALL_CACHES)
def test_trials_align_row_for_row_with_the_arrays(key):
    b = _bundle(key)
    assert len(b.trials) == len(b.y) == len(b.groups)
    for i, t in enumerate(b.trials):
        assert t.label == int(b.y[i])
        assert t.subject == b.subject_order[int(b.groups[i])]


# ── the S6 / S6B prompt-axis caches ─────────────────────────────────────────

def test_karaone_all_cache_carries_all_eleven_prompts():
    # S6 runs the phonological contrasts over the 4 words AND the 7 phonemes.
    # A cache holding only the words cannot express +/-nasal or C/V at all.
    b = _bundle(KARAONE_IMAGINED_ALL)
    assert {t.prompt for t in b.trials} == set(KARAONE_PROMPTS)
    assert len(KARAONE_PROMPTS) == 11
    assert len(b.trials) == 1913


def test_karaone_all_cache_is_a_superset_of_the_words_cache():
    # Same subjects, same window, same trials — the 11-prompt cache just stops
    # discarding the 7 phonemes. If the four word counts disagree, the two
    # caches were not built from the same epochs and cannot be compared.
    words = _bundle(KARAONE_WORDS)
    allp = _bundle(KARAONE_IMAGINED_ALL)
    def counts(b, prompts):
        out: dict[str, int] = {}
        for t in b.trials:
            if t.prompt in prompts:
                out[t.prompt] = out.get(t.prompt, 0) + 1
        return out
    w = {t.prompt for t in words.trials}
    assert counts(words, w) == counts(allp, w)


def test_karaone_spoken_cache_is_the_spoken_condition():
    b = _bundle(KARAONE_SPOKEN_ALL)
    assert {t.condition for t in b.trials} == {"spoken"}
    assert {t.prompt for t in b.trials} == set(KARAONE_PROMPTS)


def test_spoken_window_is_a_prefix_of_the_imagined_window():
    """Guard against confounding window LENGTH with condition.

    The spoken segment is ~2.0 s and the imagined segment ~5.0 s, so the two
    caches cannot share a window without either truncating imagined or running
    spoken off the end of its segment. Both therefore start at tmin=0.0 with
    the same sampling rate, which makes the imagined cache croppable to the
    spoken window by array slicing alone — no rebuild, and no length confound
    in an imagined-vs-spoken comparison. This test is what keeps that true.
    """
    im = _bundle(KARAONE_IMAGINED_ALL).manifest
    sp = _bundle(KARAONE_SPOKEN_ALL).manifest
    assert im["window_sec"][0] == sp["window_sec"][0] == 0.0
    assert sp["window_sec"][1] <= im["window_sec"][1]
    assert im["config"]["sfreq"] == sp["config"]["sfreq"]


# ── emg flags ───────────────────────────────────────────────────────────────

def test_emg_flags_match_the_authors_rejection_record():
    # S0-PRE-A: 115 flagged trials across 30 sessions — 0 pronounced, 72 inner,
    # 43 visualized. The pronounced condition was excluded from the authors'
    # EMG control by name, so 0 there means "unmeasured", not "clean".
    inner = _bundle(DS_ACTION_INNER)
    overt = _bundle(DS_ACTION_OVERT)
    assert sum(t.emg_flag == 1 for t in inner.trials) == 72
    assert sum(t.emg_flag == 1 for t in overt.trials) == 0


def test_emg_flag_census_holds_on_the_new_ds003626_caches():
    # The same 115 flags, reached by a different route: the join is proved
    # per-cache against events.dat, so a cache built with a different
    # --conditions selection is an independent check that the trial order the
    # flags address is the trial order we cached.
    assert sum(t.emg_flag == 1 for t in _bundle(DS_ACTION_VIS).trials) == 43
    allt = _bundle(DS_ACTION_ALL3).trials
    by_cond: dict[str, int] = {}
    for t in allt:
        if t.emg_flag == 1:
            by_cond[t.condition] = by_cond.get(t.condition, 0) + 1
    assert by_cond == {"inner": 72, "visualized": 43}
    assert sum(t.emg_flag == 1 for t in allt) == 115


def test_dropping_emg_flagged_removes_exactly_the_flagged_trials():
    if not _have(DS_ACTION_INNER):
        pytest.skip("cache not built")
    kept = load_cache(DS_ACTION_INNER, load_X=False, drop_emg_flagged=True)
    assert len(kept.trials) == 2236 - 72
    assert all(t.emg_flag != 1 for t in kept.trials)


@pytest.mark.parametrize("key", KARAONE_PROMPT_CACHES)
def test_karaone_emg_flag_is_unknown_not_clean(key):
    # KaraOne ships no EMG rejection record. Recording 0 ("not flagged") would
    # assert something the dataset never established; -1 says so.
    b = _bundle(key)
    assert {t.emg_flag for t in b.trials} == {-1}


# ── provenance ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("key", ALL_CACHES)
def test_cache_sha256_is_recorded_and_stable(key):
    b = _bundle(key)
    assert b.cache_sha256 and len(b.cache_sha256) == 64
    assert load_cache(key, load_X=False).cache_sha256 == b.cache_sha256

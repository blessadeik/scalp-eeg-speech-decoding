"""
Tasks are VIEWS over caches, never caches of their own.

We have roughly twenty contrasts and five caches. Baking a label scheme into a
cache would mean rebuilding several gigabytes every time a contrast is defined,
and — worse — it would make the label the primary key, so `prompt` could not be
held out independently. Instead a TaskDefinition maps prompt -> class at split
time. Prompts absent from `label_map` are EXCLUDED from the task entirely,
which is how C/V drops the four word prompts without a separate cache.

Sources for the groupings
-------------------------
KaraOne phonological categories are taken from the dataset authors' own
description, not reconstructed:

    http://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html
    "+/-Nasal: presence or absence of nasal features (m, n vs. others)"
    "+/-Bilabial: presence or absence of bilabial articulation (m, piy vs. others)"
    "+/-iy: presence of high-front vowel (iy, piy, tiy, diy)"
    "+/-uw: presence of high-back vowel (uw)"
    "C/V: distinguishes vowel-only versus consonant categories"

  Zhao & Rudzicz (2015), ICASSP, doi:10.1109/ICASSP.2015.7178118
  Saha, Abdul-Mageed & Fels (2019), arXiv:1904.05746

  ONE DELIBERATE EXTENSION, flagged because it is ours and not theirs. The
  authors state the contrasts over the seven phonemic prompts. We extend
  +/-nasal, +/-bilabial and +/-uw to the four word prompts by their onset or
  nucleus (gnaw and knew are nasal-initial; pat and pot are bilabial-initial;
  knew carries /uw/). Two reasons: it roughly doubles the trial count, which is
  the binding constraint in this project; and +/-uw over phonemes alone has a
  single positive prompt, which makes leave-one-prompt-out (S6B) structurally
  impossible for it. Cross-dataset reviews of KaraOne report the same
  word-inclusive counts — "four nasal", "four high-front" — so this matches
  what the comparison literature does. C/V is left phoneme-only, exactly as
  stated, because "two vowel or five consonant syllables" names its members.

ds003626 contrasts follow docs/RESCUE_PLAN_v2.md 3.6: the four direction words
decomposed into an axis contrast, the two within-axis pairs, and all six
pairwise word contrasts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# ── prompt sets ─────────────────────────────────────────────────────────────

DS_UP, DS_DOWN, DS_RIGHT, DS_LEFT = "arriba", "abajo", "derecha", "izquierda"
DS_WORDS = (DS_UP, DS_DOWN, DS_RIGHT, DS_LEFT)

KO_WORDS = ("gnaw", "knew", "pat", "pot")
KO_PHONEMES = ("/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/")
KO_ALL = tuple(sorted(KO_WORDS + KO_PHONEMES))

# Cache keys. The 11-prompt KaraOne cache does not exist yet — the current
# KaraOne cache is words-only — so the phonological tasks below are DEFINED but
# not RUNNABLE until it is built. `is_runnable()` says which is which rather
# than letting a task fail obscurely mid-sweep.
CACHE_DS_INNER = "inner_speech_c1_action_128.0hz_1.0-45.0"
CACHE_DS_OVERT = "inner_speech_c0_action_128.0hz_1.0-45.0"
CACHE_DS_CUE = "inner_speech_c0_cue_128.0hz_1.0-45.0"
CACHE_KO_WORDS = "karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0"
CACHE_KO_ALL = "karaone_imagined_all_t0.0-5.0_128.0hz_1.0-45.0"
CACHE_KO_ROUTE_B = "karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0"


@dataclass(frozen=True)
class TaskDefinition:
    """
    One classification task, as a view over one cache.

    label_map : prompt -> class index. A prompt not present here is excluded
        from the task, which is how a binary contrast is carved out of an
        11-prompt cache without touching the cache.
    balance : subsample to equal class counts with a fixed seed. Balancing is
        done PER SUBJECT, not globally: the reported metric is per-subject
        accuracy against a per-subject binomial threshold, and that threshold
        is only correct if chance really is 1/n_classes for each held-out
        subject. Globally balanced but per-subject skewed data would quietly
        break every significance statement in the paper.
    """
    name: str
    cache_key: str
    label_map: Dict[str, int]
    n_classes: int
    balance: bool = True
    citation: str = ""
    notes: str = ""

    def __post_init__(self):
        classes = set(self.label_map.values())
        if classes != set(range(self.n_classes)):
            raise ValueError(
                f"{self.name}: label_map uses classes {sorted(classes)} but "
                f"n_classes={self.n_classes}; classes must be 0..n-1")
        if len(classes) < 2:
            raise ValueError(f"{self.name}: needs at least 2 classes")

    @property
    def class_names(self) -> List[str]:
        """A readable name per class: the prompts that map to it."""
        out = []
        for c in range(self.n_classes):
            members = sorted(p for p, v in self.label_map.items() if v == c)
            out.append("+".join(members))
        return out

    @property
    def chance(self) -> float:
        return 1.0 / self.n_classes

    def label_fn(self):
        """A callable for protocols.assert_split_valid / leave_one_prompt_out."""
        lm = self.label_map
        return lambda t: lm[t.prompt]


def _binary(positives: Sequence[str], universe: Sequence[str]) -> Dict[str, int]:
    pos = set(positives)
    unknown = pos - set(universe)
    if unknown:
        raise ValueError(f"prompts {sorted(unknown)} are not in the universe")
    return {p: (1 if p in pos else 0) for p in universe}


def _pairwise(a: str, b: str) -> Dict[str, int]:
    return {a: 0, b: 1}


# ── ds003626 ────────────────────────────────────────────────────────────────

_DS_RP = "docs/RESCUE_PLAN_v2.md 3.6"


def _ds_family(cache_key: str, tag: str) -> List[TaskDefinition]:
    tasks = [
        TaskDefinition(
            name=f"ds003626_{tag}_4class", cache_key=cache_key,
            label_map={DS_UP: 0, DS_DOWN: 1, DS_RIGHT: 2, DS_LEFT: 3},
            n_classes=4, citation=_DS_RP,
            notes="the original framing; ~28 trials/class/subject makes this "
                  "the hardest possible test of whether any speech content is "
                  "present"),
        TaskDefinition(
            # up/down vs left/right. The largest ds003626 contrast by trial
            # count, and the one RESCUE_PLAN 7 targets at 0.53-0.60 LOSO.
            name=f"ds003626_{tag}_axis", cache_key=cache_key,
            label_map=_binary((DS_UP, DS_DOWN), DS_WORDS),
            n_classes=2, citation=_DS_RP,
            notes="vertical (arriba/abajo) vs horizontal (derecha/izquierda)"),
        TaskDefinition(
            name=f"ds003626_{tag}_updown", cache_key=cache_key,
            label_map=_pairwise(DS_UP, DS_DOWN), n_classes=2, citation=_DS_RP,
            notes="within-axis pair"),
        TaskDefinition(
            name=f"ds003626_{tag}_leftright", cache_key=cache_key,
            label_map=_pairwise(DS_RIGHT, DS_LEFT), n_classes=2, citation=_DS_RP,
            notes="within-axis pair"),
    ]
    for i, a in enumerate(DS_WORDS):
        for b in DS_WORDS[i + 1:]:
            tasks.append(TaskDefinition(
                name=f"ds003626_{tag}_{a}_vs_{b}", cache_key=cache_key,
                label_map=_pairwise(a, b), n_classes=2, citation=_DS_RP,
                notes="one of the six pairwise word contrasts"))
    return tasks


# ── KaraOne ─────────────────────────────────────────────────────────────────

_KO_CITE = ("Zhao & Rudzicz (2015) ICASSP doi:10.1109/ICASSP.2015.7178118; "
            "categories per cs.toronto.edu/~complingweb/data/karaOne")

KO_NASAL = ("/m/", "/n/", "gnaw", "knew")
KO_BILABIAL = ("/m/", "/piy/", "pat", "pot")
KO_IY = ("/iy/", "/piy/", "/tiy/", "/diy/")
KO_UW = ("/uw/", "knew")
KO_CONSONANT = ("/piy/", "/tiy/", "/diy/", "/m/", "/n/")
KO_VOWEL = ("/iy/", "/uw/")


def _karaone_family() -> List[TaskDefinition]:
    return [
        TaskDefinition(
            name="karaone_nasal", cache_key=CACHE_KO_ALL,
            label_map=_binary(KO_NASAL, KO_ALL), n_classes=2,
            citation=_KO_CITE,
            notes="word prompts assigned by nasal onset (gnaw, knew) — our "
                  "extension of the authors' phoneme-level definition"),
        TaskDefinition(
            name="karaone_bilabial", cache_key=CACHE_KO_ALL,
            label_map=_binary(KO_BILABIAL, KO_ALL), n_classes=2,
            citation=_KO_CITE,
            notes="word prompts assigned by bilabial onset (pat, pot)"),
        TaskDefinition(
            name="karaone_iy", cache_key=CACHE_KO_ALL,
            label_map=_binary(KO_IY, KO_ALL), n_classes=2, citation=_KO_CITE,
            notes="high-front vowel; exactly the authors' four prompts, no "
                  "word carries /iy/"),
        TaskDefinition(
            name="karaone_uw", cache_key=CACHE_KO_ALL,
            label_map=_binary(KO_UW, KO_ALL), n_classes=2, citation=_KO_CITE,
            notes="high-back vowel; knew added because /uw/ alone gives one "
                  "positive prompt and no valid leave-one-prompt-out"),
        TaskDefinition(
            name="karaone_cv", cache_key=CACHE_KO_ALL,
            label_map={**{p: 1 for p in KO_CONSONANT},
                       **{p: 0 for p in KO_VOWEL}},
            n_classes=2, citation=_KO_CITE,
            notes="phoneme prompts ONLY — the authors name its members as two "
                  "vowel and five consonant syllables, so the four words are "
                  "excluded rather than assigned"),
        TaskDefinition(
            name="karaone_4word", cache_key=CACHE_KO_WORDS,
            label_map={"gnaw": 0, "knew": 1, "pat": 2, "pot": 3}, n_classes=4,
            citation=_KO_CITE,
            notes="kept for continuity with the logged runs; RESCUE_PLAN 3.6 "
                  "is explicit that this is not a headline task — nobody "
                  "reports it because it does not work"),
        TaskDefinition(
            name="karaone_speech_vs_rest", cache_key=CACHE_KO_ROUTE_B,
            label_map={"rest": 0, "speech": 1}, n_classes=2,
            citation="Route B; see docs/RESCUE_PLAN_v2.md 5(b)",
            notes="the project's strongest and most attackable result; the "
                  "prompt axis here is the segment state, not a word, because "
                  "build_route_b_cache.py does not carry the imagined word "
                  "through"),
    ]


# ── registry ────────────────────────────────────────────────────────────────

TASKS: Dict[str, TaskDefinition] = {
    t.name: t
    for t in (_ds_family(CACHE_DS_INNER, "inner")
              + _ds_family(CACHE_DS_OVERT, "overt")
              + _ds_family(CACHE_DS_CUE, "overt_cue")
              + _karaone_family())
}


def get_task(name: str) -> TaskDefinition:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}. Known: {sorted(TASKS)}")
    return TASKS[name]


def is_runnable(task: TaskDefinition, cache_dir=None) -> bool:
    """Whether the cache this task views has actually been built."""
    from pathlib import Path
    from scripts.build_cache import DEFAULT_CACHE
    root = Path(cache_dir) if cache_dir else DEFAULT_CACHE
    return (root / task.cache_key / "manifest.json").exists()


# ── applying a task to a loaded cache ───────────────────────────────────────

def apply_task(task: TaskDefinition, trials: Sequence, seed: int = 42
               ) -> Tuple[List[int], List[int]]:
    """
    Select and balance the rows this task uses.

    Returns (rows, labels) where `rows` indexes into the loaded arrays and
    `labels[i]` is the task class of `rows[i]`. Trials whose prompt is not in
    `label_map` are dropped.

    Balancing is per subject and per class, down to that subject's smallest
    class, with a fixed seed. See TaskDefinition.balance for why per subject.
    """
    import numpy as np

    rows = [i for i, t in enumerate(trials) if t.prompt in task.label_map]
    if not rows:
        raise ValueError(
            f"{task.name}: no trial in this cache carries a prompt from "
            f"{sorted(task.label_map)}. Prompts present: "
            f"{sorted({t.prompt for t in trials})}")

    if task.balance:
        rng = np.random.default_rng(seed)
        by_cell: Dict[Tuple[str, int], List[int]] = {}
        for i in rows:
            by_cell.setdefault(
                (trials[i].subject, task.label_map[trials[i].prompt]), []
            ).append(i)
        by_subject: Dict[str, List[int]] = {}
        for (sub, _cls), members in by_cell.items():
            by_subject.setdefault(sub, []).append(len(members))
        keep: List[int] = []
        for (sub, _cls), members in sorted(by_cell.items()):
            n = min(by_subject[sub])
            keep.extend(rng.choice(members, size=n, replace=False).tolist()
                        if n < len(members) else members)
        rows = sorted(keep)

    return rows, [task.label_map[trials[i].prompt] for i in rows]

"""
The stimulus inventory: what each cached event code actually means.

`prompt` is the GROUND-TRUTH STIMULUS and is deliberately distinct from `label`.
A label is whatever integer a task assigns; a prompt is the thing the
participant was shown or asked to produce, and it never changes when the task
changes. Splits along the prompt axis (S6B's leave-one-prompt-out) depend on
this distinction being real rather than nominal.

Everything here is decoding metadata that is already in the cache — no raw data
is touched. The code→meaning tables are re-exported from the two loaders rather
than restated, so there is exactly one source of truth per dataset.

Sources
-------
ds003626 conditions and classes : docs/DATASETS.md 1.1, 1.5, 1.9
                                  docs/S0_PRE_A_VERDICT.md (the 0/1 correction)
KaraOne prompt codes            : docs/DATASETS.md 2.1, and
                                  src/dataio/karaone_loader.py, which must
                                  match karaone_to_bids.py
"""
from __future__ import annotations

from typing import Dict, Tuple

from src.dataio.inner_speech_derivatives_loader import (
    CLASS_NAMES as _DS_CLASS_GLOSS,
    CONDITION_NAMES as DS003626_CONDITIONS,
)
from src.dataio.karaone_loader import (
    ALL_CLASSES as KARAONE_PROMPTS,
    WORDS as KARAONE_WORDS,
    PHONEMES as KARAONE_PHONEMES,
    _CODE_TO_META as KARAONE_CODE_TO_META,
)

__all__ = [
    "DS003626_CONDITIONS", "DS003626_PROMPTS", "DS003626_GLOSS",
    "KARAONE_PROMPTS", "KARAONE_WORDS", "KARAONE_PHONEMES",
    "KARAONE_CODE_TO_META", "ROUTE_B_STATES",
    "decode_event_code", "dataset_kind_for_cache",
]

# The four ds003626 stimuli are Spanish words, cued by arrows. up/down/right/
# left is an English gloss and is kept separately so nothing downstream mistakes
# it for the stimulus. All four are trisyllabic and paroxytone, and the protocol
# allots a fixed 2.5 s per trial, so there is no duration or stress confound
# (docs/DATASETS.md 1.5).
DS003626_PROMPTS: Dict[int, str] = {
    1: "arriba", 2: "abajo", 3: "derecha", 4: "izquierda",
}
DS003626_GLOSS: Dict[int, str] = dict(_DS_CLASS_GLOSS)  # 1:"up" … 4:"left"

# Route B contrasts two segments of the same continuous KaraOne recording:
# rest = clearing_inds, speech = thinking_inds. The word being imagined during
# the thinking segment is NOT recorded in that cache — build_route_b_cache.py
# keeps only the segment label — so the prompt axis for Route B is the segment
# state, not a word. Recovering the word means rebuilding that cache with the
# thinking_inds index carried through; flagged here because S6/S6B will want it.
ROUTE_B_STATES: Dict[int, str] = {0: "rest", 1: "speech"}


# BCI Competition 2020 Track 3. Order is the competition's, taken from the
# events.tsv `value` column and cross-checked against `trial_type` on load --
# alphabetising would renumber the classes and leave every accuracy metric
# unchanged while destroying any per-class analysis.
BCIC2020_PROMPTS: Dict[int, str] = {
    1: "Hello", 2: "Help me", 3: "Stop", 4: "Thank you", 5: "Yes",
}


def dataset_kind_for_cache(key: str, manifest: dict) -> str:
    """
    Classify a cache key into the three decoding schemes we have.

    Returns one of "ds003626", "karaone_prompts", "karaone_route_b",
    "bcic2020".
    """
    if manifest.get("dataset") == "bcic2020" or key.startswith("bcic2020"):
        return "bcic2020"
    if manifest.get("dataset") == "inner_speech" or key.startswith("inner_speech"):
        return "ds003626"
    if "speech-vs-rest" in key:
        return "karaone_route_b"
    return "karaone_prompts"


def decode_event_code(code: int, kind: str) -> Tuple[str, str]:
    """
    Map one cached event code to (condition, prompt).

    ds003626 encodes `condition * 10 + class` so the three conditions can share
    one array for cross-paradigm work (docs/DATASETS.md 1.9). KaraOne encodes
    imagined as 1-11 and spoken as 101-111, ordered by `sorted(WORDS +
    PHONEMES)` — so the phonemes come first alphabetically, which is easy to
    get backwards by assuming words lead.
    """
    code = int(code)
    if kind == "ds003626":
        cond, cls = divmod(code, 10)
        if cond not in DS003626_CONDITIONS or cls not in DS003626_PROMPTS:
            raise ValueError(f"ds003626 event code {code} decodes to "
                             f"condition={cond} class={cls}, which is not in "
                             f"the inventory")
        return DS003626_CONDITIONS[cond], DS003626_PROMPTS[cls]
    if kind == "karaone_route_b":
        if code not in ROUTE_B_STATES:
            raise ValueError(f"Route B event code {code} is not 0 (rest) or 1 (speech)")
        return ROUTE_B_STATES[code], ROUTE_B_STATES[code]
    if kind == "bcic2020":
        # Five imagined phrases, codes 1-5 in the competition's own order. The
        # condition is "imagined" for every trial -- the dataset has no overt
        # arm -- and is returned explicitly so a TrialIndex from this corpus is
        # never mistaken for one where condition varies.
        if code not in BCIC2020_PROMPTS:
            raise ValueError(f"BCIC2020-3 event code {code} is not in the 1-5 "
                             f"prompt registry {sorted(BCIC2020_PROMPTS)}")
        return "imagined", BCIC2020_PROMPTS[code]
    if kind == "karaone_prompts":
        if code not in KARAONE_CODE_TO_META:
            raise ValueError(f"KaraOne event code {code} is not in the 1-11 / "
                             f"101-111 prompt registry")
        return KARAONE_CODE_TO_META[code]
    raise ValueError(f"unknown dataset kind {kind!r}")

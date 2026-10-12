"""
ds006104 events: the join, the label axes, and the two contrasts we refuse.

WHY THIS IS A SEPARATE MODULE FROM THE LOADER
---------------------------------------------
Everything here is decidable from ~2.8 MB of TSV, with no EDF and no MNE. That
is what let the traps below be found before 47 GB was downloaded, and it is what
lets them stay under test on a checkout with no raw data.

THE DATASET IS NOT WHAT THIS PROJECT'S NOTES SAID
-------------------------------------------------
`docs/ANALYSIS_PLAN.md` S18 and the project memory both describe ds006104
as "listening + overt repetition". It is neither of those things in part:

  * There is NO overt repetition and no production of any kind. Exactly two
    event types exist across all 24 subjects: `stimulus` (14,630) and `TMS`
    (14,630). The task is phoneme DISCRIMINATION -- listen, then button-press.
  * EVERY trial carries TMS: paired pulse at 110% of resting motor threshold,
    fired a median 50 ms (p99 144 ms) before the auditory stimulus, targeted at
    lip M1, tongue M1, BA44 or BA06, each with a matched `control_*` condition.

The listening premise survives -- perceived speech cannot be articulatory EMG,
which is what defeated ds003626 (S2 C8) and KaraOne (S17) -- but TMS replaces one
artifact with another, and the `control_*` arm is what makes it tractable.

TRAP 1 -- THE LABEL IS ON THE WRONG ROW
---------------------------------------
`place`, `manner`, `voicing` and `category` are `n/a` on ALL 14,630 stimulus
rows. They are populated only on the TMS row immediately preceding each
stimulus. Phoneme identity (`phoneme1..3`) is the other way round: on the
stimulus row. So every trial is a JOIN of two rows, and a loader that reads
labels off the stimulus row silently gets an empty label column.

The join is positional (stimulus at index i pairs with TMS at i-1). Verified
across the whole dataset: 14,630 stimulus rows preceded by a TMS row, 0 not.
`load_events` asserts it per file rather than trusting that count to hold.

TRAP 2 -- TMS TARGET IS CONFOUNDED WITH TWO OBVIOUS CONTRASTS
-------------------------------------------------------------
Measured over all 24 subjects, active (lip/tongue) versus control stimulation:

    place     alveolar   n=5936   52.8% active     <- usable
              bilabial   n=3476   55.1% active     <- usable
              vowels     n=1525    0.0% active     <- NEVER stimulated
    manner    stop       n=8802   57.4% active     <- usable
              fricative  n= 610    0.0% active     <- NEVER stimulated
    voicing   no         n=5676   55.2% active
              yes        n=3736   51.4% active

So **consonant-vs-vowel** -- the contrast the S18 prompt suggests starting with
-- and **stop-vs-fricative** are each perfectly confounded with whether motor
cortex was stimulated. A decoder scoring above chance on either would be reading
a TMS artifact, and it would look exactly like a positive result. This is the
S2 C8 failure mode with a different generator, so those axes raise instead of
returning labels.

The clean primary is **bilabial vs alveolar**: both consonants, ~9,400 trials,
2.3 points of TMS imbalance. `voicing` is second at 3.8 points. Restricting to
`control_*` trials removes the question entirely and still leaves ~4,400 trials.

TRAP 3 -- NUL BYTES
-------------------
48 of the 113 events files contain NUL bytes and raise
`_csv.Error: line contains NUL` in a bare `csv.reader`. Stripped on read.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

__all__ = ["TrialEvent", "load_events", "LABEL_AXES", "CONFOUNDED_AXES",
           "tms_balance", "ACTIVE_TARGETS"]

# TMS targets that deliver stimulation to a speech-motor or language site. The
# `control_*` variants are the matched control conditions.
ACTIVE_TARGETS = ("lip", "tongue", "BA44", "BA06")


@dataclass(frozen=True)
class TrialEvent:
    """One trial: a stimulus row joined to the TMS row that precedes it."""
    onset: float                  # stimulus onset, seconds into the recording
    tms_onset: float
    tms_target: str               # "lip" | "control_lip" | ... | "control_"
    place: str                    # from the TMS row; "" when n/a
    manner: str
    voicing: str
    category: str
    phoneme1: str                 # from the STIMULUS row
    phoneme2: str
    phoneme3: str
    trial: str

    @property
    def tms_active(self) -> bool:
        """True when a speech-motor/language site was actually stimulated."""
        return not self.tms_target.startswith("control")

    @property
    def tms_lag_s(self) -> float:
        return self.onset - self.tms_onset


def _clean(v: Optional[str]) -> str:
    v = (v or "").strip()
    return "" if v in ("n/a", "") else v


def load_events(path: Union[str, Path]) -> List[TrialEvent]:
    """
    Parse one `*_events.tsv` into trials, joining each stimulus to its TMS row.

    Raises if the positional join does not hold, rather than dropping the
    offending trial -- a silently shortened trial list is how a mislabelled
    dataset gets decoded and believed.
    """
    path = Path(path)
    raw = path.read_bytes().replace(b"\x00", b"")        # TRAP 3
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8", "replace")),
                               delimiter="\t"))

    out: List[TrialEvent] = []
    for i, r in enumerate(rows):
        if (r.get("trial_type") or "").strip() != "stimulus":
            continue
        if i == 0 or (rows[i - 1].get("trial_type") or "").strip() != "TMS":
            raise ValueError(
                f"{path.name}: stimulus at row {i} is not preceded by a TMS "
                f"row. The positional join this dataset requires does not hold "
                f"here, so every label after this point would be wrong.")
        t = rows[i - 1]
        out.append(TrialEvent(
            onset=float(r["onset"]), tms_onset=float(t["onset"]),
            tms_target=_clean(t.get("tms_target")) or "control_",
            # TRAP 1: the linguistic label comes from the TMS row `t`...
            place=_clean(t.get("place")), manner=_clean(t.get("manner")),
            voicing=_clean(t.get("voicing")), category=_clean(t.get("category")),
            # ...and phoneme identity from the stimulus row `r`.
            phoneme1=_clean(r.get("phoneme1")), phoneme2=_clean(r.get("phoneme2")),
            phoneme3=_clean(r.get("phoneme3")), trial=_clean(t.get("trial")),
        ))
    return out


def _refuse(axis: str, why: str) -> Callable[[str], Optional[str]]:
    def _f(value: str) -> Optional[str]:
        raise ValueError(
            f"label axis {axis!r} is confounded with TMS target and must not be "
            f"decoded on this dataset: {why} A decoder scoring above chance "
            f"here would be reading a TMS artifact. Use 'place' (bilabial vs "
            f"alveolar) or 'voicing' instead.")
    return _f


def _binary(*keep: str) -> Callable[[str], Optional[str]]:
    """Map a value to itself when it is one of the contrast's classes, else None."""
    allowed = set(keep)

    def _f(value: str) -> Optional[str]:
        return value if value in allowed else None
    return _f


# The axes a task may be built on. Confounded axes are present but raise, so a
# caller naming one gets the reason rather than a KeyError they might work around.
LABEL_AXES: Dict[str, Callable[[str], Optional[str]]] = {
    "place": _binary("bilabial", "alveolar"),
    "voicing": _binary("yes", "no"),
    "category": _refuse(
        "category", "vowels receive 0% active (lip/tongue) TMS against ~53% for "
        "consonants, so consonant-vs-vowel is perfectly confounded."),
    "manner": _refuse(
        "manner", "fricatives receive 0% active TMS against 57.4% for stops, so "
        "stop-vs-fricative is perfectly confounded."),
}
CONFOUNDED_AXES = ("category", "manner")


def tms_balance(events: List[TrialEvent], axis: str) -> Dict[str, Dict[str, float]]:
    """
    Per class on `axis`, how many trials and what fraction had ACTIVE TMS.

    The number that has to be reported beside any ds006104 result: a contrast
    whose two classes differ in stimulation rate is partly a stimulation
    contrast. Computed on the trials actually used, not on the dataset-wide
    figures in this module's docstring, because task and cohort subsetting move
    it.
    """
    if axis in CONFOUNDED_AXES:
        LABEL_AXES[axis]("")                 # raises with the reason
    fn = LABEL_AXES[axis]
    out: Dict[str, Dict[str, float]] = {}
    for e in events:
        cls = fn(getattr(e, axis))
        if cls is None:
            continue
        d = out.setdefault(cls, {"n": 0, "n_active": 0})
        d["n"] += 1
        d["n_active"] += int(e.tms_active)
    for d in out.values():
        d["frac_active"] = d["n_active"] / d["n"] if d["n"] else float("nan")
    return out

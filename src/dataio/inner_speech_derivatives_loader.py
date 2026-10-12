"""
Loader for OpenNeuro ds003626 (Inner Speech, Nieto et al. 2022) built on the
PRE-EPOCHED DERIVATIVES rather than the raw BDFs.

Why derivatives
---------------
The raw BDF download in data/raw/inner_speech/ is truncated (files range
0.5 MB–660 MB where all should be ~650 MB; sub-06 ses-01 holds 1 second of
EEG). Epoching from those recovers only ~32% of trials and silently drops
three subjects. The derivatives downloaded intact and are strictly better:

    derivatives/<sub>/<ses>/<sub>_<ses>_eeg-epo.fif
      200 epochs, 256 Hz, tmin=-0.5, tmax=4.0, 128 channels

    derivatives/<sub>/<ses>/<sub>_<ses>_events.dat   (pickle, Nx4)
      col0 = onset sample      (unused here — epochs are already cut)
      col1 = class   1=Up 2=Down 3=Right 4=Left
      col2 = condition  0=PRONOUNCED  1=INNER  2=visualized
      col3 = session

Row i of events.dat corresponds to epoch i, so labels need no onset
alignment at all.

CONDITION CODES — CORRECTED 2026-07-30 (S0-PRE-A)
-------------------------------------------------
This loader previously had 0 and 1 transposed, i.e. it called condition 0
"inner" and condition 1 "pronounced". That was WRONG for the entire project.
The correct mapping is 0=pronounced, 1=inner, 2=visualized, established seven
independent ways in docs/S0_PRE_A_VERDICT.md — most directly by the acquisition
protocol's own MATLAB source (`Paradigms_order=[1,2,2,3,3]`: one pronounced run,
two inner, two visualized) and by EXG 20–45 Hz power, which is elevated ~9x in
condition 0 in 10 of 10 subjects and flat in conditions 1 and 2.

The cached ARRAYS were always correct — caches select by condition CODE, so only
the names were wrong. No cache rebuild is needed for this reason.

Trial budget (all 10 subjects, 30 sessions) — note this is the protocol's
1 : 2 : 2 ratio for pronounced : inner : visualized:
    pronounced 1128 | inner 2236 | visualized 2276

Time windows
------------
Nieto's trial structure within the -0.5..4.0 s epoch:
    cue     0.0 – 0.5 s   visual arrow shown
    action  1.0 – 3.5 s   participant performs inner/pronounced speech

`window="action"` (default) is the scientifically correct window.
`window="cue"` exists for the CONTROL EXPERIMENT: the Inner Speech classes are
up/down/right/left cued by arrows, so a classifier given the cue window can
decode arrow orientation via the visual evoked potential without decoding
speech at all. A genuine speech result must show action >> cue. Always run
both.

Note on preprocessing
---------------------
The derivatives are already filtered and ICA-cleaned by the dataset authors.
This loader therefore does NOT re-apply notch/ICA by default. A light band-pass
is optional (`l_freq`/`h_freq`) for harmonisation with KaraOne; pass None to
skip.

Usage
-----
    from src.dataio.inner_speech_derivatives_loader import load_inner_speech

    # INNER speech, action interval, all subjects  (condition 1, not 0)
    epochs_by_sub = load_inner_speech(conditions=[1], window="action")

    # PRONOUNCED speech — the positive control
    overt = load_inner_speech(conditions=[0], window="action")

    # cue-window control (arrow VEP; a genuine speech result needs action >> cue)
    ctrl = load_inner_speech(conditions=[1], window="cue")

    # cross-paradigm: pronounced + inner, condition kept in metadata
    both = load_inner_speech(conditions=[0, 1], window="action")
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import mne

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DERIV = PROJECT_ROOT / "data" / "raw" / "inner_speech" / "derivatives"

# class code (events.dat col1) → name
CLASS_NAMES = {1: "up", 2: "down", 3: "right", 4: "left"}
# CORRECTED 2026-07-30 (S0-PRE-A): 0 and 1 were transposed. See module docstring
# and docs/S0_PRE_A_VERDICT.md. Do not "fix" this back to 0=inner.
CONDITION_NAMES = {0: "pronounced", 1: "inner", 2: "visualized"}

# Named analysis windows, seconds relative to cue onset.
WINDOWS: Dict[str, Tuple[float, float]] = {
    "action": (1.0, 3.5),   # speech production/imagery — the real signal
    "cue":    (0.0, 0.5),   # visual arrow — CONTROL, expect high but meaningless
    "full":   (-0.5, 4.0),  # whole epoch as stored
    "early":  (0.0, 1.0),   # cue + onset of action
}


def _events_dat(deriv_root: Path, sub: str, ses: str) -> Optional[np.ndarray]:
    p = deriv_root / sub / ses / f"{sub}_{ses}_events.dat"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return np.asarray(pickle.load(fh))


def normalize_class_codes(cls: np.ndarray) -> np.ndarray:
    """
    Map a session's events.dat class column onto the 1–4 convention.

    ds003626 has shipped two encodings. The v1.0.0 derivatives — the ones every
    run in result_logs/ was built from, and the ones docs/DATASETS.md §1.2
    documents — code the four direction words 1,2,3,4. A later OpenNeuro
    release codes them 0,1,2,3. Filtering the newer release on (1,2,3,4)
    silently drops class 0 and keeps exactly 75% of every condition, turning
    the 4-class task into a 3-class one with nothing raised.

    We normalise rather than change the convention because the 1-based codes
    are load-bearing downstream: the `cond*10 + class` label encoding,
    CLASS_NAMES, prompt derivation, `y-1`/`y-11` direction recovery, and the
    frozen split hashes in result_logs/s0_legacy_splits.json all assume them.

    Disambiguation is exact, not heuristic: every one of the 30 sessions
    contains all four classes in every condition (verified 2026-08-18), so a
    0-based column always contains 0 and a 1-based one always contains 4.
    Anything else raises rather than being coerced.

    CLASS IDENTITY IS PRESERVED, not merely the count. The authors'
    `standardize_labels` (N-Nieto/Inner_Speech_Dataset,
    Python_Processing/lib/events_analysis.py) maps the trial markers in the
    same order under both encodings:

        31 "Arriba"/up -> 0    32 "Abajo"/down  -> 1
        33 "Derecha"/right -> 2  34 "Izquierda"/left -> 3

    against the older 31..34 -> 1..4. So +1 sends up/down/right/left to
    1/2/3/4, matching CLASS_NAMES and docs/DATASETS.md §1.5. A permutation
    would have preserved every accuracy metric while destroying the axis
    contrast in S6, so this was checked rather than assumed.
    """
    cls = np.asarray(cls).astype(int)
    if cls.size == 0:
        raise ValueError("events.dat class column is empty; refusing to guess "
                         "an encoding")
    observed = set(np.unique(cls).tolist())
    if observed == {1, 2, 3, 4}:
        return cls
    if observed == {0, 1, 2, 3}:
        return cls + 1
    raise ValueError(
        f"unrecognised ds003626 class encoding {sorted(observed)}; expected "
        f"either {{1,2,3,4}} (v1.0.0 derivatives) or {{0,1,2,3}} (later "
        f"release). Refusing to guess — see docs/DATASETS.md §1.2.")


def load_inner_speech_session(
    deriv_root: Path,
    sub: str,
    ses: str,
    conditions: Sequence[int] = (0,),
    classes: Sequence[int] = (1, 2, 3, 4),
    window: str | Tuple[float, float] = "action",
    sfreq_target: Optional[float] = 128.0,
    l_freq: Optional[float] = 1.0,
    h_freq: Optional[float] = 45.0,
    verbose: bool = False,
) -> Optional[mne.Epochs]:
    """
    Load one session's epochs, filtered to the requested conditions/classes
    and cropped to the requested window. Returns None if unusable.
    """
    fif = deriv_root / sub / ses / f"{sub}_{ses}_eeg-epo.fif"
    evdat = _events_dat(deriv_root, sub, ses)
    if not fif.exists() or evdat is None:
        if verbose:
            print(f"  [{sub} {ses}] missing epo.fif or events.dat — skipping")
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ep = mne.read_epochs(fif, preload=True, verbose=False)
        except Exception as exc:
            if verbose:
                print(f"  [{sub} {ses}] read_epochs failed: {str(exc)[:70]}")
            return None

    # Row i of events.dat ↔ epoch i. If they disagree the file pair is
    # inconsistent and we must not guess an alignment.
    if len(ep) != evdat.shape[0]:
        if verbose:
            print(f"  [{sub} {ses}] MISMATCH {len(ep)} epochs vs "
                  f"{evdat.shape[0]} event rows — skipping")
        return None

    cls  = normalize_class_codes(evdat[:, 1])
    cond = evdat[:, 2].astype(int)
    keep = np.isin(cond, list(conditions)) & np.isin(cls, list(classes))
    if keep.sum() == 0:
        if verbose:
            print(f"  [{sub} {ses}] no trials for conditions={list(conditions)}")
        return None

    ep = ep[np.flatnonzero(keep)]
    cls_kept, cond_kept = cls[keep], cond[keep]

    # Attach labels as real MNE events so downstream code can use event_id.
    # Encode as  cond*10 + class  so inner/pronounced stay distinguishable
    # when both are loaded together for cross-paradigm work.
    codes = cond_kept * 10 + cls_kept
    ep.events[:, 2] = codes
    ep.event_id = {
        f"{CONDITION_NAMES[c]}/{CLASS_NAMES[k]}": int(c * 10 + k)
        for c in sorted(set(cond_kept.tolist()))
        for k in sorted(set(cls_kept.tolist()))
        if ((cond_kept == c) & (cls_kept == k)).any()
    }
    ep.metadata = None  # avoid stale metadata from the source file

    # ── filter and resample on the FULL epoch, then crop ─────────────────────
    # Order matters. A 1 Hz high-pass needs ~3 s of signal to be realizable;
    # the cue window is only 0.5 s. Cropping first and filtering after made
    # filter_length (845) exceed the segment (129 samples) and produced
    # distorted output — which would silently corrupt the cue-vs-action
    # control. Filtering the full 4.5 s epoch first avoids this entirely.
    if l_freq is not None or h_freq is not None:
        ep.filter(l_freq, h_freq, verbose=False)

    if sfreq_target and abs(ep.info["sfreq"] - sfreq_target) > 1e-6:
        ep.resample(sfreq_target, npad="auto", verbose=False)

    tmin, tmax = WINDOWS[window] if isinstance(window, str) else window
    ep.crop(tmin=tmin, tmax=tmax, verbose=False)

    if verbose:
        print(f"  [{sub} {ses}] {len(ep)} trials, "
              f"{ep.get_data().shape[1]}ch × {len(ep.times)}t, "
              f"win={tmin}–{tmax}s")
    return ep


def load_inner_speech(
    deriv_root: str | Path = DEFAULT_DERIV,
    subjects: Optional[List[str]] = None,
    conditions: Sequence[int] = (0,),
    classes: Sequence[int] = (1, 2, 3, 4),
    window: str | Tuple[float, float] = "action",
    sfreq_target: Optional[float] = 128.0,
    l_freq: Optional[float] = 1.0,
    h_freq: Optional[float] = 45.0,
    min_trials: int = 10,
    verbose: bool = True,
) -> Dict[str, mne.Epochs]:
    """
    Load all subjects, concatenating their sessions.

    NOTE the default `conditions=(0,)` selects PRONOUNCED speech, not inner.
    The default is left at 0 deliberately so this call behaves exactly as it
    always has — the S0-PRE-A correction renamed the conditions, it did not
    change which trials any existing caller loads. Pass conditions=(1,) for
    inner speech.

    Returns
    -------
    dict : subject id (e.g. "sub-01") → Epochs
    """
    deriv_root = Path(deriv_root)
    if subjects is None:
        subjects = sorted(p.name for p in deriv_root.glob("sub-*") if p.is_dir())

    win_str = window if isinstance(window, str) else f"{window[0]}–{window[1]}s"
    if verbose:
        conds = "+".join(CONDITION_NAMES[c] for c in conditions)
        print(f"Inner Speech (derivatives) | conditions={conds} | window={win_str}")

    out: Dict[str, mne.Epochs] = {}
    for sub in subjects:
        sessions = sorted(p.name for p in (deriv_root / sub).glob("ses-*") if p.is_dir())
        per_ses = []
        for ses in sessions:
            ep = load_inner_speech_session(
                deriv_root, sub, ses, conditions=conditions, classes=classes,
                window=window, sfreq_target=sfreq_target,
                l_freq=l_freq, h_freq=h_freq, verbose=verbose,
            )
            if ep is not None:
                per_ses.append(ep)

        if not per_ses:
            if verbose:
                print(f"  → {sub}: no usable sessions")
            continue

        if len(per_ses) == 1:
            merged = per_ses[0]
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    merged = mne.concatenate_epochs(per_ses, verbose=False)
                except Exception as exc:
                    if verbose:
                        print(f"  → {sub}: concat failed ({str(exc)[:50]}), "
                              f"using {len(per_ses)} sessions separately is not "
                              f"supported — taking largest")
                    merged = max(per_ses, key=len)

        if len(merged) < min_trials:
            if verbose:
                print(f"  → {sub}: only {len(merged)} trials — skipping")
            continue

        out[sub] = merged
        if verbose:
            counts = {name: int((merged.events[:, 2] == code).sum())
                      for name, code in merged.event_id.items()}
            print(f"  → {sub}: {len(merged)} trials {counts}")

    if verbose:
        total = sum(len(e) for e in out.values())
        print(f"\nLoaded {len(out)} subjects, {total} trials total")
    return out

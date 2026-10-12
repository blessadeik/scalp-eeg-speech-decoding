"""
Loader for KaraOne BIDS dataset.

Event coding (set by karaone_to_bids.py):
  imagined/<label> : codes  1–11   (imagined/inner speech)
  spoken/<label>   : codes 101–111 (pre-thinking overt speech)

Classes (11 total):
  Words   : gnaw, knew, pat, pot
  Phonemes: /diy/, /iy/, /m/, /n/, /piy/, /tiy/, /uw/

Usage
-----
    from src.dataio.karaone_loader import load_karaone_all_subjects
    epochs_by_sub = load_karaone_all_subjects(
        bids_root="data/bids/karaone",
        conditions=["imagined"],        # "imagined", "spoken", or both
        label_set="words",              # "words", "phonemes", or "all"
        sfreq_target=256,
    )
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import mne
from mne_bids import BIDSPath, read_raw_bids

# ── label / event-code registry (must match karaone_to_bids.py) ─────────────
WORDS    = ["gnaw", "knew", "pat", "pot"]
PHONEMES = ["/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/"]
ALL_CLASSES = sorted(WORDS + PHONEMES)

IMAGINED_OFFSET = 1
SPOKEN_OFFSET   = 101

# Map: label → {imagined_code, spoken_code}
_LABEL_CODES: Dict[str, Dict[str, int]] = {
    lab: {
        "imagined": i + IMAGINED_OFFSET,
        "spoken":   i + SPOKEN_OFFSET,
    }
    for i, lab in enumerate(ALL_CLASSES)
}

# Reverse: code → (condition, label)
_CODE_TO_META: Dict[int, tuple] = {}
for lab, d in _LABEL_CODES.items():
    _CODE_TO_META[d["imagined"]] = ("imagined", lab)
    _CODE_TO_META[d["spoken"]]   = ("spoken",   lab)


def _build_event_id(conditions: List[str], label_set: str) -> Dict[str, int]:
    """
    Build the event_id dict for the requested conditions and label subset.

    Parameters
    ----------
    conditions : list of str
        Subset of ["imagined", "spoken"].
    label_set : str
        "words"    → gnaw, knew, pat, pot  (4 classes)
        "phonemes" → /diy/, /iy/, ...      (7 classes)
        "all"      → all 11 classes
    """
    if label_set == "words":
        labels = WORDS
    elif label_set == "phonemes":
        labels = PHONEMES
    else:
        labels = ALL_CLASSES

    event_id: Dict[str, int] = {}
    for lab in labels:
        for cond in conditions:
            key = f"{cond}/{lab}"
            event_id[key] = _LABEL_CODES[lab][cond]
    return event_id


def load_karaone_subject(
    bids_root: str | Path,
    subject: str,
    conditions: List[str] = ("imagined",),
    label_set: str = "words",
    sfreq_target: float = 256,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    notch: float = 60.0,
    reref: str = "CAR",
    tmin: float = -0.2,
    tmax: float = 0.8,
    min_trials: int = 5,
    verbose: bool = False,
) -> Optional[mne.Epochs]:
    """
    Load and return epochs for one KaraOne subject.

    Parameters
    ----------
    bids_root : path to `data/bids/karaone/`
    subject   : e.g. "MM05"
    conditions: ["imagined"], ["spoken"], or ["imagined","spoken"]
    label_set : "words", "phonemes", or "all"
    Returns None if the subject has no usable data.
    """
    bids_root = Path(bids_root)
    conditions = list(conditions)

    event_id = _build_event_id(conditions, label_set)
    if not event_id:
        raise ValueError(f"Empty event_id for conditions={conditions}, label_set={label_set}")

    bp = BIDSPath(
        subject=subject, task="speech", run="01",
        datatype="eeg", suffix="eeg", root=bids_root,
    )
    try:
        raw = read_raw_bids(bp, verbose=False)
    except Exception as exc:
        if verbose:
            print(f"  [sub-{subject}] read_raw_bids failed: {exc}")
        return None

    orig_sfreq = raw.info["sfreq"]

    # ── preprocess ────────────────────────────────────────────────────────────
    raw.load_data()
    if notch:
        raw.notch_filter(notch, verbose=False)
    raw.filter(l_freq, h_freq, verbose=False)
    if reref and reref.upper() == "CAR":
        raw.set_eeg_reference("average", projection=False, verbose=False)
    if sfreq_target and sfreq_target != orig_sfreq:
        picks_eeg = mne.pick_types(raw.info, eeg=True, eog=True, stim=False, misc=False)
        raw = raw.pick(picks_eeg)
        raw.resample(sfreq_target, npad="auto")

    # ── build events from annotations (written by write_raw_bids) ─────────────
    # mne_bids stores events as annotations; convert back to MNE events array.
    try:
        events, ev_from_annot = mne.events_from_annotations(raw, verbose=False)
    except Exception as exc:
        if verbose:
            print(f"  [sub-{subject}] events_from_annotations failed: {exc}")
        return None

    # Keep only the codes in our target event_id
    target_codes = set(event_id.values())
    # ev_from_annot maps annotation description → integer; we need the inverse
    # of _CODE_TO_META to re-map annotation strings like "imagined//uw/" → code
    annot_to_code: Dict[str, int] = {}
    for desc, mne_code in ev_from_annot.items():
        # desc is the annotation string e.g. "imagined//uw/"
        # find the original event code from our registry
        for lab, d in _LABEL_CODES.items():
            for cond, orig_code in d.items():
                if desc == f"{cond}/{lab}" and orig_code in target_codes:
                    annot_to_code[desc] = orig_code

    if not annot_to_code:
        if verbose:
            print(f"  [sub-{subject}] no matching annotations for event_id={list(event_id.keys())[:4]}...")
        return None

    # Remap MNE-assigned codes → our original codes
    mne_to_orig = {mne_code: annot_to_code[desc]
                   for desc, mne_code in ev_from_annot.items()
                   if desc in annot_to_code}
    mask = np.isin(events[:, 2], list(mne_to_orig.keys()))
    events_filtered = events[mask].copy()
    for mne_code, orig_code in mne_to_orig.items():
        events_filtered[events_filtered[:, 2] == mne_code, 2] = orig_code

    if len(events_filtered) < min_trials:
        if verbose:
            print(f"  [sub-{subject}] only {len(events_filtered)} matching trials — skipping")
        return None

    # ── epoch ─────────────────────────────────────────────────────────────────
    picks = mne.pick_types(raw.info, eeg=True, stim=False, eog=False)
    try:
        ep = mne.Epochs(
            raw, events_filtered, event_id=event_id,
            tmin=tmin, tmax=tmax,
            baseline=None, picks=picks,
            preload=True, verbose=False,
        )
    except Exception as exc:
        if verbose:
            print(f"  [sub-{subject}] epoching failed: {exc}")
        return None

    if len(ep) == 0:
        if verbose:
            print(f"  [sub-{subject}] 0 epochs after epoching")
        return None

    if verbose:
        cond_str = "+".join(conditions)
        print(f"  [sub-{subject}] {len(ep)} epochs ({cond_str}/{label_set}) "
              f"— classes: {list(ep.event_id.keys())}", flush=True)
    return ep


def load_karaone_all_subjects(
    bids_root: str | Path,
    conditions: List[str] = ("imagined",),
    label_set: str = "words",
    subjects: Optional[List[str]] = None,
    sfreq_target: float = 256,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    notch: float = 60.0,
    reref: str = "CAR",
    tmin: float = -0.2,
    tmax: float = 0.8,
    min_trials: int = 5,
    verbose: bool = True,
) -> Dict[str, mne.Epochs]:
    """
    Load all (or selected) KaraOne subjects.

    Returns
    -------
    dict : subject_id → Epochs
    """
    bids_root = Path(bids_root)
    if subjects is None:
        subjects = sorted(
            p.name.replace("sub-", "") for p in bids_root.iterdir()
            if p.is_dir() and p.name.startswith("sub-")
        )

    result: Dict[str, mne.Epochs] = {}
    for sub in subjects:
        if verbose:
            cond_str = "+".join(conditions)
            print(f"Loading sub-{sub} (conditions: {cond_str}, labels: {label_set}) …", flush=True)
        ep = load_karaone_subject(
            bids_root=bids_root,
            subject=sub,
            conditions=conditions,
            label_set=label_set,
            sfreq_target=sfreq_target,
            l_freq=l_freq,
            h_freq=h_freq,
            notch=notch,
            reref=reref,
            tmin=tmin,
            tmax=tmax,
            min_trials=min_trials,
            verbose=verbose,
        )
        if ep is not None:
            result[sub] = ep
            if verbose:
                print(f"  → sub-{sub}: {len(ep)} epochs, "
                      f"classes={list(ep.event_id.keys())}", flush=True)
        else:
            if verbose:
                print(f"  → sub-{sub}: no usable data — skipped")
    return result

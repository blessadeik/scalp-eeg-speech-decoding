"""
Loader for OpenNeuro ds003626 – Inner Speech dataset (Nieto et al. 2022).

Event code scheme (from BDF Status channel):
  31 = stimulus onset, class 1 (Up / Arriba)
  32 = stimulus onset, class 2 (Down / Abajo)
  33 = stimulus onset, class 3 (Right / Derecha)
  34 = stimulus onset, class 4 (Left / Izquierda)
  42,44,45,46 = response / feedback windows  → IGNORED
  11-17, 21-23, 51, 6x, 65536 = housekeeping  → IGNORED

The derivatives/<sub>/<ses>/<sub>_<ses>_events.dat file (pickle, ndarray Nx4):
  col 0: onset sample (at original sfreq)
  col 1: class label  (1=Up, 2=Down, 3=Right, 4=Left)
  col 2: condition    (0=inner speech, 1=pronounced, 2=visualized)
  col 3: session index

We use events.dat as the authoritative source of trial boundaries and labels,
then build an MNE events array and epoch the (preprocessed) BDF accordingly.

Conditions
----------
INNER      = 0   (imagined / inner speech)
PRONOUNCED = 1   (overt / spoken speech)
VISUALIZED = 2   (visual imagery)

Usage
-----
    from src.dataio.inner_speech_loader import load_inner_speech_subject
    epochs = load_inner_speech_subject(
        bids_root="data/raw/inner_speech",
        subject="01",
        conditions=[0],          # inner speech only
        sfreq_target=256,
        l_freq=1.0, h_freq=45.0, notch=60.0,
        reref="CAR", tmin=-0.2, tmax=0.8,
    )
"""

from __future__ import annotations
import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import mne
from mne_bids import BIDSPath, read_raw_bids

# ── class metadata ──────────────────────────────────────────────────────────
STIMULUS_CODES = {31: "up", 32: "down", 33: "right", 34: "left"}

CONDITION_NAMES = {0: "inner", 1: "pronounced", 2: "visualized"}

# Housekeeping codes to strip (anything not in STIMULUS_CODES or a response)
_HOUSEKEEPING = {11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 51,
                 61, 62, 63, 64, 65536}
_RESPONSE_CODES = {42, 44, 45, 46}


# ── helpers ──────────────────────────────────────────────────────────────────

def _load_events_dat(deriv_root: Path, subject: str, session: str) -> Optional[np.ndarray]:
    """
    Return Nx4 array from derivatives events.dat, or None if missing.
    Columns: [onset_sample, class(1-4), condition(0-2), session].
    """
    path = deriv_root / f"sub-{subject}" / f"ses-{session}" / \
           f"sub-{subject}_ses-{session}_events.dat"
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        arr = pickle.load(fh)
    return np.array(arr)


def _preprocess_raw(raw: mne.io.BaseRaw, sfreq_target: Optional[float],
                    l_freq: float, h_freq: float, notch: float,
                    reref: str) -> mne.io.BaseRaw:
    raw.load_data()
    if notch:
        raw.notch_filter(notch, verbose=False)
    raw.filter(l_freq, h_freq, verbose=False)
    if reref and reref.upper() == "CAR":
        raw.set_eeg_reference("average", projection=False, verbose=False)
    if sfreq_target:
        # Drop stim/misc channels before resampling to avoid MNE warning
        # about stim-channel event information becoming unreliable.
        # We use events.dat (not the stim channel) for trial onsets, so
        # discarding the stim channel is safe.
        picks_eeg = mne.pick_types(raw.info, eeg=True, eog=True,
                                   stim=False, misc=False)
        raw = raw.pick(picks_eeg)
        raw.resample(sfreq_target, npad="auto")
    return raw


def _evdat_to_mne_events(evdat: np.ndarray,
                          conditions: List[int],
                          raw_sfreq_orig: float,
                          raw_sfreq_new: float) -> tuple[np.ndarray, dict]:
    """
    Build MNE events array from events.dat, filtered to requested conditions.

    Because BDF and events.dat share the same sample clock (original sfreq),
    after resampling we must scale onsets by sfreq_new / sfreq_orig.

    Returns
    -------
    events : (N, 3) int array   – [onset_resampled, 0, class_code]
    event_id : dict             – e.g. {"up": 31, "down": 32, ...}
    """
    mask = np.isin(evdat[:, 2], conditions)
    ev = evdat[mask]
    if ev.size == 0:
        return np.empty((0, 3), dtype=int), {}

    scale = raw_sfreq_new / raw_sfreq_orig
    onsets_resampled = np.round(ev[:, 0] * scale).astype(int)

    # class col (1-4) → BDF stimulus code (31-34)
    stim_codes = (ev[:, 1] + 30).astype(int)   # 1→31, 2→32, 3→33, 4→34

    events = np.column_stack([
        onsets_resampled,
        np.zeros(len(ev), dtype=int),
        stim_codes,
    ])

    event_id = {name: code for code, name in STIMULUS_CODES.items()
                if code in stim_codes}
    return events, event_id


# ── public API ───────────────────────────────────────────────────────────────

def load_inner_speech_subject(
    bids_root: str | Path,
    subject: str,
    conditions: List[int] = (0,),        # 0=inner, 1=pronounced, 2=visualized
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
    Load and return all sessions for one subject, filtered to the requested
    condition(s), as a single concatenated Epochs object.

    Returns None if the subject has no usable data.
    """
    bids_root = Path(bids_root)
    deriv_root = bids_root / "derivatives"

    sessions = sorted(
        p.name for p in (bids_root / f"sub-{subject}").iterdir()
        if p.is_dir() and p.name.startswith("ses-")
    )

    all_epochs: List[mne.Epochs] = []
    orig_sfreq_cache: Optional[float] = None

    for ses in sessions:
        ses_id = ses.replace("ses-", "")

        # ── load events.dat ────────────────────────────────────────────────
        evdat = _load_events_dat(deriv_root, subject, ses_id)
        if evdat is None:
            if verbose:
                print(f"  [sub-{subject} {ses}] no events.dat — skipping")
            continue

        # count trials for requested conditions before loading BDF
        cond_mask = np.isin(evdat[:, 2], list(conditions))
        n_trials = int(cond_mask.sum())
        if n_trials < min_trials:
            if verbose:
                print(f"  [sub-{subject} {ses}] only {n_trials} trials "
                      f"for conditions {conditions} — skipping", flush=True)
            continue


        # ── load raw BDF ───────────────────────────────────────────────────
        bp = BIDSPath(
            subject=subject, session=ses_id, task="innerspeech",
            datatype="eeg", suffix="eeg", root=bids_root,
        )
        try:
            raw = read_raw_bids(bp, verbose=False)
        except Exception as exc:
            if verbose:
                print(f"  [sub-{subject} {ses}] read_raw_bids failed: {exc}")
            continue

        raw.set_montage("standard_1020", on_missing="ignore")
        orig_sfreq = raw.info["sfreq"]
        if orig_sfreq_cache is None:
            orig_sfreq_cache = orig_sfreq

        # ── guard: skip sessions where onsets exceed the recording length ──
        # events.dat onsets are in samples at orig_sfreq; raw.n_times is the
        # recording length at that same sfreq (before any resampling).
        max_onset = int(evdat[cond_mask, 0].max())
        if max_onset >= raw.n_times:
            if verbose:
                print(f"  [sub-{subject} {ses}] max onset ({max_onset}) ≥ "
                      f"n_times ({raw.n_times}) — short/incomplete recording, skipping",
                      flush=True)
            continue

        # ── preprocess ────────────────────────────────────────────────────
        raw = _preprocess_raw(raw, sfreq_target, l_freq, h_freq, notch, reref)
        new_sfreq = raw.info["sfreq"]

        # ── build events from events.dat ──────────────────────────────────
        events, event_id = _evdat_to_mne_events(
            evdat, list(conditions), orig_sfreq, new_sfreq
        )
        if events.shape[0] < min_trials:
            if verbose:
                print(f"  [sub-{subject} {ses}] {events.shape[0]} events after "
                      f"condition filter — skipping")
            continue

        # ── epoch ─────────────────────────────────────────────────────────
        picks = mne.pick_types(raw.info, eeg=True, stim=False, eog=False)
        try:
            ep = mne.Epochs(
                raw, events, event_id=event_id,
                tmin=tmin, tmax=tmax,
                baseline=None, picks=picks,
                preload=True, verbose=False,
            )
        except Exception as exc:
            if verbose:
                print(f"  [sub-{subject} {ses}] epoching failed: {exc}")
            continue

        if len(ep) == 0:
            if verbose:
                print(f"  [sub-{subject} {ses}] 0 epochs after epoching")
            continue

        all_epochs.append(ep)
        if verbose:
            cond_str = "+".join(CONDITION_NAMES[c] for c in conditions
                                if c in CONDITION_NAMES)
            print(f"  [sub-{subject} {ses}] {len(ep)} epochs "
                  f"({cond_str}) — classes: {list(ep.event_id.keys())}",
                  flush=True)

    if not all_epochs:
        return None
    if len(all_epochs) == 1:
        return all_epochs[0]
    try:
        return mne.concatenate_epochs(all_epochs)
    except Exception:
        return all_epochs[0]   # fallback: return largest session


def load_inner_speech_all_subjects(
    bids_root: str | Path,
    conditions: List[int] = (0,),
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
) -> dict[str, mne.Epochs]:
    """
    Load subjects and return a dict: subject_id → Epochs.

    Parameters
    ----------
    conditions : list of int
        0 = inner speech, 1 = pronounced speech, 2 = visualized.
        Pass [0] for inner-only; [0,1] for spoken+inner cross-paradigm.
    subjects : list of str, optional
        Subject IDs to load (e.g. ["03", "05"]). None = all subjects.
    """
    bids_root = Path(bids_root)
    if subjects is None:
        subjects = sorted(
            p.name.replace("sub-", "") for p in bids_root.iterdir()
            if p.is_dir() and p.name.startswith("sub-")
        )

    result: dict[str, mne.Epochs] = {}
    for sub in subjects:
        if verbose:
            cond_str = "+".join(CONDITION_NAMES.get(c, str(c)) for c in conditions)
            print(f"Loading sub-{sub} (conditions: {cond_str}) …", flush=True)
        ep = load_inner_speech_subject(
            bids_root=bids_root,
            subject=sub,
            conditions=conditions,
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
                print(f"  → sub-{sub}: {len(ep)} total epochs, "
                      f"classes={list(ep.event_id.keys())}", flush=True)
        else:
            if verbose:
                print(f"  → sub-{sub}: no usable data — skipped")

    return result

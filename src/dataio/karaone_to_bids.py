#!/usr/bin/env python
"""
KaraOne CNT → BIDS converter.

Data structure (per subject, e.g. MM05):
  <raw_root>/MM05/p/spoclab/users/szhao/EEG/data/MM05/
    Acquisition 232 Data.cnt   -- raw EEG
    epoch_inds.mat             -- thinking_inds (N,), speaking_inds (2N,)
    all_features_ICA.mat       -- prompts: N-length cell array of label strings

Labels (11 classes):
  Words   : gnaw, knew, pat, pot
  Phonemes: /diy/, /iy/, /m/, /n/, /piy/, /tiy/, /uw/

Event coding:
  imagined (thinking)  : code = class_idx + 1   (codes  1–11)
  spoken   (pre-think) : code = class_idx + 101  (codes 101–111)

epoch_inds.mat keys:
  thinking_inds  (1, N) object — each cell is [[start, end]] at raw sfreq
  speaking_inds  (1, 2N) object — alternates [pre-thinking, post-thinking] pairs
  clearing_inds  (1, N) object — rest periods (not used)
"""
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import mne
from mne_bids import BIDSPath, write_raw_bids
from scipy.io import loadmat

# ── global label registry ────────────────────────────────────────────────────
WORDS    = ["gnaw", "knew", "pat", "pot"]
PHONEMES = ["/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/"]
ALL_CLASSES = sorted(WORDS + PHONEMES)          # 11 classes, alphabetical
PROMPT_TO_IDX = {p: i for i, p in enumerate(ALL_CLASSES)}   # 0-indexed

IMAGINED_OFFSET = 1    # imagined event codes:  1–11
SPOKEN_OFFSET   = 101  # spoken   event codes: 101–111

EVENT_ID: Dict[str, int] = {}
for p, i in PROMPT_TO_IDX.items():
    EVENT_ID[f"imagined/{p}"] = i + IMAGINED_OFFSET
    EVENT_ID[f"spoken/{p}"]   = i + SPOKEN_OFFSET


# ── helpers ──────────────────────────────────────────────────────────────────

def _find_data_dir(subject_dir: Path) -> Path:
    """
    Locate the nested directory that contains the .cnt and .mat files.
    KaraOne archives unpack to a deep path like:
      <subject_dir>/p/spoclab/users/szhao/EEG/data/<SUBID>/
    We find it by looking for the directory that contains epoch_inds.mat.
    """
    hits = list(subject_dir.rglob("epoch_inds.mat"))
    if not hits:
        raise FileNotFoundError(f"epoch_inds.mat not found under {subject_dir}")
    return hits[0].parent


def _find_cnt(data_dir: Path) -> Path:
    cands = list(data_dir.glob("*.cnt"))
    if not cands:
        raise FileNotFoundError(f"No .cnt file in {data_dir}")
    cands.sort(key=lambda p: p.stat().st_size, reverse=True)
    return cands[0]


def _read_prompts(data_dir: Path) -> List[str]:
    """
    Read per-trial prompt labels from all_features_ICA.mat (or _noICA fallback).
    Returns a list of N label strings.
    """
    for fname in ("all_features_ICA.mat", "all_features_noICA.mat"):
        p = data_dir / fname
        if not p.exists():
            continue
        mat = loadmat(str(p))
        af = mat["all_features"][0, 0]
        prompts_cell = af["prompts"]   # shape (1, N), each cell is a string array
        return [prompts_cell[0, i].flat[0] for i in range(prompts_cell.shape[1])]
    raise FileNotFoundError(f"No all_features_*.mat found in {data_dir}")


def _cell_onset(cell) -> int:
    """Extract start sample from a [[start, end]] cell entry."""
    return int(np.array(cell).flat[0])


def _read_epoch_inds(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (thinking_onsets, spoken_onsets) as 1-D int arrays of sample indices.

    speaking_inds has 2×N entries alternating [pre-thinking, post-thinking].
    We use the pre-thinking (even-indexed) entries as spoken onsets.
    """
    mat = loadmat(str(data_dir / "epoch_inds.mat"))
    ti = mat["thinking_inds"]   # (1, N) object
    si = mat["speaking_inds"]   # (1, 2N) object
    N = ti.shape[1]

    thinking_onsets = np.array([_cell_onset(ti[0, i]) for i in range(N)], dtype=int)
    # Pre-thinking spoken: indices 0, 2, 4, ... (every other, starting at 0)
    spoken_onsets = np.array([_cell_onset(si[0, 2 * i]) for i in range(N)], dtype=int)
    return thinking_onsets, spoken_onsets


def _make_events(thinking_onsets: np.ndarray,
                 spoken_onsets: np.ndarray,
                 prompts: List[str]) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Build MNE events array (M, 3) combining imagined + spoken trials.
    Trials with unknown labels are skipped with a warning.
    """
    rows = []
    for onset, label in zip(thinking_onsets, prompts):
        idx = PROMPT_TO_IDX.get(label)
        if idx is None:
            print(f"[WARN] Unknown imagined label '{label}' — skipping")
            continue
        rows.append([onset, 0, idx + IMAGINED_OFFSET])

    for onset, label in zip(spoken_onsets, prompts):
        idx = PROMPT_TO_IDX.get(label)
        if idx is None:
            print(f"[WARN] Unknown spoken label '{label}' — skipping")
            continue
        rows.append([onset, 0, idx + SPOKEN_OFFSET])

    events = np.array(rows, dtype=int)
    # Sort by onset
    events = events[events[:, 0].argsort()]

    # Only keep event_id entries that appear in this subject's events
    codes_present = set(events[:, 2].tolist())
    event_id = {k: v for k, v in EVENT_ID.items() if v in codes_present}
    return events, event_id


# ── public API ───────────────────────────────────────────────────────────────

def convert_subject(subject_dir: Path, bids_root: Path, task: str = "speech",
                    line_freq: Optional[int] = 60):
    sub_name = subject_dir.name   # e.g. "MM05"
    data_dir = _find_data_dir(subject_dir)
    cnt_path = _find_cnt(data_dir)
    print(f"==> Subject {sub_name}: reading {cnt_path.name}")

    raw = mne.io.read_raw_cnt(str(cnt_path), preload=False, verbose=False)
    raw.set_montage("standard_1020", on_missing="ignore")
    if line_freq is not None:
        raw.info["line_freq"] = float(line_freq)
    # Clear any existing annotations (stim-channel events like code 255) so that
    # only our custom events are written to the BIDS events.tsv.
    raw.set_annotations(mne.Annotations([], [], []))

    prompts = _read_prompts(data_dir)
    thinking_onsets, spoken_onsets = _read_epoch_inds(data_dir)

    if len(prompts) != len(thinking_onsets):
        m = min(len(prompts), len(thinking_onsets))
        print(f"[WARN] {sub_name}: prompts ({len(prompts)}) != thinking_inds ({len(thinking_onsets)}); trimming to {m}")
        prompts = prompts[:m]
        thinking_onsets = thinking_onsets[:m]
        spoken_onsets = spoken_onsets[:m]

    events, event_id = _make_events(thinking_onsets, spoken_onsets, prompts)
    n_imagined = int((events[:, 2] < SPOKEN_OFFSET).sum())
    n_spoken   = int((events[:, 2] >= SPOKEN_OFFSET).sum())
    print(f"   Events: {n_imagined} imagined + {n_spoken} spoken, classes={sorted(set(prompts))}")

    bids_path = BIDSPath(
        subject=sub_name,
        task=task,
        run="01",
        datatype="eeg",
        root=bids_root,
        suffix="eeg",
    )

    write_raw_bids(
        raw=raw,
        bids_path=bids_path,
        events=events,
        event_id=event_id,
        overwrite=True,
        verbose=False,
    )
    print(f"   Wrote BIDS for sub-{sub_name} → {bids_path.directory}")


def convert_karaone_raw_to_bids(raw_root: Path, bids_root: Path, task: str = "speech"):
    subs = [p for p in raw_root.iterdir() if p.is_dir()]
    if not subs:
        raise SystemExit(f"No subject folders under {raw_root}")
    bids_root.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    for sdir in sorted(subs):
        try:
            convert_subject(sdir, bids_root, task=task)
            ok += 1
        except Exception as e:
            print(f"[ERROR] {sdir.name}: {e}")
            failed.append(sdir.name)
    print(f"\nDone: {ok} subjects converted, {len(failed)} failed: {failed}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    raw_root  = project_root / "data" / "raw"  / "karaone"
    bids_root = project_root / "data" / "bids" / "karaone"

    if len(sys.argv) >= 2:
        raw_root = Path(sys.argv[1])
    if len(sys.argv) >= 3:
        bids_root = Path(sys.argv[2])

    print(f"Raw KaraOne root:  {raw_root}")
    print(f"BIDS output root:  {bids_root}")
    convert_karaone_raw_to_bids(raw_root, bids_root, task="speech")
    print("KaraOne → BIDS conversion complete.")

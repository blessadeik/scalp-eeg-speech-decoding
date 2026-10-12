#!/usr/bin/env python3
"""
Route B cache: KaraOne speech-attempt vs rest (binary).

Clean design — no recording-artifact confound:
  For each trial, KaraOne records a REST period (clearing_inds) and an
  IMAGINED-SPEECH period (thinking_inds), interleaved in the SAME continuous
  recording. So rest and speech share drift, impedance, time-of-day — the only
  systematic difference is speech attempt vs rest.

  label 0 = rest   (clearing_inds)
  label 1 = speech (thinking_inds)

Per subject: 132 rest + 132 speech (balanced). Onsets are samples at the .cnt
sampling rate (1000 Hz); scaled after resampling.

Output matches the standard cache layout so scripts/train.py can consume it:
    ~/eeg_cache/<key>/sub-<id>.npz  (X, y, session)
    ~/eeg_cache/<key>/manifest.json

Usage
-----
    python scripts/build_route_b_cache.py
    python scripts/build_route_b_cache.py --win_sec 4.0 --sfreq 128
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CACHE = Path.home() / "eeg_cache"
KARAONE_RAW = PROJECT_ROOT / "data" / "raw" / "karaone"


def _find_data_dir(subject_dir: Path) -> Path:
    hits = list(subject_dir.rglob("epoch_inds.mat"))
    if not hits:
        raise FileNotFoundError(f"epoch_inds.mat not found under {subject_dir}")
    return hits[0].parent


def _seg_bounds(cell) -> tuple[int, int]:
    a = np.array(cell).ravel()
    return int(a[0]), int(a[1])


def build_subject(subject_dir: Path, args) -> tuple[np.ndarray, np.ndarray] | None:
    import mne
    mne.set_log_level("ERROR")

    data_dir = _find_data_dir(subject_dir)
    cnts = sorted(data_dir.glob("*.cnt"), key=lambda p: p.stat().st_size, reverse=True)
    if not cnts:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_cnt(str(cnts[0]), preload=True, verbose=False)

    orig_sf = raw.info["sfreq"]

    # same preprocessing as the other caches
    if args.notch:
        raw.notch_filter(args.notch, verbose=False)
    raw.filter(args.l_freq, args.h_freq, verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, stim=False, misc=False, eog=False)
    raw.pick(picks)
    if args.reref.upper() == "CAR":
        raw.set_eeg_reference("average", projection=False, verbose=False)
    if args.sfreq and abs(orig_sf - args.sfreq) > 1e-6:
        raw.resample(args.sfreq, npad="auto", verbose=False)

    data = raw.get_data()                      # (C, T_total) at args.sfreq
    C, T_total = data.shape
    scale = args.sfreq / orig_sf
    win = int(round(args.win_sec * args.sfreq))  # fixed window length in samples

    mat = loadmat(str(data_dir / "epoch_inds.mat"))
    clearing = mat["clearing_inds"]            # (1, N) rest
    thinking = mat["thinking_inds"]            # (1, N) speech
    N = thinking.shape[1]

    X, y = [], []
    for arr, label in [(clearing, 0), (thinking, 1)]:
        for i in range(arr.shape[1]):
            s0, _ = _seg_bounds(arr[0, i])
            start = int(round(s0 * scale))
            end = start + win
            if start < 0 or end > T_total:
                continue                        # segment too short / out of range
            X.append(data[:, start:end].astype(np.float32))
            y.append(label)

    if not X:
        return None
    return np.stack(X), np.asarray(y, dtype=np.int64)


def main(args):
    key = f"karaone_speech-vs-rest_{args.win_sec}s_{args.sfreq}hz_{args.l_freq}-{args.h_freq}"
    out_dir = Path(args.cache_dir).expanduser() / key
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Building Route B cache: {key}\n  -> {out_dir}\n")

    subs = sorted(p for p in KARAONE_RAW.iterdir()
                  if p.is_dir() and not p.name.startswith("."))
    stats = {"subjects": {}, "n_trials": 0}
    t0 = time.time()
    for sd in subs:
        name = sd.name
        out_f = out_dir / f"sub-{name}.npz"
        if out_f.exists() and not args.force:
            d = np.load(out_f)
            stats["subjects"][name] = int(len(d["y"])); stats["n_trials"] += int(len(d["y"]))
            print(f"  {name}: cached ({len(d['y'])}) — skip"); continue
        try:
            res = build_subject(sd, args)
        except Exception as e:
            print(f"  {name}: FAILED — {str(e)[:60]}"); continue
        if res is None:
            print(f"  {name}: no usable data"); continue
        X, y = res
        np.savez_compressed(out_f, X=X, y=y, session=np.zeros(len(y), dtype=np.int64))
        n_rest, n_speech = int((y == 0).sum()), int((y == 1).sum())
        stats["subjects"][name] = int(len(y)); stats["n_trials"] += int(len(y))
        print(f"  {name}: X={X.shape}  rest={n_rest} speech={n_speech}  "
              f"({time.time()-t0:.0f}s elapsed)", flush=True)

    stats["class_names"] = {"rest": 0, "speech": 1}
    stats["window_sec"] = [0.0, args.win_sec]
    manifest = {"key": key, "dataset": "karaone_route_b",
                "built": datetime.now().isoformat(timespec="seconds"),
                "config": vars(args), **stats}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    total_mb = sum(f.stat().st_size for f in out_dir.glob("*.npz")) / 1e6
    print(f"\n{'='*56}\n  {key}\n  subjects={len(stats['subjects'])}  "
          f"trials={stats['n_trials']}  size={total_mb:.0f}MB\n{'='*56}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--win_sec", type=float, default=4.0)
    ap.add_argument("--sfreq", type=float, default=128.0)
    ap.add_argument("--l_freq", type=float, default=1.0)
    ap.add_argument("--h_freq", type=float, default=45.0)
    ap.add_argument("--notch", type=float, default=60.0)
    ap.add_argument("--reref", default="CAR")
    main(ap.parse_args())

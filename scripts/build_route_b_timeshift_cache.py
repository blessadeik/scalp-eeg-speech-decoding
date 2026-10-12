#!/usr/bin/env python3
"""
Re-extract the KaraOne Route B segments at several window positions, for S2 C4.

WHY A REBUILD IS UNAVOIDABLE
----------------------------
`scripts/build_route_b_cache.py` stores the FIRST `win_sec` seconds of each
segment. The C4 time-shift control needs the same segments taken at a
DIFFERENT position, and those samples are not in the cache. They have to come
from the .cnt.

THE TRIAL STRUCTURE, MEASURED (not assumed)
-------------------------------------------
Per trial k, in acquisition order, at the 1000 Hz recording rate:

    clearing[k]   ~5.0 s   REST          preceded by trial k-1's overt speech
    <stimulus>    ~2.0 s   prompt shown/heard
    thinking[k]   ~5.0 s   IMAGINED SPEECH
    <overt>       1.9-13 s spoken aloud

Both clearing and thinking are ~5 s, so a 4 s window has ~1 s of freedom and a
2 s window has ~3 s. The stimulus interval is taken as the GAP between
clearing[k] and thinking[k] -- see `stimulus_intervals` for why searching
`speaking_inds` for it does not work on all 14 subjects.

One segment in the corpus is shorter than the 4 s window (MM09 clearing[34],
3.350 s), and `build_route_b_cache.py` overruns it into the stimulus period
because it bounds the window against the recording length rather than the
segment. The 4 s anchor variants reproduce that overrun deliberately, via
`allow_overrun`; the shifted 2 s variants never do.

PREPROCESSING IS COPIED FROM build_route_b_cache.py VERBATIM
------------------------------------------------------------
notch 60 Hz, band-pass 1-45 Hz, pick_types(eeg=True), common average reference
over all 68 picked channels, resample to 128 Hz. Identical on purpose: the C4
cells are read as deltas against the cached extraction, so any preprocessing
difference would be confounded with the window shift. Cell C4-0 re-extracts the
CACHED window positions through this same path and must reproduce the cached
result, which is what proves the rebuild is faithful.

SUBJECT COVERAGE
----------------
All 14 subjects have a local .cnt and a local epoch_inds.mat as of 2026-08-02,
so C4 runs at full power and its anchor is directly comparable to the
14-subject 0.6515. The first C4 pass ran on the 4 subjects materialized at the
time (MM12, MM14, MM16, MM21) and had to be read internally; those figures are
superseded. Trial counts are NOT uniform -- MM05 and P02 have 165 trials and
MM08 has 131, against 132 for the rest.

Usage
-----
    python scripts/build_route_b_timeshift_cache.py --subject MM12
    python scripts/build_route_b_timeshift_cache.py --list
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.windows import (  # noqa: E402
    WindowSpec, WindowTooShort, window_bounds,
)

DEFAULT_CACHE = Path.home() / "eeg_cache"
KARAONE_RAW = PROJECT_ROOT / "data" / "raw" / "karaone"
KEY = "karaone_route_b_timeshift_128.0hz_1.0-45.0"

# (segment, anchor, win_sec). `clearing` is REST, `thinking` is SPEECH.
# ("clearing", "onset", 4.0) and ("thinking", "onset", 4.0) are exactly what
# build_route_b_cache.py stored; everything else is new.
VARIANTS: Tuple[Tuple[str, str, float], ...] = (
    ("clearing", "onset", 4.0),
    ("thinking", "onset", 4.0),
    ("clearing", "onset", 2.0),
    ("clearing", "offset", 2.0),
    ("thinking", "onset", 2.0),
    ("thinking", "offset", 2.0),
)


def variant_key(segment: str, anchor: str, win_s: float) -> str:
    return f"{segment}_{anchor}_{win_s:g}"


def _seg_list(mat, key: str) -> List[Tuple[int, int]]:
    a = mat[key]
    out = []
    for i in range(a.shape[1]):
        v = np.array(a[0, i]).ravel()
        out.append((int(v[0]), int(v[1])))
    return out


def stimulus_intervals(clearing, thinking, speaking, tol: int = 100
                       ) -> Tuple[List[Tuple[int, int]], int, int]:
    """
    The prompt-presentation interval per trial, plus a cross-check count.

    DEFINED as the gap between clearing[k]'s offset and thinking[k]'s onset.
    That gap is present in every trial of every subject (median 2.01-2.07 s
    across all 14) and needs no search, so latency coverage is 100%.

    An earlier version instead SEARCHED `speaking_inds` for a segment lying
    between the two, and lost coverage on two subjects for reasons that are
    properties of the annotation rather than of the recording: MM20's
    `speaking_inds` contains literal duplicate entries, so a uniqueness test
    saw two hits for 80 trials; and MM15 simply has no entry in the gap for 22
    trials, its `speaking_inds` holding ~5 s spoken segments flush against the
    clearing and thinking boundaries instead. Neither affects where a window
    goes -- windows anchor on the clearing/thinking bounds -- but both would
    have put holes in the reported latencies.

    Returns (intervals, n_agree, n_checked): where a unique deduplicated
    speaking segment does fall inside the gap, it is compared against the gap
    and counted, so the definition is validated rather than asserted.
    """
    out, agree, checked = [], 0, 0
    for c, t in zip(clearing, thinking):
        gap = (int(c[1]), int(t[0]))
        out.append(gap)
        hits = sorted({(int(s[0]), int(s[1])) for s in speaking
                       if s[0] >= c[1] and s[1] <= t[0]})
        if len(hits) == 1:
            checked += 1
            if (abs(hits[0][0] - gap[0]) <= tol
                    and abs(hits[0][1] - gap[1]) <= tol):
                agree += 1
    return out, agree, checked


def _data_dir(subject_dir: Path) -> Path:
    hits = list(subject_dir.rglob("epoch_inds.mat"))
    if not hits:
        raise FileNotFoundError(f"epoch_inds.mat not found under {subject_dir}")
    return hits[0].parent


def available_subjects() -> List[str]:
    """Subjects with BOTH a .cnt and an epoch_inds.mat locally materialized."""
    out = []
    for sd in sorted(p for p in KARAONE_RAW.iterdir()
                     if p.is_dir() and not p.name.startswith(".")):
        if list(sd.rglob("epoch_inds.mat")) and list(sd.rglob("*.cnt")):
            out.append(sd.name)
    return out


def build_subject(subject: str, a) -> Dict:
    import mne
    mne.set_log_level("ERROR")

    sd = KARAONE_RAW / subject
    dd = _data_dir(sd)
    cnts = sorted(dd.glob("*.cnt"), key=lambda p: p.stat().st_size, reverse=True)
    if not cnts:
        raise FileNotFoundError(f"no .cnt under {dd}")

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_cnt(str(cnts[0]), preload=True, verbose=False)
    orig_sf = raw.info["sfreq"]

    # ── identical to build_route_b_cache.py ────────────────────────────────
    raw.notch_filter(a.notch, verbose=False)
    raw.filter(a.l_freq, a.h_freq, verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, stim=False, misc=False, eog=False)
    raw.pick(picks)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    if a.sfreq and abs(orig_sf - a.sfreq) > 1e-6:
        raw.resample(a.sfreq, npad="auto", verbose=False)

    data = raw.get_data().astype(np.float32)     # (C, T) at a.sfreq
    del raw
    C, T = data.shape
    scale = a.sfreq / orig_sf
    print(f"  {subject}: {C} ch x {T} samples @ {a.sfreq:g} Hz "
          f"(read+filter {time.time() - t0:.0f}s)", flush=True)

    mat = loadmat(str(dd / "epoch_inds.mat"))
    clearing = _seg_list(mat, "clearing_inds")
    thinking = _seg_list(mat, "thinking_inds")
    speaking = _seg_list(mat, "speaking_inds")
    stim, n_agree, n_checked = stimulus_intervals(clearing, thinking, speaking)
    n_trials = len(thinking)
    print(f"    stimulus interval: {n_trials} trials, cross-checked against a "
          f"unique speaking segment in {n_checked}, agreeing in {n_agree}",
          flush=True)

    segs = {"clearing": clearing, "thinking": thinking}

    def scaled(seg):
        return (int(round(seg[0] * scale)), int(round(seg[1] * scale)))

    arrays: Dict[str, np.ndarray] = {}
    kept: Dict[str, np.ndarray] = {}
    latency: Dict[str, Dict[str, float]] = {}

    for segment, anchor, win_s in VARIANTS:
        win = int(round(win_s * a.sfreq))
        spec = WindowSpec(anchor, 0)
        # The 4 s onset variants ARE the cached extraction and must reproduce
        # it, overrun included. The shifted 2 s variants must not -- a window
        # that left its segment would contain the stimulus period, which is
        # exactly what the control holds constant.
        overrun = (anchor == "onset" and win_s >= 4.0)
        rows, ids, lat_on, lat_off, n_over = [], [], [], [], 0
        for k, seg in enumerate(segs[segment]):
            s = scaled(seg)
            try:
                lo, hi = window_bounds(spec, s, win, allow_overrun=overrun)
            except WindowTooShort:
                continue                      # segment shorter than the window
            if lo < 0 or hi > T:
                continue
            if hi > s[1]:
                n_over += 1
            rows.append(data[:, lo:hi])
            ids.append(k)
            # Latency of the window edges relative to the STIMULUS ONSET, in
            # seconds -- the quantity C4 is trying to match. Defined for every
            # trial, so there are no gaps to explain away.
            s_on = stim[k][0] * scale
            lat_on.append((lo - s_on) / a.sfreq)
            lat_off.append((hi - s_on) / a.sfreq)
        key = variant_key(segment, anchor, win_s)
        arrays[key] = np.stack(rows).astype(np.float32)
        kept[key] = np.asarray(ids, dtype=np.int64)
        latency[key] = {
            "window_start_re_stimulus_onset_s": float(np.median(lat_on)),
            "window_end_re_stimulus_onset_s": float(np.median(lat_off)),
            "n_trials_kept": int(len(ids)),
            "n_overrunning_segment": int(n_over),
        }
        print(f"    {key:<22s} {arrays[key].shape}  "
              f"{('overrun=' + str(n_over) + '  ') if n_over else ''}"
              f"[{latency[key]['window_start_re_stimulus_onset_s']:+.3f}, "
              f"{latency[key]['window_end_re_stimulus_onset_s']:+.3f}] s "
              f"re stimulus onset", flush=True)

    out_dir = Path(a.cache_dir).expanduser() / KEY
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"sub-{subject}.npz",
        **{f"X_{k}": v for k, v in arrays.items()},
        **{f"ids_{k}": v for k, v in kept.items()},
    )
    meta = {"subject": subject, "n_trials": n_trials,
            "n_channels": int(C), "orig_sfreq": float(orig_sf),
            "sfreq": float(a.sfreq),
            "stimulus_crosscheck": {"checked": int(n_checked),
                                    "agree": int(n_agree)},
            "latency": latency,
            "counts": {k: int(v.shape[0]) for k, v in arrays.items()}}
    (out_dir / f"meta-{subject}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  {subject}: written ({time.time() - t0:.0f}s)", flush=True)
    return meta


def main(a) -> int:
    subs = available_subjects()
    if a.list:
        print(f"subjects with local .cnt AND epoch_inds.mat ({len(subs)}): "
              f"{', '.join(subs)}")
        return 0
    todo = [a.subject] if a.subject else subs
    missing = [s for s in todo if s not in subs]
    if missing:
        raise SystemExit(f"no local raw data for {missing}; available: {subs}")

    out_dir = Path(a.cache_dir).expanduser() / KEY
    for s in todo:
        if (out_dir / f"sub-{s}.npz").exists() and not a.force:
            print(f"  {s}: cached — skip", flush=True)
            continue
        build_subject(s, a)

    # Rebuilt from every meta-*.json on disk, NOT from `todo`. Building one
    # subject per process is how this stays inside 8 GB of RAM, and an earlier
    # version wrote the manifest from `todo` alone -- so each single-subject
    # invocation silently replaced a complete manifest with a one-subject one,
    # and the decode script then ran on whichever subject happened to be last.
    metas = [json.loads(p.read_text())
             for p in sorted(out_dir.glob("meta-*.json"))]

    manifest = {
        "key": KEY, "dataset": "karaone_route_b_timeshift",
        "purpose": "S2 C4 time-shift control — same segments, shifted windows",
        "source_cache": "karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0",
        "variants": [variant_key(*v) for v in VARIANTS],
        "config": {k: v for k, v in vars(a).items()
                   if k not in ("list", "force", "subject")},
        "subjects": {m["subject"]: m for m in metas},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nmanifest -> {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--subject", default=None,
                    help="one subject; omit to do all available")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sfreq", type=float, default=128.0)
    ap.add_argument("--l_freq", type=float, default=1.0)
    ap.add_argument("--h_freq", type=float, default=45.0)
    ap.add_argument("--notch", type=float, default=60.0)
    raise SystemExit(main(ap.parse_args()))

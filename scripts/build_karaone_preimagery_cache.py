#!/usr/bin/env python3
"""
KaraOne PRE-IMAGERY caches, with windows anchored on the end of rest.

WHY THIS EXISTS
---------------
The historical "spoken" caches (karaone_spoken_*) are not speech. Their events
come from speaking_inds[2i], the 2 s segment between rest and imagery that the
dataset's protocol assigns to the stimulus and to articulator positioning
(docs/DATASETS.md 2.1). Worse, speaking_inds alternates [pre, post] and the
alternation breaks in three participants:
    MM20  40 even entries duplicate earlier onsets (MNE refuses to epoch it)
    MM15  20 trials, MM16 118 of 132: offset by one, so the exported segment is
          the PREVIOUS trial's spoken response carrying the current prompt
That is 138 of the 1,781 exported trials (90 of 1,133 phoneme trials).

This builder takes the same interval directly as the gap between the end of
rest (clearing_inds[i][1]) and the start of imagery (thinking_inds[i][0]), which
is clean for all 14 participants -- exactly how A2's engagement analysis
(scripts/build_karaone_engagement_cache.py) defines its pre-imagery window.

WHAT IS IDENTICAL TO THE HISTORICAL CACHES, AND HOW THAT IS PROVED
------------------------------------------------------------------
Everything except the event onsets: the BIDS recording read, notch, band-pass,
common average reference over all picked channels, the eeg+eog pick before
resampling, the eeg pick at epoching (68 channels), MNE's events_from_
annotations rounding, and tmin/tmax. The preprocessing below is the
karaone_loader's, line for line. `--verify` proves it rather than asserting it:
it re-runs this exact code path with the OLD event onsets and requires the
output to equal the historical cache array for that participant.

Two further checks run on every participant and refuse on failure:
  * every imagery event in the BIDS export must sit at exactly thinking_inds'
    sample with exactly the raw prompt -- the proof that the export and
    epoch_inds.mat share one time base, so clearing_inds can be used directly;
  * a trial is kept only if its rest-to-imagery gap is LONGER than the window,
    so no window ever contains imagery. Dropped trials are listed in the
    manifest, per participant.

Event codes stay 101-111 so load_cache and the S17 script decode them
unchanged; the manifest and the cache key say what the interval is.

    .venv_eeg/Scripts/python.exe scripts/build_karaone_preimagery_cache.py --verify
    .venv_eeg/Scripts/python.exe scripts/build_karaone_preimagery_cache.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BIDS_ROOT = PROJECT_ROOT / "data" / "bids" / "karaone"
DEFAULT_CACHE = Path.home() / "eeg_cache"

# The four caches the S17 battery and the papers need, mirroring the
# historical spoken caches one for one (docs/DATASETS.md 2.3b).
SPECS = [
    # label_set, tmin, tmax, sfreq, l_freq, h_freq
    ("phonemes", 0.0, 2.0, 128.0, 1.0, 45.0),    # the audited baseline window
    ("phonemes", -1.5, 3.5, 128.0, 1.0, 45.0),   # filter context for band cells
    ("phonemes", 0.0, 2.0, 512.0, 1.0, 200.0),   # the only >45 Hz cache
    ("all", 0.0, 2.0, 128.0, 1.0, 45.0),         # all 11 prompts
]
WINDOW_S = 2.0          # the analysis window every cache shares; sets the gap rule
NOTCH, REREF = 60.0, "CAR"


def cache_key(label_set: str, tmin: float, tmax: float, sfreq: float,
              l_freq: float, h_freq: float) -> str:
    return (f"karaone_preimagery_{label_set}_t{tmin}-{tmax}_{sfreq}hz_"
            f"{l_freq}-{h_freq}")


def historical_key(label_set, tmin, tmax, sfreq, l_freq, h_freq) -> str:
    return (f"karaone_spoken_{label_set}_t{tmin}-{tmax}_{sfreq}hz_"
            f"{l_freq}-{h_freq}")


# ── the two pure rules, tested in tests/test_preimagery_cache.py ─────────────

@dataclass(frozen=True)
class Window:
    trial: int          # row in the participant's trial order (thinking_inds)
    onset_sample: int   # end of rest, in the recording's own samples
    prompt: str
    gap_s: float


def preimagery_windows(clearing: Sequence[Tuple[int, int]],
                       thinking: Sequence[Tuple[int, int]],
                       prompts: Sequence[str], sfreq: float,
                       window_s: float = WINDOW_S) -> Tuple[List[Window], List[int]]:
    """One window per trial, starting at the end of rest; drop short gaps."""
    n = min(len(clearing), len(thinking), len(prompts))
    kept, dropped = [], []
    for i in range(n):
        c_end, t_start = int(clearing[i][1]), int(thinking[i][0])
        if c_end >= t_start:
            raise ValueError(f"trial {i}: rest ends at {c_end}, after imagery "
                             f"starts at {t_start}")
        gap = (t_start - c_end) / sfreq
        # strictly longer: the window's last sample (tmax is inclusive in MNE)
        # must still precede the first sample of imagery
        if gap > window_s:
            kept.append(Window(i, c_end, prompts[i], gap))
        else:
            dropped.append(i)
    return kept, dropped


def assert_bids_alignment(imagined: Sequence[Tuple[int, str]],
                          thinking: Sequence[Tuple[int, int]],
                          prompts: Sequence[str]) -> None:
    """The export's imagery events must equal thinking_inds sample for sample."""
    n = min(len(thinking), len(prompts))
    if len(imagined) != n:
        raise RuntimeError(f"BIDS has {len(imagined)} imagery events, "
                           f"epoch_inds/prompts have {n}")
    for i, ((s, desc), seg, lab) in enumerate(zip(imagined, thinking, prompts)):
        if int(s) != int(seg[0]) or desc != f"imagined/{lab}":
            raise RuntimeError(
                f"trial {i}: BIDS imagery event ({s}, {desc!r}) != "
                f"thinking_inds ({seg[0]}, 'imagined/{lab}'); the export and "
                f"epoch_inds.mat do not share a time base")


# ── the build, preprocessing copied from src/dataio/karaone_loader.py ────────

def _epoch_subject(sub: str, label_set: str, tmin: float, tmax: float,
                   sfreq: float, l_freq: float, h_freq: float,
                   onsets: str = "preimagery"):
    """Returns (X, y, info). onsets='historical' reproduces the old cache."""
    import mne
    from mne_bids import BIDSPath, read_raw_bids
    from scipy.io import loadmat

    import scripts.build_route_b_timeshift_cache as rb
    from src.dataio.karaone_loader import _build_event_id
    from src.dataio.karaone_to_bids import _read_prompts

    mne.set_log_level("ERROR")
    event_id = _build_event_id(["spoken"], label_set)

    bp = BIDSPath(subject=sub, task="speech", run="01", datatype="eeg",
                  suffix="eeg", root=BIDS_ROOT)
    raw = read_raw_bids(bp, verbose=False)
    orig_sfreq = raw.info["sfreq"]

    dd = rb._data_dir(rb.KARAONE_RAW / sub)
    m = loadmat(str(dd / "epoch_inds.mat"))
    clearing = rb._seg_list(m, "clearing_inds")
    thinking = rb._seg_list(m, "thinking_inds")
    prompts = [str(p) for p in _read_prompts(dd)]
    n = min(len(prompts), len(thinking))   # karaone_to_bids trims the same way

    ann = raw.annotations
    imagined = [(int(round(o * orig_sfreq)), d) for o, d in
                zip(ann.onset, ann.description) if d.startswith("imagined/")]
    assert_bids_alignment(imagined, thinking[:n], prompts[:n])

    info: Dict = {"n_trials_total": n}
    if onsets == "preimagery":
        kept, dropped = preimagery_windows(clearing[:n], thinking[:n],
                                           prompts[:n], orig_sfreq)
        want = set(event_id)
        kept = [w for w in kept if f"spoken/{w.prompt}" in want]
        info.update(dropped_short_gap=dropped,
                    gap_s_min=float(min(w.gap_s for w in kept)),
                    gap_s_median=float(np.median([w.gap_s for w in kept])),
                    trial_index=[w.trial for w in kept])
        raw.set_annotations(mne.Annotations(
            onset=[w.onset_sample / orig_sfreq for w in kept],
            duration=[0.0] * len(kept),
            description=[f"spoken/{w.prompt}" for w in kept],
            orig_time=ann.orig_time))
    elif onsets != "historical":
        raise ValueError(onsets)

    # ── preprocess: karaone_loader.load_karaone_subject, verbatim ────────────
    raw.load_data()
    if NOTCH:
        raw.notch_filter(NOTCH, verbose=False)
    raw.filter(l_freq, h_freq, verbose=False)
    if REREF and REREF.upper() == "CAR":
        raw.set_eeg_reference("average", projection=False, verbose=False)
    if sfreq and sfreq != orig_sfreq:
        picks_eeg = mne.pick_types(raw.info, eeg=True, eog=True, stim=False, misc=False)
        raw = raw.pick(picks_eeg)
        raw.resample(sfreq, npad="auto")

    events, ev_from_annot = mne.events_from_annotations(raw, verbose=False)
    code_of = {d: c for d, c in event_id.items()}
    mne_to_orig = {mc: code_of[d] for d, mc in ev_from_annot.items() if d in code_of}
    ev = events[np.isin(events[:, 2], list(mne_to_orig))].copy()
    for mc, oc in mne_to_orig.items():
        ev[ev[:, 2] == mc, 2] = oc

    picks = mne.pick_types(raw.info, eeg=True, stim=False, eog=False)
    ep = mne.Epochs(raw, ev, event_id={d: c for d, c in event_id.items()
                                       if c in set(ev[:, 2])},
                    tmin=tmin, tmax=tmax, baseline=None, picks=picks,
                    preload=True, verbose=False)
    if onsets == "preimagery" and len(ep) != len(info["trial_index"]):
        raise RuntimeError(f"sub-{sub}: {len(ep)} epochs from "
                           f"{len(info['trial_index'])} windows; MNE dropped some")
    X = ep.get_data().astype(np.float32)
    y = ep.events[:, 2].astype(np.int64)
    if onsets == "preimagery":
        want_y = [event_id[f"spoken/{p}"] for p in
                  (prompts[i] for i in info["trial_index"])]
        if list(y) != want_y:
            raise RuntimeError(f"sub-{sub}: epoch labels do not follow trial order")
    info["n_channels"] = int(X.shape[1])
    return X, y, info


def verify(subjects: Sequence[str]) -> None:
    """Re-run this code path with the OLD onsets; it must equal the old cache."""
    spec = SPECS[0]
    old = DEFAULT_CACHE / historical_key(*spec)
    for sub in subjects:
        X, y, _ = _epoch_subject(sub, *spec, onsets="historical")
        z = np.load(old / f"sub-{sub}.npz")
        same_y = np.array_equal(y, z["y"])
        d = float(np.abs(X.astype(np.float64) - z["X"].astype(np.float64)).max()) \
            if X.shape == z["X"].shape else float("inf")
        print(f"  verify sub-{sub}: X {X.shape} vs {z['X'].shape}  labels equal "
              f"{same_y}  max|diff| {d:.3e} V", flush=True)
        if not same_y or d != 0.0:
            raise SystemExit(f"sub-{sub}: this builder does NOT reproduce "
                             f"{old.name}; refusing to build")
    print("  verify: the builder reproduces the historical cache exactly")


def build(spec, subjects: Sequence[str], force: bool) -> Path:
    key = cache_key(*spec)
    out = DEFAULT_CACHE / key
    out.mkdir(parents=True, exist_ok=True)
    per_sub: Dict[str, Dict] = {}
    t0 = time.time()
    class_names: Dict[str, int] = {}
    for sub in subjects:
        f = out / f"sub-{sub}.npz"
        side = out / f"build-{sub}.json"
        if f.exists() and side.exists() and not force:
            per_sub[sub] = json.loads(side.read_text(encoding="utf-8"))
            print(f"  {key} sub-{sub}: cached", flush=True)
            continue
        X, y, info = _epoch_subject(sub, *spec)
        np.savez_compressed(f, X=X, y=y, session=np.zeros(len(y), dtype=np.int64))
        info["n_trials"] = int(len(y))
        side.write_text(json.dumps(info, indent=1), encoding="utf-8")
        per_sub[sub] = info
        print(f"  {key} sub-{sub}: {X.shape}, dropped {len(info['dropped_short_gap'])} "
              f"short-gap trial(s), min gap {info['gap_s_min']:.3f} s", flush=True)
    from src.dataio.karaone_loader import _build_event_id
    class_names = _build_event_id(["spoken"], spec[0])
    label_set, tmin, tmax, sfreq, l_freq, h_freq = spec
    manifest = {
        "key": key, "dataset": "karaone",
        "built": datetime.now().isoformat(timespec="seconds"),
        "interval": ("pre-imagery: the gap between the end of rest "
                     "(clearing_inds[i][1]) and the start of imagery "
                     "(thinking_inds[i][0]); the protocol's stimulus state and "
                     "articulator positioning. NOT speech. Codes 101-111 are "
                     "kept from the historical 'spoken' caches for decoding."),
        "replaces": historical_key(*spec),
        "builder": "scripts/build_karaone_preimagery_cache.py",
        "config": {"dataset": "karaone", "conditions": "preimagery",
                   "label_set": label_set, "tmin": tmin, "tmax": tmax,
                   "notch": NOTCH, "reref": REREF, "sfreq": sfreq,
                   "l_freq": l_freq, "h_freq": h_freq,
                   "gap_rule": f"keep a trial only if its gap > {WINDOW_S} s"},
        "n_trials": int(sum(v["n_trials"] for v in per_sub.values())),
        "class_names": class_names,
        "window_sec": [tmin, tmax],
        "subjects": per_sub,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  {key}: {manifest['n_trials']} trials, {len(per_sub)} participants "
          f"({time.time() - t0:.0f} s)", flush=True)
    return out


def main(a) -> int:
    subjects = sorted(p.name.replace("sub-", "") for p in BIDS_ROOT.glob("sub-*")
                      if p.is_dir())
    print(f"participants: {subjects}")
    if a.verify or a.all:
        # two participants the historical export got right, chosen by name so
        # the check is reproducible; the broken three cannot match by design
        verify(["MM05", "P02"])
    if a.all:
        for spec in SPECS:
            build(spec, subjects, a.force)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="only prove the builder reproduces the historical cache")
    ap.add_argument("--all", action="store_true",
                    help="verify, then build all four pre-imagery caches")
    ap.add_argument("--force", action="store_true")
    raise SystemExit(main(ap.parse_args()))

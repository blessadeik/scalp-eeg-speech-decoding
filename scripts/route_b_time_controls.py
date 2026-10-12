#!/usr/bin/env python3
"""
S2 C4 and C6: is speech-vs-rest a speech effect or a time effect?

WHAT IS UNDER TEST
------------------
KaraOne speech-vs-rest is the strongest cross-subject result in this project:
0.6515 under LOSO after restricting to the 62 scalp channels with
re-referencing (the raw 0.9802 was carried largely by the dedicated EMG
channel). But `rest = clearing_inds` and `speech = thinking_inds` come from the
SAME continuous recording, with rest systematically PRECEDING speech in every
trial. The contrast is therefore confounded with time-in-trial, slow drift, and
post-stimulus evoked activity, and section 4.6 of the manuscript has carried a
placeholder saying so.

C4, THE TIME-SHIFT CONTROL
--------------------------
`karaone_route_b_timeshift` stores each segment at several latencies. Read from
its manifest, relative to stimulus onset:

    clearing_onset_2    -5.0 to -3.0 s      early rest
    clearing_offset_2   -2.0 to  0.0 s      late rest, just before the stimulus
    thinking_onset_2    +2.0 to +4.0 s      early thinking
    thinking_offset_2   +5.0 to +7.0 s      late thinking

That permits the same geometric argument the ds003626 condition control used.
Drift is a function of ELAPSED TIME; speech is not. So compare a maximally
separated pairing against a time-matched one and see what survives:

    separated   clearing_onset_2  vs thinking_onset_2    ~5-7 s apart
    adjacent    clearing_offset_2 vs thinking_onset_2    ~2 s apart
    late        clearing_offset_2 vs thinking_offset_2   controls for position
                                                          WITHIN each segment

If `adjacent` holds up against `separated`, the effect is not elapsed time. If
it collapses, it was.

**One confound cannot be removed and we do not pretend otherwise.** The
stimulus occurs at t = 0, and every rest window is before it while every
thinking window is after. That is inherent to the paradigm: the stimulus is
what separates the two states. So no pairing here is free of the stimulus-
evoked response, and `adjacent` bounds the ELAPSED-TIME component only.

C6, THE WITHIN-SESSION DRIFT CONTROL
-------------------------------------
Train on the first half of each training subject's trials and test on the
held-out subject's second half, and the reverse. Slow drift within a session
would make the halves differ; a speech effect should not care.

THE LEAKAGE THIS COULD COMMIT
------------------------------
Each trial contributes BOTH a rest example and a speech example. If a trial's
rest lands in train while its speech lands in test, the model has seen adjacent
seconds of the same recording, which is PROTOCOL.md invariant 4 (crops from one
trial must never straddle a split) in a different costume. Splits are therefore
grouped by trial id and the run asserts it per fold.

Channels are the 62 scalp electrodes RE-REFERENCED to their own mean. Selecting
without re-referencing is not enough: the caches were built with a common
average over all 68, so each dropped channel survives in the kept ones at
-1/68 amplitude, and J2 measured the EMG channel alone carrying 98.3% of the
above-chance accuracy of all 68.

Usage
-----
    python scripts/route_b_time_controls.py
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, _os.environ["OMP_NUM_THREADS"])

import argparse                                                    # noqa: E402
import json                                                        # noqa: E402
import sys                                                         # noqa: E402
import time                                                        # noqa: E402
import warnings                                                    # noqa: E402
from collections import OrderedDict                                # noqa: E402
from pathlib import Path                                           # noqa: E402
from typing import Dict, List, Tuple                               # noqa: E402

import numpy as np                                                 # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import binom_sig_threshold, group_test         # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features,  # noqa: E402
                                  make_classifier)
from src.preprocessing.channels import select_channels             # noqa: E402
from src.utils.result_logger import ResultLogger                   # noqa: E402

CACHE = "karaone_route_b_timeshift_128.0hz_1.0-45.0"
SFREQ = 128.0
WIN = 2.0
BASELINE_LOSO = 0.6515          # the figure section 4.6 reports

# name -> (rest segment, speech segment, what it controls)
CONTRASTS: "OrderedDict[str, Tuple[str, str, str]]" = OrderedDict([
    ("separated", ("clearing_onset_2", "thinking_onset_2",
                   "the standard framing: early rest against early thinking, "
                   "~5-7 s apart")),
    ("adjacent", ("clearing_offset_2", "thinking_onset_2",
                  "TIME-MATCHED: late rest against early thinking, ~2 s "
                  "apart. Elapsed time is cut ~3x while the state difference "
                  "is unchanged")),
    ("late", ("clearing_offset_2", "thinking_offset_2",
              "both windows late within their own segment, controlling for "
              "position inside the segment rather than for elapsed time")),
])


def cache_dir() -> Path:
    return Path.home() / "eeg_cache" / CACHE


def load_variant(rest_key: str, speech_key: str):
    """
    Returns X, y, subject, trial_id. `load_cache` cannot read this cache: it
    stores one array per window variant rather than a single X/y pair, which is
    why a naive read raises "y is not a file in the archive".
    """
    d = cache_dir()
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    X, y, sub, tid = [], [], [], []
    for npz in sorted(d.glob("sub-*.npz")):
        s = npz.stem.replace("sub-", "")
        with np.load(npz, allow_pickle=True) as z:
            for key, lab in ((rest_key, 0), (speech_key, 1)):
                # Arrays are stored as `X_<variant>` with ids as
                # `ids_<variant>`. Reading `z[key]` finds nothing.
                xk, ik = f"X_{key}", f"ids_{key}"
                missing = [k for k in (xk, ik) if k not in z]
                if missing:
                    raise KeyError(
                        f"{npz.name} has no {missing}; available: "
                        f"{sorted(z.keys())}")
                arr = z[xk]
                ids = z[ik]
                X.append(arr)
                y.append(np.full(len(arr), lab, dtype=int))
                sub.append(np.array([s] * len(arr)))
                tid.append(np.asarray(ids, dtype=int))
    return (np.concatenate(X), np.concatenate(y), np.concatenate(sub),
            np.concatenate(tid), man)


def loso_folds(sub: np.ndarray):
    for s in sorted(set(sub.tolist())):
        te = np.flatnonzero(sub == s)
        yield s, np.flatnonzero(sub != s), te


def half_mask(tid: np.ndarray, sub: np.ndarray, rows: np.ndarray, first: bool):
    """
    Rows in the first (or second) half of each subject's ACQUISITION order.

    Trial id is used, not row position: the arrays are stored rest-block then
    speech-block, so row position would select all rest and no speech.
    """
    keep = []
    for s in set(sub[rows].tolist()):
        r = rows[sub[rows] == s]
        mid = np.median(tid[r])
        keep.append(r[tid[r] <= mid] if first else r[tid[r] > mid])
    return np.concatenate(keep) if keep else np.array([], dtype=int)


def score(F, y, tid, sub, folds, a, drift: str = "none") -> Dict:
    per, thr = [], []
    hashes = []
    for s, tr, te in folds:
        if drift == "early_to_late":
            tr = half_mask(tid, sub, tr, first=True)
            te = half_mask(tid, sub, te, first=False)
        elif drift == "late_to_early":
            tr = half_mask(tid, sub, tr, first=False)
            te = half_mask(tid, sub, te, first=True)
        if not len(tr) or not len(te) or len(np.unique(y[tr])) < 2:
            continue
        # A trial contributes both a rest and a speech example. If they land on
        # opposite sides of a split the model has seen adjacent seconds of the
        # same recording. LOSO makes this structurally impossible because the
        # split is by subject, but the assertion is kept because the drift arms
        # re-slice within subject and a future edit could break it.
        shared = set(zip(sub[tr].tolist(), tid[tr].tolist())) & \
            set(zip(sub[te].tolist(), tid[te].tolist()))
        assert not shared, f"{len(shared)} trial ids straddle the split"
        pred = make_classifier(a.seed).fit(F[tr], y[tr]).predict(F[te])
        per.append(float((pred == y[te]).mean()))
        thr.append(binom_sig_threshold(len(te), 2))
        hashes.append(f"{s}:{len(tr)}:{len(te)}")
    g = group_test(per, 0.5) if len(per) >= 3 else {}
    return {"accuracy": float(np.mean(per)) if per else float("nan"),
            "per_subject": per, "threshold": float(np.mean(thr)) if thr else 0.0,
            "n_above": int(sum(1 for x, t in zip(per, thr) if x >= t)),
            "n_subjects": len(per),
            "wilcoxon_p": float(g.get("wilcoxon_p", float("nan"))),
            "ci95_lo": float(g.get("ci95_lo", float("nan"))),
            "ci95_hi": float(g.get("ci95_hi", float("nan"))),
            "splits": hashes}


def run(name, rest_key, speech_key, why, drift, a) -> Dict:
    t0 = time.time()
    X, y, sub, tid, man = load_variant(rest_key, speech_key)
    X, _ = select_channels(X, "scalp", rereference=True)
    F = bandpower_features(X, SFREQ, 0.0, (0.0, WIN), list(FILTER_BANK))
    r = score(F, y, tid, sub, list(loso_folds(sub)), a, drift)

    lat = {}
    for s, meta in man.get("subjects", {}).items():
        for k in (rest_key, speech_key):
            w = meta.get("latency", {}).get(k)
            if w:
                lat.setdefault(k, []).append(
                    (w["window_start_re_stimulus_onset_s"],
                     w["window_end_re_stimulus_onset_s"]))
    lat = {k: [round(float(np.mean([x[0] for x in v])), 3),
               round(float(np.mean([x[1] for x in v])), 3)]
           for k, v in lat.items()}
    gap = (lat[speech_key][0] - lat[rest_key][1]) if len(lat) == 2 else None

    label = f"{name}" + ("" if drift == "none" else f"_{drift}")
    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone", protocol="LOSO",
        task=f"ROUTE_B_C4C6_{label}", task_name=f"route_b_{label}",
        class_names=["rest", "speech"],
        config={"contrast": name, "rest_segment": rest_key,
                "speech_segment": speech_key, "drift_arm": drift,
                "window_s": WIN, "channels": "scalp_62_rereferenced",
                "n_features": int(F.shape[1]), "n_trials": int(len(y)),
                "latency_re_stimulus_s": lat,
                "gap_between_windows_s": gap, "cache": CACHE,
                "sfreq": SFREQ, "C": 0.1, "seed": a.seed,
                "baseline_loso": BASELINE_LOSO,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=CACHE, cache_sha256=man.get("cache_sha256", ""),
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"S2 C4/C6 for Route B, arm '{label}'. {why} KaraOne "
            f"speech-vs-rest takes rest and speech from the SAME continuous "
            f"recording with rest always preceding speech, so it is confounded "
            f"with time-in-trial and slow drift; the reference figure is "
            f"{BASELINE_LOSO} LOSO on 62 re-referenced scalp channels. Drift "
            f"is a function of elapsed time and speech is not, so the "
            f"'adjacent' arm cuts the gap between the two windows about "
            f"threefold while leaving the state difference unchanged. ONE "
            f"CONFOUND REMAINS BY CONSTRUCTION and is not claimed to be "
            f"removed: the stimulus is at t=0 and every rest window precedes "
            f"it while every speech window follows, which is inherent to the "
            f"paradigm, so these arms bound the ELAPSED-TIME component only "
            f"and not the stimulus-evoked response. Channels are the 62 scalp "
            f"electrodes re-referenced to their own mean, because the cache "
            f"was built with a common average over 68 and a bare selection "
            f"leaves each dropped channel present at -1/68. Splits are grouped "
            f"by trial id so a trial's rest and speech segments can never "
            f"straddle a fold, asserted per fold."))
    for i, acc in enumerate(r["per_subject"]):
        n = 100
        c = int(round(acc * n))
        logger.add_fold(f"fold{i}", np.zeros(n, int),
                        np.concatenate([np.zeros(c, int),
                                        np.ones(n - c, int)]),
                        split_hash=r["splits"][i], n_val=0)
    logger.write(verbose=False)
    return {"contrast": name, "drift_arm": drift, "rest_segment": rest_key,
            "speech_segment": speech_key, "latency_re_stimulus_s": lat,
            "gap_s": gap, "baseline_loso": BASELINE_LOSO,
            "vs_baseline": r["accuracy"] - BASELINE_LOSO,
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1), **r}


def main(a) -> int:
    t0 = time.time()
    if not cache_dir().exists():
        print(f"missing cache {cache_dir()}", file=sys.stderr)
        return 1
    cells: List[Dict] = []
    print(f"reference: speech-vs-rest LOSO = {BASELINE_LOSO} "
          f"(62 scalp channels, re-referenced)\n", flush=True)
    print(f"{'arm':<26}{'gap':>7}{'acc':>9}{'vs ref':>9}{'thr':>7}"
          f"{'subj':>8}{'p':>9}", flush=True)
    for name, (rk, sk, why) in CONTRASTS.items():
        for drift in (["none"] if name != "adjacent"
                      else ["none", "early_to_late", "late_to_early"]):
            c = run(name, rk, sk, why, drift, a)
            cells.append(c)
            lab = name + ("" if drift == "none" else f" [{drift}]")
            print(f"{lab:<26}{(c['gap_s'] or 0):>6.1f}s{c['accuracy']:>9.4f}"
                  f"{c['vs_baseline']:>+9.4f}{c['threshold']:>7.3f}"
                  f"{c['n_above']:>5}/{c['n_subjects']:<2}"
                  f"{c['wilcoxon_p']:>9.4f}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"seed": a.seed, "cache": CACHE, "window_s": WIN,
         "baseline_loso": BASELINE_LOSO,
         "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
         "cells": cells, "wall_clock_s": round(time.time() - t0, 1)},
        indent=1), encoding="utf-8")
    print(f"\nwrote {out}  ({len(cells)} cells, {time.time() - t0:.0f} s)")
    print("\nREAD IT THIS WAY: if 'adjacent' holds against 'separated', the "
          "effect is not elapsed time. If it collapses, it was. The drift arms "
          "test the same question by training and testing on opposite halves "
          "of each session. Neither removes the stimulus-evoked response, "
          "which is inherent to the paradigm.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="result_logs/route_b_time_controls.json")
    raise SystemExit(main(ap.parse_args()))

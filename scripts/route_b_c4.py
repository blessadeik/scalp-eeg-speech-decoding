#!/usr/bin/env python3
"""
S2 C4 — the time-shift control on the Route B scalp-only result.

THE CONFOUND
------------
In KaraOne, rest (`clearing_inds`) always PRECEDES speech (`thinking_inds`) in
the same continuous recording, with a ~2 s prompt presentation between them.
The cached extraction takes the first 4 s of each segment, so:

    rest window   spans -4.99 to -0.99 s relative to the stimulus onset
    speech window spans +2.04 to +6.04 s relative to the same stimulus onset

Any decoder can therefore reach the contrast through position in the trial or
through slow drift across it, without representing speech state at all.

WHY AN EXACT LATENCY MATCH IS IMPOSSIBLE HERE
---------------------------------------------
The paradigm has exactly one post-stimulus period per trial and it IS the
thinking period. There is no rest recorded at +2 to +6 s after a stimulus, so
no re-extraction can put the rest window at the speech window's latency. This
is a property of the acquisition design, not of the cache. Saying otherwise
would be an approximation dressed as a control.

WHAT IS ACHIEVABLE, AND WHAT IT BUYS
-------------------------------------
Both segments are ~5 s and both windows are shorter than that, so the windows
can be slid within their own segments. That turns an unmatched latency into a
measured GRADIENT, which tests the confound directly rather than assuming it
away. If the result is carried by temporal separation, accuracy must rise with
the gap between the two windows. If it is carried by speech state, accuracy
must be flat in the gap.

    cell            rest window        speech window       edge gap
    C4-far          clearing onset     thinking offset      ~8.0 s
    C4-base2s       clearing onset     thinking onset       ~5.0 s
    C4-mid          clearing offset    thinking offset      ~5.0 s
    C4-near         clearing offset    thinking onset       ~2.0 s   <- closest
    C4-0            (the cached 4 s positions, re-extracted from raw)

C4-near is the closest achievable match: the rest window ENDS at the stimulus
onset and the speech window STARTS at the stimulus offset, so both are flush
against the stimulus and 0 s from the nearest event marker. WHAT REMAINS
UNMATCHED: one precedes the stimulus and the other follows it, so the speech
window still contains any stimulus-evoked response and post-stimulus alpha
rebound. That residual is what the two null cells address.

THE NULL CELLS — the decisive pair
-----------------------------------
    C4-null-rest     early clearing vs late clearing   (both REST, no speech)
    C4-null-speech   early thinking vs late thinking   (both SPEECH)

These discard the class contrast entirely and ask what position alone buys. If
a ~3 s shift inside one segment decodes at ~0.65, then position alone
reproduces the headline and the scalp result is not evidence of speech state.
If they sit at chance, position alone buys nothing and the contrast is not a
time-in-trial artifact.

SUBJECT COVERAGE
----------------
All 14 subjects, as of 2026-08-02. The anchor C4-0 re-extracts the CACHED
window positions and is therefore directly comparable to the 14-subject
baseline 0.6515 — it must reproduce it, and if it does not, nothing downstream
is interpretable and the run should be stopped.

The first C4 pass ran on the 4 subjects whose raw data was materialized at the
time (MM12, MM14, MM16, MM21). With 4 subjects a one-sided Wilcoxon cannot
fall below p = 0.0625, so no cell could reach group significance and every
comparison had to be read as a paired delta against a 0.5672 anchor. Those
figures are SUPERSEDED by this run and are retained in
result_logs/route_b_c1_c4.md for the record.

Trial counts are not uniform: MM05 and P02 have 165 trials, MM08 has 131, the
other eleven 132. Per-subject n therefore varies (330 / 262 / 264) and each
subject's binomial threshold is computed at its own n.

BAND-POWER ONLY. No EEGNet cell is run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_route_b_timeshift_cache import KEY, variant_key  # noqa: E402
from src.eval import protocols as P                                 # noqa: E402
from src.eval.protocols import (                                    # noqa: E402
    TrialIndex, assert_split_valid, split_hash, subset,
)
from src.models.bandpower import (                                  # noqa: E402
    FILTER_BANK, bandpower_features, make_classifier,
)
from src.preprocessing.channels import select_channels              # noqa: E402
from src.utils.result_logger import ResultLogger                    # noqa: E402

SFREQ = 128.0

# cell -> (class0 variant, class1 variant, one-line purpose)
# class0 is always the REST-like member, class1 the SPEECH-like member, so a
# sign flip cannot hide in the labelling.
CELLS: "OrderedDict[str, Tuple[Tuple[str, str, float], Tuple[str, str, float], str]]" = OrderedDict([
    ("C4-0", (("clearing", "onset", 4.0), ("thinking", "onset", 4.0),
              "the cached window positions, re-extracted from raw — the anchor "
              "every other cell is a paired delta against")),
    ("C4-base2s", (("clearing", "onset", 2.0), ("thinking", "onset", 2.0),
                   "same positions as the cache, 2 s windows — the reference "
                   "for the gap sweep, edge gap ~5.0 s")),
    ("C4-far", (("clearing", "onset", 2.0), ("thinking", "offset", 2.0),
                "windows pushed apart, edge gap ~8.0 s — accuracy should RISE "
                "here if temporal separation is what carries the contrast")),
    ("C4-mid", (("clearing", "offset", 2.0), ("thinking", "offset", 2.0),
                "edge gap ~5.0 s, reached from the other side")),
    ("C4-near", (("clearing", "offset", 2.0), ("thinking", "onset", 2.0),
                 "THE TIME-SHIFT CELL — rest ends at the stimulus onset, "
                 "speech starts at the stimulus offset, edge gap ~2.0 s")),
    ("C4-null-rest", (("clearing", "onset", 2.0), ("clearing", "offset", 2.0),
                      "PURE TIME-IN-TRIAL: early vs late clearing, both REST, "
                      "no speech anywhere in the cell")),
    ("C4-null-speech", (("thinking", "onset", 2.0), ("thinking", "offset", 2.0),
                        "PURE TIME-IN-TRIAL: early vs late thinking, both "
                        "SPEECH")),
])


def load_variant(cache_dir: Path, subject: str, v: Tuple[str, str, float]):
    d = np.load(cache_dir / KEY / f"sub-{subject}.npz")
    k = variant_key(*v)
    return d[f"X_{k}"], d[f"ids_{k}"]


def build_cell(cache_dir: Path, subjects: Sequence[str],
               v0: Tuple[str, str, float], v1: Tuple[str, str, float]
               ) -> Tuple[np.ndarray, np.ndarray, List[TrialIndex]]:
    """Stack the two variants into one labelled set with TrialIndex rows."""
    Xs, ys, trials = [], [], []
    for sub in subjects:
        for label, v in ((0, v0), (1, v1)):
            X, ids = load_variant(cache_dir, sub, v)
            seg, anchor, win_s = v
            Xs.append(X)
            ys.append(np.full(len(ids), label, dtype=np.int64))
            for k in ids:
                # The window position has to go in `condition`, because
                # TrialIndex.uid is built from
                # dataset|subject|session|trial_index|condition|prompt and does
                # NOT include `window`. A null cell draws both of its classes
                # from the SAME segment of the SAME trial, so without this the
                # two members share a uid and assert_split_valid rejects the
                # split as having duplicate rows -- which it correctly did.
                trials.append(TrialIndex(
                    dataset="karaone_route_b_timeshift", subject=sub,
                    session="0", trial_index=int(k),
                    condition=f"{seg}@{anchor}_{win_s:g}s",
                    prompt=seg, label=label,
                    window=f"{anchor}_{win_s:g}s"))
    return np.concatenate(Xs), np.concatenate(ys), trials


def features(X: np.ndarray, win_s: float, name: str) -> np.ndarray:
    Xs, _ = select_channels(X, "scalp", rereference=True)
    if Xs.shape[1] != 62:
        raise SystemExit(f"{name}: expected 62 scalp channels, got {Xs.shape[1]}")
    F = bandpower_features(Xs, SFREQ, 0.0, (0.0, win_s), list(FILTER_BANK))
    del Xs
    return F


def run_cell(*, name: str, purpose: str, F: np.ndarray, y: np.ndarray,
             trials: List[TrialIndex], win_s: float, latencies: dict,
             manifest_sha: str, seed: int,
             bands: Sequence[Tuple[float, float]] = FILTER_BANK
             ) -> Tuple[str, float, List[float]]:
    t0 = time.time()
    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone_route_b", protocol="LOSO",
        task="speech-vs-rest",
        class_names=["rest", "speech"],
        config={"model": "logreg on log band power", "C": 0.1,
                "feature_window_s": [0.0, win_s],
                "feature_bands_hz": [list(b) for b in bands],
                "n_features": int(F.shape[1]), "n_channels": 62,
                "channels": "scalp", "rereference_subset": True,
                "control_cell": name, "window_latencies_s": latencies,
                "seed": seed, "cache": KEY,
                "n_subjects": len(set(t.subject for t in trials)),
                "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
                "signal_preprocessing": "re-extracted from .cnt with the "
                                        "build_route_b_cache.py chain verbatim: "
                                        "60 Hz notch, 1-45 Hz, pick_types(eeg), "
                                        "CAR over 68, resample 128 Hz"},
        seed=seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=KEY, cache_sha256=manifest_sha,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=f"Route B control cell {name}: {purpose}")

    by_subject: "OrderedDict[str, dict]" = OrderedDict()
    for tr_idx, va_idx, te_idx, meta in P.loso(trials, seed=seed, val_frac=0.2):
        tr_idx = np.concatenate([tr_idx, va_idx])
        assert_split_valid(subset(trials, tr_idx), [],
                           subset(trials, te_idx), P.LOSO, require_val=False)
        h = split_hash(subset(trials, tr_idx), [], subset(trials, te_idx))
        clf = make_classifier(seed)
        clf.fit(F[tr_idx], y[tr_idx])          # TRAIN ROWS ONLY
        pred = clf.predict(F[te_idx])
        rec = by_subject.setdefault(meta["test_subject"],
                                    {"t": [], "p": [], "h": [], "n_train": 0})
        rec["t"].append(y[te_idx]); rec["p"].append(pred)
        rec["h"].append(h); rec["n_train"] += len(tr_idx)

    per_subject = []
    for sub, rec in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(rec["t"]),
                            np.concatenate(rec["p"]),
                            split_hash=rec["h"][0], n_train=rec["n_train"],
                            n_val=0)
        per_subject.append(m["accuracy"])
    logger.write(verbose=False)

    acc = float(np.mean(per_subject))
    print(f"  {name:<16s} acc={acc:.4f}  n_test={len(y)//len(per_subject)}/subj  "
          f"{time.time() - t0:.0f}s  run_id={logger.run_id}", flush=True)
    return logger.run_id, acc, per_subject


def main(a) -> int:
    cache_dir = Path(a.cache_dir).expanduser()
    man_p = cache_dir / KEY / "manifest.json"
    if not man_p.exists():
        raise SystemExit(
            f"no time-shift cache at {cache_dir / KEY}. Build it with:\n"
            f"    python scripts/build_route_b_timeshift_cache.py")
    manifest = json.loads(man_p.read_text())
    subjects = sorted(manifest["subjects"])
    print(f"time-shift cache: {len(subjects)} subjects — {', '.join(subjects)}")

    import hashlib
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()

    # Median window latencies relative to the stimulus onset, pooled over
    # subjects. Reported per cell so the report can state exactly what was
    # matched and what was not.
    lat = {}
    for v in manifest["variants"]:
        lo = [manifest["subjects"][s]["latency"][v]["window_start_re_stimulus_onset_s"]
              for s in subjects]
        hi = [manifest["subjects"][s]["latency"][v]["window_end_re_stimulus_onset_s"]
              for s in subjects]
        lat[v] = [float(np.median(lo)), float(np.median(hi))]
    print("\nwindow position relative to STIMULUS ONSET (median over subjects):")
    for k, (lo, hi) in lat.items():
        print(f"  {k:<22s} [{lo:+.3f}, {hi:+.3f}] s")

    out = {}
    print()
    for name, (v0, v1, purpose) in CELLS.items():
        if a.cells != "all" and name not in a.cells.split(","):
            continue
        k0, k1 = variant_key(*v0), variant_key(*v1)
        win_s = v0[2]
        if v1[2] != win_s:
            raise SystemExit(f"{name}: the two members must share a window "
                             f"length or their band powers integrate over "
                             f"different durations ({v0[2]} vs {v1[2]})")
        gap = lat[k1][0] - lat[k0][1]     # edge-to-edge, class0 end -> class1 start
        X, y, trials = build_cell(cache_dir, subjects, v0, v1)
        F = features(X, win_s, name)
        del X
        cell_lat = {k0: lat[k0], k1: lat[k1], "edge_gap_s": round(gap, 3),
                    "centre_separation_s": round(
                        (lat[k1][0] + lat[k1][1]) / 2 - (lat[k0][0] + lat[k0][1]) / 2, 3)}
        print(f"  {name:<16s} {k0} vs {k1}  edge gap {gap:+.2f} s  "
              f"n={len(y)}", flush=True)
        rid, acc, ps = run_cell(name=name, purpose=purpose, F=F, y=y,
                                trials=trials, win_s=win_s, latencies=cell_lat,
                                manifest_sha=man_sha, seed=a.seed)
        out[name] = {"run_id": rid, "accuracy": acc, "per_subject": ps,
                     "edge_gap_s": round(gap, 3),
                     "centre_separation_s": cell_lat["centre_separation_s"],
                     "class0": k0, "class1": k1, "purpose": purpose,
                     "n_test_total": int(len(y))}

        # Per-band decomposition, for the cells whose band profile decides how
        # C4 is read against C1. C1 found the 14-subject scalp contrast peaking
        # in 8-13 Hz and weakest at 30-45 Hz; if the position null here has the
        # SAME profile it is the same effect, and if it is low-frequency it is
        # drift and separable from it.
        if name in a.band_cells.split(","):
            for i, band in enumerate(FILTER_BANK):
                lo, hi = band
                bname = f"{name} {lo:g}-{hi:g}Hz"
                brid, bacc, bps = run_cell(
                    name=bname,
                    purpose=f"per-band decomposition of {name}, {lo:g}-{hi:g} Hz "
                            f"alone — read against C1's profile on the "
                            f"14-subject cached contrast",
                    F=F[:, i * 62:(i + 1) * 62], y=y, trials=trials,
                    win_s=win_s, latencies=cell_lat, manifest_sha=man_sha,
                    seed=a.seed, bands=[band])
                out[bname] = {"run_id": brid, "accuracy": bacc,
                              "per_subject": bps, "parent_cell": name,
                              "band_hz": [lo, hi],
                              "edge_gap_s": round(gap, 3),
                              "n_test_total": int(len(y))}
        del F, y, trials

    p = PROJECT_ROOT / "result_logs" / "route_b_c4_cells.json"
    p.write_text(json.dumps({"subjects": subjects, "latency": lat,
                             "cells": out}, indent=2), encoding="utf-8")
    print(f"\n-> {p}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default=str(Path.home() / "eeg_cache"))
    ap.add_argument("--cells", default="all")
    ap.add_argument("--band_cells", default="C4-0,C4-far,C4-null-rest",
                    help="cells to additionally decompose band by band")
    ap.add_argument("--seed", type=int, default=42)
    raise SystemExit(main(ap.parse_args()))

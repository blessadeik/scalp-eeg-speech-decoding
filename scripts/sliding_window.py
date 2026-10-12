#!/usr/bin/env python3
"""
S10 -- when in the trial is the signal? The window has never been optimised.

WHY THIS IS THE NEXT STAGE
---------------------------
Phase 0 eliminated broken machinery: the identical code decodes condition at
0.6079 with 10/10 subjects. Phase 1 eliminated p >> n: seven of twenty rungs
survived FDR and every one was a LOSS, with the best rows-per-feature cell in
the grid (BCIC pca16, 16.67) also the worst-performing.

Two candidates remain. This stage settles the first, and it goes first for a
dependency reason rather than a cost one: **the window is an input to every
other rung.** Running a Riemannian rebuild (S9) or connectivity (S15) on the
wrong window would waste both, and this tells them which window to use.

The current windows are long. KaraOne averages band power over 5.0 s, ds003626
over 2.5 s, BCIC over 3.1 s. If covert articulation occupies ~1 s of that, a
mean over the full window attenuates it by roughly the ratio of the two -- and
no one in this project has ever checked, because a single fixed window assumes
every subject initiates covert speech at the same latency on every trial.

WHAT MAKES IT CHEAP
-------------------
Band-pass filtering is the expensive step and it does not depend on the
window, so it is hoisted out of the loop: each band is filtered ONCE per
corpus, and each of the ~40-90 windows is then a slice and a mean. That turns
what would be an hours-long sweep into minutes. Verified against
`bandpower_features` on the full window, which must agree to float tolerance --
if it does not, the fast path is computing something else and the whole curve
is void.

STATISTICS
----------
Per-window accuracy is a curve over time, so the multiple-comparison problem is
over the time axis and the correct test is a cluster-based permutation
(Maris & Oostenveld 2007). `src/eval/stats.cluster_permutation_1d` already
implements it and has never been called outside its own tests.

Reported against the R0 full-window baseline from the Phase 1 ladder: a peak
that merely equals R0 means the window was already fine and candidate 1 is
eliminated too.

Usage
-----
    python scripts/sliding_window.py
    python scripts/sliding_window.py --corpora karaone --step_s 0.1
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
from pathlib import Path                                           # noqa: E402
from typing import Dict, List                                      # noqa: E402

import numpy as np                                                 # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.losso_ceiling import generator, protocol_label        # noqa: E402
from scripts.pairwise_battery import CORPORA, _load                # noqa: E402
from scripts.representation_ladder import HONEST                   # noqa: E402
from src.eval.protocols import (assert_split_valid, split_hash,    # noqa: E402
                                subset)
from src.eval.stats import (binom_sig_threshold,                   # noqa: E402
                            cluster_permutation_1d, group_test)
from src.models.bandpower import (FILTER_BANK, band_component,     # noqa: E402
                                  bandpower_features, make_classifier)
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0


def filtered_bands(X, bands):
    """Filter once. This is the whole reason the sweep is affordable."""
    return [band_component(X, SFREQ, b) for b in bands]


def window_features(bc, t, lo, hi):
    """log mean in-band power over [lo, hi] -- a slice and a mean, no filter."""
    win = (t >= lo) & (t <= hi)
    return np.concatenate(
        [np.log(np.maximum((b[:, :, win] ** 2).mean(axis=2), 1e-30))
         for b in bc], axis=1)


def verify_fast_path(bc, t, X, d, bands):
    """
    The fast path must reproduce bandpower_features on the full window.

    Without this the curve could be a smooth, plausible artefact of a windowing
    bug, and nothing downstream would reveal it.
    """
    fast = window_features(bc, t, d["window_s"][0], d["window_s"][1])
    slow = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"], bands)
    if not np.allclose(fast, slow, atol=1e-8):
        raise AssertionError(
            f"hoisted filtering disagrees with bandpower_features "
            f"(max |diff| = {np.abs(fast - slow).max():.3e}); the sliding "
            f"curve would be measuring a different feature")


def sweep(corpus, X, d, bundle, a) -> Dict:
    kind, s5 = HONEST[corpus]
    trials, y = bundle.trials, np.array([t.label for t in bundle.trials])
    ncl = len(np.unique(y))
    bands = list(FILTER_BANK)
    t = d["tmin_s"] + np.arange(X.shape[2]) / SFREQ

    t0 = time.time()
    bc = filtered_bands(X, bands)
    verify_fast_path(bc, t, X, d, bands)
    print(f"  filtered {len(bands)} bands once in {time.time() - t0:.0f}s; "
          f"fast path verified against bandpower_features", flush=True)

    lo0, hi0 = d["window_s"]
    starts = np.arange(lo0, hi0 - a.win_s + 1e-9, a.step_s)
    folds = list(generator(kind, trials, a.seed, a.n_blocks, corpus)[0])
    const = generator(kind, trials, a.seed, a.n_blocks, corpus)[1]

    subs = sorted({str(m["fold_id"]).split("/")[0] for _, _, _, m in folds})
    curve = np.full((len(subs), len(starts)), np.nan)
    n_test = np.zeros(len(subs))
    print(f"  {len(starts)} windows of {a.win_s}s, step {a.step_s}s, "
          f"{len(folds)} folds, {len(subs)} subjects", flush=True)

    for wi, s in enumerate(starts):
        F = window_features(bc, t, s, s + a.win_s)
        acc = {}
        for tr, va, te, meta in folds:
            tr = np.concatenate([tr, va])
            if wi == 0:
                assert_split_valid(subset(trials, tr), [], subset(trials, te),
                                   const, require_val=False)
            pred = make_classifier(a.seed).fit(F[tr], y[tr]).predict(F[te])
            sub = str(meta["fold_id"]).split("/")[0]
            r = acc.setdefault(sub, [0, 0])
            r[0] += int((pred == y[te]).sum()); r[1] += len(te)
        for si, sub in enumerate(subs):
            curve[si, wi] = acc[sub][0] / acc[sub][1]
            n_test[si] = acc[sub][1]
        if wi % 10 == 0 or wi == len(starts) - 1:
            print(f"    w{wi + 1}/{len(starts)}  t={s:.2f}-{s + a.win_s:.2f}s  "
                  f"acc={curve[:, wi].mean():.4f}", flush=True)

    chance = 1.0 / ncl
    cl = cluster_permutation_1d(curve, chance, n_perm=a.n_perm, seed=a.seed)
    mean_curve = curve.mean(axis=0)
    best = int(np.argmax(mean_curve))
    thr = float(np.mean([binom_sig_threshold(int(n), ncl) for n in n_test]))
    g = group_test(curve[:, best].tolist(), chance)

    logger = ResultLogger(
        model="bandpower_lr", dataset=CORPORA[corpus]["dataset"],
        protocol=protocol_label(corpus, kind),
        task="SLIDING_WINDOW_PEAK", task_name=f"s10_{corpus}_peak",
        class_names=[str(c) for c in np.unique(y)],
        config={"corpus": corpus, "protocol_key": kind, "win_s": a.win_s,
                "step_s": a.step_s, "n_windows": len(starts),
                "peak_window_s": [float(starts[best]),
                                  float(starts[best] + a.win_s)],
                "full_window_s": list(d["window_s"]),
                "n_features": int(len(bands) * X.shape[1]),
                "n_perm_cluster": a.n_perm, "cache": d["cache"],
                "sfreq": SFREQ, "C": 0.1, "seed": a.seed,
                "n_blocks": a.n_blocks if kind == "block" else None,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=d["cache"], cache_sha256=bundle.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"S10 sliding window, {corpus}. THE PEAK WINDOW IS SELECTED ON THE "
            f"SAME DATA IT IS SCORED ON, so this accuracy is an OPTIMISTIC "
            f"upper bound and must never be quoted as a decoding result -- it "
            f"answers 'is there a better window than the full one', not 'how "
            f"well does this decode'. The defensible statistic is the "
            f"cluster-corrected curve (Maris & Oostenveld 2007), which is "
            f"reported alongside. Filtering is hoisted out of the window loop "
            f"and the fast path is asserted equal to bandpower_features on the "
            f"full window. Baseline to beat: the Phase 1 R0 full-window cell "
            f"at {s5:.4f}."))
    for si, sub in enumerate(subs):
        n = int(n_test[si]); c = int(round(curve[si, best] * n))
        logger.add_fold(sub, np.zeros(n, int),
                        np.concatenate([np.zeros(c, int),
                                        np.ones(n - c, int)]),
                        split_hash=split_hash(trials, [], []), n_val=0)
    logger.write(verbose=False)

    return {"corpus": corpus, "protocol": kind,
            "protocol_label": protocol_label(corpus, kind),
            "win_s": a.win_s, "step_s": a.step_s,
            "starts_s": [float(s) for s in starts],
            "mean_curve": [float(v) for v in mean_curve],
            "per_subject_curve": curve.tolist(), "subjects": subs,
            "chance": chance, "threshold": thr,
            "full_window_s": list(d["window_s"]), "baseline_r0": s5,
            "peak_window_s": [float(starts[best]),
                              float(starts[best] + a.win_s)],
            "peak_accuracy": float(mean_curve[best]),
            "peak_n_above": int((curve[:, best] >= thr).sum()),
            "peak_wilcoxon_p": float(g["wilcoxon_p"]),
            "peak_minus_baseline": float(mean_curve[best] - s5),
            "clusters": [
                {**c, "t_start_s": float(starts[c["start"]]),
                 "t_stop_s": float(starts[min(c["stop"],
                                              len(starts) - 1)] + a.win_s)}
                for c in cl.get("clusters", [])],
            "n_significant_clusters": int(sum(
                1 for c in cl.get("clusters", []) if c.get("significant"))),
            "t_crit": float(cl.get("t_crit", float("nan"))),
            "n_subjects": len(subs), "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    out = Path(a.out)
    done: Dict = {}
    if out.exists() and not a.no_resume:
        done = {c["corpus"]: c
                for c in json.loads(out.read_text(encoding="utf-8"))["cells"]}
        print(f"resuming: {sorted(done)} already swept", flush=True)

    cells: List[Dict] = []
    for corpus in a.corpora:
        if corpus in done:
            cells.append(done[corpus]); continue
        bundle, X, d = _load(corpus)
        kind, s5 = HONEST[corpus]
        print(f"\n=== {corpus} === {protocol_label(corpus, kind)}  "
              f"X={X.shape}  full window {d['window_s']}  R0 {s5:.4f}",
              flush=True)
        c = sweep(corpus, X, d, bundle, a)
        cells.append(c)
        print(f"  PEAK {c['peak_accuracy']:.4f} at "
              f"{c['peak_window_s'][0]:.2f}-{c['peak_window_s'][1]:.2f}s "
              f"({c['peak_minus_baseline']:+.4f} vs full window), "
              f"{c['peak_n_above']}/{c['n_subjects']} subj, thr "
              f"{c['threshold']:.3f}", flush=True)
        sig = [q for q in c["clusters"] if q.get("significant")]
        if sig:
            for q in sig:
                print(f"  CLUSTER {q['t_start_s']:.2f}-{q['t_stop_s']:.2f}s  "
                      f"mass={q['mass']:.1f}  p={q['p']:.4f}", flush=True)
        else:
            n = len(c["clusters"])
            print(f"  clusters: none survive "
                  f"({n} candidate{'s' if n != 1 else ''} formed)", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            {"seed": a.seed, "win_s": a.win_s, "step_s": a.step_s,
             "n_perm": a.n_perm, "n_blocks": a.n_blocks,
             "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
             "cells": cells, "wall_clock_s": round(time.time() - t0, 1)},
            indent=1), encoding="utf-8")
    print(f"\nwrote {out}  ({len(cells)} corpora, {time.time() - t0:.0f} s)")
    print("\nREAD THE PEAK CORRECTLY: it is selected on the data it is scored "
          "on, so it is an optimistic bound answering 'is a better window "
          "available', not a decoding result. The cluster test is the "
          "defensible statistic.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--win_s", type=float, default=0.5)
    ap.add_argument("--step_s", type=float, default=0.05)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--n_blocks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--out", default="result_logs/sliding_window_cells.json")
    args = ap.parse_args()
    args.corpora = (list(HONEST) if args.corpora == "all"
                    else [c.strip() for c in args.corpora.split(",")])
    for c in args.corpora:
        if c not in HONEST:
            ap.error(f"unknown corpus {c}; known: {sorted(HONEST)}")
    raise SystemExit(main(args))

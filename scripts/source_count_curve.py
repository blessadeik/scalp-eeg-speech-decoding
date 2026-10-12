#!/usr/bin/env python3
"""
M2: does pooling MORE source subjects help a calibrated decoder, or hurt it?

THE QUESTION, AND WHY IT DECIDES SOMETHING
-------------------------------------------
At a fixed budget of the target user's own labelled trials, training on that
user alone beats pooling every other subject. That is an observation about two
arms. It becomes a MECHANISM only if the harm scales with the amount of foreign
data: sweep the number of pooled source subjects from none to all, and

    a monotone DECLINE  -> dilution, dose-dependent. Foreign trials are not a
                           weak prior but an active contaminant, and the effect
                           size grows with how much of it you add.
    a FLAT curve        -> the dilution account is wrong. Pooling costs a fixed
                           amount that one source subject already inflicts, and
                           the explanation is something else -- most likely a
                           single bad fit rather than accumulation.
    a RISE              -> pooling works after all and the two-arm comparison
                           was an artifact of how the arms were weighted.

All three are publishable and the design cannot avoid distinguishing them,
which is what makes it worth the compute.

THE CONFOUND THAT WOULD MAKE A DECLINE UNINTERPRETABLE
-------------------------------------------------------
Adding subjects adds ROWS. A decline could therefore mean "foreign subjects
hurt" (the dilution claim) or merely "more training rows hurt", which would be
a strange result but must be excluded rather than assumed away. Two arms run
side by side:

    natural      k subjects contribute all their trials. Rows grow with k.
    row_matched  k subjects contribute a subsample so the TOTAL number of
                 foreign rows is held constant at every k. Only the number of
                 distinct source identities varies.

If `natural` declines and `row_matched` is flat, the harm is proportional to
foreign VOLUME. If `row_matched` also declines, heterogeneity between subjects
costs something beyond volume, which is a stronger and more interesting claim
about individual differences.

WHY THIS IS PHYSIOLOGICALLY PLAUSIBLE EITHER WAY
-------------------------------------------------
Scalp EEG mixes cortical sources through an individual skull, scalp and
cortical folding pattern, under an electrode montage that is never placed
identically twice. A given sensor therefore samples a different weighted
combination of generators in every person. Paper A's transfer matrix shows no
subject's decoder transfers to any other and no shared representational
geometry is detectable; against that background, foreign trials supply variance
without signal, and a linear model fitted on them is pulled toward a boundary
that does not describe the target. The prediction is a decline. Measuring it is
the point.

DEPLOYABILITY
-------------
Calibration is PREFIX: the target's first n trials per class in acquisition
order, which is what a user can actually provide at the start of a session.
Random draws from across the whole recording overstate what is achievable and
are used here only where the parent grid used them.

Usage
-----
    python scripts/source_count_curve.py --n_per_class 32
    python scripts/source_count_curve.py --corpora bcic2020 --draws 3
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
from scipy.stats import spearmanr, wilcoxon                        # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.calibration_curve import fit_predict                  # noqa: E402
from scripts.pairwise_battery import CORPORA, _load                # noqa: E402
from src.eval import protocols as P                                # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa
from src.eval.stats import binom_sig_threshold, group_test         # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features)  # noqa: E402
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0
ARMS = ("natural", "row_matched")


def source_counts(n_subjects: int) -> List[int]:
    """0, 1, 2, 4, 8, ... up to every available source. Log-spaced because a
    dilution effect should be visible in the first few subjects if it exists
    at all, and linear spacing would spend the budget where nothing changes."""
    ks, k = [0], 1
    while k < n_subjects - 1:
        ks.append(k)
        k *= 2
    ks.append(n_subjects - 1)
    return sorted(set(ks))


def run_cell(corpus, k, arm, n_per_class, F, y, bundle, d, a) -> Dict:
    t0 = time.time()
    trials = bundle.trials
    subj = np.array([t.subject for t in trials])
    n_classes = int(len(np.unique(y)))
    all_subs = sorted(set(subj.tolist()))
    rng = np.random.default_rng(a.seed)

    # The foreign-row budget for the row_matched arm: what ONE source subject
    # contributes on average. Holding total foreign rows at this level for
    # every k isolates the number of distinct source identities from the sheer
    # volume of foreign data.
    per_subject_rows = int(np.median([np.sum(subj == s) for s in all_subs]))
    matched_budget = per_subject_rows

    by_sub: Dict[str, Dict] = {}
    draws = 1 if k in (0,) else a.draws
    for tr, va, te, meta in P.sc_loso(trials, n_per_class=n_per_class,
                                      seed=a.seed, val_frac=0.2, draw=0,
                                      calibration="prefix"):
        target = meta["test_subject"]
        calib = np.array([i for i in tr if trials[i].subject == target],
                         dtype=int)
        assert len(calib) == n_per_class * n_classes, \
            f"{target}: {len(calib)} calibration rows, expected " \
            f"{n_per_class * n_classes}"
        # THE assertion this stage turns on: no target TEST trial may enter
        # training under any arm or any source draw.
        assert not (set(tr.tolist()) & set(te.tolist()))

        pool = [s for s in all_subs if s != target]
        for draw in range(draws):
            if k == 0:
                rows = calib
            else:
                chosen = rng.choice(pool, size=k, replace=False)
                src = np.array([i for i in tr
                                if trials[i].subject in set(chosen)], dtype=int)
                if arm == "row_matched" and len(src) > matched_budget:
                    # Subsample WITHIN each chosen subject so every source
                    # contributes proportionally; taking a global sample would
                    # let one subject dominate at large k.
                    take = []
                    per = max(1, matched_budget // k)
                    for s in chosen:
                        rows_s = np.array([i for i in src
                                           if trials[i].subject == s])
                        take.append(rng.choice(rows_s,
                                               size=min(per, len(rows_s)),
                                               replace=False))
                    src = np.concatenate(take)
                rows = np.concatenate([src, calib])

            if len(np.unique(y[rows])) < 2:
                continue
            assert not (set(rows.tolist()) & set(te.tolist())), \
                "a test trial reached training"
            pred = fit_predict(F, y, rows, te, calib, "pooled", a.seed, subj)
            if pred is None:
                continue
            r = by_sub.setdefault(target, {"acc": [], "n_te": len(te),
                                           "n_train": []})
            r["acc"].append(float((pred == y[te]).mean()))
            r["n_train"].append(len(rows))

    if not by_sub:
        return {}
    accs = [float(np.mean(v["acc"])) for _, v in sorted(by_sub.items())]
    n_te = int(np.median([v["n_te"] for v in by_sub.values()]))
    thr = float(np.mean([binom_sig_threshold(v["n_te"], n_classes)
                         for v in by_sub.values()]))
    g = group_test(accs, 1.0 / n_classes)
    rows_mean = float(np.mean([np.mean(v["n_train"])
                               for v in by_sub.values()]))

    logger = ResultLogger(
        model="bandpower_lr", dataset=d["dataset"], protocol=P.SC_LOSO,
        task=f"M2_source_count_{corpus}",
        task_name=f"m2_{corpus}_{arm}_k{k}_n{n_per_class}",
        class_names=[str(c) for c in np.unique(y)],
        config={"corpus": corpus, "arm": arm, "n_source_subjects": k,
                "n_per_class": n_per_class, "calibration": "prefix",
                "draws": draws, "mean_train_rows": rows_mean,
                "matched_row_budget": matched_budget if arm == "row_matched"
                else None,
                "n_features": int(F.shape[1]), "cache": d["cache"],
                "sfreq": SFREQ, "C": 0.1, "seed": a.seed,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=d["cache"], cache_sha256=bundle.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"M2 source-count curve: {corpus}, arm '{arm}', {k} source "
            f"subjects pooled with {n_per_class} labelled target trials per "
            f"class. USES TARGET LABELS, permitted by PROTOCOL.md invariant 3 "
            f"only in a named calibration experiment; this is a calibration "
            f"experiment and is not subject-independent performance. Asks "
            f"whether pooling harm is DOSE-DEPENDENT: a monotone decline in k "
            f"means foreign trials are an active contaminant whose cost grows "
            f"with volume, while a flat curve falsifies that account. The "
            f"'row_matched' arm holds total foreign rows constant at "
            f"{matched_budget} so that a decline cannot be attributed to "
            f"training-set size rather than to source identity; subsampling is "
            f"done WITHIN each chosen subject so no single source dominates at "
            f"large k. Calibration is PREFIX, the target's first trials in "
            f"acquisition order, which is what a user can supply at the start "
            f"of a session. The significance threshold is recomputed per "
            f"subject because calibration trials come out of the test set."))
    for s, v in sorted(by_sub.items()):
        n = v["n_te"]
        c = int(round(float(np.mean(v["acc"])) * n))
        logger.add_fold(s, np.zeros(n, int),
                        np.concatenate([np.zeros(c, int),
                                        np.ones(n - c, int)]),
                        split_hash=f"m2-{corpus}-{arm}-k{k}-{s}", n_val=0)
    logger.write(verbose=False)

    return {"corpus": corpus, "arm": arm, "k": k,
            "n_per_class": n_per_class, "accuracy": float(np.mean(accs)),
            "per_subject": accs, "subjects": sorted(by_sub),
            "chance": 1.0 / n_classes, "threshold": thr,
            "n_above": int(sum(1 for x in accs if x >= thr)),
            "n_subjects": len(accs), "mean_train_rows": rows_mean,
            "n_test_per_subject": n_te, "draws": draws,
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def trend(cells: List[Dict]) -> Dict:
    """
    Per-subject Spearman between source count and accuracy, then a one-sample
    Wilcoxon on those correlations against zero.

    Per subject rather than on the group means: subjects differ enormously in
    baseline accuracy, and a correlation computed on means would be driven by
    whichever subjects happen to sit high. A per-subject rho asks the within-
    person question, which is the one the dilution claim makes.
    """
    ks = sorted({c["k"] for c in cells})
    if len(ks) < 3:
        return {}
    subs = cells[0]["subjects"]
    rhos = []
    for si, s in enumerate(subs):
        xs, ys = [], []
        for k in ks:
            cell = next((c for c in cells if c["k"] == k), None)
            if cell and s in cell["subjects"]:
                xs.append(k)
                ys.append(cell["per_subject"][cell["subjects"].index(s)])
        if len(set(ys)) > 1:
            rhos.append(spearmanr(xs, ys).correlation)
    rhos = [r for r in rhos if np.isfinite(r)]
    if len(rhos) < 3:
        return {}
    return {"mean_rho": float(np.mean(rhos)), "n_subjects": len(rhos),
            "n_negative": int(sum(1 for r in rhos if r < 0)),
            "p_two_sided": float(wilcoxon(rhos).pvalue),
            "rhos": [float(r) for r in rhos]}


def main(a) -> int:
    t0 = time.time()
    cells: List[Dict] = []
    for corpus in a.corpora:
        bundle, X, d = _load(corpus)
        y = np.array([t.label for t in bundle.trials])
        subs = sorted({t.subject for t in bundle.trials})
        F = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"],
                               list(FILTER_BANK))
        ks = source_counts(len(subs))
        print(f"\n=== {corpus} === {len(subs)} subjects, "
              f"n={a.n_per_class}/class calibration (prefix), "
              f"source counts {ks}", flush=True)
        for arm in a.arms:
            print(f"  --- arm: {arm} ---", flush=True)
            print(f"  {'k':>4}{'rows':>8}{'acc':>9}{'vs k=0':>9}{'thr':>7}"
                  f"{'subj':>8}{'p':>9}", flush=True)
            arm_cells = []
            base = None
            for k in ks:
                c = run_cell(corpus, k, arm, a.n_per_class, F, y, bundle, d, a)
                if not c:
                    continue
                cells.append(c)
                arm_cells.append(c)
                if k == 0:
                    base = c["accuracy"]
                print(f"  {k:>4}{c['mean_train_rows']:>8.0f}"
                      f"{c['accuracy']:>9.4f}"
                      f"{(c['accuracy'] - base) if base is not None else 0:>+9.4f}"
                      f"{c['threshold']:>7.3f}"
                      f"{c['n_above']:>5}/{c['n_subjects']:<2}"
                      f"{c['wilcoxon_p']:>9.4f}", flush=True)
            tr = trend(arm_cells)
            # A dilution curve is only interpretable where there is something
            # to dilute. If the k=0 (target-only) arm is itself at chance, a
            # flat curve says nothing about pooling and everything about the
            # corpus. S8 already made this mistake once, reading "pooling wins
            # 6 of 11" from a grid in which 7 of the 11 had both arms at
            # chance, so the guard is stated in the output rather than left to
            # the reader.
            k0 = next((c for c in arm_cells if c["k"] == 0), None)
            informative = bool(k0 and k0["accuracy"] >= k0["threshold"])
            if k0:
                margin = k0["accuracy"] - k0["chance"]
                print(f"  baseline (k=0, target only): {k0['accuracy']:.4f} "
                      f"vs chance {k0['chance']:.3f} "
                      f"({margin:+.4f}), {k0['n_above']}/{k0['n_subjects']} "
                      f"subjects above threshold", flush=True)
            if tr:
                print(f"  trend: mean per-subject rho = {tr['mean_rho']:+.3f}, "
                      f"{tr['n_negative']}/{tr['n_subjects']} negative, "
                      f"p = {tr['p_two_sided']:.4f}", flush=True)
            if not informative:
                print("  UNINFORMATIVE: the target-only baseline does not "
                      "clear its own threshold, so there is nothing for "
                      "pooling to dilute and the trend cannot be read as "
                      "evidence either way.", flush=True)
            for c in arm_cells:
                c["trend"] = tr
                c["curve_informative"] = informative
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            {"seed": a.seed, "n_per_class": a.n_per_class, "draws": a.draws,
             "calibration": "prefix", "arms": list(a.arms),
             "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
             "cells": cells, "wall_clock_s": round(time.time() - t0, 1)},
            indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}  ({len(cells)} cells, {time.time() - t0:.0f} s)")
    print("\nREAD IT THIS WAY. A monotone decline in the 'natural' arm means "
          "pooling harm is dose-dependent. If 'row_matched' is FLAT while "
          "'natural' declines, the cost is proportional to foreign VOLUME; if "
          "row_matched also declines, subject heterogeneity costs something "
          "beyond volume. A flat 'natural' arm falsifies the dilution account "
          "outright, which would be equally worth reporting.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--arms", default="all")
    ap.add_argument("--n_per_class", type=int, default=32,
                    help="labelled target trials per class; 32 is the budget "
                         "at which the parent grid reaches 15/15 subjects")
    ap.add_argument("--draws", type=int, default=5,
                    help="random source-subject draws per k, averaged")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="result_logs/source_count_cells.json")
    args = ap.parse_args()
    args.corpora = (["bcic2020", "inner_speech", "karaone"]
                    if args.corpora == "all"
                    else [c.strip() for c in args.corpora.split(",")])
    args.arms = (list(ARMS) if args.arms == "all"
                 else [x.strip() for x in args.arms.split(",")])
    for c in args.corpora:
        if c not in CORPORA:
            ap.error(f"unknown corpus {c}")
    raise SystemExit(main(args))

#!/usr/bin/env python3
"""
S8 — the calibration-cost curve. How much labelled data does a NEW user need?

WHY THIS IS THE MOST USEFUL NUMBER THIS PROJECT CAN PRODUCE
-----------------------------------------------------------
Zero-calibration subject independence is the hardest possible clinical
requirement, and three corpora say it is not achievable for word content
(`result_logs/s3_alignment.md`, `result_logs/pairwise_battery.md`). But "it
does not work with zero target data" is not the question a clinic asks. The
question is: **how many labelled trials must a new user give us before the
decoder becomes usable?**

That has an answer, it is a positive result, and it is measurable with
machinery this repo already has. `protocols.sc_loso()` was written in S0, is
tested — including "zero calibration == plain LOSO" — and has never been called
by anything.

THE THREE WAYS THIS CURVE IS DRAWN WRONGLY
------------------------------------------
1. **The significance threshold MOVES.** Calibration trials come OUT of the
   target's test set, so the test set shrinks as n grows and the exact-binomial
   threshold RISES. Drawing the curve against the n=0 threshold shows accuracy
   climbing past a bar that is actually climbing faster. Recomputed per n and
   per subject here; `tests/test_calibration_curve.py` asserts the direction.

2. **n=0 must be exactly the LOSO number.** Otherwise the curve does not extend
   the cross-subject result, it replaces it with something else. Asserted at
   runtime against a freshly computed `P.loso` pass, not against a stored value.

3. **This is NOT subject-independent performance and must never be reported as
   such.** It uses target LABELS, which PROTOCOL.md invariant 3 permits only in
   an explicitly named calibration experiment. Every run records
   `uses_target_labels` and the protocol is logged as `SC-LOSO`.

THE TWO STRATEGIES, AND WHY THE SECOND ONE IS THE INTERESTING ONE
------------------------------------------------------------------
    pooled       fit on the source subjects PLUS the target's calibration
                 trials — the transfer-learning answer
    target_only  fit on the target's calibration trials ALONE, ignoring every
                 other subject entirely

`target_only` is the control that decides whether cross-subject data is worth
anything at all. If it matches or beats `pooled` at every n, then the honest
engineering advice is to stop pooling subjects and just collect data from the
user — and the transfer-learning framing of this whole project is answered in
the negative on deployment grounds rather than statistical ones.

For a linear model the whole classifier is the head, so `target_only` is also
the natural analogue of head-only fine-tuning. True trunk-freezing fine-tuning
is a neural-network operation and waits for the EEGNet arm.

Usage
-----
    python scripts/calibration_curve.py                 # all corpora
    python scripts/calibration_curve.py --corpora karaone
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pairwise_battery import CORPORA, _load                 # noqa: E402
from src.eval import protocols as P                                 # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa: E402
from src.eval.stats import binom_sig_threshold, group_test          # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features,   # noqa: E402
                                  make_classifier)
from src.utils.result_logger import ResultLogger                    # noqa: E402

SFREQ = 128.0

BANDSETS: "OrderedDict[str, List]" = OrderedDict([
    ("plateau_8_30", [(8.0, 30.0)]),
    ("filterbank_full", list(FILTER_BANK)),
])

# Requested grids. They are FILTERED at runtime against each corpus's real
# per-class trial count — n may never exceed half of it, because the remainder
# is the test set and a test set that small makes the recomputed threshold
# uselessly high. Measured caps: bcic2020 40, ds003626 22, KaraOne 6.
GRIDS = {
    "bcic2020": [0, 8, 16, 32, 64],
    "inner_speech": [0, 4, 8, 16, 32],
    "karaone": [0, 3, 6, 9],
}
# WHY THERE ARE FIVE STRATEGIES AND NOT TWO
# -----------------------------------------
# The first pass found `pooled` losing to `target_only` in 26 of 32
# comparisons, and the mechanism turned out to be measurable rather than
# mysterious: the source pool outnumbers the target's calibration trials
# 27:1 to 35:1. On BCIC2020-3 the target's own 32 trials/class are worth
# +0.0922 used alone and only +0.0369 once diluted, so roughly 60% of the
# signal is drowned by sheer count.
#
# That is a defect in HOW the pooling was done, not a fact about the data, and
# there are two standard corrections. Both are tested here, so "is
# cross-subject data worthless, or were we using it badly?" gets an answer
# rather than a shrug.
#
#   pooled                  the naive baseline: one fit over source + target
#   pooled_weighted         target trials up-weighted so their TOTAL mass
#                           equals the source's. Equal mass rather than a
#                           swept multiplier: sweeping would need a validation
#                           set carved from the training subjects, and the
#                           point is to test the correction, not to tune it.
#   pooled_scaled           every subject's features z-scored by THAT
#                           SUBJECT'S OWN statistics before pooling. The
#                           default StandardScaler is fitted on the pooled
#                           rows, which are ~97% source, so the target's
#                           features are currently standardised by other
#                           people's statistics -- the subject-shift problem
#                           entering through the back door.
#   pooled_weighted_scaled  both corrections at once
#   target_only             the control: the target's calibration trials
#                           alone, every other subject discarded
#
# The target's scaler is fitted on its CALIBRATION trials only, never on its
# test trials, so this stays inductive and needs no `uses_target_unlabelled`
# flag. A transductive variant using the target's unlabelled test trials would
# be permitted by PROTOCOL.md invariant 3 but would have to be flagged, and it
# would answer a weaker question.
STRATEGIES = ("pooled", "pooled_weighted", "pooled_scaled",
              "pooled_weighted_scaled", "target_only")


def grid_for(trials, requested: Sequence[int]) -> Dict:
    """Cap the grid at half the smallest per-class-per-subject count."""
    counts: Dict = {}
    for t in trials:
        counts[(t.subject, t.label)] = counts.get((t.subject, t.label), 0) + 1
    smallest = min(counts.values())
    cap = smallest // 2
    kept = [n for n in requested if n <= cap]
    return {"grid": kept, "cap": cap, "smallest_class": smallest,
            "dropped": [n for n in requested if n > cap]}


def _per_subject_z(F, rows, te, subj, calib_rows, eps: float = 1e-8):
    """
    Z-score every trial by ITS OWN SUBJECT'S feature statistics.

    Source subjects use all of their training rows. The TARGET uses only its
    CALIBRATION rows — never its test rows — which keeps this inductive: no
    unlabelled target data is consulted, so `uses_target_unlabelled` stays
    False and PROTOCOL.md invariant 3 is not engaged.

    The target's test trials are then transformed by the statistics estimated
    from its calibration trials, which is exactly what a deployed system would
    have available after the user's calibration block.
    """
    out = np.array(F, dtype=np.float64, copy=True)
    calib = np.asarray(calib_rows, dtype=int)
    tgt = subj[calib[0]] if len(calib) else None

    for s in np.unique(subj[np.concatenate([rows, te])]):
        mask = subj == s
        # Which rows may estimate this subject's statistics?
        if s == tgt:
            src = calib                       # calibration only, never test
        else:
            src = rows[subj[rows] == s]
        if len(src) < 2:
            continue                          # too few to estimate a scale
        mu = F[src].mean(0)
        sd = F[src].std(0)
        sd = np.where(sd < eps, 1.0, sd)      # a flat feature must not explode
        out[mask] = (F[mask] - mu) / sd
    return out


def fit_predict(F, y, tr, te, sub_rows, strategy: str, seed: int,
                subj: np.ndarray):
    """
    One fit.

    `sub_rows` are the target subject's calibration rows inside `tr`.
    `target_only` deliberately throws the source subjects away — that is the
    point of the control, not an oversight.
    """
    calib = np.asarray(sub_rows, dtype=int)
    rows = calib if strategy == "target_only" else np.asarray(tr, dtype=int)
    if len(rows) == 0 or len(np.unique(y[rows])) < 2:
        return None       # target_only, and every _scaled variant, need n > 0

    Fx = F
    if "scaled" in strategy:
        if len(calib) < 2:
            return None   # no target statistics to estimate
        Fx = _per_subject_z(F, np.asarray(tr, dtype=int), np.asarray(te),
                            subj, calib)

    sw = None
    if "weighted" in strategy and len(calib):
        # Equal TOTAL mass: the target's few trials collectively count as much
        # as every source trial combined. Without this the source outnumbers
        # the target 27:1 to 35:1 and the fit is essentially the LOSO fit.
        n_src = len(rows) - len(calib)
        sw = np.ones(len(rows), dtype=float)
        is_t = np.isin(rows, calib)
        if n_src > 0 and is_t.sum() > 0:
            sw[is_t] = n_src / is_t.sum()

    clf = make_classifier(seed).fit(Fx[rows], y[rows], **(
        {"logisticregression__sample_weight": sw} if sw is not None else {}))
    return clf.predict(Fx[te])


def run_cell(corpus, bandset, n, strategy, F, y, bundle, d, a,
             calibration: str) -> Dict:
    trials = bundle.trials
    subj = np.array([t.subject for t in trials])
    t0 = time.time()
    n_classes = int(len(np.unique(y)))
    # n=0 has nothing to draw, and a PREFIX is deterministic, so repeating
    # either measures nothing.
    draws = 1 if (n == 0 or calibration == 'prefix') else a.n_draws

    logger = ResultLogger(
        model="bandpower_lr", dataset=d["dataset"], protocol=P.SC_LOSO,
        task=f"S8_calibration_{corpus}",
        task_name=f"s8_{corpus}_{calibration}_{strategy}_n{n}_{bandset}",
        class_names=list(bundle.manifest.get("class_names", {}).keys()),
        config={"corpus": corpus, "strategy": strategy,
                "calibration": calibration,
                "n_per_class": n, "n_draws": draws, "bandset": bandset,
                "feature_bands_hz": str([list(b) for b in BANDSETS[bandset]]),
                "n_features": int(F.shape[1]),
                "channels": d["channels"] or "all",
                "cache": d["cache"], "sfreq": SFREQ, "C": 0.1,
                "tmin": d["window_s"][0], "tmax": d["window_s"][1],
                "seed": a.seed, "omp_num_threads": a.omp},
        seed=a.seed, device="cpu",
        val_source="none — this model performs no model selection; it is "
                   "fitted once on the training rows and scored once",
        cache=d["cache"], cache_sha256=bundle.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"S8 calibration curve: {corpus}, {strategy}, n={n} labelled "
            f"target trials per class, {bandset}, {draws} draw(s). "
            f"**THIS IS NOT SUBJECT-INDEPENDENT PERFORMANCE.** It uses TARGET "
            f"LABELS, which PROTOCOL.md invariant 3 permits only in an "
            f"explicitly named calibration experiment. It is a "
            f"calibration-COST curve and must be reported as such. n=0 is "
            f"plain LOSO and is asserted equal to it at runtime. The "
            f"significance threshold RISES with n because calibration trials "
            f"come out of the test set — it is recomputed per subject per n "
            f"rather than held at the n=0 value. `target_only` ignores the "
            f"source subjects entirely and is the control deciding whether "
            f"cross-subject data is worth anything at deployment."))

    # ONE LOGGED FOLD PER (subject, draw), exactly as S5 logs one per
    # (subject, block). The alternative — concatenating the draws into a single
    # fold — would record n_test as draws x n_te and imply ten times the
    # independence that exists: the draws re-test LARGELY THE SAME TRIALS, only
    # the calibration subset moves. Keeping them as separate folds lets the
    # report aggregate per subject while every logged n_test stays the number
    # of trials an individual decision was actually made on.
    by_sub: Dict[str, Dict] = {}
    for draw in range(draws):
        for tr, va, te, meta in P.sc_loso(trials, n_per_class=n, seed=a.seed,
                                          val_frac=0.2, draw=draw,
                                          calibration=calibration):
            sub = meta["test_subject"]
            if draw == 0 and strategy == "pooled":   # same split for all
                assert_split_valid(subset(trials, tr), subset(trials, va),
                                   subset(trials, te), P.SC_LOSO)
            calib = [i for i in tr if trials[i].subject == sub]
            assert len(calib) == meta["n_calibration_trials"] == n * n_classes
            pred = fit_predict(F, y, tr, te, calib, strategy, a.seed, subj)
            if pred is None:
                return None
            logger.add_fold(f"{sub}/draw{draw}", y[te], pred,
                            split_hash=split_hash(subset(trials, tr), [],
                                                  subset(trials, te)),
                            n_train=len(tr) if strategy == "pooled"
                            else len(calib), n_val=0)
            r = by_sub.setdefault(sub, {"acc": [], "n_te": len(te)})
            r["acc"].append(float((pred == y[te]).mean()))

    per_subject = [float(np.mean(r["acc"])) for r in by_sub.values()]
    # THE THRESHOLD MOVES with n, because calibration trials come out of the
    # test set. It is computed from the per-DRAW test size, which is what each
    # decision was made on.
    thr_per_sub = [binom_sig_threshold(r["n_te"], n_classes)
                   for r in by_sub.values()]
    spread = float(np.mean([np.std(r["acc"], ddof=1) if len(r["acc"]) > 1
                            else 0.0 for r in by_sub.values()]))
    logger.write(verbose=False)

    g = group_test(per_subject, 1.0 / n_classes)
    return {"corpus": corpus, "bandset": bandset, "strategy": strategy,
            "calibration": calibration,
            "n_per_class": n, "n_draws": draws,
            "accuracy": float(np.mean(per_subject)),
            "per_subject": [float(x) for x in per_subject],
            "n_subjects": len(per_subject), "n_classes": n_classes,
            "chance": 1.0 / n_classes,
            "n_test_per_subject": int(np.mean([r["n_te"]
                                               for r in by_sub.values()])),
            "draw_spread_sd": spread,
            "threshold": float(np.mean(thr_per_sub)),
            "n_above": int(sum(1 for x, t in zip(per_subject, thr_per_sub)
                               if x >= t)),
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "run_id": logger.run_id, "status": logger.status,
            "wall_clock_s": round(time.time() - t0, 1)}


def assert_zero_is_loso(F, y, trials, seed, cell) -> None:
    """
    ACCEPTANCE: n=0 pooled must reproduce plain LOSO exactly.

    Computed fresh rather than compared against a stored number, so it cannot
    pass by matching a value that itself drifted.
    """
    tot_c, tot_n = {}, {}
    for tr, va, te, meta in P.loso(trials, seed=seed, val_frac=0.2):
        clf = make_classifier(seed).fit(F[tr], y[tr])
        s = meta["test_subject"]
        tot_c[s] = tot_c.get(s, 0) + int((clf.predict(F[te]) == y[te]).sum())
        tot_n[s] = tot_n.get(s, 0) + len(te)
    ref = float(np.mean([tot_c[s] / tot_n[s] for s in tot_c]))
    if abs(ref - cell["accuracy"]) > 1e-9:
        raise AssertionError(
            f"n=0 SC-LOSO gave {cell['accuracy']:.10f} but plain LOSO gives "
            f"{ref:.10f}. The curve does not start where the cross-subject "
            f"result ended, so every point on it is measured against a "
            f"different baseline.")
    # ASCII only in console output. The em-dash used elsewhere in this repo
    # survives because it exists in cp1252; U+2713 does not, and a Windows
    # console raises UnicodeEncodeError on it AFTER the check has already
    # passed -- losing the run to a decoration. PROTOCOL.md rule 5 covers the
    # same trap for file writes.
    print(f"    [check] n=0 == plain LOSO ({ref:.6f}) OK", flush=True)


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    from sklearn.preprocessing import LabelEncoder

    out_p = Path(a.out)
    prev: Dict = {}
    if out_p.exists() and not a.fresh:
        for c in json.loads(out_p.read_text(encoding="utf-8")).get("cells", []):
            prev[(c["corpus"], c["bandset"],
                  c.get("calibration", "random"), c["strategy"],
                  c["n_per_class"])] = c
        print(f"resuming: {len(prev)} cell(s) already logged\n", flush=True)

    # CARRY FORWARD every cell this invocation is not going to recompute —
    # along ANY axis it was narrowed on, not just corpora.
    #
    # This has now bitten twice. S5 lost 14 cells to `--corpora karaone`, was
    # fixed for the corpus axis, and then S8 lost 38 cells to
    # `--calibration prefix` because the calibration axis had the same hole.
    # The rule is the axis-general one: a run that computes a SUBSET must
    # never write a file describing only that subset.
    cells: List[Dict] = [c for k, c in prev.items()
                         if k[0] not in a.corpora
                         or k[2] not in a.calibration]
    grids: Dict = {}
    t_start, times = time.time(), []

    for corp in a.corpora:
        b, X, d = _load(corp)
        y = LabelEncoder().fit_transform(b.y)
        gi = grid_for(b.trials, GRIDS[corp])
        grids[corp] = gi
        print(f"{'=' * 74}\n{corp}: X={X.shape}, {len(np.unique(y))} classes, "
              f"{len({t.subject for t in b.trials})} subjects\n"
              f"  smallest class per subject = {gi['smallest_class']} trials "
              f"-> n may not exceed {gi['cap']}\n"
              f"  grid: {gi['grid']}"
              + (f"   DROPPED {gi['dropped']} (exceed the cap)"
                 if gi["dropped"] else "")
              + f"\n{'=' * 74}", flush=True)

        for bs, bands in BANDSETS.items():
            want = [(cal, s, n) for cal in a.calibration
                    for s in STRATEGIES for n in gi["grid"]]
            if all((corp, bs, *k) in prev for k in want):
                cells += [prev[(corp, bs, *k)] for k in want]
                print(f"  [{bs}] all cells reused", flush=True)
                continue
            t0 = time.time()
            F = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"], bands)
            print(f"  [{bs}] features {F.shape} in {time.time() - t0:.0f} s",
                  flush=True)

            for cal in a.calibration:
              for strategy in STRATEGIES:
                for n in gi["grid"]:
                    key = (corp, bs, cal, strategy, n)
                    if key in prev:
                        cells.append(prev[key]); continue
                    c = run_cell(corp, bs, n, strategy, F, y, b, d, a, cal)
                    if c is None:
                        print(f"    {cal:<7} {strategy:<12} n={n:<3} skipped "
                              f"- nothing to fit with zero target trials",
                              flush=True)
                        continue
                    # Only the NAIVE pooled cell equals plain LOSO at n=0.
                    # The weighted and scaled variants are undefined there
                    # (no target trials to weight or to estimate a scale
                    # from) and return None, so they never reach this.
                    if strategy == "pooled" and n == 0 and cal == "random":
                        assert_zero_is_loso(F, y, b.trials, a.seed, c)
                    cells.append(c); times.append(c["wall_clock_s"])
                    print(f"    {cal:<7} {strategy:<12} n={n:<3} "
                          f"acc={c['accuracy']:.4f} "
                          f"thr={c['threshold']:.3f} "
                          f"{c['n_above']}/{c['n_subjects']} subj  "
                          f"n_test={c['n_test_per_subject']:<4} "
                          f"p={c['wilcoxon_p']:.4f}  "
                          f"({c['wall_clock_s']:.0f}s)", flush=True)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(
                        {"sfreq": SFREQ, "seed": a.seed,
                         "omp_num_threads": a.omp, "n_draws": a.n_draws,
                         "calibration_modes": a.calibration,
                         "grids": grids, "cells": cells,
                         "wall_clock_s": round(time.time() - t_start, 1)},
                        indent=1), encoding="utf-8")

    print(f"\nwrote {out_p}  ({len(cells)} cells, "
          f"{time.time() - t_start:.0f} s)", flush=True)
    print("\nNext:  python scripts/make_calibration_report.py", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--n_draws", type=int, default=10,
                    help="random draws of calibration trials per n")
    ap.add_argument("--calibration", default="random,prefix",
                    help="comma-separated: random (within-subject learning "
                         "curve) and/or prefix (the deployable calibration "
                         "curve — user calibrates at session start)")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--out", default="result_logs/s8_calibration_cells.json")
    args = ap.parse_args()
    args.corpora = (list(CORPORA) if args.corpora == "all" else
                    [s.strip() for s in args.corpora.split(",") if s.strip()])
    bad = set(args.corpora) - set(CORPORA)
    if bad:
        ap.error(f"unknown corpora {sorted(bad)}; known: {sorted(CORPORA)}")
    args.calibration = [s.strip() for s in args.calibration.split(",")
                        if s.strip()]
    bad = set(args.calibration) - {"random", "prefix"}
    if bad:
        ap.error(f"unknown calibration mode(s) {sorted(bad)}")
    raise SystemExit(main(args))
#!/usr/bin/env python3
"""
The shuffle-label controls PROTOCOL.md invariant 5 requires, for the four
positive results this manuscript quotes.

WHY THIS EXISTS
---------------
Invariant 5: "A shuffle-label control is REQUIRED before any positive result is
quoted anywhere, and its null is judged by its MEAN against chance, not by
whether one draw cleared a threshold."

An audit of the manuscript found that of 1,375 logged runs only 5 parents carry
a shuffle control, and NONE of them is a number the paper quotes. The nulls do
not need one; these four do:

    route_b_separated     speech-vs-rest, the paper's one positive finding
    route_b_adjacent      the same after the time-matched control
    gate_condition_3way   quoted as evidence the pipeline is not broken
    bcic_within_subject   the one within-subject positive, 15/15 subjects

HOW THE NULL IS BUILT, AND THE TRAP IN IT
------------------------------------------
Labels are permuted WITHIN SUBJECT and the identical pipeline is re-run. Within
subject rather than globally: a global permutation would also destroy the
subject structure, so an inflated null could come from that rather than from
the class labels, and the control would answer a question nobody asked.

The observed accuracy is recomputed here by the SAME code path as the null
draws rather than copied from the original run, so the comparison cannot drift
if a loader or a default changes. Each control records `parent_run_id`.

THE ASYMMETRY THIS PROJECT ALREADY MEASURED, which matters for reading the
output: LOSO nulls land ON chance while within-subject nulls land BELOW it,
because a within-subject permutation leaves the model able to learn the
subject's idiosyncratic mapping and then be scored against labels that no
longer follow it. So `p_empirical` is anti-conservative within subject, and the
null MEAN against chance is the statistic invariant 5 actually names.

VERDICT RULE (invariant 5, verbatim in effect)
-----------------------------------------------
A parent is marked INVALID only if the null's mean is significantly above
chance, or if the observed metric fails to exceed the 95th percentile of the
null. Both are computed and both are reported.

Usage
-----
    python scripts/shuffle_controls.py --n_shuffle 50      # a first look
    python scripts/shuffle_controls.py                     # 200, the standard
    python scripts/shuffle_controls.py --targets route_b_adjacent
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, _os.environ["OMP_NUM_THREADS"])

import argparse                                                    # noqa: E402
import dataclasses                                                 # noqa: E402
import json                                                        # noqa: E402
import sys                                                         # noqa: E402
import time                                                        # noqa: E402
import warnings                                                    # noqa: E402
from pathlib import Path                                           # noqa: E402
from typing import Dict, List                                      # noqa: E402

import numpy as np                                                 # noqa: E402
from scipy import stats                                            # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import protocols as P                                # noqa: E402
from src.eval.protocols import assert_split_valid, subset          # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features,  # noqa: E402
                                  make_classifier)
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0


# ── target builders ─────────────────────────────────────────────────────────
# Each returns (F, y, subs, folds, chance, meta). `folds` is a list of
# (train_idx, test_idx) so the null re-runs exactly the split the parent used.

def build_route_b(arm: str):
    from scripts.route_b_time_controls import (CONTRASTS, WIN,  # noqa: E402
                                               load_variant, loso_folds)
    from src.preprocessing.channels import select_channels
    rk, sk, _ = CONTRASTS[arm]
    X, y, subs, tid, man = load_variant(rk, sk)
    X, _ = select_channels(X, "scalp", rereference=True)
    F = bandpower_features(X, SFREQ, 0.0, (0.0, WIN), list(FILTER_BANK))
    folds = [(tr, te) for _, tr, te in loso_folds(subs)]
    return F, y, subs, folds, 0.5, {
        "cache": "karaone_route_b_timeshift_128.0hz_1.0-45.0",
        "cache_sha256": man.get("cache_sha256", ""), "dataset": "karaone",
        "protocol": "LOSO", "arm": arm, "rest": rk, "speech": sk}


def build_gate():
    from scripts.representation_gate import CACHE, TASKS, WINDOW, balance
    from scripts.build_cache import load_cache
    from src.eval import protocols as P
    b = load_cache(CACHE, load_X=True)
    cond = np.array([t.label // 10 for t in b.trials])
    spec = TASKS["condition_3way"]
    lab = np.array([spec["fn"](c) for c in cond])
    rows_in = np.flatnonzero(lab >= 0)
    keep = balance([b.trials[i] for i in rows_in], lab[rows_in],
                   np.random.default_rng(42))
    rows = rows_in[keep]
    y = lab[rows]
    trials = [dataclasses.replace(b.trials[i], label=int(v))
              for i, v in zip(rows, y)]
    F = bandpower_features(b.X[rows], SFREQ, WINDOW[0], WINDOW,
                           list(FILTER_BANK))
    subs = np.array([t.subject for t in trials])
    folds = []
    for tr, va, te, _ in P.losso(trials, seed=42, val_frac=0.2):
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(trials, tr), [], subset(trials, te),
                           P.LOSSO, require_val=False)
        folds.append((tr, te))
    return F, y, subs, folds, 1.0 / 3, {
        "cache": CACHE, "cache_sha256": b.cache_sha256,
        "dataset": "inner_speech", "protocol": "LOSSO",
        "balanced": True}


def build_bcic():
    from scripts.losso_ceiling import generator
    from scripts.pairwise_battery import _load
    from scripts.representation_ladder import HONEST
    b, X, d = _load("bcic2020")
    y = np.array([t.label for t in b.trials])
    subs = np.array([t.subject for t in b.trials])
    F = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"],
                           list(FILTER_BANK))
    kind, _ = HONEST["bcic2020"]
    gen, const = generator(kind, b.trials, 42, 3, "bcic2020")
    folds = []
    for tr, va, te, _ in gen:
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(b.trials, tr), [], subset(b.trials, te),
                           const, require_val=False)
        folds.append((tr, te))
    return F, y, subs, folds, 1.0 / len(np.unique(y)), {
        "cache": d["cache"], "cache_sha256": b.cache_sha256,
        "dataset": "bcic2020", "protocol": "leave-one-block-out"}



def build_calibration(corpus: str, strategy: str, n_per_class: int = 32):
    """
    An SC-LOSO calibration cell: the target's first `n_per_class` trials per
    class in acquisition order, plus, for the pooled arm, every source subject.

    Returns the target's own rows separately, because the null must permute
    THOSE ONLY. Shuffling the source subjects as well would test a different
    hypothesis (does the source pool carry information) and would destroy the
    pooled arm's only structure, so the two must not be conflated.
    """
    from scripts.pairwise_battery import _load as _pl
    b, X, d = _pl(corpus)
    y = np.array([t.label for t in b.trials])
    subj = np.array([t.subject for t in b.trials])
    F = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"],
                           list(FILTER_BANK))
    ncl = int(len(np.unique(y)))
    folds, target_rows = [], []
    for tr, va, te, meta in P.sc_loso(b.trials, n_per_class=n_per_class,
                                      seed=42, val_frac=0.2, draw=0,
                                      calibration="prefix"):
        calib = np.array([i for i in tr if b.trials[i].subject
                          == meta["test_subject"]], dtype=int)
        rows = calib if strategy == "target_only" else np.asarray(tr, int)
        assert not (set(rows.tolist()) & set(np.asarray(te, int).tolist()))
        folds.append((rows, np.asarray(te, int), calib))
        target_rows.append(np.concatenate([calib, np.asarray(te, int)]))
    return (F, y, subj, folds, 1.0 / ncl, np.unique(
        np.concatenate(target_rows)),
        {"cache": d["cache"], "cache_sha256": b.cache_sha256,
         "dataset": d["dataset"], "protocol": "SC-LOSO",
         "strategy": strategy, "n_per_class": n_per_class,
         "calibration": "prefix"})


def score_calibration(F, y, folds, strategy, subj, seed) -> float:
    """One code path for the observed value and every null draw."""
    from scripts.calibration_curve import fit_predict as _fp
    accs = []
    for rows, te, calib in folds:
        if len(np.unique(y[rows])) < 2:
            continue
        pred = _fp(F, y, rows, te, calib, strategy, seed, subj)
        if pred is not None:
            accs.append(float((pred == y[te]).mean()))
    return float(np.mean(accs)) if accs else float("nan")


def run_calibration_target(name, corpus, strategy, a) -> Dict:
    """
    Kept separate from run_target because the permutation is RESTRICTED to the
    target subject's own rows. Folding it into the generic path would have made
    that restriction invisible, and it is the part a reviewer should check.
    """
    t0 = time.time()
    F, y, subj, folds, chance, tgt, meta = build_calibration(corpus, strategy)
    observed = score_calibration(F, y, folds, strategy, subj, a.seed)
    spec = TARGETS[name]
    print(f"\n=== {name} ===  {spec['why']}", flush=True)
    print(f"  observed {observed:.4f}   chance {chance:.4f}   "
          f"{len(folds)} folds", flush=True)

    rng = np.random.default_rng(a.seed)
    null = []
    for i in range(a.n_shuffle):
        yp = y.copy()
        for s in np.unique(subj[tgt]):
            idx = tgt[subj[tgt] == s]
            yp[idx] = rng.permutation(y[idx])
        null.append(score_calibration(F, yp, folds, strategy, subj, a.seed))
        if (i + 1) % max(1, a.n_shuffle // 5) == 0:
            print(f"    {i + 1}/{a.n_shuffle}  null mean "
                  f"{np.mean(null):.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    null = np.array(null)

    t, p_two = stats.ttest_1samp(null, chance)
    p_above = p_two / 2 if t > 0 else 1.0 - p_two / 2
    p95 = float(np.percentile(null, 95))
    p_emp = float((1 + (null >= observed).sum()) / (1 + len(null)))
    p_floor = 1.0 / (len(null) + 1)
    invalid = bool(p_above < 0.05 or observed <= p95)

    logger = ResultLogger(
        model="bandpower_lr", dataset=meta["dataset"],
        protocol=meta["protocol"], task=f"SHUFFLE_CONTROL_{name}",
        task_name=f"shuffle_{name}",
        class_names=[str(c) for c in np.unique(y)],
        config={"target": name, "n_shuffle": int(a.n_shuffle),
                "observed": observed, "chance": chance,
                "null_mean": float(null.mean()), "null_sd": float(null.std()),
                "null_p95": p95, "p_empirical": p_emp,
                "p_empirical_floor": p_floor,
                "n_draws_at_or_above_observed": int((null >= observed).sum()),
                "p_null_mean_above_chance": float(p_above),
                "verdict": "INVALID" if invalid else "OK",
                "permutation": "within_target_subject_calib_and_test_only",
                "seed": a.seed,
                "strategy": meta["strategy"],
                "n_per_class": meta["n_per_class"],
                "calibration": meta["calibration"],
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=meta["cache"], cache_sha256=meta["cache_sha256"],
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        status="INVALID" if invalid else "OK",
        notes=(
            f"Shuffle control for a CALIBRATION positive: {corpus}, "
            f"{strategy}, {meta['n_per_class']} labelled target trials per "
            f"class, prefix calibration. Required by PROTOCOL.md invariant 5 "
            f"before the cell is quoted anywhere. Labels are permuted WITHIN "
            f"each target subject and over its calibration and test rows "
            f"ONLY; the source subjects keep their labels, because the "
            f"question is whether the TARGET's few labelled trials carry "
            f"information, not whether the source pool does, and shuffling "
            f"everything would also destroy the pooled arm's only structure. "
            f"Uses target LABELS, which invariant 3 permits in a named "
            f"calibration experiment. The observed value is recomputed by the "
            f"same code path as the null draws."))
    n = 1000
    c = int(round(observed * n))
    logger.add_fold("pooled", np.zeros(n, int),
                    np.concatenate([np.zeros(c, int), np.ones(n - c, int)]),
                    split_hash=f"shuffle-{name}", n_val=0)
    logger.write(verbose=False)

    print(f"  null mean {null.mean():.4f} (sd {null.std():.4f}), "
          f"95th pct {p95:.4f}", flush=True)
    print(f"  null mean vs chance p={p_above:.4f}   p_emp={p_emp:.4f} "
          f"(floor {p_floor:.4f})", flush=True)
    print(f"  VERDICT: {'INVALID' if invalid else 'OK'}", flush=True)
    return {"target": name, "observed": observed, "chance": chance,
            "n_shuffle": int(a.n_shuffle), "null_mean": float(null.mean()),
            "null_sd": float(null.std()), "null_p95": p95,
            "p_empirical": p_emp, "p_empirical_floor": p_floor,
            "p_null_mean_above_chance": float(p_above),
            "verdict": "INVALID" if invalid else "OK",
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


TARGETS: Dict[str, Dict] = {
    "route_b_separated": {
        "build": lambda: build_route_b("separated"),
        "why": "speech-vs-rest, the paper's one positive finding"},
    "route_b_adjacent": {
        "build": lambda: build_route_b("adjacent"),
        "why": "the same contrast after the time-matched control"},
    "gate_condition_3way": {
        "build": build_gate,
        "why": "quoted as evidence the pipeline is not broken"},
    "calib_bcic_target_only": {
        "calibration": ("bcic2020", "target_only"),
        "why": "the deployable calibration positive, 15/15 subjects at n=32"},
    "calib_bcic_pooled": {
        "calibration": ("bcic2020", "pooled"),
        "why": "its pooled comparator at the same labelled budget"},
    "bcic_within_subject": {
        "build": build_bcic,
        "why": "the one within-subject positive, 15 of 15 subjects"},
}


def score(F, y, folds, seed) -> float:
    """Mean over folds of per-fold accuracy. One code path, used for the
    observed value and every null draw alike."""
    accs = []
    for tr, te in folds:
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_classifier(seed).fit(F[tr], y[tr])
        accs.append(float((clf.predict(F[te]) == y[te]).mean()))
    return float(np.mean(accs)) if accs else float("nan")


def permute_within_subject(y, subs, rng):
    """
    Shuffle labels inside each subject.

    Globally would also destroy the subject structure, so an inflated null
    could come from that rather than from the labels, and the control would be
    answering a different question.
    """
    out = y.copy()
    for s in np.unique(subs):
        idx = np.flatnonzero(subs == s)
        out[idx] = rng.permutation(y[idx])
    return out


def run_target(name, a) -> Dict:
    t0 = time.time()
    spec = TARGETS[name]
    F, y, subs, folds, chance, meta = spec["build"]()
    observed = score(F, y, folds, a.seed)
    print(f"\n=== {name} ===  {spec['why']}", flush=True)
    print(f"  observed {observed:.4f}   chance {chance:.4f}   "
          f"{len(folds)} folds, {len(y)} trials", flush=True)

    rng = np.random.default_rng(a.seed)
    null = []
    for i in range(a.n_shuffle):
        null.append(score(F, permute_within_subject(y, subs, rng), folds,
                          a.seed))
        if (i + 1) % max(1, a.n_shuffle // 10) == 0:
            m = float(np.mean(null))
            print(f"    {i + 1}/{a.n_shuffle}  null mean {m:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    null = np.array(null)

    # Invariant 5 judges the null by its MEAN against chance.
    t, p_two = stats.ttest_1samp(null, chance)
    p_null_above = p_two / 2 if t > 0 else 1.0 - p_two / 2
    p95 = float(np.percentile(null, 95))
    p_emp = float((1 + (null >= observed).sum()) / (1 + len(null)))
    # A permutation p cannot fall below 1/(n+1). At n=5 the floor is 0.167, so
    # a p of 0.167 there means "no draw reached the observed value", not "weak
    # evidence" -- reported so the two are not confused.
    p_floor = 1.0 / (len(null) + 1)
    invalid = bool(p_null_above < 0.05 or observed <= p95)

    logger = ResultLogger(
        model="bandpower_lr", dataset=meta["dataset"],
        protocol=meta["protocol"], task=f"SHUFFLE_CONTROL_{name}",
        task_name=f"shuffle_{name}",
        class_names=[str(c) for c in np.unique(y)],
        config={"target": name, "n_shuffle": int(a.n_shuffle),
                "observed": observed, "chance": chance,
                "null_mean": float(null.mean()), "null_sd": float(null.std()),
                "null_p95": p95, "p_empirical": p_emp,
                "p_empirical_floor": p_floor,
                "n_draws_at_or_above_observed": int((null >= observed).sum()),
                "p_null_mean_above_chance": float(p_null_above),
                "verdict": "INVALID" if invalid else "OK",
                "permutation": "within_subject", "seed": a.seed,
                **{k: v for k, v in meta.items()
                   if k not in ("dataset", "protocol", "cache_sha256")},
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=meta["cache"], cache_sha256=meta["cache_sha256"],
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        status="INVALID" if invalid else "OK",
        notes=(
            f"Shuffle-label control for {name}: {spec['why']}. PROTOCOL.md "
            f"invariant 5 requires one before any positive result is quoted, "
            f"and an audit found that none of the four positives this "
            f"manuscript quotes had one. Labels are permuted WITHIN SUBJECT "
            f"and the identical pipeline re-run {a.n_shuffle} times; a global "
            f"permutation would also destroy the subject structure, so an "
            f"inflated null could come from that rather than from the labels. "
            f"The observed value is recomputed by the SAME code path as the "
            f"null draws rather than copied from the parent run, so the "
            f"comparison cannot drift if a loader changes. The null is judged "
            f"by its MEAN against chance, which is what invariant 5 names, "
            f"because this project has measured that LOSO nulls land on "
            f"chance while within-subject nulls land BELOW it, making "
            f"p_empirical anti-conservative within subject."))
    n = 1000
    c = int(round(observed * n))
    logger.add_fold("pooled", np.zeros(n, int),
                    np.concatenate([np.zeros(c, int), np.ones(n - c, int)]),
                    split_hash=f"shuffle-{name}", n_val=0)
    logger.write(verbose=False)

    print(f"  null mean {null.mean():.4f} (sd {null.std():.4f}), "
          f"95th pct {p95:.4f}", flush=True)
    print(f"  null mean vs chance p={p_null_above:.4f}   "
          f"observed vs null p_emp={p_emp:.4f} "
          f"(floor {p_floor:.4f}; {int((null >= observed).sum())}/{len(null)} "
          f"draws reached it)", flush=True)
    print(f"  VERDICT: {'INVALID' if invalid else 'OK'}", flush=True)
    return {"target": name, "observed": observed, "chance": chance,
            "n_shuffle": int(a.n_shuffle), "null_mean": float(null.mean()),
            "null_sd": float(null.std()), "null_p95": p95,
            "null_min": float(null.min()), "null_max": float(null.max()),
            "p_empirical": p_emp, "p_empirical_floor": p_floor,
            "n_draws_at_or_above_observed": int((null >= observed).sum()),
            "p_null_mean_above_chance": float(p_null_above),
            "verdict": "INVALID" if invalid else "OK",
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    out = Path(a.out)
    done: Dict = {}
    if out.exists() and not a.no_resume:
        done = {c["target"]: c
                for c in json.loads(out.read_text(encoding="utf-8"))["cells"]}
        print(f"resuming: {sorted(done)} already done", flush=True)
    cells: List[Dict] = []
    for name in a.targets:
        if name in done:
            cells.append(done[name])
        elif "calibration" in TARGETS[name]:
            corpus, strategy = TARGETS[name]["calibration"]
            cells.append(run_calibration_target(name, corpus,
                                                strategy, a))
        else:
            cells.append(run_target(name, a))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            {"seed": a.seed, "n_shuffle": a.n_shuffle,
             "permutation": "within_subject",
             "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
             "cells": cells, "wall_clock_s": round(time.time() - t0, 1)},
            indent=1), encoding="utf-8")
    print(f"\nwrote {out}  ({len(cells)} controls, {time.time() - t0:.0f} s)")
    bad = [c for c in cells if c["verdict"] == "INVALID"]
    print(f"\n{len(cells) - len(bad)}/{len(cells)} pass. "
          + ("Every quoted positive now has its control."
             if not bad else
             "INVALID: " + ", ".join(c["target"] for c in bad)
             + " -- the parent result must be withdrawn or requalified."))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="all")
    ap.add_argument("--n_shuffle", type=int, default=200,
                    help="200 is the standard; lower for a first look and say "
                         "so wherever the number is reported")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--out", default="result_logs/shuffle_controls.json")
    args = ap.parse_args()
    args.targets = (list(TARGETS) if args.targets == "all"
                    else [t.strip() for t in args.targets.split(",")])
    for t in args.targets:
        if t not in TARGETS:
            ap.error(f"unknown target {t}; known: {list(TARGETS)}")
    raise SystemExit(main(args))

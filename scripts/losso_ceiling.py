#!/usr/bin/env python3
"""
S5 — the HONEST within-subject ceiling, and the generalization gap.

THE PROBLEM THIS FIXES
----------------------
Every within-subject number in this project is a stratified 5-fold over a
subject's POOLED trials, which puts trials sharing electrode placement,
impedance, drift and arousal on both sides of the split. So the 5-fold figure is
an OPTIMISTIC ceiling, and the generalization gap the project reports (5-fold
minus LOSO) is overstated at the within-subject end.

WHAT THIS RUNS
--------------
Every available protocol on the SAME features, in one pass, so the gaps are
exactly comparable rather than assembled from historical runs with different
feature sets:

    within_subject_kfold   the optimistic ceiling (pools sessions/blocks)
    losso / block          the honest ceiling — see below, it differs by corpus
    loso                   cross-subject

WHAT `session` MEANS IS NOT THE SAME ON EVERY CORPUS
-----------------------------------------------------
The first version of this script hardcoded BCIC2020-3 as single-session and
crashed on the real data. The three corpora differ, and the difference is
scientific rather than cosmetic:

  ds003626    three GENUINE recording sessions per subject (80/80/40 trials).
              Leave-one-session-out is available and is the strongest control.

  BCIC2020-3  three separate RUNS which are also the competition's 300/50/50
              train/val/test partition — not three recording days. Holding one
              out is a real recording discontinuity and worth reporting, but the
              fold supplying 300 of the 400 test trials trains on only 100 while
              the other two train on 350. So a BALANCED block split is run
              beside it, never instead of it, and the run-level result is
              labelled `leave-one-run-out`, never LOSSO.

  KaraOne     one session per subject. Block split only.

The block split cuts contiguous runs of `trial_index`, i.e. acquisition order.
It controls within-session drift but NOT electrode placement, so it is a weaker
control than a true session hold-out and is labelled `leave-one-block-out`
everywhere.

WHY IT MATTERS BEYOND THE CEILING
---------------------------------
S2B's ordering gate asserts `within-subject > LOSO`. It cannot run against a
session-leaky within-subject number without begging the question, and
BCIC2020-3 — where this project's one unresolved within-subject positive lives —
is exactly the corpus whose 5-fold figure S18 showed to be exposed to run-order
structure.

Usage
-----
    python scripts/losso_ceiling.py                    # all corpora, ~15 min
    python scripts/losso_ceiling.py --n_shuffle 50     # with empirical nulls
    python scripts/losso_ceiling.py --corpora bcic2020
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

# THE HONEST CEILING IS NOT THE SAME PROTOCOL ON EVERY CORPUS, and the first
# version of this file hardcoded it wrongly. What the `session` axis MEANS
# differs, and conflating the three would be a reporting error rather than a
# bug — so each corpus declares what its sessions are and what may be run.
#
#   ds003626      3 genuine recording sessions (80/80/40)  -> true LOSSO
#   BCIC2020-3    3 separate RUNS that are also the competition's 300/50/50
#                 train/val/test partition. Holding one out is a real recording
#                 discontinuity, so it is worth running -- but the fold that
#                 supplies 300 of the 400 test trials trains on only 100, while
#                 the other two train on 350. So the balanced block split is run
#                 BESIDE it, never instead of it.
#   KaraOne       1 session -> block split only
SESSION_AXIS = {
    "inner_speech": {
        "honest": ["losso"],
        "session_label": "LOSSO (leave-one-session-out)",
        "what_sessions_are": "three genuine recording sessions per subject",
    },
    "bcic2020": {
        "honest": ["losso", "block"],
        "session_label": "leave-one-run-out",
        "what_sessions_are": "three separate runs, which are also the "
                             "competition's 300/50/50 train/val/test split — "
                             "NOT three recording days",
        "block_ignores_sessions": True,
    },
    "karaone": {
        "honest": ["block"],
        "session_label": None,
        "what_sessions_are": "a single session per subject",
    },
}

PROTOCOL_LABEL = {
    "within_subject": "within-subject-5fold",
    "losso": "LOSSO",
    "block": "leave-one-block-out",
    "loso": "LOSO",
}


def protocol_label(corpus: str, kind: str) -> str:
    """`losso` means different things per corpus; the label must say which."""
    if kind == "losso":
        return SESSION_AXIS[corpus]["session_label"] or "LOSSO"
    return PROTOCOL_LABEL[kind]


def protocols_for(corpus: str) -> List[str]:
    return ["within_subject"] + SESSION_AXIS[corpus]["honest"] + ["loso"]


def generator(kind: str, trials, seed: int, n_blocks: int, corpus: str):
    if kind == "within_subject":
        return (P.within_subject_kfold(trials, seed=seed, k=5, val_frac=0.2),
                P.WITHIN_SUBJECT_KFOLD)
    if kind == "losso":
        return P.losso(trials, seed=seed, val_frac=0.2), P.LOSSO
    if kind == "block":
        return (P.leave_one_block_out(
            trials, seed=seed, n_blocks=n_blocks, val_frac=0.2,
            ignore_session_boundaries=bool(
                SESSION_AXIS[corpus].get("block_ignores_sessions"))),
            P.LEAVE_ONE_BLOCK_OUT)
    if kind == "loso":
        return P.loso(trials, seed=seed, val_frac=0.2), P.LOSO
    raise ValueError(kind)


def run_cell(corpus: str, kind: str, bandset: str, F, y, bundle, d, a) -> Dict:
    trials = bundle.trials
    t0 = time.time()

    logger = ResultLogger(
        model="bandpower_lr", dataset=d["dataset"],
        protocol=protocol_label(corpus, kind),
        task=f"S5_ceiling_{corpus}",
        task_name=f"s5_{corpus}_{kind}_{bandset}",
        class_names=list(bundle.manifest.get("class_names", {}).keys()),
        config={"corpus": corpus, "protocol_key": kind, "bandset": bandset,
                "feature_bands_hz": str([list(b) for b in BANDSETS[bandset]]),
                "n_features": int(F.shape[1]),
                "n_channels": int(bundle.X.shape[1]),
                "channels": d["channels"] or "all",
                "n_blocks": a.n_blocks if kind == "block" else None,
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
            f"S5 ceiling: {corpus}, {protocol_label(corpus, kind)}, "
            f"{bandset}. Sessions here are "
            f"{SESSION_AXIS[corpus]['what_sessions_are']}. "
            f"{d['note']}. Every within-subject number in this project until "
            f"now was a stratified 5-fold over POOLED trials, which is "
            f"optimistic: for ds003626 it pools three sessions, and everywhere "
            f"it lets a decoder exploit within-session drift. This runs all "
            f"three protocols on the SAME features so the generalization gap "
            f"is internally consistent instead of assembled from historical "
            f"runs. leave-one-block-out controls DRIFT but not electrode "
            f"placement, so it is a weaker control than LOSSO and is never "
            f"reported as LOSSO. S2B's ordering gate needs this."))

    def score(labels, log):
        gen, const = generator(kind, trials, a.seed, a.n_blocks, corpus)
        by: "OrderedDict[str, Dict]" = OrderedDict()
        for tr, va, te, meta in gen:
            tr = np.concatenate([tr, va])       # no model selection to leak
            if log is not None:                 # asserted once, not 200x
                assert_split_valid(subset(trials, tr), [], subset(trials, te),
                                   const, require_val=False)
            h = (split_hash(subset(trials, tr), [], subset(trials, te))
                 if log is not None else "")
            clf = make_classifier(a.seed).fit(F[tr], labels[tr])
            r = by.setdefault(meta["fold_id"] if kind in ("losso", "block")
                              else meta["test_subject"],
                              {"t": [], "p": [], "h": [], "n": 0})
            r["t"].append(labels[te]); r["p"].append(clf.predict(F[te]))
            r["h"].append(h); r["n"] += len(tr)
        accs = []
        for fid, r in by.items():
            yt, yp = np.concatenate(r["t"]), np.concatenate(r["p"])
            if log is not None:
                m = log.add_fold(fid, yt, yp, split_hash=r["h"][0],
                                 n_train=r["n"], n_val=0)
            else:
                from src.utils.result_logger import fold_metrics
                m = fold_metrics(yt, yp)
            accs.append(m["accuracy"])
        return accs

    per_fold = score(y, logger)

    if a.n_shuffle:
        from src.eval.shuffle_control import run_shuffle_control
        logger.set_shuffle_control(run_shuffle_control(
            lambda perm, i: float(np.mean(score(perm, None))),
            y, [t.subject for t in trials], n_shuffle=a.n_shuffle,
            seed=a.seed, observed=float(np.mean(per_fold)),
            chance=1.0 / len(np.unique(y)), progress=False))

    logger.write(verbose=False)

    ncl = int(len(np.unique(y)))

    # THE UNIT OF ANALYSIS IS THE SUBJECT, AND THE THRESHOLD MUST MATCH IT.
    # Under LOSSO and leave-one-block-out a subject contributes SEVERAL folds,
    # so there are two different n's in play and using the wrong one is silent.
    # A KaraOne block holds ~16 test trials, whose 4-class threshold is 0.500;
    # but the per-subject accuracy pools all of that subject's blocks (~50
    # trials, threshold ~0.38), because a block split partitions the subject's
    # trials and every trial is tested exactly once. Comparing the pooled
    # accuracy against the single-block threshold would understate every
    # subject count without raising anything.
    by_sub: Dict[str, Dict] = {}
    for f in logger.folds:
        sub = str(f["fold_id"]).split("/")[0]
        r = by_sub.setdefault(sub, {"correct": 0.0, "n": 0})
        r["correct"] += float(f["accuracy"]) * int(f["n_test"])
        r["n"] += int(f["n_test"])
    per_subject = [r["correct"] / r["n"] for r in by_sub.values()]
    thr_per_sub = [binom_sig_threshold(r["n"], ncl) for r in by_sub.values()]
    thr = float(np.mean(thr_per_sub))
    n_sub = int(np.mean([r["n"] for r in by_sub.values()]))
    g = group_test(per_subject, 1.0 / ncl)

    return {"corpus": corpus, "protocol": kind,
            "protocol_label": protocol_label(corpus, kind),
            "bandset": bandset,
            # Headline is the SUBJECT-level mean, matching every other table in
            # this project. The fold-level mean is kept beside it because for
            # LOSSO/block the two differ when folds are unequal in size.
            "accuracy": float(np.mean(per_subject)),
            "accuracy_by_fold": float(np.mean(per_fold)),
            "per_fold": [float(x) for x in per_fold],
            "per_subject": [float(x) for x in per_subject],
            "n_folds": len(per_fold), "n_subjects": len(per_subject),
            "n_classes": ncl, "chance": 1.0 / ncl,
            "n_test_per_fold": int(np.mean([f["n_test"]
                                            for f in logger.folds])),
            "n_test_per_subject": n_sub, "threshold": thr,
            "n_above": int(sum(1 for x, t in zip(per_subject, thr_per_sub)
                               if x >= t)),
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "run_id": logger.run_id,
            "shuffle_control": logger.shuffle_control,
            "status": logger.status,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    from sklearn.preprocessing import LabelEncoder

    out_p = Path(a.out)
    done: Dict = {}
    prev: Dict = {}
    if out_p.exists() and not a.fresh:
        for c in json.loads(out_p.read_text(encoding="utf-8")).get("cells", []):
            key = (c["corpus"], c["protocol"], c["bandset"])
            prev[key] = c
            # A cell is only REUSABLE if its null was built at the draw count
            # now being asked for. Matching on "has a control at all" would
            # silently keep a 50-draw null when 200 was requested — which is
            # exactly the re-test path a flagged cell needs. But a cell that is
            # not reusable is still not discardable: see `carried` below.
            sc = c.get("shuffle_control") or {}
            if a.n_shuffle and int(sc.get("n_shuffle", 0)) != a.n_shuffle:
                continue
            done[key] = c
        if done:
            print(f"resuming: {len(done)} cell(s) already logged in {out_p}\n",
                  flush=True)

    plan = [(corp, kind, bs)
            for corp in a.corpora
            for kind in protocols_for(corp)
            for bs in BANDSETS]
    todo = [k for k in plan if k not in done]
    print(f"{len(plan)} cells, {len(todo)} to run "
          f"({len(plan) - len(todo)} reused)\n", flush=True)

    # CARRY FORWARD every cell for a corpus NOT selected this run. Without
    # this, `--corpora karaone` rewrites the file with karaone only and the
    # other 14 cells vanish from the derived record — which is exactly what
    # happened on the first 200-draw re-test. The run JSONs are append-only and
    # were never at risk, but the file the report reads was.
    carried = [c for k, c in prev.items() if k[0] not in a.corpora]
    if carried:
        print(f"carrying forward {len(carried)} cell(s) for "
              f"{sorted({c['corpus'] for c in carried})}\n", flush=True)

    cells: List[Dict] = list(carried)
    t_start, times = time.time(), []
    for corp in a.corpora:
        b, X, d = _load(corp)
        y = LabelEncoder().fit_transform(b.y)
        n_ses = len({t.session for t in b.trials})
        print(f"{'=' * 72}\n{corp}: X={X.shape}, {len(np.unique(y))} classes, "
              f"{len({t.subject for t in b.trials})} subjects, "
              f"{n_ses} session(s)\n"
              f"  sessions are: {SESSION_AXIS[corp]['what_sessions_are']}\n"
              f"  protocols: "
              f"{', '.join(protocol_label(corp, k) for k in protocols_for(corp))}"
              f"\n{'=' * 72}", flush=True)

        for bs, bands in BANDSETS.items():
            keys = [(corp, k, bs) for k in protocols_for(corp)]
            if all(k in done for k in keys):
                cells += [done[k] for k in keys]
                print(f"  [{bs}] all protocols reused", flush=True)
                continue
            t0 = time.time()
            F = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"], bands)
            print(f"  [{bs}] features {F.shape} in {time.time() - t0:.0f} s",
                  flush=True)
            for k in keys:
                if k in done:
                    cells.append(done[k]); continue
                c = run_cell(corp, k[1], bs, F, y, b, d, a)
                cells.append(c)
                times.append(c["wall_clock_s"])
                left = len(todo) - len(times)
                eta = (f"  ETA {left * float(np.mean(times)) / 60:.1f} min"
                       if left > 0 else "  done")
                sc = c.get("shuffle_control")
                print(f"    {c['protocol_label']:<22} acc={c['accuracy']:.4f} "
                      f"thr={c['threshold']:.3f} "
                      f"{c['n_above']}/{c['n_subjects']} subj  "
                      f"p={c['wilcoxon_p']:.4f}"
                      + (f"  null={sc['null_mean']:.4f}" if sc else "")
                      + f"  ({c['wall_clock_s']:.0f}s){eta}", flush=True)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(
                    {"sfreq": SFREQ, "seed": a.seed, "omp_num_threads": a.omp,
                     "n_blocks": a.n_blocks, "n_shuffle": a.n_shuffle,
                     "session_axis": SESSION_AXIS, "cells": cells,
                     "wall_clock_s": round(time.time() - t_start, 1)},
                    indent=1), encoding="utf-8")

    print(f"\nwrote {out_p}  ({len(cells)} cells, "
          f"{time.time() - t_start:.0f} s)", flush=True)
    print("\nNext:  python scripts/make_losso_report.py", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--n_blocks", type=int, default=3,
                    help="contiguous blocks for single-session corpora")
    ap.add_argument("--n_shuffle", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--out", default="result_logs/s5_ceiling_cells.json")
    args = ap.parse_args()
    args.corpora = (list(CORPORA) if args.corpora == "all" else
                    [s.strip() for s in args.corpora.split(",") if s.strip()])
    bad = set(args.corpora) - set(CORPORA)
    if bad:
        ap.error(f"unknown corpora {sorted(bad)}; known: {sorted(CORPORA)}")
    raise SystemExit(main(args))
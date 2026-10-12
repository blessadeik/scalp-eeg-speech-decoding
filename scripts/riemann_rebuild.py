#!/usr/bin/env python3
"""
S9 -- the Riemannian rebuild, run as a ladder against the band-power baseline.

THE ARGUMENT FOR THIS STAGE
----------------------------
Phase 0 eliminated broken machinery. Phase 1 eliminated p >> n -- seven of
twenty rungs survived FDR and every one was a LOSS, with the best
rows-per-feature cell in the grid also the worst-performing.

What Phase 1 also showed is that the class information is weak and DISTRIBUTED
across many channel x band features. But every feature this project has ever
computed is PER-CHANNEL power, which has no cross-channel term at all. A
spatial pattern seen only through its marginals looks exactly like "weak and
distributed". Covariance is that missing term, and it is the largest untested
gap in the representation.

MDM matters specifically at these trial counts: it fits one SPD matrix per
class rather than a coefficient per feature, so it stays well-posed where a
tangent-space linear model does not. KaraOne trains on ~33 rows per fold.

WHAT IS BEING COMPARED
-----------------------
Q0 reproduces the existing `scripts/train_riemann.py` -- full montage, one
wideband, tangent space, which is 8,256 features from ~1,000 trials on
ds003626 -- so the rebuild is measured against what it replaces and not only
against band power. Every rung runs the SAME honest protocol and the SAME
folds as the Phase 1 ladder, so `split_hash` is comparable throughout and the
band-power R0 is a like-for-like reference.

Usage
-----
    python scripts/riemann_rebuild.py
    python scripts/riemann_rebuild.py --corpora karaone --configs Q1_mdm_full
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
from scripts.representation_ladder import HONEST, ROI, roi_index   # noqa: E402
from src.eval.protocols import (assert_split_valid, split_hash,    # noqa: E402
                                subset)
from src.eval.stats import binom_sig_threshold, group_test         # noqa: E402
from src.models.riemann_pipeline import GRID, covariances          # noqa: E402
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0


def run_cell(corpus, cfg_name, C, X, y, bundle, d, a) -> Dict:
    t0 = time.time()
    cfg = GRID[cfg_name]
    kind, s5 = HONEST[corpus]
    trials = bundle.trials
    ncl = len(np.unique(y))
    ridx = roi_index(corpus)
    n_ch = X.shape[1]
    dims = cfg.dims(n_ch, len(ridx) if ridx else None, ncl)

    gen, const = generator(kind, trials, a.seed, a.n_blocks, corpus)
    by: Dict[str, Dict] = {}
    n_train: List[int] = []
    for tr, va, te, meta in gen:
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(trials, tr), [], subset(trials, te), const,
                           require_val=False)
        pred = cfg.fit_predict(C, X, SFREQ, y, tr, te, ridx, n_ch, a.seed)
        n_train.append(len(tr))
        r = by.setdefault(str(meta["fold_id"]).split("/")[0],
                          {"c": 0, "n": 0,
                           "h": split_hash(subset(trials, tr), [],
                                           subset(trials, te))})
        r["c"] += int((pred == y[te]).sum()); r["n"] += len(te)

    rows = float(np.mean(n_train))
    logger = ResultLogger(
        model=f"riemann_{cfg.clf}", dataset=CORPORA[corpus]["dataset"],
        protocol=protocol_label(corpus, kind),
        task=f"S9_{cfg_name}", task_name=f"s9_{corpus}_{cfg_name}",
        class_names=[str(c) for c in np.unique(y)],
        config={"corpus": corpus, "config": cfg_name, "classifier": cfg.clf,
                "reduction": cfg.reduction, "n_components": cfg.n_comp,
                "recenter": cfg.recenter, "n_bands": cfg.n_bands,
                "bands_hz": (None if cfg.bands is None
                             else str([list(b) for b in cfg.bands])),
                "effective_dim": int(dims),
                "effective_dim_meaning": (
                    "free parameters fitted: n_bands*k(k+1)/2 for tangent "
                    "space, n_classes*k(k+1)/2 for MDM (one SPD matrix per "
                    "class), plus a geodesic filter for FgMDM"),
                "n_reduced_channels": int(
                    cfg.n_reduced(n_ch, len(ridx) if ridx else None)),
                "mean_train_rows": rows,
                "rows_per_dim": float(rows / max(dims, 1)),
                "meets_s9_dim_rule": bool(dims < rows / 5),
                "roi": (ROI.get(corpus, (None, None))[1] if cfg.reduction
                        == "roi" else None),
                "cov_estimator": "scm_then_shrink_after_reduction",
                "protocol_key": kind, "cache": d["cache"], "sfreq": SFREQ,
                "n_blocks": a.n_blocks if kind == "block" else None,
                "seed": a.seed,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=d["cache"], cache_sha256=bundle.cache_sha256,
        alignment_mode=("riemannian_recentring_train_fitted" if cfg.recenter
                        else "none"),
        normalization_mode="covariance",
        uses_target_unlabelled=False,
        notes=(
            f"S9 Riemannian rebuild, {cfg_name}: {cfg.why}. Tests whether the "
            f"CROSS-CHANNEL term buys anything band power cannot see -- every "
            f"feature in this project so far has been per-channel power. Same "
            f"honest protocol and same folds as the Phase 1 ladder, whose "
            f"band-power R0 on this corpus is {s5:.4f}. Covariances are SAMPLE "
            f"covariances because the congruence identity cov(WX)=W cov(X) W^T "
            f"holds for SCM and NOT for a shrunk estimator; shrinkage is "
            f"applied after the reduction, at the dimension the classifier "
            f"works in. Spatial PCA is the top-k eigenvectors of the mean "
            f"TRAINING covariance and the re-centring reference is the "
            f"Riemannian mean of TRAINING trials, so no test trial enters any "
            f"fitted quantity. Effective dimension {dims} against {rows:.0f} "
            f"training rows."))
    per, thr = [], []
    for sub, r in by.items():
        per.append(r["c"] / r["n"]); thr.append(binom_sig_threshold(r["n"], ncl))
        logger.add_fold(sub, np.zeros(r["n"], int),
                        np.concatenate([np.zeros(r["c"], int),
                                        np.ones(r["n"] - r["c"], int)]),
                        split_hash=r["h"], n_val=0)
    logger.write(verbose=False)
    g = group_test(per, 1.0 / ncl)
    return {"corpus": corpus, "config": cfg_name, "classifier": cfg.clf,
            "reduction": cfg.reduction, "n_bands": cfg.n_bands,
            "recenter": cfg.recenter, "effective_dim": int(dims),
            "mean_train_rows": rows, "rows_per_dim": float(rows / max(dims, 1)),
            "meets_s9_dim_rule": bool(dims < rows / 5),
            "protocol": kind, "protocol_label": protocol_label(corpus, kind),
            "accuracy": float(np.mean(per)),
            "per_subject": [float(x) for x in per],
            "chance": 1.0 / ncl, "threshold": float(np.mean(thr)),
            "n_above": int(sum(1 for x, t in zip(per, thr) if x >= t)),
            "n_subjects": len(per), "bandpower_r0": s5,
            "vs_bandpower": float(np.mean(per) - s5),
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    out = Path(a.out)
    done: Dict = {}
    if out.exists() and not a.no_resume:
        done = {(c["corpus"], c["config"]): c
                for c in json.loads(out.read_text(encoding="utf-8"))["cells"]}
        print(f"resuming: {len(done)} cells already logged", flush=True)

    cells: List[Dict] = []
    skipped: List[str] = []
    for corpus in a.corpora:
        kind, s5 = HONEST[corpus]
        bundle, X, d = _load(corpus)
        y = np.array([t.label for t in bundle.trials])
        tc = time.time()
        C = covariances(X).astype(np.float32)
        print(f"\n=== {corpus} === {protocol_label(corpus, kind)}  X={X.shape}"
              f"  band-power R0 {s5:.4f}", flush=True)
        print(f"  wideband covariances {C.shape} in {time.time() - tc:.0f}s "
              f"({C.nbytes / 1e6:.0f} MB)", flush=True)
        print(f"{'config':<20}{'clf':>7}{'dim':>6}{'rows':>7}{'r/d':>7}"
              f"{'acc':>9}{'vs BP':>9}{'thr':>7}{'subj':>8}{'p':>9}",
              flush=True)
        for name in a.configs:
            cfg = GRID[name]
            if cfg.reduction == "roi" and corpus not in ROI:
                skipped.append(f"{corpus}/{name}: no ROI module for this cache")
                print(f"{name:<20}  SKIPPED -- no ROI module", flush=True)
                continue
            key = (corpus, name)
            c = done[key] if key in done else run_cell(
                corpus, name, C, X, y, bundle, d, a)
            cells.append(c)
            flag = "" if c["meets_s9_dim_rule"] else "  [dim > n/5]"
            print(f"{name:<20}{c['classifier']:>7}{c['effective_dim']:>6}"
                  f"{c['mean_train_rows']:>7.0f}{c['rows_per_dim']:>7.2f}"
                  f"{c['accuracy']:>9.4f}{c['vs_bandpower']:>+9.4f}"
                  f"{c['threshold']:>7.3f}{c['n_above']:>5}/"
                  f"{c['n_subjects']:<2}{c['wilcoxon_p']:>9.4f}{flag}",
                  flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(
                {"seed": a.seed, "sfreq": SFREQ, "n_blocks": a.n_blocks,
                 "bandpower_r0": {k: v[1] for k, v in HONEST.items()},
                 "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
                 "skipped": skipped, "cells": cells,
                 "wall_clock_s": round(time.time() - t0, 1)},
                indent=1), encoding="utf-8")
        del C
    print(f"\nwrote {out}  ({len(cells)} cells, {time.time() - t0:.0f} s)")
    for s in skipped:
        print(f"  SKIPPED {s}")
    best = max(cells, key=lambda c: c["vs_bandpower"]) if cells else None
    if best:
        print(f"\nbest vs band power: {best['corpus']} {best['config']} "
              f"{best['accuracy']:.4f} ({best['vs_bandpower']:+.4f}), "
              f"{best['n_above']}/{best['n_subjects']} subjects. Paired "
              f"per-subject tests decide this, not the difference of means.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--configs", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_blocks", type=int, default=3)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--out", default="result_logs/riemann_cells.json")
    args = ap.parse_args()
    args.corpora = (list(HONEST) if args.corpora == "all"
                    else [c.strip() for c in args.corpora.split(",")])
    args.configs = (list(GRID) if args.configs == "all"
                    else [c.strip() for c in args.configs.split(",")])
    for c in args.corpora:
        if c not in HONEST:
            ap.error(f"unknown corpus {c}; known: {sorted(HONEST)}")
    for c in args.configs:
        if c not in GRID:
            ap.error(f"unknown config {c}; known: {list(GRID)}")
    raise SystemExit(main(args))

#!/usr/bin/env python3
"""
S7 -- is anything shared across subjects? The decisive experiment.

WHY THIS IS THE GAP
-------------------
The cross-subject claim in this project rests on one family of approach. There
are 761 LOSO runs in `result_logs/` and only 27 apply any alignment; every one
trains on the POOLED remaining subjects. `RESCUE_PLAN_v2` section 4 names the
transfer matrix and RSA as "the decisive experiment" for whether anything is
shared at all, and neither had been built.

The distinction that matters: a pooled decoder failing is consistent with two
very different worlds.

  (i) subjects share a representational geometry, but pooling N-1 of them
      averages incompatible individual mappings into noise -- in which case
      SOURCE SELECTION is the lever and cross-subject decoding is achievable;
  (ii) nothing is shared, in which case no domain-adaptation method can create
      it and the null is a fact about scalp EEG rather than about pooling.

A pooled LOSO number cannot distinguish these. Two analyses can.

1. TRANSFER MATRIX. Train on subject i alone, test on subject j, for every
   ordered pair. The diagonal is within-subject. If some off-diagonal cells
   clear threshold after FDR, subjects form clusters and pooling dilutes them;
   if the whole off-diagonal sits at chance, pooling was never the problem.
   The follow-up is direct: LOSO restricted to the test subject's nearest
   sources, against pooled LOSO over all N-1. If restriction wins, source
   selection is a real and reportable contribution.

2. RSA. Per subject, build a representational dissimilarity matrix over the
   classes from the class-mean covariances -- CLASSIFIER-FREE, so it cannot be
   blamed on any decoder -- and correlate RDMs across subject pairs. The null
   permutes class labels within subject. Shared geometry can exist here even
   where no classifier transfers, and that is precisely world (i).

WHAT WOULD MAKE THIS INVALID, AND THE GUARD
--------------------------------------------
Training on one subject and testing on another means the test subject
contributes NO trials to fitting, which is a stronger guarantee than LOSO
gives. But the covariance RDM is computed per subject over that subject's own
trials, so it must never be used to select anything. It is descriptive only,
and its permutation null is built by shuffling class labels within subject.

Usage
-----
    python scripts/transfer_matrix.py
    python scripts/transfer_matrix.py --corpora bcic2020 --n_perm 2000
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
from scipy.stats import spearmanr                                  # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pairwise_battery import CORPORA, _load                # noqa: E402
from scripts.representation_ladder import HONEST                   # noqa: E402
from src.eval.stats import binom_sig_threshold, fdr_bh             # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features,  # noqa: E402
                                  make_classifier)
from src.models.riemann_pipeline import (DEFAULT_SHRINKAGE,        # noqa: E402
                                         covariances, reduce_cov)
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0


def transfer(F, y, subs, uniq, seed) -> np.ndarray:
    """
    A[i, j] = accuracy training on subject i, testing on subject j.

    The diagonal is left as NaN and filled separately by within-subject CV:
    training and testing a subject on the same trials would be meaningless.
    """
    n = len(uniq)
    A = np.full((n, n), np.nan)
    for i, si in enumerate(uniq):
        tr = np.flatnonzero(subs == si)
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_classifier(seed).fit(F[tr], y[tr])
        for j, sj in enumerate(uniq):
            if i == j:
                continue
            te = np.flatnonzero(subs == sj)
            A[i, j] = float((clf.predict(F[te]) == y[te]).mean())
    return A


def diagonal_within(F, y, subs, uniq, seed) -> np.ndarray:
    """Within-subject 5-fold, for the diagonal only."""
    from sklearn.model_selection import StratifiedKFold
    out = np.full(len(uniq), np.nan)
    for i, s in enumerate(uniq):
        idx = np.flatnonzero(subs == s)
        ys = y[idx]
        if len(idx) < 10 or min(np.bincount(ys)[np.bincount(ys) > 0]) < 5:
            continue
        acc = []
        for tr, te in StratifiedKFold(5, shuffle=True,
                                      random_state=seed).split(idx, ys):
            clf = make_classifier(seed).fit(F[idx[tr]], ys[tr])
            acc.append((clf.predict(F[idx[te]]) == ys[te]).mean())
        out[i] = float(np.mean(acc))
    return out


def class_rdms(X, y, subs, uniq, alpha: float = DEFAULT_SHRINKAGE
               ) -> Dict[str, np.ndarray]:
    """
    Per-subject RDM from Riemannian distances between class-mean covariances.

    Classifier-free by construction, which is the point: it cannot be blamed
    on a decoder, and it can find shared geometry where no decoder transfers.

    THE REGULARISATION IS NOT OPTIONAL. Every cache in this project is common
    average referenced, and a CAR subtracts the channel mean from each channel,
    removing one degree of freedom. Every sample covariance is therefore rank
    n_channels - 1: positive SEMI-definite, never positive definite.
    `mean_riemann` and `distance_riemann` both take a matrix logarithm and
    require strict positive definiteness, so the raw covariance raises
    "Matrices must be positive definite" on the first real corpus.

    `reduce_cov(C, None, alpha)` is reused rather than reimplemented -- it
    applies the same shrinkage and SPD floor that S9's grid runs on, so the
    geometry here is the geometry measured there.
    """
    from pyriemann.utils.distance import distance_riemann
    from pyriemann.utils.mean import mean_riemann
    classes = np.unique(y)
    out = {}
    for s in uniq:
        idx = np.flatnonzero(subs == s)
        means = []
        ok = True
        for c in classes:
            rows = idx[y[idx] == c]
            if len(rows) < 3:
                ok = False
                break
            C = reduce_cov(covariances(X[rows]), None, alpha)
            means.append(mean_riemann(C))
        if not ok:
            continue
        k = len(classes)
        D = np.zeros((k, k))
        for a in range(k):
            for b in range(a + 1, k):
                D[a, b] = D[b, a] = distance_riemann(means[a], means[b])
        out[s] = D
    return out


def rsa(rdms: Dict[str, np.ndarray]) -> Dict:
    """Mean pairwise Spearman correlation between subject RDMs, off-diagonal."""
    subs = sorted(rdms)
    if len(subs) < 3:
        return {}
    k = next(iter(rdms.values())).shape[0]
    # A k-class RDM has k(k-1)/2 off-diagonal entries, and a Spearman
    # correlation of two length-1 vectors is NaN. With k=2 the analysis is not
    # merely weak, it is undefined -- so refuse rather than propagate a NaN
    # into the report as though it were a measurement. All three corpora here
    # have k >= 4; this guards a future binary contrast.
    if k < 3:
        return {"error": f"RSA needs >= 3 classes, got {k}",
                "mean_r": float("nan"), "n_pairs": 0, "subjects": subs}
    iu = np.triu_indices(k, 1)
    vecs = {s: rdms[s][iu] for s in subs}
    rs = [spearmanr(vecs[a], vecs[b]).correlation
          for i, a in enumerate(subs) for b in subs[i + 1:]]
    rs = [r for r in rs if np.isfinite(r)]
    return {"mean_r": float(np.mean(rs)) if rs else float("nan"),
            "n_pairs": len(rs), "subjects": subs,
            "pairwise_r": [float(r) for r in rs]}


def rsa_null(X, y, subs, uniq, observed, n_perm, seed,
             alpha: float = DEFAULT_SHRINKAGE) -> Dict:
    """
    Permute CLASS LABELS WITHIN SUBJECT and rebuild the RDMs.

    Within-subject permutation is what makes the null the right one: it
    destroys the class structure while preserving every subject's own
    covariance scale and channel geometry, so a positive result cannot come
    from subjects merely resembling each other.
    """
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for s in uniq:
            idx = np.flatnonzero(subs == s)
            yp[idx] = rng.permutation(y[idx])
        r = rsa(class_rdms(X, yp, subs, uniq, alpha))
        if r:
            null.append(r["mean_r"])
    null = np.array(null)
    if not len(null):
        return {}
    p = float((1 + (null >= observed).sum()) / (1 + len(null)))
    return {"null_mean": float(null.mean()), "null_sd": float(null.std()),
            "null_p95": float(np.percentile(null, 95)),
            "p_empirical": p, "n_perm": int(len(null))}


def run_corpus(corpus, a) -> Dict:
    t0 = time.time()
    bundle, X, d = _load(corpus)
    y = np.array([t.label for t in bundle.trials])
    subs = np.array([t.subject for t in bundle.trials])
    uniq = sorted(set(subs.tolist()))
    ncl = len(np.unique(y))
    F = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"],
                           list(FILTER_BANK))

    print(f"\n=== {corpus} === {len(uniq)} subjects, {ncl} classes, "
          f"chance {1 / ncl:.3f}", flush=True)
    A = transfer(F, y, subs, uniq, a.seed)
    np.fill_diagonal(A, diagonal_within(F, y, subs, uniq, a.seed))

    n_te = int(np.median([np.sum(subs == s) for s in uniq]))
    thr = binom_sig_threshold(n_te, ncl)
    off = A[~np.eye(len(uniq), dtype=bool)]
    off = off[np.isfinite(off)]
    # One-sided exact binomial per off-diagonal cell, then FDR across the
    # whole family -- n_subjects^2 - n_subjects tests is exactly the kind of
    # family that finds something by chance uncorrected.
    from scipy.stats import binom
    pv = [float(binom.sf(int(round(v * n_te)) - 1, n_te, 1 / ncl))
          for v in off]
    rej, q = fdr_bh(pv)
    print(f"  diagonal (within-subject)  mean {np.nanmean(np.diag(A)):.4f}",
          flush=True)
    print(f"  off-diagonal (pair transfer) mean {off.mean():.4f}  "
          f"max {off.max():.4f}  threshold {thr:.3f}", flush=True)
    print(f"  off-diagonal cells clearing threshold : "
          f"{int((off >= thr).sum())}/{len(off)}", flush=True)
    print(f"  surviving FDR across the family       : {int(sum(rej))}/{len(pv)}",
          flush=True)

    print("  building classifier-free RDMs...", flush=True)
    rdms = class_rdms(X, y, subs, uniq)
    obs = rsa(rdms)
    nul = (rsa_null(X, y, subs, uniq, obs["mean_r"], a.n_perm, a.seed)
           if obs and a.n_perm else {})
    if obs:
        print(f"  RSA mean pairwise Spearman r = {obs['mean_r']:+.4f} "
              f"over {obs['n_pairs']} subject pairs", flush=True)
    if nul:
        print(f"  permutation null: mean {nul['null_mean']:+.4f}, "
              f"95th pct {nul['null_p95']:+.4f}, p = {nul['p_empirical']:.4f} "
              f"({nul['n_perm']} draws)", flush=True)

    logger = ResultLogger(
        model="bandpower_lr", dataset=CORPORA[corpus]["dataset"],
        protocol="pairwise-transfer (train 1 subject, test 1 subject)",
        task="S7_TRANSFER_MATRIX", task_name=f"s7_{corpus}_transfer",
        class_names=[str(c) for c in np.unique(y)],
        config={"corpus": corpus, "n_subjects": len(uniq),
                "n_test_per_subject": n_te, "threshold": float(thr),
                "off_diag_mean": float(off.mean()),
                "off_diag_max": float(off.max()),
                "off_diag_above_threshold": int((off >= thr).sum()),
                "off_diag_survive_fdr": int(sum(rej)),
                "rsa_mean_r": obs.get("mean_r"),
                "rsa_p_empirical": nul.get("p_empirical"),
                "n_perm": a.n_perm, "cache": d["cache"], "seed": a.seed,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - no model selection; every cell is a single fit",
        cache=d["cache"], cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"S7, {corpus}. The experiment RESCUE_PLAN_v2 section 4 calls "
            f"decisive and which had never been built. A pooled LOSO null "
            f"cannot distinguish (i) subjects share a geometry but pooling "
            f"averages incompatible individual mappings into noise, from (ii) "
            f"nothing is shared. The transfer matrix separates them: every "
            f"ordered pair trained on one subject and tested on another, so "
            f"the test subject contributes no trial to fitting -- a stronger "
            f"guarantee than LOSO. Off-diagonal cells are FDR-corrected across "
            f"the whole n^2-n family. The RSA is CLASSIFIER-FREE, built from "
            f"Riemannian distances between class-mean covariances, so shared "
            f"geometry can be detected where no decoder transfers; its null "
            f"permutes class labels WITHIN subject, which destroys class "
            f"structure while preserving each subject's own covariance scale "
            f"so a positive cannot come from subjects merely resembling each "
            f"other. Descriptive only: nothing here selects a model."))
    for i, s in enumerate(uniq):
        row = A[i][np.isfinite(A[i])]
        c = int(round(float(np.nanmean(row)) * n_te))
        logger.add_fold(s, np.zeros(n_te, int),
                        np.concatenate([np.zeros(c, int),
                                        np.ones(n_te - c, int)]),
                        split_hash=f"s7-{corpus}-{s}", n_val=0)
    logger.write(verbose=False)

    return {"corpus": corpus, "subjects": uniq, "n_classes": ncl,
            "chance": 1.0 / ncl, "threshold": float(thr),
            "n_test_per_subject": n_te, "matrix": A.tolist(),
            "diagonal_mean": float(np.nanmean(np.diag(A))),
            "off_diagonal_mean": float(off.mean()),
            "off_diagonal_max": float(off.max()),
            "off_above_threshold": int((off >= thr).sum()),
            "off_total": int(len(off)),
            "off_survive_fdr": int(sum(rej)),
            "rsa": obs, "rsa_null": nul, "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    out = Path(a.out)
    cells: List[Dict] = []
    done = {}
    if out.exists() and not a.no_resume:
        done = {c["corpus"]: c
                for c in json.loads(out.read_text(encoding="utf-8"))["cells"]}
        print(f"resuming: {sorted(done)} already done", flush=True)
    for corpus in a.corpora:
        cells.append(done[corpus] if corpus in done else run_corpus(corpus, a))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            {"seed": a.seed, "n_perm": a.n_perm, "sfreq": SFREQ,
             "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
             "cells": cells, "wall_clock_s": round(time.time() - t0, 1)},
            indent=1), encoding="utf-8")
    print(f"\nwrote {out}  ({len(cells)} corpora, {time.time() - t0:.0f} s)")
    print("\nVERDICT depends on two numbers per corpus: how many off-diagonal")
    print("cells survive FDR, and whether the RSA exceeds its within-subject")
    print("permutation null. Any off-diagonal structure means pooling dilutes")
    print("and SOURCE SELECTION is the lever; none, plus an RSA at its null,")
    print("means nothing is shared and no domain adaptation can create it.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--n_perm", type=int, default=1000,
                    help="RSA permutations; 0 skips the null")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--out", default="result_logs/transfer_matrix_cells.json")
    args = ap.parse_args()
    args.corpora = (list(HONEST) if args.corpora == "all"
                    else [c.strip() for c in args.corpora.split(",")])
    for c in args.corpora:
        if c not in HONEST:
            ap.error(f"unknown corpus {c}; known: {sorted(HONEST)}")
    raise SystemExit(main(args))

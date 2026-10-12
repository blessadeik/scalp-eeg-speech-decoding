#!/usr/bin/env python3
"""
Phase 1 -- attack p >> n before attacking the representation.

THE DIAGNOSIS THIS TESTS
-------------------------
Under the HONEST within-subject split, training rows per fold against feature
count:

    corpus         train rows   features   max defensible (n/5)   accuracy
    BCIC2020-3        ~265         384            ~53              0.3147
    ds003626          ~150         768            ~30              0.2788
    KaraOne            ~33         372             ~7              0.2583

The only corpus where within-subject decoding works at all is the only one
where training rows are not massively outnumbered by features. KaraOne fits 372
features from about 33 rows; by the n_train/5 rule S9 applies to its own
Riemannian baseline, it can defensibly carry seven. Its accuracy is not
measuring the data, it is measuring L2 shrinkage.

So before asking whether phase, connectivity or a deeper model sees more, fix
the ratio. Two directions, and only these two exist:

    fewer features  R1 (one band), R2 (PCA), R3 (anatomical ROI)
    more rows       R4 (crops)

WHAT LOCKS THIS TO THE EXISTING NUMBERS
----------------------------------------
R0 imports its protocol dispatch from `scripts/losso_ceiling.py` and its corpus
definitions from `scripts/pairwise_battery.py` rather than restating them, so
it runs the same code path S5 ran. It MUST reproduce the S5 honest cells --
0.3147 / 0.2788 / 0.2583 -- and the run asserts it. If the baseline rung does
not reproduce, the ladder is measuring a different pipeline and no comparison
between rungs means anything.

Note the honest protocol is NOT within-subject 5-fold. That split pools
sessions and, on ds003626, pools the acquisition blocks too, which is how the
Phase 0 gate reached 0.8535 on a task where LOSSO gives 0.6079.

THE CROP RUNG, AND WHY IT DOES NOT TOUCH protocols.py
------------------------------------------------------
Crops of one trial share a uid, and `assert_split_valid` raises on duplicate
uids. The obvious fix -- add a `crop` field to TrialIndex -- would change every
uid and therefore every `split_hash`, destroying the one assertion that proves
each rung ran on the SAME split as the baseline. So the split is built on
TRIALS exactly as R0 builds it, and crops are expanded inside each side of the
split afterwards. split_hash is bit-identical to R0's, and no crop can cross
the boundary because the boundary was drawn before crops existed.

Evaluation averages predicted probabilities across a test trial's crops, which
keeps the train and test feature distributions matched; scoring cropped
training against a full-window test feature would compare different windows.

Usage
-----
    python scripts/representation_ladder.py                 # all corpora
    python scripts/representation_ladder.py --corpora karaone
    python scripts/representation_ladder.py --rungs R0_baseline,R4_crops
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
from typing import Dict, List                                      # noqa: E402

import numpy as np                                                 # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.losso_ceiling import (SESSION_AXIS, generator,        # noqa: E402
                                   protocol_label)
from scripts.pairwise_battery import CORPORA, _load                # noqa: E402
from src.eval.protocols import (assert_split_valid, split_hash,    # noqa: E402
                                subset)
from src.eval.stats import binom_sig_threshold, group_test         # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features,  # noqa: E402
                                  make_classifier)
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0

# The honest within-subject protocol per corpus, and the S5 number it must
# reproduce at R0. bcic2020 has two honest protocols; `block` is the one the
# ladder locks to, because leave-one-run-out trains one fold on 100 trials.
HONEST = {"bcic2020": ("block", 0.3147),
          "inner_speech": ("losso", 0.2788),
          "karaone": ("block", 0.2583)}

MU_BETA = ((8.0, 30.0),)
MU_BETA_SPLIT = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0))

# ROI is unavailable for bcic2020: its cache carries no channel names, and
# neither channel_rois (biosemi128) nor karaone_rois applies. Reported as a
# skip rather than silently omitted.
ROI = {"inner_speech": ("channel_rois", "central_sensorimotor"),
       "karaone": ("karaone_rois", "speech_motor")}

RUNGS: "OrderedDict[str, Dict]" = OrderedDict([
    ("R0_baseline", {"kind": "static", "bands": FILTER_BANK, "roi": None,
                     "why": "the locked baseline; must reproduce S5 exactly"}),
    ("R1_mu_beta_1band", {"kind": "static", "bands": MU_BETA, "roi": None,
                          "why": "one 8-30 Hz band: 6x fewer features, and "
                                 "the band with the motor rationale"}),
    ("R1b_mu_beta_3band", {"kind": "static", "bands": MU_BETA_SPLIT,
                           "roi": None,
                           "why": "2x fewer features, keeping mu/beta apart"}),
    ("R2_pca16", {"kind": "pca", "bands": FILTER_BANK, "n_comp": 16,
                  "roi": None, "why": "train-fitted PCA to 16 components"}),
    ("R2_pca32", {"kind": "pca", "bands": FILTER_BANK, "n_comp": 32,
                  "roi": None, "why": "train-fitted PCA to 32 components"}),
    ("R2_pca64", {"kind": "pca", "bands": FILTER_BANK, "n_comp": 64,
                  "roi": None, "why": "train-fitted PCA to 64 components"}),
    ("R3_roi", {"kind": "static", "bands": FILTER_BANK, "roi": True,
                "why": "speech-motor ROI only; 2-3x fewer features, and "
                       "unlike PCA the reduction is anatomical, not fitted"}),
    ("R4_crops", {"kind": "crops", "bands": FILTER_BANK, "roi": None,
                  "n_crops": 5,
                  "why": "the only rung that adds ROWS instead of removing "
                         "columns -- 5x training rows at zero data cost"}),
])


def roi_index(corpus: str) -> "List[int] | None":
    spec = ROI.get(corpus)
    if spec is None:
        return None
    mod, name = spec
    if mod == "channel_rois":
        from src.preprocessing.channel_rois import roi_indices
        return roi_indices(name)
    from src.preprocessing.karaone_rois import scalp_roi_indices
    return scalp_roi_indices(name)


def crop_windows(d, n_crops: int):
    """
    n_crops sub-windows of half the full length, evenly spaced.

    Half-length keeps each crop long enough for the 1 Hz edge of the filter
    bank to mean something; evenly spaced starts keep the set symmetric about
    the trial so no crop is privileged.
    """
    lo, hi = d["window_s"]
    length = (hi - lo) / 2.0
    starts = np.linspace(lo, hi - length, n_crops)
    return [(float(s), float(s + length)) for s in starts]


def features(X, d, rung, corpus):
    """Static feature matrix, or the (n_trials, n_crops, p) crop tensor."""
    bands = list(rung["bands"])
    if rung["roi"]:
        idx = roi_index(corpus)
        X = X[:, idx, :]
    if rung["kind"] == "crops":
        wins = crop_windows(d, rung["n_crops"])
        return np.stack([bandpower_features(X, SFREQ, d["tmin_s"], w, bands)
                         for w in wins], axis=1), wins
    return bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"], bands), None


def fit_predict(rung, F, y, tr, te, seed):
    """Returns predictions for `te`. All fitting sees `tr` rows only."""
    if rung["kind"] == "crops":
        n_c, p = F.shape[1], F.shape[2]
        Xtr = F[tr].reshape(-1, p)
        ytr = np.repeat(y[tr], n_c)
        clf = make_classifier(seed).fit(Xtr, ytr)
        proba = clf.predict_proba(F[te].reshape(-1, p))
        proba = proba.reshape(len(te), n_c, -1).mean(axis=1)
        return clf.classes_[proba.argmax(axis=1)]
    if rung["kind"] == "pca":
        from sklearn.decomposition import PCA
        k = min(rung["n_comp"], len(tr) - 1, F.shape[1])
        pca = PCA(n_components=k, random_state=seed).fit(F[tr])
        return make_classifier(seed).fit(pca.transform(F[tr]),
                                         y[tr]).predict(pca.transform(F[te]))
    return make_classifier(seed).fit(F[tr], y[tr]).predict(F[te])


def run_cell(corpus, rung_name, F, wins, y, bundle, d, a) -> Dict:
    t0 = time.time()
    rung = RUNGS[rung_name]
    kind, s5 = HONEST[corpus]
    trials = bundle.trials
    ncl = len(np.unique(y))
    p_eff = (F.shape[-1] if rung["kind"] != "pca"
             else min(rung["n_comp"], F.shape[1]))

    gen, const = generator(kind, trials, a.seed, a.n_blocks, corpus)
    by: Dict[str, Dict] = {}
    n_train_rows: List[int] = []
    for tr, va, te, meta in gen:
        tr = np.concatenate([tr, va])
        # The split is built on TRIALS and validated before any crop exists,
        # which is what makes split_hash comparable across every rung.
        assert_split_valid(subset(trials, tr), [], subset(trials, te), const,
                           require_val=False)
        h = split_hash(subset(trials, tr), [], subset(trials, te))
        if rung["kind"] == "crops":
            assert not (set(tr.tolist()) & set(te.tolist())), \
                "a trial appears on both sides; crops would cross the split"
        pred = fit_predict(rung, F, y, tr, te, a.seed)
        n_train_rows.append(len(tr) * (F.shape[1]
                                       if rung["kind"] == "crops" else 1))
        r = by.setdefault(str(meta["fold_id"]).split("/")[0],
                          {"c": 0, "n": 0, "h": h})
        r["c"] += int((pred == y[te]).sum()); r["n"] += len(te)

    logger = ResultLogger(
        model="bandpower_lr", dataset=CORPORA[corpus]["dataset"],
        protocol=protocol_label(corpus, kind),
        task=f"LADDER_{rung_name}", task_name=f"ladder_{corpus}_{rung_name}",
        class_names=[str(c) for c in np.unique(y)],
        config={"corpus": corpus, "rung": rung_name, "rung_kind": rung["kind"],
                "protocol_key": kind, "n_features": int(p_eff),
                "n_features_raw": int(F.shape[-1]),
                "mean_train_rows_per_fold": float(np.mean(n_train_rows)),
                "rows_per_feature": float(np.mean(n_train_rows) / max(p_eff, 1)),
                "feature_bands_hz": str([list(b) for b in rung["bands"]]),
                "roi": (ROI.get(corpus, (None, None))[1] if rung["roi"]
                        else None),
                "n_crops": rung.get("n_crops"), "crop_windows_s": wins,
                "n_blocks": a.n_blocks if kind == "block" else None,
                "cache": d["cache"], "sfreq": SFREQ, "C": 0.1,
                "tmin": d["tmin_s"], "window_s": list(d["window_s"]),
                "seed": a.seed,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=d["cache"], cache_sha256=bundle.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"Phase 1 representation ladder, rung {rung_name}: {rung['why']}. "
            f"Attacks p>>n rather than the representation: under the honest "
            f"split KaraOne fits 372 features from ~33 training rows, where "
            f"S9's own n_train/5 rule allows 7. Protocol dispatch and corpus "
            f"definitions are IMPORTED from losso_ceiling/pairwise_battery, "
            f"not restated, so R0 runs the same code path S5 ran and must "
            f"reproduce {s5:.4f}; the run asserts it. Every scaler and PCA is "
            f"fitted on training rows only. For the crop rung the split is "
            f"built and validated on TRIALS before crops exist, so split_hash "
            f"stays identical to R0 and no crop can straddle the boundary; "
            f"test scores average predicted probabilities across a trial's "
            f"crops so train and test see the same window length. NOT a "
            f"content tripwire candidate at these accuracies."))
    per, thr = [], []
    for sub, r in by.items():
        per.append(r["c"] / r["n"]); thr.append(binom_sig_threshold(r["n"], ncl))
        logger.add_fold(sub, np.zeros(r["n"], int),
                        np.concatenate([np.zeros(r["c"], int),
                                        np.ones(r["n"] - r["c"], int)]),
                        split_hash=r["h"], n_val=0)
    logger.write(verbose=False)
    g = group_test(per, 1.0 / ncl)
    return {"corpus": corpus, "rung": rung_name, "protocol": kind,
            "protocol_label": protocol_label(corpus, kind),
            "accuracy": float(np.mean(per)),
            "per_subject": [float(x) for x in per],
            "chance": 1.0 / ncl, "threshold": float(np.mean(thr)),
            "n_above": int(sum(1 for x, t in zip(per, thr) if x >= t)),
            "n_subjects": len(per), "n_features": int(p_eff),
            "mean_train_rows": float(np.mean(n_train_rows)),
            "rows_per_feature": float(np.mean(n_train_rows) / max(p_eff, 1)),
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "split_hashes": sorted({r["h"] for r in by.values()}),
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    out = Path(a.out)
    done: Dict = {}
    if out.exists() and not a.no_resume:
        prev = json.loads(out.read_text(encoding="utf-8"))
        done = {(c["corpus"], c["rung"]): c for c in prev.get("cells", [])}
        print(f"resuming: {len(done)} cells already logged", flush=True)

    cells: List[Dict] = []
    skipped: List[str] = []
    for corpus in a.corpora:
        kind, s5 = HONEST[corpus]
        bundle, X, d = _load(corpus)
        y = np.array([t.label for t in bundle.trials])
        print(f"\n=== {corpus} === {protocol_label(corpus, kind)}  "
              f"X={X.shape}  S5 baseline {s5:.4f}", flush=True)
        print(f"{'rung':<20}{'feat':>6}{'rows':>7}{'r/f':>7}{'acc':>9}"
              f"{'d(R0)':>9}{'thr':>7}{'subj':>8}{'p':>9}", flush=True)
        base = None
        for rung_name in a.rungs:
            rung = RUNGS[rung_name]
            if rung["roi"] and corpus not in ROI:
                skipped.append(f"{corpus}/{rung_name}: no channel names in "
                               f"this cache, and no ROI module applies")
                print(f"{rung_name:<20}  SKIPPED -- no ROI module for "
                      f"{corpus}", flush=True)
                continue
            key = (corpus, rung_name)
            if key in done:
                c = done[key]
            else:
                F, wins = features(X, d, rung, corpus)
                c = run_cell(corpus, rung_name, F, wins, y, bundle, d, a)
            cells.append(c)
            if rung_name == "R0_baseline":
                base = c["accuracy"]
                if abs(base - s5) > 1e-3 and not a.allow_baseline_drift:
                    raise AssertionError(
                        f"{corpus} R0 gave {base:.4f}, S5 gave {s5:.4f}. The "
                        f"ladder is not running the pipeline it claims to "
                        f"reproduce; every rung comparison would be invalid. "
                        f"Pass --allow_baseline_drift only to investigate.")
            dlt = (c["accuracy"] - base) if base is not None else float("nan")
            print(f"{rung_name:<20}{c['n_features']:>6}"
                  f"{c['mean_train_rows']:>7.0f}{c['rows_per_feature']:>7.2f}"
                  f"{c['accuracy']:>9.4f}{dlt:>+9.4f}{c['threshold']:>7.3f}"
                  f"{c['n_above']:>5}/{c['n_subjects']:<2}"
                  f"{c['wilcoxon_p']:>9.4f}"
                  + ("  <- reproduces S5" if rung_name == "R0_baseline"
                     else ""), flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"seed": a.seed, "sfreq": SFREQ, "n_blocks": a.n_blocks,
         "honest_protocol": {k: v[0] for k, v in HONEST.items()},
         "s5_baseline": {k: v[1] for k, v in HONEST.items()},
         "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
         "skipped": skipped, "cells": cells,
         "wall_clock_s": round(time.time() - t0, 1)},
        indent=1), encoding="utf-8")
    print(f"\nwrote {out}  ({len(cells)} cells, {time.time() - t0:.0f} s)")
    for s in skipped:
        print(f"  SKIPPED {s}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--rungs", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_blocks", type=int, default=3,
                    help="must match the S5 run for R0 to reproduce")
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--allow_baseline_drift", action="store_true",
                    help="do not use for a reported run: it disables the "
                         "assertion that R0 reproduces S5")
    ap.add_argument("--out", default="result_logs/ladder_cells.json")
    args = ap.parse_args()
    args.corpora = (list(HONEST) if args.corpora == "all"
                    else [c.strip() for c in args.corpora.split(",")])
    args.rungs = (list(RUNGS) if args.rungs == "all"
                  else [r.strip() for r in args.rungs.split(",")])
    for c in args.corpora:
        if c not in HONEST:
            ap.error(f"unknown corpus {c}; known: {sorted(HONEST)}")
    for r in args.rungs:
        if r not in RUNGS:
            ap.error(f"unknown rung {r}; known: {list(RUNGS)}")
    raise SystemExit(main(args))

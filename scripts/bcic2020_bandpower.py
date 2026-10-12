#!/usr/bin/env python3
"""
S18 — the band-power reference decoder on BCI Competition 2020, Track 3.

WHY THIS IS THE PRIMARY DECODER AND EEGNET IS THE COMPARATOR
------------------------------------------------------------
S16 measured both on injected effects of known size in these same pipelines:

    band-power LR      floor k = 0.1  (~0.54 uV), BOTH protocols, and the floor
                       holds across three draws of the synthetic subject
                       parameters -- so it *reliably* detects, not "detected at
                       this seed".
    EEGNet F1=16/D=4   floor k = 0.4  (2.16 uV) under LOSO; never detected
                       within-subject up to k = 0.8 (4.31 uV).
    EEGNet F1=8/D=2    never detected under either protocol. Banned for new
                       work by PROTOCOL.md operating rule 1.

So a band-power null here is quantitative and a within-subject EEGNet null is
not. Both are run; where they disagree, that disagreement is the result.

THE CONTRAST
------------
Five imagined phrases -- Hello, Help me, Stop, Thank you, Yes -- 15 subjects,
80 trials per class per subject, chance 0.20. This is the project's densest
content task: 80 per class against ds003626 inner's ~56 and KaraOne imagined
words' ~12.

WHAT THE FIELD REPORTS ON THIS DATASET, WRITTEN DOWN BEFORE WE RUN
------------------------------------------------------------------
A 2026 benchmark (arXiv:2607.27268) reports within-subject balanced accuracy of
25.7-30.2% and **cross-subject at chance (~20%) for every model tried**,
including EEG foundation models. UGR-MINDVOICE independently reports LOSO word
identity at 2.8%. If our LOSO lands at chance, that is a replication of the
field, not a failure of this pipeline -- and unlike the field's report, ours
comes with a sensitivity floor in microvolts attached.

Recording the prediction here, before the run, is the point: it is what stops a
chance result being reinterpreted afterwards as evidence of a bug, and stops an
above-chance result being accepted without the audit PROTOCOL.md requires.

Usage
-----
    python scripts/bcic2020_bandpower.py --protocol both
    python scripts/bcic2020_bandpower.py --protocol loso --n_shuffle 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                            # noqa: E402
from src.eval import protocols as P                                   # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa: E402
from src.models.bandpower import (                                    # noqa: E402
    FILTER_BANK, bandpower_features, make_classifier,
)
from src.utils.result_logger import ResultLogger                      # noqa: E402

CACHE = "bcic2020_imagined5_128.0hz_1.0-45.0"
SFREQ = 128.0
# The wideband cache, built to answer the one question the 1-45 Hz cache
# cannot: does the band ladder keep climbing above 45 Hz? Native sampling is
# 256 Hz (Nyquist 128), so 100 Hz is reachable. 60 Hz line noise is NOT
# notched by the loader, so the bands straddle it (45-58, 62-100) rather
# than sitting on it, and 100 Hz is the cap to stay clear of the 120 Hz
# harmonic.
CACHE_WIDE = "bcic2020_imagined5_256.0hz_1.0-100.0"
SFREQ_WIDE = 256.0
WINDOW_S = (0.0, 3.10546875)      # the whole imagined-speech trial

FEATURE_SETS = {
    "plateau_8_30": ([(8.0, 30.0)],
                     "log 8-30 Hz power per channel over the whole trial -- the "
                     "reference decoder whose sensitivity S16 measured at a "
                     "0.54 uV class-dependent desynchronization, reliable "
                     "across three seeds"),
    "filterbank_full": (list(FILTER_BANK),
                        "log power per channel in each of 6 bands -- the wider "
                        "net, sensitivity not separately calibrated"),
}
# The band split, the C8/S17 control adapted to this dataset. A within-subject
# positive on imagined speech has exactly one artifact story worth taking
# seriously -- covert articulatory EMG -- and it lives at 30-45 Hz. A drift
# story lives at 1-4 Hz. A neural speech-motor story lives at 8-30 Hz. This
# dataset carries no EOG/EMG channels, so unlike KaraOne there is no
# artifact-channel decoder to fall back on and the band profile IS the control.
for _lo, _hi in FILTER_BANK:
    FEATURE_SETS[f"band_{_lo:g}_{_hi:g}"] = (
        [(_lo, _hi)],
        f"log {_lo:g}-{_hi:g} Hz power per channel alone -- the band split. "
        f"NEURAL: the effect sits in 8-30 Hz mu/beta. MUSCULAR: it concentrates "
        f"in 30-45 Hz. DRIFT: it concentrates in 1-4 Hz.")

for _lo, _hi in ((45.0, 58.0), (62.0, 100.0)):
    FEATURE_SETS[f"wide_{_lo:g}_{_hi:g}"] = (
        [(_lo, _hi)],
        f"log {_lo:g}-{_hi:g} Hz power per channel, on the 256 Hz / 1-100 Hz "
        f"cache -- above the 45 Hz ceiling every other cache in this project "
        f"stops at. If the ladder keeps climbing here, the first hypothesis "
        f"is muscle, not gamma-band speech coding.")

PROTOCOL_LABEL = {"loso": "LOSO", "within_subject": "within-subject-5fold"}


def run_cell(bundle, F, y, protocol: str, feature_set: str, a,
             cache: str = CACHE, sfreq: float = SFREQ,
             h_freq: float = 45.0) -> Dict:
    """
    One logged cell.

    `cache`/`sfreq`/`h_freq` are PARAMETERS, not module constants, because the
    `wide_*` feature sets read a different cache from every other cell. Until
    2026-08-20 they were read from module scope here while `main` chose the
    cache in a local variable, so the four `wide_*` runs recorded
    `cache=CACHE` (128 Hz, 1-45 Hz) while actually training on the 256 Hz /
    1-100 Hz cache — a 62-100 Hz result stamped with a cache whose passband
    stops at 45 Hz. `cache_sha256` came from the real bundle throughout, so the
    recorded name and the recorded hash disagree, which is what makes the
    affected runs identifiable. result_logs/ is append-only, so those four JSONs
    are corrected by `result_logs/cache_corrections.json`, not edited.
    """
    from sklearn.preprocessing import LabelEncoder

    bands, description = FEATURE_SETS[feature_set]
    key = f"bcic2020_{feature_set}_{protocol}"
    print(f"\n{'=' * 70}\n{key}\n{'=' * 70}", flush=True)
    t0 = time.time()

    trials = bundle.trials
    gen, const = ((P.loso(trials, seed=a.seed, val_frac=0.2), P.LOSO)
                  if protocol == "loso" else
                  (P.within_subject_kfold(trials, seed=a.seed, k=5, val_frac=0.2),
                   P.WITHIN_SUBJECT_KFOLD))

    logger = ResultLogger(
        model="bandpower_lr", dataset="bcic2020",
        protocol=PROTOCOL_LABEL[protocol], task="5class_imagined_phrase",
        task_name=f"bcic2020_{feature_set}",
        class_names=list(bundle.manifest.get("class_names", {}).keys()),
        config={"model": "logreg on log band power", "C": 0.1,
                "feature_set": feature_set,
                "feature_bands_hz": [list(b) for b in bands],
                "n_features": int(F.shape[1]), "n_channels": int(bundle.X.shape[1]),
                "cache": cache, "seed": a.seed,
                "tmin": WINDOW_S[0], "tmax": WINDOW_S[1], "sfreq": sfreq,
                "l_freq": 1.0, "h_freq": h_freq,
                "filter_mode": "per_trial",
                "omp_num_threads": a.omp},
        seed=a.seed, device="cpu",
        val_source="none -- this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=cache, cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(f"S18 BCIC2020-3: 5-class imagined phrase, band-power reference "
               f"decoder. {description}. PRIMARY decoder per S16, which measured "
               f"its floor at ~0.54 uV under both protocols (reliable across 3 "
               f"seeds) against EEGNet F1=16/D=4 at 2.16 uV LOSO and no "
               f"within-subject floor at all. Band-limiting is PER TRIAL: this "
               f"dataset's runs are concatenated epochs with zero inter-trial "
               f"signal, so filtering the 'continuous' recording would mix each "
               f"trial with its neighbour and neighbours land in different folds "
               f"under within_subject k-fold. Field prior, recorded before the "
               f"run: arXiv:2607.27268 reports cross-subject at chance (~20%) "
               f"for every model on this dataset."))

    def score(labels, log):
        by_sub: "OrderedDict[str, Dict]" = OrderedDict()
        for tr, va, te, meta in gen if log is not None else (
                P.loso(trials, seed=a.seed, val_frac=0.2) if protocol == "loso"
                else P.within_subject_kfold(trials, seed=a.seed, k=5, val_frac=0.2)):
            tr = np.concatenate([tr, va])       # no model selection to leak through
            assert_split_valid(subset(trials, tr), [], subset(trials, te),
                               const, require_val=False)
            h = split_hash(subset(trials, tr), [], subset(trials, te))
            clf = make_classifier(a.seed)
            clf.fit(F[tr], labels[tr])
            pred = clf.predict(F[te])
            r = by_sub.setdefault(meta["test_subject"],
                                  {"t": [], "p": [], "h": [], "n": 0})
            r["t"].append(labels[te]); r["p"].append(pred)
            r["h"].append(h); r["n"] += len(tr)
        accs = []
        for sub, r in by_sub.items():
            yt, yp = np.concatenate(r["t"]), np.concatenate(r["p"])
            if log is not None:
                m = log.add_fold(sub, yt, yp, split_hash=r["h"][0],
                                 n_train=r["n"], n_val=0)
                print(f"  {sub}: acc={m['accuracy']:.3f}", flush=True)
            else:
                from src.utils.result_logger import fold_metrics
                m = fold_metrics(yt, yp)
            accs.append(m["accuracy"])
        return accs

    per_subject = score(y, logger)

    if a.n_shuffle:
        from src.eval.shuffle_control import run_shuffle_control
        print(f"\n  shuffle control: {a.n_shuffle} draws", flush=True)
        summary = run_shuffle_control(
            lambda perm, i: float(np.mean(score(perm, None))),
            y, [t.subject for t in trials], n_shuffle=a.n_shuffle, seed=a.seed,
            observed=float(np.mean(per_subject)),
            chance=1.0 / len(np.unique(y)))
        logger.set_shuffle_control(summary)

    logger.write()
    acc = float(np.mean(per_subject))
    print(f"  -> {key}: acc={acc:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    return {"key": key, "protocol": protocol, "feature_set": feature_set,
            "accuracy": acc, "per_subject": [float(x) for x in per_subject],
            "run_id": logger.run_id,
            "n_test": [int(f["n_test"]) for f in logger.folds],
            "subjects": [f["fold_id"] for f in logger.folds],
            "n_classes": int(len(np.unique(y)))}


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    from sklearn.preprocessing import LabelEncoder

    wide = a.features.startswith("wide_")
    cache, sfreq = (CACHE_WIDE, SFREQ_WIDE) if wide else (CACHE, SFREQ)
    bundle = load_cache(cache, load_X=True)
    y = LabelEncoder().fit_transform(bundle.y)
    print(f"cache={cache}  X={bundle.X.shape}  subjects={len(bundle.subject_order)}  "
          f"classes={len(np.unique(y))}  chance={1/len(np.unique(y)):.3f}")

    protocols = (["within_subject", "loso"] if a.protocol == "both"
                 else [a.protocol])
    feature_sets = (list(FEATURE_SETS) if a.features == "both" else [a.features])

    out_p = Path(a.out)
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text(encoding="utf-8"))
    done = {(r["feature_set"], r["protocol"]) for r in results}

    for fs in feature_sets:
        bands, _ = FEATURE_SETS[fs]
        t0 = time.time()
        F = bandpower_features(bundle.X, sfreq, WINDOW_S[0], WINDOW_S, bands)
        print(f"features[{fs}]: {F.shape[1]} "
              f"({bundle.X.shape[1]} ch x {len(bands)} band(s))  "
              f"({time.time() - t0:.0f} s)", flush=True)
        for protocol in protocols:
            if (fs, protocol) in done:
                print(f"  skip {fs}/{protocol} (already done)"); continue
            results.append(run_cell(bundle, F, y, protocol, fs, a,
                                    cache=cache, sfreq=sfreq,
                                    h_freq=100.0 if wide else 45.0))
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")

    print(f"\nwrote {out_p}  ({len(results)} cells)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="both",
                    choices=["both", "loso", "within_subject"])
    ap.add_argument("--features", default="both",
                    choices=["both"] + list(FEATURE_SETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_shuffle", type=int, default=0,
                    help="draws for the empirical null; 200 for a reported cell")
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--out", default="result_logs/bcic2020_bandpower_cells.json")
    ap.add_argument("--fresh", action="store_true")
    raise SystemExit(main(ap.parse_args()))

#!/usr/bin/env python3
"""
Does pairwise word separability replicate across corpora, or is it a
BCIC2020-3 property?

WHY
---
`result_logs/per_word_accuracy.md` found that BCIC2020-3's 5-way accuracy of
0.33 hides real pairwise structure: all 10 phrase pairs separate above chance
within subject, including in the 8-13 Hz mu band, which sits entirely below the
~20 Hz floor of surface EMG (Muthukumaraswamy 2013, Front Hum Neurosci 7:138)
and is therefore the one band the myogenic account cannot reach.

A single-corpus effect is a hint. This runs the identical test on all three
corpora at a MATCHED sampling rate and band ceiling so the three are actually
comparable, which the 256 Hz cells in `per_word_report.py` are not.

TWO THINGS THE OTHER CORPORA GIVE THAT BCIC2020-3 CANNOT
--------------------------------------------------------
1. **No length confound.** BCIC2020-3's phrases differ in syllable count, and
   the 2026 cross-dataset evaluation attributes its own cross-category gains on
   this dataset to imagery duration. The other two have no such variation:
   ds003626's four Spanish words are ALL trisyllabic and paroxytone with a fixed
   2.5 s stimulus interval (docs/DATASETS.md 1.5), and KaraOne's four words
   (gnaw, knew, pat, pot) are ALL monosyllabic. So a pairwise effect there
   cannot be duration.

2. **A second covert corpus and a same-subject overt comparison.** ds003626
   carries inner and pronounced speech from the same subjects, same session,
   same electrodes.

WHAT IS DELIBERATELY MATCHED, AND WHAT CANNOT BE
------------------------------------------------
Matched: 128 Hz caches, a 1-45 Hz passband, the same three band sets, the same
band-power decoder at C=0.1, the same protocols, seed and thread count.

Not matched, and not matchable: trials per subject. BCIC2020-3 gives 160 trials
per pair per subject, ds003626 ~112, KaraOne ~24. The per-subject binomial
threshold therefore ranges from 0.569 to about 0.71, and KaraOne's is so high
that only the GROUP test can carry it. That is a property of the corpora, not a
flaw in the design, but it means "subjects above threshold" is not comparable
across the three and only the group-level statistics are.

Usage
-----
    python scripts/pairwise_battery.py                       # all three
    python scripts/pairwise_battery.py --corpora karaone     # one
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                             # noqa: E402
from src.eval import protocols as P                                    # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset   # noqa: E402
from src.eval.stats import binom_sig_threshold, fdr_bh, group_test     # noqa: E402
from src.models.bandpower import bandpower_features, make_classifier    # noqa: E402
from src.utils.result_logger import ResultLogger                       # noqa: E402

SFREQ = 128.0

# 30-45 Hz is the highest band these caches reach. It is NOT the 62-100 Hz band
# that indicted BCIC2020-3 — no 128 Hz cache can carry that — so it is the
# closest available proxy for "is the effect concentrated at the top of the
# spectrum", and must not be reported as if it were the same measurement.
BANDSETS: "OrderedDict[str, List]" = OrderedDict([
    ("mu_8_13", [(8.0, 13.0)]),
    ("neural_8_30", [(8.0, 30.0)]),
    ("high_30_45", [(30.0, 45.0)]),
])

PROTOCOL_LABEL = {"within_subject": "within-subject-5fold", "loso": "LOSO"}

CORPORA: Dict[str, Dict] = {
    "bcic2020": {
        "cache": "bcic2020_imagined5_128.0hz_1.0-45.0",
        "dataset": "bcic2020", "window_s": (0.0, 3.10546875), "tmin_s": 0.0,
        "channels": None, "condition": "imagined",
        "note": "15 subjects, 5 imagined phrases, 80 trials/class/subject. "
                "Phrase length VARIES here (1 or 2 syllables) — the one corpus "
                "in this battery with a duration confound",
    },
    "inner_speech": {
        "cache": "inner_speech_c1_action_128.0hz_1.0-45.0",
        "dataset": "inner_speech", "window_s": (1.0, 3.5), "tmin_s": 1.0,
        "channels": None, "condition": "inner",
        "note": "ds003626 INNER speech (c1 is INNER per S0-PRE-A, not what the "
                "cache directory name suggests), 10 subjects, ~56 "
                "trials/class/subject. All four Spanish words are trisyllabic "
                "and paroxytone with a fixed 2.5 s interval, so there is no "
                "duration confound by construction",
    },
    "karaone": {
        "cache": "karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0",
        "dataset": "karaone", "window_s": (0.0, 5.0), "tmin_s": 0.0,
        "channels": "scalp", "condition": "imagined",
        "note": "KaraOne imagined words, 14 subjects, ~12 trials/class/subject "
                "— the binding constraint in this battery. All four words are "
                "monosyllabic, so no duration confound. Channels MUST be scalp "
                "WITH re-referencing: J2 found the EMG channel carries 98.3% of "
                "the above-chance accuracy on Route B, and the 68-channel CAR "
                "spread it into every stored scalp value",
    },
}


def _load(name: str):
    d = CORPORA[name]
    b = load_cache(d["cache"], load_X=True)
    X = b.X
    if d["channels"] == "scalp":
        from src.preprocessing.channels import select_channels
        X, _ = select_channels(X, "scalp", rereference=True)
    return b, X, d


def corpus_cells(name: str, a, done: Dict) -> List[Dict]:
    from sklearn.preprocessing import LabelEncoder

    b, X, d = _load(name)
    y = LabelEncoder().fit_transform(b.y)
    names = list(b.manifest.get("class_names", {}).keys())
    if len(names) != len(np.unique(y)):
        raise RuntimeError(
            f"{name}: manifest lists {len(names)} classes but the cache holds "
            f"{len(np.unique(y))} — the name-to-code mapping cannot be trusted "
            f"and every pairwise label would be mislabelled")
    pairs = list(itertools.combinations(range(len(names)), 2))
    print(f"\n{'=' * 72}\n{name}: X={X.shape}, {len(names)} classes "
          f"{names}, {len(pairs)} pairs\n{'=' * 72}", flush=True)

    out: List[Dict] = []
    for protocol in a.protocols:
        for bandset, bands in BANDSETS.items():
            keys = [(name, protocol, bandset, (names[i], names[j]))
                    for i, j in pairs]
            if all(k in done for k in keys):
                print(f"\n--- {name}/{protocol}/{bandset}: reusing ---",
                      flush=True)
                out += [done[k] for k in keys]
                continue
            print(f"\n--- {name}/{protocol}/{bandset} ({bands}) ---", flush=True)
            t0 = time.time()
            F = bandpower_features(X, SFREQ, d["tmin_s"], d["window_s"], bands)
            print(f"    features {F.shape} in {time.time() - t0:.0f} s",
                  flush=True)
            out += _run_bandset(b, X, d, y, names, pairs, a, name, protocol,
                                bandset, bands, F, done)
    return out


def _run_bandset(bundle, X, d, y, names, pairs, a, corpus, protocol, bandset,
                 bands, F, done) -> List[Dict]:
    trials = bundle.trials
    out: List[Dict] = []
    for ia, ib in pairs:
        na, nb = names[ia], names[ib]
        # `--pairs` exists so a single flagged cell can be re-run at a higher
        # draw count without recomputing the family. A 50-draw null flags
        # `null_mean_above_chance` at roughly the alpha rate by chance, and the
        # flag sets status=INVALID — so a flag has to be either substantiated or
        # withdrawn at 200 draws, not left standing as an unexplained record.
        if a.pairs and f"{na}|{nb}" not in a.pairs:
            continue
        if (corpus, protocol, bandset, (na, nb)) in done:
            out.append(done[(corpus, protocol, bandset, (na, nb))])
            continue
        rows = np.flatnonzero((y == ia) | (y == ib))
        yb = (y[rows] == ib).astype(int)
        # Relabel so protocols.py stratifies and asserts on the BINARY axis
        # rather than on the cache's own class codes.
        sub_trials = [dataclasses.replace(t, label=int(v))
                      for t, v in zip(subset(trials, rows), yb)]
        Fp = F[rows]

        logger = ResultLogger(
            model="bandpower_lr", dataset=d["dataset"],
            protocol=PROTOCOL_LABEL[protocol],
            task=f"pairwise_{na}_vs_{nb}".replace(" ", "-").replace("/", "-"),
            task_name=f"pwbattery_{corpus}_{bandset}",
            class_names=[na, nb],
            config={"corpus": corpus, "pair": f"{na}|{nb}", "bandset": bandset,
                    "protocol_key": protocol,
                    "feature_bands_hz": str([list(b) for b in bands]),
                    "n_features": int(Fp.shape[1]),
                    "n_channels": int(X.shape[1]),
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
                f"Pairwise battery: {na} vs {nb}, {corpus}, {bandset}, "
                f"{PROTOCOL_LABEL[protocol]}. {d['note']}. Does the BCIC2020-3 "
                f"pairwise result replicate across corpora, or is it a "
                f"property of that one dataset? Matched at 128 Hz / 1-45 Hz so "
                f"the three are comparable. 8-13 Hz is the band of interest: "
                f"it sits entirely below the ~20 Hz floor of surface EMG "
                f"(Muthukumaraswamy 2013), so the myogenic account that "
                f"explains S2 C8, S17 and BCIC2020-3's frequency ladder cannot "
                f"reach it. NOTE 30-45 Hz here is NOT the 62-100 Hz band that "
                f"indicted BCIC2020-3 — no 128 Hz cache can carry that — so it "
                f"is a proxy for 'top of the spectrum', not the same "
                f"measurement."))

        def score(labels, log):
            gen = (P.within_subject_kfold(sub_trials, seed=a.seed, k=5,
                                          val_frac=0.2)
                   if protocol == "within_subject"
                   else P.loso(sub_trials, seed=a.seed, val_frac=0.2))
            const = (P.WITHIN_SUBJECT_KFOLD if protocol == "within_subject"
                     else P.LOSO)
            by_sub: "OrderedDict[str, Dict]" = OrderedDict()
            for tr, va, te, meta in gen:
                tr = np.concatenate([tr, va])   # no model selection to leak
                if log is not None:             # asserted once, not 200x
                    assert_split_valid(subset(sub_trials, tr), [],
                                       subset(sub_trials, te), const,
                                       require_val=False)
                h = (split_hash(subset(sub_trials, tr), [],
                                subset(sub_trials, te)) if log is not None
                     else "")
                clf = make_classifier(a.seed).fit(Fp[tr], labels[tr])
                r = by_sub.setdefault(meta["test_subject"],
                                      {"t": [], "p": [], "h": [], "n": 0})
                r["t"].append(labels[te]); r["p"].append(clf.predict(Fp[te]))
                r["h"].append(h); r["n"] += len(tr)
            accs = []
            for sub, r in by_sub.items():
                yt = np.concatenate(r["t"]); yp = np.concatenate(r["p"])
                if log is not None:
                    m = log.add_fold(sub, yt, yp, split_hash=r["h"][0],
                                     n_train=r["n"], n_val=0)
                else:
                    from src.utils.result_logger import fold_metrics
                    m = fold_metrics(yt, yp)
                accs.append(m["accuracy"])
            return accs

        per_subject = score(yb, logger)

        if a.n_shuffle and bandset in a.shuffle_bands:
            from src.eval.shuffle_control import run_shuffle_control
            logger.set_shuffle_control(run_shuffle_control(
                lambda perm, i: float(np.mean(score(perm, None))),
                yb, [t.subject for t in sub_trials],
                n_shuffle=a.n_shuffle, seed=a.seed,
                observed=float(np.mean(per_subject)), chance=0.5,
                progress=False))

        logger.write(verbose=False)

        n_per = int(np.mean([f["n_test"] for f in logger.folds]))
        thr = float(binom_sig_threshold(n_per, 2))
        g = group_test(per_subject, 0.5)
        cell = {"corpus": corpus, "pair": [na, nb], "bandset": bandset,
                "protocol": protocol,
                "protocol_label": PROTOCOL_LABEL[protocol],
                "accuracy": float(np.mean(per_subject)),
                "per_subject": [float(x) for x in per_subject],
                "best_subject": float(np.max(per_subject)),
                "threshold": thr, "n_test_per_subject": n_per,
                "n_above": int(sum(1 for x in per_subject if x >= thr)),
                "n_subjects": len(per_subject),
                "wilcoxon_p": float(g["wilcoxon_p"]),
                "ci95_lo": float(g["ci95_lo"]),
                "ci95_hi": float(g["ci95_hi"]),
                "run_id": logger.run_id,
                "shuffle_control": logger.shuffle_control,
                "status": logger.status}
        out.append(cell)
        sc = logger.shuffle_control
        extra = (f"  null={sc['null_mean']:.4f}" if sc else "")
        print(f"  {na[:14]:<15} vs {nb[:14]:<15} {cell['accuracy']:.4f}  "
              f"{cell['n_above']:>2}/{cell['n_subjects']}  "
              f"thr={thr:.3f}  p={cell['wilcoxon_p']:.4f}{extra}", flush=True)
    return out


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    t0 = time.time()

    out_p = Path(a.out)
    done: Dict = {}
    if out_p.exists() and not a.fresh:
        for c in json.loads(out_p.read_text(encoding="utf-8")).get("cells", []):
            done[(c["corpus"], c["protocol"], c["bandset"],
                  tuple(c["pair"]))] = c
        if a.n_shuffle:
            for k, c in list(done.items()):
                if k[2] in a.shuffle_bands and not c.get("shuffle_control"):
                    del done[k]
        print(f"reusing {len(done)} cells from {out_p}")

    cells: List[Dict] = []
    for name in a.corpora:
        cells += corpus_cells(name, a, done)

    # FDR is applied WITHIN each corpus, not across all three. The families are
    # separate questions asked of separate instruments with different trial
    # counts and thresholds; pooling them would let a corpus with many pairs
    # dilute the correction for one with few, and would make the KaraOne column
    # depend on whether BCIC2020-3 happened to be run in the same invocation.
    for name in a.corpora:
        g = [c for c in cells if c["corpus"] == name]
        rejected, p_adj = fdr_bh([c["wilcoxon_p"] for c in g])
        for c, r, q in zip(g, rejected, p_adj):
            c["fdr_reject"] = bool(r)
            c["p_adj"] = float(q)
            c["fdr_family"] = f"{name} ({len(g)} cells)"

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(
        {"sfreq": SFREQ, "seed": a.seed, "omp_num_threads": a.omp,
         "corpora": {k: CORPORA[k] for k in a.corpora},
         "bandsets": {k: [list(b) for b in v] for k, v in BANDSETS.items()},
         "n_shuffle": a.n_shuffle, "cells": cells,
         "wall_clock_s": round(time.time() - t0, 1)},
        indent=1), encoding="utf-8")
    print(f"\nwrote {out_p}  ({len(cells)} cells, "
          f"{time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--protocol", default="both",
                    choices=["both", "within_subject", "loso"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--n_shuffle", type=int, default=0)
    ap.add_argument("--shuffle_bands", default="all")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--pairs", default="",
                    help="comma-separated 'A|B' class-name pairs to restrict "
                         "to, for re-running one flagged cell at a higher draw "
                         "count. Empty means all pairs.")
    ap.add_argument("--out", default="result_logs/pairwise_battery_cells.json")
    args = ap.parse_args()
    args.pairs = {s.strip() for s in args.pairs.split(",") if s.strip()}
    args.corpora = (list(CORPORA) if args.corpora == "all" else
                    [s.strip() for s in args.corpora.split(",") if s.strip()])
    bad = set(args.corpora) - set(CORPORA)
    if bad:
        ap.error(f"unknown corpora {sorted(bad)}; known: {sorted(CORPORA)}")
    args.protocols = (["within_subject", "loso"] if args.protocol == "both"
                      else [args.protocol])
    args.shuffle_bands = (set(BANDSETS) if args.shuffle_bands == "all" else
                          {s.strip() for s in args.shuffle_bands.split(",")
                           if s.strip()})
    bad = args.shuffle_bands - set(BANDSETS)
    if bad:
        ap.error(f"unknown band set(s) {sorted(bad)}; known: {sorted(BANDSETS)}")
    raise SystemExit(main(args))
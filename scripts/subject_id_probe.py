#!/usr/bin/env python3
"""
S12a — the subject-identity probe. What turns a null into a mechanism.

THE PROBLEM WITH THE NULL AS IT STANDS
--------------------------------------
This project's cross-subject result currently says "we looked and did not find
word content". That is an absence, and a reviewer is entitled to read it as a
failure of method. Three corpora, six alignment variants (S3), a corrected
calibration curve (S8) and a seven-gate audit (S2B) all point the same way, but
none of them explains WHY.

There are two very different worlds that produce the same null:

    A. Subject shift dominates the representation. The word signal is there,
       buried under between-person variance, and domain adaptation is the
       lever that has not been pulled hard enough.

    B. The shift is gone and there is still no shared word structure. Nothing
       is buried; there is nothing to find at this SNR.

Task accuracy cannot tell these apart -- both give chance. The probe can, by
asking a different question of the same features: **how much SUBJECT identity
survives at each stage of the pipeline?**

    subject-ID high   + task at chance  ->  world A: shift dominates
    subject-ID chance + task at chance  ->  world B: THE MECHANISTIC NULL
    subject-ID chance + task above      ->  real generalisation; send to S2B
    subject-ID high AFTER alignment     ->  the alignment did not work, which
                                            is a null about the METHOD and must
                                            not be confused with world B

That last row is the trap. A probe that only reports the first three would let
a failed alignment masquerade as a demonstration that nothing is there.

WHY THE SPLIT IS A POOLED BLOCK SPLIT
--------------------------------------
Subject identity cannot be probed under LOSO -- the test subject is absent from
train by construction, so the answer is chance for a trivial reason. It needs a
within-subject split, and a RANDOM one would be inflated: within-session drift
makes "which part of the recording is this" a proxy for "who is this", and S5
measured that drift at 0.013-0.032 of accuracy on these corpora. So the probe
holds out the same CONTIGUOUS BLOCK from every subject at once
(`leave_one_block_out(..., pool_subjects=True)`) and trains one classifier
across all subjects on the remaining blocks.

WHY BAND-POWER AND NOT EEGNET
------------------------------
S16 measured EEGNet's LOSO detection floor at 2.16 uV against band-power's
0.54 uV, so band-power is the more sensitive instrument by roughly 4x. A probe
run on the less sensitive representation would understate how much subject
information is present, which is the direction that would flatter world B.

Usage
-----
    python scripts/subject_id_probe.py
    python scripts/subject_id_probe.py --corpora bcic2020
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

from scripts.pairwise_battery import CORPORA, _load                 # noqa: E402
from src.eval import protocols as P                                 # noqa: E402
from src.eval.protocols import assert_split_valid, subset           # noqa: E402
from src.eval.stats import binom_sig_threshold, group_test          # noqa: E402
from src.models.bandpower import bandpower_features, make_classifier  # noqa: E402
from src.preprocessing.alignment import (align_by_subject,           # noqa: E402
                                         alignment_uses_target_unlabelled)
from src.utils.result_logger import ResultLogger                    # noqa: E402

SFREQ = 128.0
PLATEAU = [(8.0, 30.0)]

# The representation stages, in pipeline order. `raw` is the control: subject
# identity MUST be highly decodable there, or the probe is not working and no
# later stage means anything.
STAGES: "OrderedDict[str, str]" = OrderedDict([
    ("raw", "none"),
    ("after_EA_transductive", "ea_transductive"),
    ("after_EA_inductive20", "ea_inductive20"),
    ("after_RA", "ra"),
])


def probe(F: np.ndarray, trials, subj_code: np.ndarray, n_blocks: int,
          seed: int) -> Dict:
    """
    One probe: predict SUBJECT identity from these features.

    Returns pooled accuracy over the block folds. The unit here is the TRIAL,
    not the subject -- the question is how recoverable identity is per trial,
    and there is one classifier over everyone rather than one per person.
    """
    import dataclasses as _dc

    # The label the split machinery stratifies on must be the SUBJECT, not the
    # task class, or a fold could contain no example of a subject it is asked
    # to predict while every assertion still passed.
    relabelled = [_dc.replace(t, label=int(c))
                  for t, c in zip(trials, subj_code)]
    correct = n = 0
    per_fold = []
    for tr, va, te, meta in P.leave_one_block_out(
            relabelled, seed=seed, n_blocks=n_blocks, val_frac=0.2,
            ignore_session_boundaries=True, pool_subjects=True):
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(relabelled, tr), [],
                           subset(relabelled, te), P.LEAVE_ONE_BLOCK_OUT,
                           require_val=False)
        clf = make_classifier(seed).fit(F[tr], subj_code[tr])
        hit = int((clf.predict(F[te]) == subj_code[te]).sum())
        correct += hit; n += len(te)
        per_fold.append(hit / len(te))
    return {"accuracy": correct / n, "per_fold": per_fold, "n_test": n}


def task_within_subject(F: np.ndarray, trials, y_task: np.ndarray,
                        seed: int) -> Dict:
    """
    WITHIN-SUBJECT task accuracy at this stage. The ambiguity resolver.

    A drop in subject-ID has two readings and the probe alone cannot separate
    them: the transform removed SUBJECT information specifically, or it
    destroyed information generally and identity fell because everything did.
    Cross-subject task accuracy cannot arbitrate -- it sits at chance before
    and after, so there is nothing there to lose.

    Within-subject task accuracy can. A transform that preserved
    task-relevant structure keeps this number; one that flattened the features
    drags it down too. Measured on the SAME feature matrix the probe just used,
    so the two numbers describe one representation rather than two.
    """
    by: Dict[str, Dict] = {}
    for tr, va, te, meta in P.within_subject_kfold(trials, seed=seed, k=5,
                                                   val_frac=0.2):
        tr = np.concatenate([tr, va])
        clf = make_classifier(seed).fit(F[tr], y_task[tr])
        r = by.setdefault(meta["test_subject"], {"c": 0, "n": 0})
        r["c"] += int((clf.predict(F[te]) == y_task[te]).sum())
        r["n"] += len(te)
    per_sub = [v["c"] / v["n"] for v in by.values() if v["n"]]
    return {"accuracy": float(np.mean(per_sub)),
            "per_subject": [float(x) for x in per_sub]}


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    from sklearn.preprocessing import LabelEncoder

    out_p = Path(a.out)
    prev: Dict = {}
    if out_p.exists() and not a.fresh:
        for c in json.loads(out_p.read_text(encoding="utf-8")).get("cells", []):
            # A cell written before the within-subject check existed is not
            # reusable: it is missing the field the verdict now turns on.
            if "task_within_subject" not in c:
                continue
            prev[(c["corpus"], c["stage"])] = c
        print(f"resuming: {len(prev)} cell(s) already logged\n", flush=True)
    # Carry forward corpora not selected -- the axis-general rule from S5/S8.
    cells: List[Dict] = [c for k, c in prev.items() if k[0] not in a.corpora]

    t_start = time.time()
    for corp in a.corpora:
        b, X, d = _load(corp)
        subs = sorted({t.subject for t in b.trials})
        subj_code = LabelEncoder().fit_transform([t.subject for t in b.trials])
        chance = 1.0 / len(subs)
        y_task = LabelEncoder().fit_transform(b.y)
        print(f"{'=' * 74}\n{corp}: X={X.shape}, {len(subs)} subjects "
              f"-> subject-ID chance {chance:.4f}\n{'=' * 74}", flush=True)

        for stage, align in STAGES.items():
            if (corp, stage) in prev:
                cells.append(prev[(corp, stage)])
                print(f"  {stage:<24} reused", flush=True)
                continue
            t0 = time.time()
            Xa = align_by_subject(X, [t.subject for t in b.trials], align)
            F = bandpower_features(Xa, SFREQ, d["tmin_s"], d["window_s"],
                                   PLATEAU)
            res = probe(F, b.trials, subj_code, a.n_blocks, a.seed)
            tw = task_within_subject(F, b.trials, y_task, a.seed)

            logger = ResultLogger(
                model="bandpower_lr", dataset=d["dataset"],
                protocol="leave-one-block-out-pooled",
                task=f"S12_subject_id_{corp}",
                task_name=f"s12probe_{corp}_{stage}",
                class_names=subs,
                config={"corpus": corp, "stage": stage, "align": align,
                        "n_blocks": a.n_blocks, "n_features": int(F.shape[1]),
                        "feature_bands_hz": str([list(x) for x in PLATEAU]),
                        "cache": d["cache"], "sfreq": SFREQ, "C": 0.1,
                        "tmin": d["window_s"][0], "tmax": d["window_s"][1],
                        "seed": a.seed, "omp_num_threads": a.omp},
                seed=a.seed, device="cpu",
                val_source="none - this probe performs no model selection",
                cache=d["cache"], cache_sha256=b.cache_sha256,
                alignment_mode=align,
                normalization_mode="log_bandpower_train_scaler",
                uses_target_unlabelled=alignment_uses_target_unlabelled(align),
                notes=(
                    f"S12a subject-identity probe: {corp}, stage {stage} "
                    f"(align={align}). Predicts WHO a trial came from, not "
                    f"what was said. Read it BESIDE the task accuracy at the "
                    f"same stage: subject-ID high with task at chance means "
                    f"subject shift dominates and domain adaptation is the "
                    f"lever; subject-ID AT CHANCE with task at chance means "
                    f"the shift was removed and there is still no shared word "
                    f"structure, which is the mechanistic form of this "
                    f"project's null. `raw` is the control -- identity must be "
                    f"highly decodable there or the probe is not working. The "
                    f"split holds the same contiguous block out of EVERY "
                    f"subject at once, because a random split would let "
                    f"within-session drift stand in for identity and inflate "
                    f"exactly the number being measured (S5 measured that "
                    f"drift at 0.013-0.032 here)."))
            for i, acc in enumerate(res["per_fold"]):
                nb = res["n_test"] // len(res["per_fold"])
                yt = np.zeros(nb, dtype=int)
                yp = np.concatenate([np.zeros(int(round(acc * nb)), dtype=int),
                                     np.ones(nb - int(round(acc * nb)),
                                             dtype=int)])
                logger.add_fold(f"block{i}", yt, yp, n_val=0)
            logger.write(verbose=False)

            thr = float(binom_sig_threshold(
                res["n_test"] // max(len(res["per_fold"]), 1), len(subs)))
            cell = {"corpus": corp, "stage": stage, "align": align,
                    "subject_id_accuracy": res["accuracy"],
                    "per_fold": res["per_fold"], "chance": chance,
                    "threshold": thr, "n_subjects": len(subs),
                    "n_test": res["n_test"],
                    "task_within_subject": tw["accuracy"],
                    "task_within_per_subject": tw["per_subject"],
                    "task_chance": float(1.0 / len(np.unique(y_task))),
                    "uses_target_unlabelled":
                        alignment_uses_target_unlabelled(align),
                    "run_id": logger.run_id,
                    "wall_clock_s": round(time.time() - t0, 1)}
            cells.append(cell)
            print(f"  {stage:<24} subject-ID {res['accuracy']:.4f} "
                  f"(x{res['accuracy'] / chance:.1f})   "
                  f"task within-subject {tw['accuracy']:.4f} "
                  f"(chance {1.0 / len(np.unique(y_task)):.3f})  "
                  f"({cell['wall_clock_s']:.0f}s)", flush=True)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(
                {"sfreq": SFREQ, "seed": a.seed, "omp_num_threads": a.omp,
                 "n_blocks": a.n_blocks, "bands": [list(x) for x in PLATEAU],
                 "stages": dict(STAGES), "cells": cells,
                 "wall_clock_s": round(time.time() - t_start, 1)},
                indent=1), encoding="utf-8")

    print(f"\nwrote {out_p}  ({len(cells)} cells, "
          f"{time.time() - t_start:.0f} s)", flush=True)
    print("\nNext:  python scripts/make_subject_probe_report.py", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--n_blocks", type=int, default=3)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--out", default="result_logs/s12_subject_probe_cells.json")
    args = ap.parse_args()
    args.corpora = (list(CORPORA) if args.corpora == "all" else
                    [s.strip() for s in args.corpora.split(",") if s.strip()])
    bad = set(args.corpora) - set(CORPORA)
    if bad:
        ap.error(f"unknown corpora {sorted(bad)}; known: {sorted(CORPORA)}")
    raise SystemExit(main(args))

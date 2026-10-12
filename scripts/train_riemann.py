#!/usr/bin/env python3
"""
Classical Riemannian-geometry baseline (the abstract's "classical Riemannian
approach"), evaluated under the SAME leakage-free protocols from
src/eval/protocols.py as the neural nets and logged to the SAME result_logs/,
so numbers are directly comparable.

Pipeline: spatial covariance -> tangent-space projection -> logistic regression.
There is no per-fold model selection (no early stopping, no checkpointing, no
hyperparameter sweep), so there is no validation split and none is needed. The
protocol still carves one; this script folds it back into the training set,
which is exactly what the pre-S0 LeaveOneGroupOut version trained on, and
passes an empty val set to assert_split_valid with require_val=False rather
than pretending to hold out data it never reads.

Usage
-----
    python scripts/train_riemann.py --cache inner_speech_c1_action_128.0hz_1.0-45.0 --eval loso
    python scripts/train_riemann.py --cache <key> --eval within_subject
"""
from __future__ import annotations
import argparse, sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.build_cache import load_cache
from src.eval import protocols as P
from src.eval.protocols import assert_split_valid, split_hash, subset
from src.utils.result_logger import ResultLogger

SEED = 42

PROTOCOLS = {
    "loso": (lambda tr, a: P.loso(tr, seed=a.seed, val_frac=0.2), P.LOSO),
    "losso": (lambda tr, a: P.losso(tr, seed=a.seed, val_frac=0.2), P.LOSSO),
    "within_subject": (
        lambda tr, a: P.within_subject_kfold(tr, seed=a.seed, k=a.n_folds,
                                             val_frac=0.2),
        P.WITHIN_SUBJECT_KFOLD),
    "within_session": (
        lambda tr, a: P.within_session(tr, seed=a.seed, k=a.n_folds,
                                       val_frac=0.2),
        P.WITHIN_SESSION),
}


def make_clf():
    return make_pipeline(
        Covariances(estimator="oas"),
        TangentSpace(metric="riemann"),
        LogisticRegression(max_iter=1000, C=1.0),
    )


def main(args):
    bundle = load_cache(args.cache, load_X=True,
                        drop_emg_flagged=args.drop_emg_flagged)
    X, trials, manifest = bundle.X, bundle.trials, bundle.manifest
    le = LabelEncoder().fit(bundle.y); y = le.transform(bundle.y)
    n_classes = len(le.classes_)
    class_names = list(manifest.get("class_names", {}).keys()) or [str(c) for c in le.classes_]

    dataset = ("inner_speech" if "inner" in args.cache
               else "karaone_route_b" if "speech-vs-rest" in args.cache else "karaone")
    task = ("speech-vs-rest" if "speech-vs-rest" in args.cache
            else f"{n_classes}class_" + manifest.get("config", {}).get("window", "imagined"))
    protocol = {"loso": "LOSO", "losso": "LOSSO",
                "within_subject": f"within-subject-{args.n_folds}fold",
                "within_session": f"within-session-{args.n_folds}fold"}[args.eval]

    print(f"Riemann | {args.cache} | X={X.shape} | classes={n_classes} | {protocol}")
    cfg = dict(vars(args)); cfg["cache"] = args.cache
    cfg.update({"tmin": manifest.get("window_sec", ["", ""])[0],
                "tmax": manifest.get("window_sec", ["", ""])[1]})
    logger = ResultLogger(model="riemann", dataset=dataset, protocol=protocol, task=task,
                          class_names=class_names, config=cfg,
                          val_source="none (no model selection; test scored once)",
                          notes=args.notes, seed=args.seed, device="cpu",
                          cache=args.cache, cache_sha256=bundle.cache_sha256,
                          alignment_mode="none", normalization_mode="none",
                          uses_target_unlabelled=False)

    gen_factory, protocol_const = PROTOCOLS[args.eval]
    by_subject: "OrderedDict[str, dict]" = OrderedDict()

    for tr_idx, va_idx, te_idx, meta in gen_factory(trials, args):
        # No model selection happens here, so val is folded into train — which
        # is precisely the set the pre-S0 LeaveOneGroupOut version fitted on.
        fit_idx = np.sort(np.concatenate([tr_idx, va_idx]))
        assert_split_valid(subset(trials, fit_idx), [], subset(trials, te_idx),
                           protocol_const, require_val=False)
        h = split_hash(subset(trials, fit_idx), [], subset(trials, te_idx))

        clf = make_clf(); clf.fit(X[fit_idx], y[fit_idx])
        yp = clf.predict(X[te_idx])

        acc = by_subject.setdefault(meta["test_subject"], {
            "y_true": [], "y_pred": [], "hashes": [], "n_train": 0})
        acc["y_true"].append(y[te_idx]); acc["y_pred"].append(yp)
        acc["hashes"].append(h); acc["n_train"] += len(fit_idx)

    for sub, a in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(a["y_true"]),
                            np.concatenate(a["y_pred"]),
                            split_hash=a["hashes"][0] if len(a["hashes"]) == 1
                            else _combine(a["hashes"]),
                            n_train=a["n_train"], n_val=0)
        print(f"  {sub}: acc={m['accuracy']:.3f} f1={m['macro_f1']:.3f}")

    logger.write()


def _combine(hashes):
    import hashlib
    h = hashlib.sha256()
    for x in hashes:
        h.update(x.encode()); h.update(b"\x00")
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--eval", default="loso", choices=sorted(PROTOCOLS))
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--drop_emg_flagged", action="store_true", default=True)
    ap.add_argument("--no_drop_emg_flagged", dest="drop_emg_flagged",
                    action="store_false")
    ap.add_argument("--notes", default="")
    main(ap.parse_args())

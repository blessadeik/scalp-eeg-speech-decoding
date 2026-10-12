#!/usr/bin/env python3
"""
The band-power reference decoder on the REAL inner-speech data. No injection.

WHY THIS IS THE MOST IMPORTANT CELL IN THE STAGE
------------------------------------------------
The project's central claim is that inner-speech word identity does not decode
from scalp EEG. Its evidence is EEGNet at 0.2485 LOSO and 0.2392 within-subject
on ds003626 cond1 — both at chance against a 0.303 threshold.

S2-SYN showed that number bounds ONLY EEGNet. On the same 2236 trials, with a
synthetic 8-30 Hz class-dependent desynchronization added, EEGNet stayed at
chance at every effect size up to k=0.8 (4.3 uV peak, an 80% desynchronization)
while a logistic regression on log band power reached 0.9807 within-subject.
An EEGNet null therefore excludes nothing about mu/beta band-power signal, and
the inner-speech null as it stands is not evidence for the claim it is quoted
for.

This script closes that gap. It runs the decoder that PROVABLY detects a 0.54 uV
class-dependent desynchronization in these very recordings (the k=0.1 cell of
result_logs/synthetic_floor.md) on the real, uninjected data. If it also returns
chance, the null is supported by an instrument with demonstrated sensitivity to
exactly the kind of effect it is claiming is absent — which is the evidence the
null currently lacks.

TWO FEATURE CONFIGURATIONS, and the reason for both
---------------------------------------------------
`plateau_8_30` reproduces the synthetic sweep's reference decoder exactly: log
8-30 Hz power per channel over 1.25-2.50 s. Its virtue is that its sensitivity
is MEASURED — 0.54 uV, from the k grid — so a null from it is quantitative. Its
limitation is that its window and band were chosen to match an effect we
injected ourselves, and a real speech-motor effect need not sit there.

`filterbank_full` widens it to the whole action window (1.0-3.5 s) and the six
bands of docs/RESCUE_PLAN_v2.md 3.3, so a real effect in any band or anywhere in
the window has somewhere to land. Its sensitivity is not separately calibrated
and its 768 features against ~180 within-subject training trials is a harder
regime, so it is the broader net, not the more sensitive one. Reported together;
neither alone answers the question.

Neither configuration is tuned against the outcome. The bands are the plan's,
fixed before this ran; the window is the cache's own action window; C is the
0.1 the synthetic sweep already used. There is nothing here to select on.

LEAKAGE
-------
Splits come from src/eval/protocols.py and assert_split_valid is called before
every fit. The scaler and the classifier are fitted on training rows only. The
model performs no model selection, so it has no validation set to leak through
and the test rows are scored exactly once.

Usage
-----
    python scripts/bandpower_real.py                     # 4 cells
    python scripts/bandpower_real.py --features plateau_8_30 --protocol loso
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

from scripts.build_cache import load_cache                       # noqa: E402
from src.eval import protocols as P                              # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa: E402
from src.models.bandpower import (                               # noqa: E402
    FILTER_BANK, bandpower_features, make_classifier,
)
from src.utils.result_logger import ResultLogger                 # noqa: E402

CACHE = "inner_speech_c1_action_128.0hz_1.0-45.0"    # c1 = INNER (S0-PRE-A)
SFREQ = 128.0
TMIN_S = 1.0

# drop_emg_flagged=False matches the EEGNet runs this is being compared against
# (20260728_194653 / 20260728_213209 predate the S0 flag), so the two numbers
# differ in the decoder and nothing else. --drop_emg_flagged runs the ablation.
DROP_EMG_FLAGGED = False

# The EEGNet numbers this cell exists to qualify.
EEGNET = {
    "loso": ("20260728_194653_eegnet_inner_speech_LOSO", 0.24854629629629632),
    "within_subject": ("20260728_213209_eegnet_inner_speech_within-subject-5fold",
                       0.23918518518518522),
}

FEATURE_SETS = {
    # name: (window_s, bands, one-line description for the run JSON)
    "plateau_8_30": (
        (1.25, 2.50), [(8.0, 30.0)],
        "log 8-30 Hz power per channel over 1.25-2.50 s — IDENTICAL to the "
        "synthetic sweep's reference decoder, whose sensitivity on these "
        "recordings is measured at a 0.54 uV class-dependent desynchronization"),
    "filterbank_full": (
        (1.0, 3.5), list(FILTER_BANK),
        "log power per channel in each of 6 bands (1-4, 4-8, 8-13, 13-20, "
        "20-30, 30-45 Hz) over the full 1.0-3.5 s action window — the wider net, "
        "sensitivity not separately calibrated"),
}


def run_cell(feature_set: str, protocol: str, seed: int, bundle, y, drop_emg):
    window_s, bands, description = FEATURE_SETS[feature_set]
    key = f"{feature_set}_{'within' if protocol == 'within_subject' else 'loso'}"
    print(f"\n{'=' * 72}\nREAL DATA  {key}  seed={seed}\n{'=' * 72}", flush=True)
    t0 = time.time()

    F = bandpower_features(bundle.X, SFREQ, TMIN_S, window_s, bands)
    print(f"  features: {F.shape[1]} "
          f"({bundle.X.shape[1]} channels x {len(bands)} band(s))", flush=True)

    gen = (P.loso(bundle.trials, seed=seed, val_frac=0.2) if protocol == "loso"
           else P.within_subject_kfold(bundle.trials, seed=seed, k=5, val_frac=0.2))
    const = P.LOSO if protocol == "loso" else P.WITHIN_SUBJECT_KFOLD

    logger = ResultLogger(
        model="bandpower_lr", dataset="inner_speech",
        protocol="LOSO" if protocol == "loso" else "within-subject-5fold",
        task="4class_action",
        class_names=list(bundle.manifest.get("class_names", {}).keys()),
        config={"model": "logreg on log band power", "feature_set": feature_set,
                "feature_window_s": list(window_s),
                "feature_bands_hz": [list(b) for b in bands],
                "n_features": int(F.shape[1]), "C": 0.1, "seed": seed,
                "cache": CACHE, "drop_emg_flagged": drop_emg,
                "tmin": TMIN_S, "tmax": 3.5, "sfreq": SFREQ,
                "l_freq": 1.0, "h_freq": 45.0,
                "eegnet_comparator_run_id": EEGNET[protocol][0],
                "eegnet_comparator_accuracy": EEGNET[protocol][1]},
        seed=seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=CACHE, cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(f"REAL ds003626 inner speech, NO injection. {description}. "
               f"Run because S2-SYN showed EEGNet is blind to band-power effects "
               f"of any size on this exact cache, so its {EEGNET[protocol][1]:.4f} "
               f"({EEGNET[protocol][0]}) bounds only what EEGNet can represent. "
               f"This decoder detects an injected 0.54 uV desynchronization in "
               f"these recordings, so its result bounds mu/beta band-power "
               f"signal as well."))

    by_subject: "OrderedDict[str, Dict]" = OrderedDict()
    for tr_idx, va_idx, te_idx, meta in gen:
        # No model selection, so val is legitimately unused and folded into
        # train. require_val=False states that rather than carving out a
        # validation set that is never read.
        tr_idx = np.concatenate([tr_idx, va_idx])
        assert_split_valid(subset(bundle.trials, tr_idx), [],
                           subset(bundle.trials, te_idx), const,
                           require_val=False)
        h = split_hash(subset(bundle.trials, tr_idx), [],
                       subset(bundle.trials, te_idx))
        clf = make_classifier(seed)
        clf.fit(F[tr_idx], y[tr_idx])       # TRAIN ROWS ONLY, scaler included
        pred = clf.predict(F[te_idx])
        a = by_subject.setdefault(meta["test_subject"],
                                  {"t": [], "p": [], "h": [], "n_train": 0})
        a["t"].append(y[te_idx]); a["p"].append(pred)
        a["h"].append(h); a["n_train"] += len(tr_idx)

    per_subject = []
    for sub, a in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(a["t"]), np.concatenate(a["p"]),
                            split_hash=a["h"][0], n_train=a["n_train"], n_val=0)
        per_subject.append(m["accuracy"])
        print(f"  {sub}: acc={m['accuracy']:.3f}", flush=True)
    logger.write()

    acc = float(np.mean(per_subject))
    dt = time.time() - t0
    print(f"  -> {key}: acc={acc:.4f}  (EEGNet {EEGNET[protocol][1]:.4f})  "
          f"({dt:.0f} s)", flush=True)
    return {"key": key, "feature_set": feature_set, "protocol": protocol,
            "seed": seed, "drop_emg_flagged": drop_emg,
            "window_s": list(window_s), "bands": [list(b) for b in bands],
            "n_features": int(F.shape[1]), "run_id": logger.run_id,
            "accuracy": acc, "per_subject": [float(x) for x in per_subject],
            "subjects": [f["fold_id"] for f in logger.folds],
            "n_test": [int(f["n_test"]) for f in logger.folds],
            "n_classes": int(y.max()) + 1,
            "eegnet_comparator": {"run_id": EEGNET[protocol][0],
                                  "accuracy": EEGNET[protocol][1]},
            "wall_clock_s": round(dt, 1)}


def main(a):
    from sklearn.preprocessing import LabelEncoder

    bundle = load_cache(CACHE, load_X=True, drop_emg_flagged=a.drop_emg_flagged)
    y = LabelEncoder().fit_transform(bundle.y)
    print(f"cache={CACHE} sha256={bundle.cache_sha256[:16]}…  X={bundle.X.shape}  "
          f"drop_emg_flagged={a.drop_emg_flagged}")

    feature_sets = (list(FEATURE_SETS) if a.features == "both" else [a.features])
    protocols = (["within_subject", "loso"] if a.protocol == "both"
                 else [a.protocol])

    out_p = Path(a.out)
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text())
    done = {(r["key"], r["seed"], r.get("drop_emg_flagged")) for r in results}

    for fs in feature_sets:
        for protocol in protocols:
            key = f"{fs}_{'within' if protocol == 'within_subject' else 'loso'}"
            if (key, a.seed, a.drop_emg_flagged) in done:
                print(f"  skip {key} (already done)")
                continue
            results.append(run_cell(fs, protocol, a.seed, bundle, y,
                                    a.drop_emg_flagged))
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="both",
                    choices=["both"] + list(FEATURE_SETS))
    ap.add_argument("--protocol", default="both",
                    choices=["both", "within_subject", "loso"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop_emg_flagged", action="store_true",
                    default=DROP_EMG_FLAGGED,
                    help="drop the 72 author-flagged cond1 trials. OFF by "
                         "default so this is comparable to the EEGNet runs, "
                         "which predate the flag.")
    ap.add_argument("--out", default="result_logs/bandpower_real_cells.json")
    ap.add_argument("--fresh", action="store_true")
    main(ap.parse_args())

#!/usr/bin/env python3
"""
The band-power reference decoder on the KaraOne Route B speech-vs-rest cache,
with the channel-audit subsetting.

WHY THIS EXISTS, AND WHEN IT SHOULD BE RUN
------------------------------------------
S2-SYN (result_logs/synthetic_floor.md) established that EEGNet is blind to
band-power effects on these pipelines: on an injected 8-30 Hz class-dependent
desynchronization it stayed at chance at every effect size up to a 4.3 uV peak,
while a logistic regression on log band power reached 0.9807. Any EEGNet null
therefore bounds only what EEGNet can represent.

For Route B that caveat is weaker than for the word tasks — speech-vs-rest is a
STATE contrast, where low-frequency and evoked structure is plausibly what
carries the signal, and EEGNet reads that fine. So this is not needed to
interpret a cell that SURVIVES.

It is needed for exactly one outcome: if the scalp-only re-referenced cell
(2b) collapses to chance, that result is ambiguous between "no scalp signal"
and "no scalp signal EEGNET CAN SEE". A scalp-only null must not be reported
without this cell disambiguating it.

Features are the six-band filter bank of docs/RESCUE_PLAN_v2.md 3.3 over the
full 4 s epoch. Nothing here is tuned against the outcome: the bands are the
plan's, the window is the cache's own, and C is the 0.1 the synthetic sweep
already used.

LEAKAGE
-------
Splits come from src/eval/protocols.py and assert_split_valid runs before every
fit. The scaler and the classifier are fitted on training rows only. The model
performs no model selection, so it has no validation set to leak through and
the test rows are scored exactly once.

Usage
-----
    python scripts/route_b_bandpower.py --channels scalp --rereference_subset
    python scripts/route_b_bandpower.py --channels all
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path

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
from src.preprocessing.channels import select_channels           # noqa: E402
from src.utils.result_logger import ResultLogger                 # noqa: E402
from sklearn.preprocessing import LabelEncoder                   # noqa: E402

CACHE = "karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0"
SFREQ = 128.0
TMIN_S = 0.0
WINDOW_S = (0.0, 4.0)

# The EEGNet number this decoder exists to qualify.
EEGNET_BASELINE = ("20260728_115049_eegnet_karaone_LOSO", 0.8808036746968043)

# (channels, rereference) -> the audit cell this reproduces. Running the whole
# panel through ONE instrument makes the subsets comparable to each other, which
# the EEGNet cells are not: EEGNet early-stops after ~15 epochs where the EMG
# channel makes the task trivial and runs all 100 where it does not, so its
# cells differ in training length as well as in channels.
CELL_NAMES = {
    ("all", False): "base",
    ("scalp", True): "2b",
    ("scalp", False): "2a",
    ("nonscalp", False): "3",
    ("emg", False): "3b",
}


def main(a) -> int:
    t0 = time.time()
    bundle = load_cache(CACHE, load_X=True, drop_emg_flagged=False)
    X = bundle.X

    channel_names = None
    if a.channels != "all" or a.rereference_subset:
        X, channel_names = select_channels(X, a.channels,
                                           rereference=a.rereference_subset)
        print(f"channels={a.channels} -> {X.shape[1]} kept"
              f"{'  [re-referenced to subset mean]' if a.rereference_subset else ''}",
              flush=True)

    le = LabelEncoder().fit(bundle.y)
    y = le.transform(bundle.y)
    n_classes = len(le.classes_)

    F = bandpower_features(X, SFREQ, TMIN_S, WINDOW_S, list(FILTER_BANK))
    print(f"features: {F.shape[1]} ({X.shape[1]} channels x "
          f"{len(FILTER_BANK)} bands)", flush=True)

    label = (f"{a.channels}"
             f"{'+reref' if a.rereference_subset else ''}")
    # Cell name must be unique per (channels, rereference) pair: the collector
    # matches on this marker, and two cells sharing one would silently report
    # the newer run's numbers under both names.
    cell = CELL_NAMES.get((a.channels, bool(a.rereference_subset)))
    if cell is None:
        raise SystemExit(
            f"no cell name registered for channels={a.channels} "
            f"rereference={a.rereference_subset}; add one to CELL_NAMES rather "
            f"than logging a run the collector cannot identify.")
    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone_route_b", protocol="LOSO",
        task="speech-vs-rest",
        class_names=list(bundle.manifest.get("class_names", {}).keys()),
        config={"model": "logreg on log band power", "C": 0.1,
                "feature_window_s": list(WINDOW_S),
                "feature_bands_hz": [list(b) for b in FILTER_BANK],
                "n_features": int(F.shape[1]),
                "n_channels": int(X.shape[1]), "channel_names": channel_names,
                "channels": a.channels,
                "rereference_subset": bool(a.rereference_subset),
                "seed": a.seed, "cache": CACHE,
                "tmin": TMIN_S, "tmax": WINDOW_S[1], "sfreq": SFREQ,
                "l_freq": 1.0, "h_freq": 45.0,
                "eegnet_comparator_run_id": EEGNET_BASELINE[0],
                "eegnet_comparator_accuracy": EEGNET_BASELINE[1]},
        seed=a.seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=CACHE, cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(f"Route B channel audit cell {cell}-bp: band-power decoder on "
               f"channels={label}. Disambiguates an EEGNet null between 'no "
               f"signal' and 'no signal EEGNet can see' — S2-SYN showed EEGNet "
               f"blind to band-power effects of any size on these pipelines."))

    by_subject: "OrderedDict[str, dict]" = OrderedDict()
    for tr_idx, va_idx, te_idx, meta in P.loso(bundle.trials, seed=a.seed,
                                               val_frac=0.2):
        # No model selection, so val is legitimately unused and folded into
        # train rather than carved out and never read.
        tr_idx = np.concatenate([tr_idx, va_idx])
        assert_split_valid(subset(bundle.trials, tr_idx), [],
                           subset(bundle.trials, te_idx), P.LOSO,
                           require_val=False)
        h = split_hash(subset(bundle.trials, tr_idx), [],
                       subset(bundle.trials, te_idx))
        clf = make_classifier(a.seed)
        clf.fit(F[tr_idx], y[tr_idx])       # TRAIN ROWS ONLY, scaler included
        pred = clf.predict(F[te_idx])
        rec = by_subject.setdefault(meta["test_subject"],
                                    {"t": [], "p": [], "h": [], "n_train": 0})
        rec["t"].append(y[te_idx]); rec["p"].append(pred)
        rec["h"].append(h); rec["n_train"] += len(tr_idx)

    per_subject = []
    for sub, rec in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(rec["t"]),
                            np.concatenate(rec["p"]),
                            split_hash=rec["h"][0], n_train=rec["n_train"],
                            n_val=0)
        per_subject.append(m["accuracy"])
        print(f"  loso {sub}: acc={m['accuracy']:.3f}", flush=True)
    logger.write()

    acc = float(np.mean(per_subject))
    print(f"\n-> bandpower {label}: acc={acc:.4f}  chance={1/n_classes:.2f}  "
          f"(EEGNet all-68 baseline {EEGNET_BASELINE[1]:.4f})  "
          f"({time.time() - t0:.0f} s)", flush=True)
    print(f"run_id={logger.run_id}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="scalp",
                    choices=["all", "scalp", "nonscalp", "emg", "noemg"])
    ap.add_argument("--rereference_subset", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    raise SystemExit(main(ap.parse_args()))

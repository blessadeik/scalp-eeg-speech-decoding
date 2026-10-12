#!/usr/bin/env python3
"""
Does C4's anchor drop because of the rebuild, or because of 3 training subjects?

C4 runs on the 4 subjects with local raw data. Its anchor cell C4-0 re-extracts
the CACHED window positions from the .cnt and scores 0.5672, while those same 4
subjects score 0.6392 inside the 14-subject baseline. Two explanations, with
opposite consequences:

  (a) the re-extraction is not faithful to the cache -> every C4 cell is
      measuring the rebuild, and C4 says nothing about the confound;
  (b) LOSO over 4 subjects trains on 3 instead of 13 -> the drop is
      training-set starvation, C4's internal comparisons remain valid, and only
      the comparison to the 14-subject number is off-limits.

This decides it, using the ORIGINAL cache with no re-extraction anywhere: LOSO
restricted to the same 4 subjects, same channels, same features. If this lands
near 0.5672 the answer is (b).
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

from scripts.build_cache import load_cache                          # noqa: E402
from src.eval import protocols as P                                 # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa: E402
from src.models.bandpower import (                                  # noqa: E402
    FILTER_BANK, bandpower_features, make_classifier,
)
from src.preprocessing.channels import select_channels              # noqa: E402
from src.utils.result_logger import ResultLogger                    # noqa: E402
from sklearn.preprocessing import LabelEncoder                      # noqa: E402

CACHE = "karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0"
SFREQ, WINDOW_S = 128.0, (0.0, 4.0)
SUBJECTS = ("MM12", "MM14", "MM16", "MM21")
C4_0_ACC = 0.5672        # the re-extracted anchor this is compared against


def main(a) -> int:
    t0 = time.time()
    bundle = load_cache(CACHE, load_X=True, drop_emg_flagged=False)
    keep = np.array([i for i, t in enumerate(bundle.trials)
                     if t.subject.replace("sub-", "") in SUBJECTS])
    if not len(keep):
        raise SystemExit(f"no trials for {SUBJECTS}; subjects present: "
                         f"{sorted({t.subject for t in bundle.trials})}")
    trials = [bundle.trials[i] for i in keep]
    got = sorted({t.subject for t in trials})
    print(f"restricted to {len(got)} subjects: {got}  ({len(keep)} trials)")

    X, _ = select_channels(bundle.X[keep], "scalp", rereference=True)
    if X.shape[1] != 62:
        raise SystemExit(f"expected 62 scalp channels, got {X.shape[1]}")
    y = LabelEncoder().fit_transform(bundle.y[keep])
    sha, manifest = bundle.cache_sha256, dict(bundle.manifest)
    del bundle

    F = bandpower_features(X, SFREQ, 0.0, WINDOW_S, list(FILTER_BANK))
    del X

    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone_route_b", protocol="LOSO",
        task="speech-vs-rest",
        class_names=list(manifest.get("class_names", {}).keys()),
        config={"model": "logreg on log band power", "C": 0.1,
                "feature_window_s": list(WINDOW_S),
                "feature_bands_hz": [list(b) for b in FILTER_BANK],
                "n_features": int(F.shape[1]), "n_channels": 62,
                "channels": "scalp", "rereference_subset": True,
                "control_cell": "C4-cached4",
                "restricted_to_subjects": list(SUBJECTS),
                "signal_preprocessing": "none — the original cache, no "
                                        "re-extraction",
                "seed": a.seed, "cache": CACHE, "sfreq": SFREQ,
                "c4_0_reextracted_accuracy": C4_0_ACC},
        seed=a.seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=CACHE, cache_sha256=sha,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=("Route B control cell C4-cached4: the 14-subject baseline "
               "pipeline restricted to the 4 subjects with local raw data, on "
               "the ORIGINAL cache. Separates C4's anchor drop into 'the "
               "rebuild is unfaithful' vs 'LOSO over 4 subjects trains on 3'."))

    by_subject: "OrderedDict[str, dict]" = OrderedDict()
    for tr, va, te, meta in P.loso(trials, seed=a.seed, val_frac=0.2):
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(trials, tr), [], subset(trials, te),
                           P.LOSO, require_val=False)
        h = split_hash(subset(trials, tr), [], subset(trials, te))
        clf = make_classifier(a.seed)
        clf.fit(F[tr], y[tr])
        pred = clf.predict(F[te])
        rec = by_subject.setdefault(meta["test_subject"],
                                    {"t": [], "p": [], "h": [], "n": 0})
        rec["t"].append(y[te]); rec["p"].append(pred)
        rec["h"].append(h); rec["n"] += len(tr)

    accs = []
    for sub, rec in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(rec["t"]),
                            np.concatenate(rec["p"]),
                            split_hash=rec["h"][0], n_train=rec["n"], n_val=0)
        accs.append(m["accuracy"])
        print(f"  {sub}: {m['accuracy']:.4f}", flush=True)
    logger.write(verbose=False)

    acc = float(np.mean(accs))
    print(f"\ncached, 4 subjects, 3 training subjects : {acc:.4f}")
    print(f"re-extracted anchor C4-0                : {C4_0_ACC:.4f}")
    print(f"same 4 subjects inside 14-subject LOSO  : 0.6392")
    print(f"\n-> the rebuild accounts for {abs(acc - C4_0_ACC):.4f}; "
          f"training-set size accounts for {abs(0.6392 - acc):.4f}")
    print(f"run_id={logger.run_id}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    raise SystemExit(main(ap.parse_args()))

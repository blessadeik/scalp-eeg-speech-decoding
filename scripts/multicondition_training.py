#!/usr/bin/env python3
"""
S11 -- does the idle data help? Multi-condition training for the word task.

THE ONE CANDIDATE LEFT
-----------------------
Four explanations for the low within-subject ceiling have been eliminated by
measurement: broken machinery (Phase 0), p >> n (Phase 1), the missing
cross-channel term (S9), and the window (S10). What survives is the plainest
one, and the only one no representation can fix: **there are not enough trials
per class**. Accuracy tracks that variable and nothing else across the three
corpora -- 80 trials/class gives 0.3147 with 15/15 subjects, 56 gives 0.2788
with 2/10, 12 gives 0.2583 with 1/14.

There is idle data. ds003626 trains its inner-speech word task on 2,236 trials
while 1,128 PRONOUNCED and 2,276 VISUALIZED trials sit unused -- the same ten
subjects, the same three sessions, the same electrodes, the same 1.0-3.5 s
window, and **the same four Spanish words**. KaraOne has 1,913 spoken trials
idle against 696 imagined ones. That is the experiment.

WHY POOLING RATHER THAN A PRETRAINED TRUNK
-------------------------------------------
The obvious form of this stage is a shared neural trunk with a word head and a
condition head. It is the wrong instrument here. The decoder that has won every
comparison in this project is band power with logistic regression: it beat
every Riemannian configuration in S9 (0 of 23 lost to it) and every reduction
in Phase 1. EEGNet meanwhile has never been shown to detect an injected effect
at any size at the capacity these caches were run at. Building the stage around
a model that may be blind would confound "the extra data does not help" with
"this model cannot use it".

Because all three conditions cue the SAME four words, the extra trials can be
added directly as training rows for the same labels. That tests the data-volume
hypothesis with the instrument that works, and a neural variant remains
available afterwards if pooling shows a gain worth chasing.

THE LEAKAGE THIS STAGE COULD EASILY COMMIT
-------------------------------------------
Under LOSSO one session is held out. Adding pronounced or visualized trials
FROM THAT HELD-OUT SESSION into training would hand the model that session's
electrode placement, impedance and drift statistics -- session leakage wearing
the costume of data augmentation, and it would look like a clean gain. Extra
trials are therefore restricted to the sessions present in the training fold,
and the run asserts it per fold rather than trusting the construction.

The test set is target-condition trials only, always, and the split is built on
target trials alone -- so `split_hash` is identical to the Phase 1 R0 cell and
the comparison is like-for-like.

TWO WARNINGS THAT TRAVEL WITH THE PRONOUNCED ARM
-------------------------------------------------
S2 C8 returned MUSCULAR for ds003626 pronounced: two lip electrodes decode
0.6708 against the 128-channel scalp montage's 0.3422. Pretraining on it risks
teaching the decoder EMG. That cannot leak into the test score, which is inner
trials only, but it can waste capacity or actively mislead -- so the arms are
run SEPARATELY (pronounced-only, visualized-only, both) and never bundled, so a
gain can be attributed to a source.

And Phase 0 measured condition to be collinear with time-in-session on this
corpus. That does not affect this design, because condition is not being
decoded here -- it is being pooled over -- but it is why the condition-head
formulation was avoided.

Usage
-----
    python scripts/multicondition_training.py
    python scripts/multicondition_training.py --corpora inner_speech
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

from scripts.build_cache import load_cache                         # noqa: E402
from scripts.losso_ceiling import generator, protocol_label        # noqa: E402
from scripts.pairwise_battery import CORPORA                       # noqa: E402
from scripts.representation_ladder import HONEST                   # noqa: E402
from src.eval.protocols import (assert_split_valid, split_hash,    # noqa: E402
                                subset)
from src.eval.stats import binom_sig_threshold, group_test         # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features,  # noqa: E402
                                  make_classifier)
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0

# target cache, then the idle caches that share its label set.
SOURCES: "OrderedDict[str, Dict]" = OrderedDict([
    ("inner_speech", {
        "target": "inner_speech_c1_action_128.0hz_1.0-45.0",
        "window_s": (1.0, 3.5), "tmin_s": 1.0, "channels": None,
        "label_of": lambda lab: lab % 10,          # cond*10 + class -> class
        "extra": OrderedDict([
            ("pronounced", "inner_speech_c0_action_128.0hz_1.0-45.0"),
            ("visualized", "inner_speech_c2_action_128.0hz_1.0-45.0"),
        ]),
        "note": "same 10 subjects, same 3 sessions, same electrodes, same "
                "1.0-3.5 s window, same four Spanish words. The cleanest "
                "possible test of the data-volume hypothesis.",
    }),
])

ARMS = ["none", "pronounced", "visualized", "both"]


def load(cache, channels):
    b = load_cache(cache, load_X=True)
    X = b.X
    if channels == "scalp":
        from src.preprocessing.channels import select_channels
        X, _ = select_channels(X, "scalp", rereference=True)
    return b, X


def arm_sources(arm, spec):
    if arm == "none":
        return []
    if arm == "both":
        return list(spec["extra"])
    return [arm]


def run_cell(corpus, arm, spec, tgt_b, F_t, y_t, extra, a) -> Dict:
    t0 = time.time()
    kind, s5 = HONEST[corpus]
    trials = tgt_b.trials
    ncl = len(np.unique(y_t))
    names = arm_sources(arm, spec)

    gen, const = generator(kind, trials, a.seed, a.n_blocks, corpus)
    by: Dict[str, Dict] = {}
    n_rows, n_added = [], []
    for tr, va, te, meta in gen:
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(trials, tr), [], subset(trials, te), const,
                           require_val=False)
        sub = str(meta["fold_id"]).split("/")[0]

        # The split is built on TARGET trials only, so split_hash matches the
        # Phase 1 R0 cell exactly and the comparison is like-for-like.
        h = split_hash(subset(trials, tr), [], subset(trials, te))
        train_sessions = {trials[i].session for i in tr}
        train_subject = {trials[i].subject for i in tr}
        held_out = {trials[i].session for i in te}

        Fx, yy = [F_t[tr]], [y_t[tr]]
        added = 0
        for nm in names:
            eb, EF, ey = extra[nm]
            # THE ASSERTION THIS STAGE TURNS ON. Extra trials may come only
            # from sessions already in the training fold; a trial from the
            # held-out session would be session leakage dressed as
            # augmentation, and would read as a clean gain.
            keep = np.array([i for i, t in enumerate(eb.trials)
                             if t.subject in train_subject
                             and t.session in train_sessions], dtype=int)
            if len(keep):
                bad = {eb.trials[i].session for i in keep} & held_out
                assert not bad, (f"{nm}: extra trials from held-out "
                                 f"session(s) {sorted(bad)} reached training")
                Fx.append(EF[keep]); yy.append(ey[keep]); added += len(keep)
        Xtr = np.concatenate(Fx); ytr = np.concatenate(yy)
        n_rows.append(len(Xtr)); n_added.append(added)

        pred = make_classifier(a.seed).fit(Xtr, ytr).predict(F_t[te])
        r = by.setdefault(sub, {"c": 0, "n": 0, "h": h})
        r["c"] += int((pred == y_t[te]).sum()); r["n"] += len(te)

    rows, add = float(np.mean(n_rows)), float(np.mean(n_added))
    logger = ResultLogger(
        model="bandpower_lr", dataset=CORPORA[corpus]["dataset"],
        protocol=protocol_label(corpus, kind),
        task=f"S11_multicondition_{arm}", task_name=f"s11_{corpus}_{arm}",
        class_names=[str(c) for c in np.unique(y_t)],
        config={"corpus": corpus, "arm": arm, "extra_sources": names,
                "target_cache": spec["target"],
                "extra_caches": {n: spec["extra"][n] for n in names},
                "mean_train_rows": rows, "mean_extra_rows": add,
                "row_multiplier": float(rows / max(rows - add, 1)),
                "n_features": int(F_t.shape[1]), "protocol_key": kind,
                "sfreq": SFREQ, "C": 0.1, "seed": a.seed,
                "n_blocks": a.n_blocks if kind == "block" else None,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=spec["target"], cache_sha256=tgt_b.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"S11 multi-condition training, arm '{arm}'. The last candidate "
            f"standing after Phase 0, Phase 1, S9 and S10 each eliminated one: "
            f"there are not enough trials per class. All three ds003626 "
            f"conditions cue the SAME four Spanish words on the same subjects, "
            f"sessions, electrodes and window, so idle trials are added "
            f"directly as training rows for the same labels. Pooling rather "
            f"than a shared neural trunk because band power + LR has beaten "
            f"every alternative in this project (0 of 23 Riemannian configs "
            f"beat it in S9) while EEGNet has never been shown to detect an "
            f"injected effect -- building on a possibly blind model would "
            f"confound 'the data does not help' with 'this model cannot use "
            f"it'. The split is built on TARGET trials only so split_hash "
            f"matches the Phase 1 R0 cell; the test set is target-condition "
            f"trials only; and extra trials are restricted to sessions already "
            f"in the training fold, asserted per fold, because adding trials "
            f"from the held-out session would be session leakage disguised as "
            f"augmentation. Arms are run separately, never bundled, because "
            f"S2 C8 returned MUSCULAR for pronounced (lip electrodes 0.6708 vs "
            f"scalp 0.3422) and a gain must be attributable to a source. "
            f"Band-power baseline on this corpus: {s5:.4f}."))
    per, thr = [], []
    for sub, r in by.items():
        per.append(r["c"] / r["n"]); thr.append(binom_sig_threshold(r["n"], ncl))
        logger.add_fold(sub, np.zeros(r["n"], int),
                        np.concatenate([np.zeros(r["c"], int),
                                        np.ones(r["n"] - r["c"], int)]),
                        split_hash=r["h"], n_val=0)
    logger.write(verbose=False)
    g = group_test(per, 1.0 / ncl)
    return {"corpus": corpus, "arm": arm, "extra_sources": names,
            "accuracy": float(np.mean(per)),
            "per_subject": [float(x) for x in per],
            "chance": 1.0 / ncl, "threshold": float(np.mean(thr)),
            "n_above": int(sum(1 for x, t in zip(per, thr) if x >= t)),
            "n_subjects": len(per), "mean_train_rows": rows,
            "mean_extra_rows": add,
            "row_multiplier": float(rows / max(rows - add, 1)),
            "protocol": kind, "protocol_label": protocol_label(corpus, kind),
            "baseline_r0": s5, "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "split_hashes": sorted({r["h"] for r in by.values()}),
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    cells: List[Dict] = []
    for corpus in a.corpora:
        spec = SOURCES[corpus]
        kind, s5 = HONEST[corpus]
        tgt_b, Xt = load(spec["target"], spec["channels"])
        y_t = np.array([spec["label_of"](t.label) for t in tgt_b.trials])
        F_t = bandpower_features(Xt, SFREQ, spec["tmin_s"], spec["window_s"],
                                 list(FILTER_BANK))
        extra = {}
        for nm, cache in spec["extra"].items():
            eb, Xe = load(cache, spec["channels"])
            extra[nm] = (eb,
                         bandpower_features(Xe, SFREQ, spec["tmin_s"],
                                            spec["window_s"],
                                            list(FILTER_BANK)),
                         np.array([spec["label_of"](t.label)
                                   for t in eb.trials]))
            assert set(np.unique(extra[nm][2])) == set(np.unique(y_t)), \
                f"{nm} does not share the target label set"
            print(f"  {nm}: {len(eb.trials)} idle trials", flush=True)

        print(f"\n=== {corpus} === {protocol_label(corpus, kind)}  "
              f"target {len(tgt_b.trials)} trials  band-power R0 {s5:.4f}",
              flush=True)
        print(f"{'arm':<14}{'rows':>7}{'added':>7}{'x':>6}{'acc':>9}"
              f"{'vs R0':>9}{'thr':>7}{'subj':>8}{'p':>9}", flush=True)
        base = None
        for arm in a.arms:
            c = run_cell(corpus, arm, spec, tgt_b, F_t, y_t, extra, a)
            cells.append(c)
            if arm == "none":
                base = c["accuracy"]
                if abs(base - s5) > 1e-3:
                    raise AssertionError(
                        f"arm 'none' gave {base:.4f}, Phase 1 R0 gave "
                        f"{s5:.4f}; the comparison is not like-for-like")
            print(f"{arm:<14}{c['mean_train_rows']:>7.0f}"
                  f"{c['mean_extra_rows']:>7.0f}"
                  f"{c['row_multiplier']:>6.2f}{c['accuracy']:>9.4f}"
                  f"{c['accuracy'] - s5:>+9.4f}{c['threshold']:>7.3f}"
                  f"{c['n_above']:>5}/{c['n_subjects']:<2}"
                  f"{c['wilcoxon_p']:>9.4f}"
                  + ("  <- reproduces R0" if arm == "none" else ""),
                  flush=True)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"seed": a.seed, "sfreq": SFREQ, "n_blocks": a.n_blocks,
         "baseline_r0": {k: v[1] for k, v in HONEST.items()},
         "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
         "cells": cells, "wall_clock_s": round(time.time() - t0, 1)},
        indent=1), encoding="utf-8")
    print(f"\nwrote {out}  ({len(cells)} cells, {time.time() - t0:.0f} s)")
    print("\nPaired per-subject tests decide this, not the difference of "
          "means -- the same lesson the Phase 0 boundary cells taught.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="all")
    ap.add_argument("--arms", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_blocks", type=int, default=3)
    ap.add_argument("--out", default="result_logs/multicondition_cells.json")
    args = ap.parse_args()
    args.corpora = (list(SOURCES) if args.corpora == "all"
                    else [c.strip() for c in args.corpora.split(",")])
    args.arms = (list(ARMS) if args.arms == "all"
                 else [x.strip() for x in args.arms.split(",")])
    for c in args.corpora:
        if c not in SOURCES:
            ap.error(f"unknown corpus {c}; known: {sorted(SOURCES)}")
    for x in args.arms:
        if x not in ARMS:
            ap.error(f"unknown arm {x}; known: {ARMS}")
    raise SystemExit(main(args))

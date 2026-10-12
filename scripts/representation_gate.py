#!/usr/bin/env python3
"""
Phase 0 — the gate. Does this pipeline decode ANYTHING on ds003626?

WHY THIS RUNS BEFORE THE REPRESENTATION LADDER
-----------------------------------------------
Within-subject word accuracy on ds003626 is 0.2788 against a chance of 0.250,
with 2 of 10 subjects clearing threshold. Before spending days asking whether a
richer representation lifts that, one question has to be answered: is the
pipeline decoding anything at all on this corpus, or is something upstream --
epoching, condition codes, the 1.0-3.5 s window -- broken?

`inner_speech_c012_action_128.0hz_1.0-45.0` answers it. 5,640 trials, all three
conditions, same subjects, same electrodes, same window, and **zero runs against
it in the entire project**. Decoding WHICH CONDITION a trial came from should be
easy: pronounced speech moves the articulators, visualized involves no speech at
all. If the pipeline cannot do that, the ladder would measure the bug rather
than the representation.

THE THREE CELLS, AND WHY THE THIRD IS THE INTERESTING ONE
----------------------------------------------------------
    3-way condition            expect >> 0.333. A failure stops the ladder.
    pronounced vs the rest     expect high; S2 C8 says this is muscular, so a
                               failure means the cache does not reproduce a
                               finding already established from it.
    inner vs visualized        UNKNOWN. Both covert, same arrow cue, same
                               session, same electrodes. They differ only in
                               whether covert articulation occurred. If this
                               clears threshold it is a NON-MUSCULAR covert
                               positive control -- the thing S2 C8 and S17 both
                               failed to supply, and which the project has
                               needed since.

THE BALANCE TRAP
----------------
The cache is 1128 / 2236 / 2276 -- a 1:2:2 ratio, because the acquisition
protocol runs one pronounced block and two each of inner and visualized. Left
unbalanced, a majority-class predictor scores 0.4035 against a nominal chance of
0.3333, and every threshold in `src/eval/stats.py` assumes 1/n_classes. The gate
would then "pass" on nothing at all. Trials are therefore subsampled per subject
PER SESSION to that cell's smallest condition count, seeded, with the counts
recorded in the run JSON.

A HIGH SCORE HERE IS NOT A CONTENT RESULT
------------------------------------------
PROTOCOL.md's content tripwires (4-class LOSO > 0.40, within-subject 4-class >
0.55) are about WORD IDENTITY. Condition decoding at 0.75 fires none of them and
must not be escalated to `/verify`.

Usage
-----
    python scripts/representation_gate.py
"""
from __future__ import annotations

# D2: OpenBLAS/MKL read this when the shared library loads, which happens on
# `import numpy`. Every existing driver in this repo calls os.environ.setdefault
# inside main() -- long after that -- so the value is written into the run JSON
# while the process actually runs on the default thread count. PROTOCOL.md
# operating rule 3 says thread count moves accuracy by ~0.0018 and changes which
# subjects clear threshold, so it is set HERE, before the first import.
import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, _os.environ["OMP_NUM_THREADS"])

import argparse                                                    # noqa: E402
import dataclasses                                                 # noqa: E402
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
from src.eval import protocols as P                                # noqa: E402
from src.eval.protocols import (assert_split_valid, split_hash,    # noqa: E402
                                subset)
from src.eval.stats import binom_sig_threshold, group_test         # noqa: E402
from src.models.bandpower import (FILTER_BANK, bandpower_features,  # noqa: E402
                                  make_classifier)
from src.utils.result_logger import ResultLogger                   # noqa: E402

CACHE = "inner_speech_c012_action_128.0hz_1.0-45.0"
SFREQ = 128.0
WINDOW = (1.0, 3.5)
COND_NAME = {0: "pronounced", 1: "inner", 2: "visualized"}

# task -> (label function over condition code, class names)
TASKS: "OrderedDict[str, Dict]" = OrderedDict([
    ("condition_3way", {
        "fn": lambda c: c,
        "names": ["pronounced", "inner", "visualized"],
        "why": "THE GATE. If this fails, epoching / condition codes / the "
               "1.0-3.5 s window are wrong and the ladder must not run."}),
    ("pronounced_vs_covert", {
        "fn": lambda c: 0 if c == 0 else 1,
        "names": ["pronounced", "inner+visualized"],
        "why": "S2 C8 established this is easy and MUSCULAR. A failure means "
               "the cache does not reproduce a finding already drawn from it."}),
    ("inner_vs_visualized", {
        "fn": lambda c: {1: 0, 2: 1}.get(c, -1),
        "names": ["inner", "visualized"],
        "why": "THE INTERESTING ONE. Both covert, same arrow cue, same "
               "session, same electrodes; they differ only in whether covert "
               "articulation occurred. Clearing threshold here would be a "
               "NON-MUSCULAR covert positive control, which S2 C8 and S17 "
               "both failed to supply."}),
])

PROTOCOLS = OrderedDict([("losso", "LOSSO"),
                         ("within_subject", "within-subject-5fold")])


def balance(trials, lab, rng) -> np.ndarray:
    """
    Subsample per (subject, session) to that cell's smallest class count.

    Applied to the TASK LABEL, not to the condition code, and re-applied for
    every task. Balancing conditions once is not enough: collapsing three
    balanced conditions into `pronounced vs {inner, visualized}` gives a 1:2
    split, so a majority-class predictor scores 0.667 against the 0.500 chance
    the threshold assumes -- the same defect the 1:2:2 cache has, one level
    down. `test_representation_gate.py` pins both.

    Per SESSION rather than per subject because the protocol runs one
    pronounced block and two each of the others within each session; balancing
    at the subject level would leave a session-by-class imbalance that LOSSO
    would then hand to the classifier as a free cue.
    """
    keep: List[int] = []
    by: Dict = {}
    for i, t in enumerate(trials):
        by.setdefault((t.subject, t.session), {}).setdefault(lab[i],
                                                             []).append(i)
    for cell, per_class in sorted(by.items()):
        n = min(len(v) for v in per_class.values())
        for c in sorted(per_class):
            keep.extend(rng.choice(per_class[c], size=n,
                                   replace=False).tolist())
    return np.sort(np.array(keep, dtype=int))


def generator(kind, trials, seed):
    if kind == "losso":
        return P.losso(trials, seed=seed, val_frac=0.2), P.LOSSO
    return (P.within_subject_kfold(trials, seed=seed, k=5, val_frac=0.2),
            P.WITHIN_SUBJECT_KFOLD)


def run_cell(task, proto, F, y, trials, bundle, a, counts) -> Dict:
    t0 = time.time()
    spec = TASKS[task]
    ncl = len(spec["names"])
    try:
        import threadpoolctl
        pools = [{"internal_api": p.get("internal_api"),
                  "num_threads": p.get("num_threads")}
                 for p in threadpoolctl.threadpool_info()]
    except Exception:
        pools = "threadpoolctl unavailable"

    logger = ResultLogger(
        model="bandpower_lr", dataset="inner_speech",
        protocol=PROTOCOLS[proto], task=f"GATE_{task}",
        task_name=f"gate_{task}_{proto}",
        class_names=spec["names"],
        config={"task": task, "protocol_key": proto, "balanced": True,
                "balanced_counts_per_cell": counts,
                "feature_bands_hz": str([list(b) for b in FILTER_BANK]),
                "n_features": int(F.shape[1]), "cache": CACHE, "sfreq": SFREQ,
                "tmin": WINDOW[0], "tmax": WINDOW[1], "C": 0.1,
                "seed": a.seed, "drop_emg_flagged": a.drop_emg,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
                "threadpool_info": str(pools)},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=CACHE, cache_sha256=bundle.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"Phase 0 gate: {task}, {PROTOCOLS[proto]}. {spec['why']} "
            f"Decodes CONDITION, not word identity, on the c012 cache which "
            f"had ZERO runs against it before this. Trials are SUBSAMPLED per "
            f"subject per session to the smallest condition count in that "
            f"cell: the cache is 1128/2236/2276, so unbalanced a "
            f"majority-class predictor scores 0.4035 against a nominal chance "
            f"of 0.3333 and every threshold in src/eval/stats.py would be "
            f"wrong. A high score here is NOT a content result and fires none "
            f"of PROTOCOL.md's content tripwires, which are about word "
            f"identity -- do not escalate a passing gate to /verify. "
            f"OMP_NUM_THREADS is pinned BEFORE the first import here, unlike "
            f"the existing drivers which set it inside main() after numpy is "
            f"already loaded."))

    gen, const = generator(proto, trials, a.seed)
    by: Dict[str, Dict] = {}
    for tr, va, te, meta in gen:
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(trials, tr), [], subset(trials, te), const,
                           require_val=False)
        clf = make_classifier(a.seed).fit(F[tr], y[tr])
        r = by.setdefault(str(meta["fold_id"]).split("/")[0],
                          {"c": 0, "n": 0,
                           "h": split_hash(subset(trials, tr), [],
                                           subset(trials, te))})
        r["c"] += int((clf.predict(F[te]) == y[te]).sum()); r["n"] += len(te)

    per_sub, thr_sub = [], []
    for sub, r in by.items():
        acc = r["c"] / r["n"]
        per_sub.append(acc)
        thr_sub.append(binom_sig_threshold(r["n"], ncl))
        yt = np.zeros(r["n"], dtype=int)
        yp = np.concatenate([np.zeros(r["c"], dtype=int),
                             np.ones(r["n"] - r["c"], dtype=int)])
        logger.add_fold(sub, yt, yp, split_hash=r["h"], n_val=0)
    logger.write(verbose=False)

    g = group_test(per_sub, 1.0 / ncl)
    return {"task": task, "protocol": proto, "n_classes": ncl,
            "accuracy": float(np.mean(per_sub)),
            "per_subject": [float(x) for x in per_sub],
            "chance": 1.0 / ncl, "threshold": float(np.mean(thr_sub)),
            "n_above": int(sum(1 for x, t in zip(per_sub, thr_sub) if x >= t)),
            "n_subjects": len(per_sub),
            "n_test_per_subject": int(np.mean([r["n"] for r in by.values()])),
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "run_id": logger.run_id, "drop_emg_flagged": a.drop_emg,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t_start = time.time()
    bundle = load_cache(CACHE, load_X=True, drop_emg_flagged=a.drop_emg)
    cond_all = np.array([t.label // 10 for t in bundle.trials])
    print(f"cache={CACHE}  X={bundle.X.shape}", flush=True)
    print("  unbalanced counts: "
          + ", ".join(f"{COND_NAME[c]} {int((cond_all == c).sum())}"
                      for c in (0, 1, 2)), flush=True)

    F_all = bandpower_features(bundle.X, SFREQ, WINDOW[0], WINDOW,
                               list(FILTER_BANK))

    cells: List[Dict] = []
    all_counts: Dict[str, Dict] = {}
    for task, spec in TASKS.items():
        # Balance PER TASK, on the task label. See balance()'s docstring: the
        # binary collapses re-unbalance what a one-shot condition balance fixed.
        lab_all = np.array([spec["fn"](c) for c in cond_all])
        rows_in = np.flatnonzero(lab_all >= 0)
        sub = [bundle.trials[i] for i in rows_in]
        keep = balance(sub, lab_all[rows_in], np.random.default_rng(a.seed))
        rows = rows_in[keep]
        y = lab_all[rows]
        trials = [dataclasses.replace(bundle.trials[i], label=int(v))
                  for i, v in zip(rows, y)]
        F = F_all[rows]

        counts = {n: int((y == k).sum()) for k, n in enumerate(spec["names"])}
        all_counts[task] = counts
        maj = max(counts.values()) / len(y)
        assert abs(maj - 1 / len(spec["names"])) < 1e-9, \
            f"{task} still unbalanced: majority-class {maj:.4f}"
        print(f"--- {task}  ({len(spec['names'])} classes, chance "
              f"{1 / len(spec['names']):.3f}) ---", flush=True)
        print(f"    balanced: " + ", ".join(f"{k} {v}" for k, v in
                                            counts.items())
              + f"   ({len(rows)} of {len(rows_in)} eligible trials kept)",
              flush=True)
        for proto in PROTOCOLS:
            c = run_cell(task, proto, F, y, trials, bundle, a, counts)
            cells.append(c)
            flag = "PASS" if c["n_above"] > c["n_subjects"] / 2 else "weak"
            print(f"    {PROTOCOLS[proto]:<22} acc={c['accuracy']:.4f}  "
                  f"thr={c['threshold']:.3f}  {c['n_above']}/"
                  f"{c['n_subjects']} subj  p={c['wilcoxon_p']:.4f}  "
                  f"[{flag}]  ({c['wall_clock_s']:.0f}s)", flush=True)
        print(flush=True)
    counts = all_counts

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"cache": CACHE, "seed": a.seed, "balanced": True,
         "balanced_counts_per_task": counts, "unbalanced_counts":
             {COND_NAME[c]: int((cond_all == c).sum()) for c in (0, 1, 2)},
         "drop_emg_flagged": a.drop_emg,
         "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
         "cells": cells, "wall_clock_s": round(time.time() - t_start, 1)},
        indent=1), encoding="utf-8")

    gate = [c for c in cells if c["task"] == "condition_3way"]
    ok = any(c["n_above"] > c["n_subjects"] / 2 for c in gate)
    print(f"wrote {out}  ({len(cells)} cells, {time.time() - t_start:.0f} s)")
    print(f"\nGATE: {'PASS' if ok else 'FAIL'} -- "
          + ("the pipeline decodes condition on this corpus, so epoching, "
             "labels and window are sound and the ladder may proceed."
             if ok else
             "the pipeline cannot decode condition. STOP. Something upstream "
             "is broken and the ladder would measure the bug."), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop_emg", action="store_true",
                    help="drop the 115 trials the dataset authors' EMG control "
                         "flagged but never removed from eeg-epo.fif")
    ap.add_argument("--out", default="result_logs/gate_condition_cells.json")
    raise SystemExit(main(ap.parse_args()))

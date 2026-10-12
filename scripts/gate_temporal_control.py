#!/usr/bin/env python3
"""
Is the ds003626 condition effect covert articulation, or session drift?

THE PROBLEM
-----------
`Paradigms_order = [1,2,2,3,3]` runs the conditions in contiguous blocks, and
the measurement is unambiguous: in all 30 sessions the ordinal positions are
`pronounced [0-39]  inner [40-119]  visualized [120-199]`. A single threshold
on within-session trial position separates inner from visualized at **1.0000
in every session**.

Condition is therefore not merely correlated with time-in-session, it is a
deterministic function of it. The two are perfectly collinear, so no
residualisation, covariate or regression control can separate them -- removing
time removes condition. The Phase 0 gate's 0.8604 within-subject
inner-vs-visualized cell is consistent with covert articulation AND with a
decoder that has learned nothing but electrode drift, and the cell alone cannot
tell them apart.

THE TEST THAT CAN
-----------------
Not a statistical control -- a geometric one. Drift is a function of elapsed
time; condition is not. So shrink the elapsed time and watch what survives.

For each session take the LAST w inner trials and the FIRST w visualized
trials. They straddle the block boundary, so they are adjacent in time: the
mean separation falls from ~80 trials at w=40 to ~10 at w=5, while the
condition difference is unchanged by construction.

    if accuracy HOLDS as w shrinks  -> the effect is condition
    if accuracy DECAYS toward chance -> the effect was elapsed time

THE MATCHED CONTROL THAT MAKES IT INTERPRETABLE
------------------------------------------------
A decay could also just be small-n. So every boundary cell is paired with a
drift control of IDENTICAL GEOMETRY: two adjacent w-wide windows taken from
INSIDE one condition block, where the temporal separation is the same and the
condition is constant. That control measures exactly how much drift alone buys
at that n and that spacing.

    boundary > drift control  -> condition information above drift
    boundary ~ drift control  -> the cell was drift

Two boundaries exist and both are run: inner|visualized (the interesting one,
both covert) and pronounced|inner (where S2 C8 predicts a large muscular
difference, so it doubles as a positive control on this design -- if the
boundary test cannot detect overt speech against imagined at close range, the
design is too insensitive to trust when it reports a null).

Usage
-----
    python scripts/gate_temporal_control.py
"""
from __future__ import annotations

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
from typing import Dict, List, Tuple                               # noqa: E402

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
SFREQ, WINDOW = 128.0, (1.0, 3.5)
COND = {0: "pronounced", 1: "inner", 2: "visualized"}

# (early condition, late condition) -- blocks run 0, then 1, then 2
BOUNDARIES = OrderedDict([
    ("inner|visualized", (1, 2)),
    ("pronounced|inner", (0, 1)),
])
WIDTHS = (40, 20, 10, 5)


def session_blocks(trials) -> Dict[Tuple[str, str], Dict[int, List[int]]]:
    """(subject, session) -> condition -> row indices, in acquisition order."""
    by: Dict = {}
    for i, t in enumerate(trials):
        by.setdefault((t.subject, t.session), []).append((t.trial_index, i))
    out = {}
    for cell, rows in by.items():
        rows.sort()
        per: Dict[int, List[int]] = {}
        for _, i in rows:
            per.setdefault(trials[i].label // 10, []).append(i)
        out[cell] = per
    return out


def drift_block(blocks, lo_c, hi_c) -> int:
    """
    Which of the two blocks hosts the drift control.

    The pronounced block is 40 trials against inner's and visualized's 80
    (Paradigms_order=[1,2,2,3,3] runs it once), and a drift control needs 2w
    trials from a SINGLE block. Anchoring pronounced|inner's control in
    pronounced would therefore lose every width above 20 -- exactly the narrow
    widths that carry the argument. Host it in the larger block instead.
    """
    tot = {c: sum(len(per.get(c, [])) for per in blocks.values())
           for c in (lo_c, hi_c)}
    return max(tot, key=lambda c: (tot[c], -c))


def run_length(per) -> int:
    """
    Trials per RUN, inferred from the pronounced block.

    Paradigms_order=[1,2,2,3,3] runs pronounced exactly once, so its block IS
    one run. Every other block is a whole number of runs of that length --
    verified across all 30 sessions, including the three irregular ones
    (40/40/120, 20/60/20, 28/56/56), which all divide evenly.
    """
    return len(per.get(0, []))


def drift_break_rows(blocks, cond_c, w, cells=None):
    """
    The control the first live result showed was missing.

    A block boundary is not only a change of condition -- it is also a RUN
    BREAK, where the subject rests, is re-instructed, moves and re-engages.
    The smooth drift control in drift_rows() sits INSIDE a single run at every
    w <= 20, so it cannot calibrate that. Everything the boundary test
    attributed to condition is, on that evidence alone, equally attributable to
    crossing a run break.

    This control crosses a run break with CONDITION HELD CONSTANT: the last w
    trials of one run against the first w of the next, both inside the same
    condition block. Same geometry, same n, same adjacency, same break.

        boundary > drift_break  -> condition information beyond the break
        boundary ~ drift_break  -> the effect was the run break, not condition
    """
    rows, lab, skipped = [], [], 0
    for cell, per in sorted(blocks.items()):
        a, rl = per.get(cond_c, []), run_length(per)
        if ((cells is not None and cell not in cells)
                or rl < w or len(a) < rl + w):
            skipped += 1
            continue
        rows.extend(a[rl - w:rl]); lab.extend([0] * w)
        rows.extend(a[rl:rl + w]); lab.extend([1] * w)
    return np.array(rows, int), np.array(lab, int), skipped


def eligible(blocks, lo_c, hi_c, drift_c, w):
    """
    Sessions that can supply BOTH cells at width w, and subjects with at least
    two such sessions.

    Both cells are restricted to this one set. Letting them run on different
    session sets would compare two different samples of subjects and sessions,
    which is the confound the matched geometry exists to remove -- and the
    per-session skip alone left sub-03 with a single session, which `losso`
    rightly refuses.
    """
    ok = [cell for cell, per in sorted(blocks.items())
          if len(per.get(lo_c, [])) >= w and len(per.get(hi_c, [])) >= w
          and len(per.get(drift_c, [])) >= 2 * w
          and run_length(per) >= w                       # run-break control
          and len(per.get(drift_c, [])) >= run_length(per) + w]
    n_ses = {}
    for sub, _ in ok:
        n_ses[sub] = n_ses.get(sub, 0) + 1
    keep = [c for c in ok if n_ses[c[0]] >= 2]        # LOSSO needs 2 sessions
    dropped = sorted({c[0] for c in ok} - {c[0] for c in keep})
    return keep, len(blocks) - len(keep), dropped


def boundary_rows(blocks, lo_c, hi_c, w, cells=None):
    """Last w of the earlier block vs first w of the later block."""
    rows, lab, skipped = [], [], 0
    for cell, per in sorted(blocks.items()):
        a, b = per.get(lo_c, []), per.get(hi_c, [])
        if (cells is not None and cell not in cells) or len(a) < w or len(b) < w:
            skipped += 1
            continue
        rows.extend(a[-w:]); lab.extend([0] * w)
        rows.extend(b[:w]);  lab.extend([1] * w)
    return np.array(rows, int), np.array(lab, int), skipped


def drift_rows(blocks, cond_c, w, cells=None, at_leading_edge=False):
    """
    Two adjacent w-wide windows INSIDE one condition block -- identical
    geometry to the boundary test, condition held constant.

    The anchor matters and is not cosmetic. The control must sit in the SAME
    REGION OF THE SESSION as the boundary it calibrates, because drift is not
    uniform: impedance settling, alpha and fatigue all differ between the start
    and the end of a 200-trial session. Hosting inner|visualized's control in
    the visualized block and anchoring it at that block's trailing edge would
    measure drift at the very end of the session against a boundary that sits
    at its middle -- and any difference between the two would then be
    attributable to session position rather than to condition.

    So the control hugs the boundary from whichever side hosts it: trailing
    edge when hosted in the earlier block, leading edge when hosted in the
    later one.
    """
    rows, lab, skipped = [], [], 0
    for cell, per in sorted(blocks.items()):
        a = per.get(cond_c, [])
        if (cells is not None and cell not in cells) or len(a) < 2 * w:
            skipped += 1
            continue
        pair = ((a[:w], a[w:2 * w]) if at_leading_edge
                else (a[-2 * w:-w], a[-w:]))
        rows.extend(pair[0]); lab.extend([0] * w)
        rows.extend(pair[1]); lab.extend([1] * w)
    return np.array(rows, int), np.array(lab, int), skipped


def run(kind, name, w, rows, lab, F, trials, bundle, a, skipped) -> Dict:
    t0 = time.time()
    y = lab
    tr_list = [dataclasses.replace(trials[i], label=int(v))
               for i, v in zip(rows, y)]
    Fx = F[rows]
    by: Dict[str, Dict] = {}
    for tr, va, te, meta in P.losso(tr_list, seed=a.seed, val_frac=0.2):
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(tr_list, tr), [], subset(tr_list, te),
                           P.LOSSO, require_val=False)
        clf = make_classifier(a.seed).fit(Fx[tr], y[tr])
        r = by.setdefault(str(meta["fold_id"]).split("/")[0],
                          {"c": 0, "n": 0,
                           "h": split_hash(subset(tr_list, tr), [],
                                           subset(tr_list, te))})
        r["c"] += int((clf.predict(Fx[te]) == y[te]).sum()); r["n"] += len(te)

    per, thr = [], []
    logger = ResultLogger(
        model="bandpower_lr", dataset="inner_speech", protocol="LOSSO",
        task=f"TEMPORAL_{kind}_{name.replace('|', '_vs_')}_w{w}",
        task_name=f"temporal_{kind}_w{w}",
        class_names=(name.split("|") if kind == "boundary"
                     else [f"{name}_run_k", f"{name}_run_k+1"]
                     if kind == "drift_break"
                     else [f"{name}_early", f"{name}_late"]),
        config={"kind": kind, "contrast": name, "width_trials": w,
                "sessions_skipped_too_small": skipped,
                "n_trials": int(len(rows)), "n_features": int(F.shape[1]),
                "cache": CACHE, "seed": a.seed, "C": 0.1,
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=CACHE, cache_sha256=bundle.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            "ds003626 condition is a DETERMINISTIC FUNCTION of time-in-session: "
            "Paradigms_order=[1,2,2,3,3] gives contiguous blocks at ordinal "
            "positions pron [0-39] inner [40-119] vis [120-199] in all 30 "
            "sessions, and a single threshold on position separates inner from "
            "visualized at 1.0000 everywhere. The two are perfectly collinear, "
            "so no residualisation can separate them. This run shrinks the "
            "ELAPSED TIME instead: 'boundary' cells take the last w trials of "
            "one block against the first w of the next, which are adjacent in "
            "time while the condition difference is unchanged. Two matched "
            "controls of IDENTICAL geometry, both condition-constant: 'drift' "
            "is two adjacent w-wide windows inside one run, measuring what "
            "smooth drift alone buys; 'drift_break' is the last w trials of "
            "one run against the first w of the next, inside one condition "
            "block. drift_break is the DECISIVE one, because a block boundary "
            "is also a RUN BREAK -- rest, re-instruction, movement, "
            "re-engagement -- which the in-run control cannot calibrate at "
            "w<=20. boundary > drift_break means condition information beyond "
            "the break; boundary ~ drift_break means the effect WAS the break. "
            "Run length is inferred as the pronounced block size, since "
            "Paradigms_order=[1,2,2,3,3] runs pronounced exactly once; all 30 "
            "sessions divide evenly. NOT a content result: this decodes "
            "condition, not word identity, and fires none of PROTOCOL.md's "
            "content tripwires."))
    for sub, r in by.items():
        per.append(r["c"] / r["n"]); thr.append(binom_sig_threshold(r["n"], 2))
        logger.add_fold(sub, np.zeros(r["n"], int),
                        np.concatenate([np.zeros(r["c"], int),
                                        np.ones(r["n"] - r["c"], int)]),
                        split_hash=r["h"], n_val=0)
    logger.write(verbose=False)
    g = group_test(per, 0.5)
    return {"kind": kind, "contrast": name, "width": w,
            "accuracy": float(np.mean(per)),
            "per_subject": [float(x) for x in per],
            "threshold": float(np.mean(thr)), "chance": 0.5,
            "n_above": int(sum(1 for x, t in zip(per, thr) if x >= t)),
            "n_subjects": len(per), "n_trials": int(len(rows)),
            "n_test_per_subject": int(np.mean([r["n"] for r in by.values()])),
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "sessions_skipped": skipped, "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    bundle = load_cache(CACHE, load_X=True)
    F = bandpower_features(bundle.X, SFREQ, WINDOW[0], WINDOW,
                           list(FILTER_BANK))
    blocks = session_blocks(bundle.trials)
    print(f"cache={CACHE}  X={bundle.X.shape}  {len(blocks)} sessions\n",
          flush=True)

    cells: List[Dict] = []
    for name, (lo, hi) in BOUNDARIES.items():
        dc = drift_block(blocks, lo, hi)
        print(f"=== {name} ===   drift control hosted in {COND[dc]}",
              flush=True)
        print(f"{'w':>4}  {'boundary':>24}   {'drift (in-run)':>24}   "
              f"{'drift (RUN BREAK)':>24}   lift vs break", flush=True)
        for w in WIDTHS:
            cells_ok, skipped, dropped = eligible(blocks, lo, hi, dc, w)
            br, bl, bs = boundary_rows(blocks, lo, hi, w, cells_ok)
            dr, dl, ds = drift_rows(blocks, dc, w, cells_ok,
                                    at_leading_edge=(dc == hi))
            kr, kl, ks = drift_break_rows(blocks, dc, w, cells_ok)
            if not len(kr) or not len(br) or not len(dr) \
                    or len({c[0] for c in cells_ok}) < 3:
                print(f"{w:>4}  (too few eligible sessions: "
                      f"{len(cells_ok)} sessions, "
                      f"{len({c[0] for c in cells_ok})} subjects)", flush=True)
                continue
            if dropped:
                print(f"      [w={w}: dropped {', '.join(dropped)} "
                      f"-- fewer than 2 eligible sessions]", flush=True)
            b = run("boundary", name, w, br, bl, F, bundle.trials, bundle,
                    a, bs)
            d = run("drift", COND[dc], w, dr, dl, F, bundle.trials, bundle,
                    a, ds)
            k = run("drift_break", COND[dc], w, kr, kl, F, bundle.trials,
                    bundle, a, ks)
            # The comparison is only meaningful if all three cells ran on the
            # same subjects with the same amount of data. Assert it rather than
            # trusting eligible() to have been called correctly.
            for other, nm in ((d, "drift"), (k, "drift_break")):
                assert b["n_subjects"] == other["n_subjects"], \
                    (f"w={w}: boundary saw {b['n_subjects']} subjects, {nm} "
                     f"{other['n_subjects']} -- the samples must match")
                assert b["n_trials"] == other["n_trials"], \
                    f"w={w}: {nm} {b['n_trials']} vs {other['n_trials']}"
            for c_ in (b, d, k):
                c_["drift_hosted_in"] = COND[dc]
                c_["subjects_dropped"] = dropped
            cells.extend([b, d, k])
            lift = b["accuracy"] - k["accuracy"]           # vs the RUN BREAK
            v = ("condition > run break" if lift > 0.03 else
                 "INDISTINGUISHABLE FROM THE RUN BREAK" if lift <= 0.01 else
                 "marginal")
            print(f"{w:>4}  {b['accuracy']:.4f} {b['n_above']:>2}/"
                  f"{b['n_subjects']} p={b['wilcoxon_p']:.4f}   "
                  f"{d['accuracy']:.4f} {d['n_above']:>2}/"
                  f"{d['n_subjects']} p={d['wilcoxon_p']:.4f}   "
                  f"{k['accuracy']:.4f} {k['n_above']:>2}/"
                  f"{k['n_subjects']} p={k['wilcoxon_p']:.4f}   "
                  f"{lift:+.4f}  {v}", flush=True)
        print(flush=True)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"cache": CACHE, "seed": a.seed, "widths": list(WIDTHS),
         "boundaries": {k: list(v) for k, v in BOUNDARIES.items()},
         "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
         "cells": cells, "wall_clock_s": round(time.time() - t0, 1)},
        indent=1), encoding="utf-8")
    print(f"wrote {out}  ({len(cells)} cells, {time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="result_logs/gate_temporal_cells.json")
    raise SystemExit(main(ap.parse_args()))

#!/usr/bin/env python3
"""
Collect the S2 C1 / C3 / C4 Route B control cells and emit their statistics.

Cells are found by `config.control_cell`, an exact field written by
scripts/route_b_c1_c3.py and scripts/route_b_c4.py -- NOT by substring matching
on run notes. The Route B verdict document records why: "cell 3" is a prefix of
"cell 3b", and a substring match silently reported a one-channel result as a
six-channel one. An exact key cannot do that.

Where a cell was run more than once (the C1/C3 sweep was re-run after a
mistyped comparator constant, and C4 after a uid collision was fixed), the
MOST RECENT run wins and the superseded ones are listed so the count in
result_logs/runs is accountable.

Usage
-----
    python scripts/make_route_b_c1_c4_report.py

Emits result_logs/route_b_c1_c4_cells.json, the machine-readable companion to
the narrative in result_logs/route_b_c1_c4.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import summarize_run  # noqa: E402

RUNS = PROJECT_ROOT / "result_logs" / "runs"
OUT_MD = PROJECT_ROOT / "result_logs" / "route_b_c1_c4.md"
OUT_JSON = PROJECT_ROOT / "result_logs" / "route_b_c1_c4_cells.json"

BASELINE_RUN = "20260802_030314_bandpower_lr_karaone_route_b_LOSO"
C4_SUBJECTS = ["MM12", "MM14", "MM16", "MM21"]


def load_cells() -> Tuple[Dict[str, dict], Dict[str, List[str]]]:
    """control_cell -> newest run summary, plus the superseded run_ids."""
    best: Dict[str, dict] = {}
    seen: Dict[str, List[str]] = {}
    for p in sorted(RUNS.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        cell = (d.get("config") or {}).get("control_cell")
        if not cell:
            continue
        seen.setdefault(cell, []).append(d["run_id"])
        prev = best.get(cell)
        if prev is None or d["timestamp"] > prev["timestamp"]:
            best[cell] = d
    superseded = {c: [r for r in ids if r != best[c]["run_id"]]
                  for c, ids in seen.items()}
    return best, superseded


def stat_row(d: dict) -> dict:
    s = summarize_run(d)
    return {
        "run_id": s["run_id"], "acc": s["accuracy"],
        "thr_pooled": s["sig_thr_pooled"], "thr_subj": s["sig_thr_per_subject"],
        "n_above": s["n_above_thr"], "n_subj": s["n_subjects"],
        "n_test": s["n_test"], "wilcoxon_p": s["wilcoxon_p"],
        "ci": (s["ci95_lo"], s["ci95_hi"]),
        "per_subject": s["per_subject_accuracy"],
        "folds": [f.get("fold_id") for f in d.get("folds", [])],
        "n_features": (d.get("config") or {}).get("n_features"),
        "n_channels": (d.get("config") or {}).get("n_channels"),
    }


def fmt(r: dict, ref: Optional[float] = None) -> str:
    d = f"{r['acc'] - ref:+.4f}" if ref is not None else "—"
    return (f"| {r['acc']:.4f} | {d} | {r['thr_pooled']:.3f} | "
            f"{r['n_above']}/{r['n_subj']} | {r['wilcoxon_p']:.4f} | "
            f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] |")


def main(a) -> int:
    best, superseded = load_cells()
    if not best:
        raise SystemExit("no runs carry config.control_cell — run "
                         "scripts/route_b_c1_c3.py and scripts/route_b_c4.py")

    base = stat_row(json.loads((RUNS / f"{BASELINE_RUN}.json").read_text()))
    ref = base["acc"]

    # The 14-subject baseline restricted to the four subjects the FIRST C4 pass
    # could use. Retained so the superseded 4-subject figures stay readable;
    # C4 now runs on all 14, so its reference is the full baseline.
    by_sub = {f.replace("sub-", ""): v
              for f, v in zip(base["folds"], base["per_subject"])}
    base4 = float(np.mean([by_sub[s] for s in C4_SUBJECTS]))

    rows = {c: stat_row(d) for c, d in best.items()}
    out = {"baseline": base, "baseline_4subject_slice": base4,
           "cells": rows, "superseded": superseded}
    OUT_JSON.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    def block(keys, reference):
        lines = []
        for k in keys:
            if k in rows:
                lines.append(f"| {k} " + fmt(rows[k], reference))
        return "\n".join(lines)

    c1 = [f"C1 {lo:g}-{hi:g} Hz" for lo, hi in
          [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]]
    c1hp = [f"C1-hp {lo:g}-{hi:g} Hz" for lo, hi in
            [(4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]]
    c4 = ["C4-cached4", "C4-0", "C4-base2s", "C4-far", "C4-mid", "C4-near",
          "C4-null-rest", "C4-null-speech"]

    print(f"baseline (14 subj): {ref:.4f}   "
          f"slice over the first pass's 4 subjects: {base4:.4f}\n")
    hdr = "| cell | acc | delta | thr | above | Wilcoxon p | 95% CI |"
    sep = "|---|---|---|---|---|---|---|"
    for title, keys, r in (("C0/C1", ["C0"] + c1, ref),
                           ("C3/C1-hp", ["C3", "C3b"] + c1hp, ref),
                           ("C4", c4, ref)):
        print(f"\n## {title}\n{hdr}\n{sep}\n{block(keys, r)}")

    print(f"\n-> {OUT_JSON}")
    dup = {c: v for c, v in superseded.items() if v}
    if dup:
        print(f"\nsuperseded runs (older duplicates of a re-run cell): "
              f"{sum(len(v) for v in dup.values())} across {len(dup)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(argparse.ArgumentParser().parse_args()))

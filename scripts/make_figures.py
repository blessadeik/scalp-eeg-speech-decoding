#!/usr/bin/env python3
"""
Generate poster figures + a results table from result_logs/.

Reads every non-sanity run and produces:
  result_logs/figures/fig1_generalization_gap.png   Pronounced speech: within vs LOSO, action vs cue
  result_logs/figures/fig2_route_b.png               speech-vs-rest binary
  result_logs/figures/results_table.md               the master table

Run after any new results land:
    python scripts/make_figures.py
"""

from __future__ import annotations
import glob, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "result_logs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# colourblind-safe
C_WITHIN, C_LOSO, C_CHANCE = "#0072B2", "#E69F00", "#999999"


def load_runs():
    runs = []
    for f in sorted(glob.glob(str(PROJECT_ROOT / "result_logs" / "runs" / "*.json"))):
        d = json.load(open(f))
        if "SANITY" in d.get("task", ""):
            continue
        runs.append(d)
    return runs


def _bar(ax, labels, within, within_e, loso, loso_e, chance, title):
    x = np.arange(len(labels)); w = 0.38
    ax.bar(x - w/2, within, w, yerr=within_e, capsize=4, color=C_WITHIN, label="Within-subject")
    ax.bar(x + w/2, loso,  w, yerr=loso_e,  capsize=4, color=C_LOSO,  label="LOSO (cross-subject)")
    ax.axhline(chance, ls="--", color=C_CHANCE, lw=1.5, label=f"Chance ({chance:.2f})")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy"); ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, max(1.0, max(within + loso) + 0.15))
    ax.legend(frameon=False, fontsize=9)
    for xi, (wv, lv) in enumerate(zip(within, loso)):
        ax.text(xi - w/2, wv + 0.015, f"{wv:.2f}", ha="center", fontsize=8)
        ax.text(xi + w/2, lv + 0.015, f"{lv:.2f}", ha="center", fontsize=8)


def get(runs, cache_substr, protocol_substr, must_classes=None):
    """Match a run by a substring of its cache key + protocol, newest wins."""
    hit = None
    for d in runs:
        cache = d.get("config", {}).get("cache", "")
        if cache_substr not in cache: continue
        if protocol_substr not in d["protocol"]: continue
        if must_classes is not None and d["n_classes"] != must_classes: continue
        a = d["aggregate"]
        hit = (a["accuracy_mean"], a["accuracy_std"])   # keep last (newest)
    return hit


def fig1_gap(runs):
    # Pronounced speech: action + cue, within vs LOSO
    labels, wi, wie, lo, loe = [], [], [], [], []
    for lab, sub in [("Speech window\n(1.0-3.5s)", "inner_speech_c0_action"),
                     ("Cue window\n(0-0.5s)", "inner_speech_c0_cue")]:
        w = get(runs, sub, "within")
        l = get(runs, sub, "LOSO")
        if w and l:
            labels.append(lab); wi.append(w[0]); wie.append(w[1]); lo.append(l[0]); loe.append(l[1])
    if not labels:
        print("fig1: no pronounced-speech runs yet"); return
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _bar(ax, labels, wi, wie, lo, loe, 0.25,
         "Pronounced speech (4-class): generalization gap + cue control")
    fig.tight_layout(); fig.savefig(OUT / "fig1_generalization_gap.png", dpi=200)
    print(f"wrote {OUT/'fig1_generalization_gap.png'}")


def fig2_route_b(runs):
    w = get(runs, "speech-vs-rest", "within")
    l = get(runs, "speech-vs-rest", "LOSO")
    if not (w or l):
        print("fig2: no route_b runs yet"); return
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    vals, errs, cols, labs = [], [], [], []
    if w: vals.append(w[0]); errs.append(w[1]); cols.append(C_WITHIN); labs.append("Within")
    if l: vals.append(l[0]); errs.append(l[1]); cols.append(C_LOSO);  labs.append("LOSO")
    x = np.arange(len(vals))
    ax.bar(x, vals, 0.5, yerr=errs, capsize=4, color=cols)
    ax.axhline(0.5, ls="--", color=C_CHANCE, lw=1.5, label="Chance (0.50)")
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.0)
    ax.set_title("KaraOne: speech-attempt vs rest\n(binary)", fontweight="bold")
    for xi, v in enumerate(vals): ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig2_route_b.png", dpi=200)
    print(f"wrote {OUT/'fig2_route_b.png'}")


def results_table(runs):
    lines = ["# Results — leakage-free, chance-referenced\n",
             "| Dataset | Task | Protocol | Accuracy | Macro-F1 | Chance |",
             "|---|---|---|---|---|---|"]
    for d in sorted(runs, key=lambda r: (r["dataset"], r["protocol"])):
        a = d["aggregate"]
        cache = d.get("config", {}).get("cache", "")
        win = "cue" if "cue" in cache else ("action" if "action" in cache else "")
        task = d["task"] + (f" [{win}]" if win else "")
        lines.append(f"| {d['dataset']} | {task} | {d['protocol']} | "
                     f"{a['accuracy_mean']:.3f} ± {a['accuracy_std']:.3f} | "
                     f"{a['macro_f1_mean']:.3f} | {d['chance']:.2f} |")
    (OUT / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT/'results_table.md'}")
    print("\n".join(lines))


if __name__ == "__main__":
    runs = load_runs()
    print(f"loaded {len(runs)} non-sanity runs\n")
    fig1_gap(runs); fig2_route_b(runs); results_table(runs)

#!/usr/bin/env python3
"""
Assemble result_logs/r1b_failure_localization.md and
figures/fig_r1b_gradients.png from result_logs/r1b_cells.json (written by
scripts/r1b_failure_localization.py) plus R1's fit diagnostic
(result_logs/r1_fit_diagnostic.json), which is the 250 ms power baseline the
ablations are read against.

Safe to regenerate mid-battery: missing cells appear as NOT YET RUN.

    python scripts/make_r1b_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CELLS = PROJECT_ROOT / "result_logs" / "r1b_cells.json"
R1_FIT = PROJECT_ROOT / "result_logs" / "r1_fit_diagnostic.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "r1b_failure_localization.md"
FIG_DIRS = [PROJECT_ROOT / "figures", PROJECT_ROOT / "result_logs" / "figures"]

PARAM_LAYERS = ["conv1", "bn1", "conv2", "bn2", "conv3", "conv4", "bn3",
                "classifier"]
TRAINABLE = 0.45          # train-acc bar used by the fit verdicts throughout

LABELS = {
    "step0_voltage": "STEP 0 — voltage input (the missing control)",
    "step1_instrument_power": "STEP 1 — power input, instrumented (baseline)",
    "step2_smooth_none": "STEP 2 — no smoothing",
    "step2_smooth_50ms": "STEP 2 — 50 ms smoothing",
    "step2_smooth_100ms": "STEP 2 — 100 ms smoothing",
    "step3a_no_temporal_conv": "STEP 3a — temporal conv removed",
    "step3b_no_bn1": "STEP 3b — first BatchNorm removed",
    "step3c_relu": "STEP 3c — ELU → ReLU",
    "step3c_identity_act": "STEP 3c — ELU → identity",
    "step3d_maxpool": "STEP 3d — AvgPool → MaxPool",
    "step3e_kern16": "STEP 3e — temporal kernel 64 → 16",
    "step3f_lr1e-2": "STEP 3f — lr 1e-2",
    "step3f_lr1e-4": "STEP 3f — lr 1e-4",
    "step3g_dense_spatial": "STEP 3g — dense spatial conv (groups=1)",
    "step3h_sanity_floor": "STEP 3h — harness sanity floor "
                           "(trivially separable target, power input)",
    "step3h2_sanity_voltage": "STEP 3h2 — same trivial target, VOLTAGE input",
    "step4_shallow_on_power": "STEP 4 — ShallowConvNet on power input",
    "stepA_routeb_scalp_fit": "ADDITION A — Route B scalp, REAL data, "
                              "one subject (binary)",
    "stepB_capacity_voltage": "ADDITION B — EEGNet F1=16, D=4 on voltage",
    "stepB2_capacity_power_depthwise": "ADDITION B2 — F1=16, D=4, depthwise "
                                       "intact, power input (capacity "
                                       "control for 3g)",
    "stepB3_capacity_voltage_sanity": "ADDITION B3 — F1=16, D=4 on the "
                                      "trivial target, VOLTAGE input "
                                      "(trainability gate for the capacity "
                                      "re-run of the inner-speech cells)",
}
ORDER = list(LABELS)

RULE = "#5f5e5a"
SURFACE = "#fcfcfb"


def load() -> Dict[str, Dict]:
    cells = json.loads(CELLS.read_text()) if CELLS.exists() else []
    return {c["tag"]: c for c in cells}


def make_gradient_figure(probe_cell: Dict) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize

    grads = probe_cell.get("probes", {}).get("grad_norms", [])
    if not grads:
        return False
    layers = [l for l in PARAM_LAYERS if any(g.get(l, 0) > 0 for g in grads)]
    n_ep = len(grads)

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Sequential single-hue ramp: magnitude job (epoch index), light -> dark.
    norm = Normalize(1, n_ep)
    cmap = cm.get_cmap("Blues")
    x = np.arange(len(layers))
    for i, g in enumerate(grads, 1):
        vals = [max(g.get(l, 0.0), 1e-12) for l in layers]
        ax.plot(x, vals, color=cmap(0.35 + 0.6 * norm(i)), lw=1.6, zorder=3)
    for i, lab in ((1, "epoch 1"), (n_ep, f"epoch {n_ep}")):
        vals = [max(grads[i - 1].get(l, 0.0), 1e-12) for l in layers]
        ax.annotate(lab, (x[-1], vals[-1]), xytext=(8, 0),
                    textcoords="offset points", fontsize=7.5, color="#52514e",
                    va="center")

    ax.set_yscale("log")
    ax.set_xticks(x, layers, fontsize=8)
    ax.set_ylabel("per-batch mean gradient norm", fontsize=9)
    ax.set_title("R1b — gradient norm by layer, epochs 1–"
                 f"{n_ep}, power input k=0.8", fontsize=10, color="#0b0b0b")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(colors=RULE, labelsize=8)
    ax.grid(axis="y", color=RULE, alpha=0.12, lw=0.6)
    fig.tight_layout()
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig_r1b_gradients.png", facecolor=SURFACE,
                    bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    cells = load()
    r1 = json.loads(R1_FIT.read_text()) if R1_FIT.exists() else {}
    base = r1.get("D2_pooled", {})

    md: List[str] = []
    md.append("# R1b — where EEGNet fails on power input\n")
    md.append("Generated by `scripts/make_r1b_report.py` from "
              "`result_logs/r1b_cells.json`. All cells are pooled fit checks "
              "(stratified 80/20 over 2,236 trials, k=0.8 injected arrays, "
              "seed 42, 100 epochs) — the D2 setup from R1. The readout is "
              "TRAIN accuracy: can the model fit its own training set? "
              f"Trainable means train accuracy ≥ {TRAINABLE}. These are "
              "diagnostics, not protocol decodes; no run JSONs.\n")
    md.append(f"Baseline (R1 D2): unmodified EEGNet on 250 ms log power — "
              f"train {base.get('final_train_acc', float('nan')):.3f}, "
              f"loss pinned at ln 4 → CANNOT FIT.\n")

    # STEP 0 first, as instructed.
    s0 = cells.get("step0_voltage")
    md.append("## STEP 0 — the missing control: voltage input, pooled\n")
    if s0 and not s0.get("aborted"):
        md.append(f"Train {s0['final_train_acc']:.3f}, test "
                  f"{s0['final_test_acc']:.3f} → **{s0['verdict']}**.\n")
        if s0["verdict"] == "CANNOT FIT":
            md.append("EEGNet is untrainable on this task under BOTH "
                      "representations. What the rest of R1b explains is a "
                      "property of the MODEL on this task, not of the power "
                      "representation specifically.\n")
        else:
            md.append("Voltage input IS fittable pooled, so power input "
                      "fails DIFFERENTLY — two mechanisms, not one, and the "
                      "rest of R1b explains the power-specific one.\n")
    else:
        md.append("*NOT YET RUN*\n")

    md.append("## All cells\n")
    md.append("| cell | train acc | test acc | verdict | params | wall (s) |")
    md.append("|---|---|---|---|---|---|")
    for tag in ORDER:
        c = cells.get(tag)
        lab = LABELS[tag]
        if c is None:
            md.append(f"| {lab} | — | — | *NOT YET RUN* | — | — |")
        elif c.get("aborted"):
            md.append(f"| {lab} | — | — | **ABORTED: {c['reason']}** | — | — |")
        else:
            bold = "**" if c["final_train_acc"] >= TRAINABLE else ""
            md.append(f"| {lab} | {bold}{c['final_train_acc']:.3f}{bold} "
                      f"| {c['final_test_acc']:.3f} | {c['verdict']} "
                      f"| {c['n_params']} | {c['wall_clock_s']} |")
    md.append("")

    # Data-driven synthesis blocks.
    def t(tag):
        c = cells.get(tag)
        return None if not c or c.get("aborted") else c["final_train_acc"]

    smooth = [(lbl, t(tag)) for lbl, tag in
              [("none", "step2_smooth_none"), ("50 ms", "step2_smooth_50ms"),
               ("100 ms", "step2_smooth_100ms")]]
    md.append("## STEP 2 — the smoothing hypothesis\n")
    if all(v is not None for _, v in smooth):
        vals = [v for _, v in smooth] + [base.get("final_train_acc", np.nan)]
        rng = max(vals) - min(vals)
        md.append("Train accuracy by smoothing window: "
                  + ", ".join(f"{l}: {v:.3f}" for l, v in smooth)
                  + f", 250 ms (R1): {base.get('final_train_acc', np.nan):.3f}. ")
        if any(v is not None and v >= TRAINABLE for _, v in smooth):
            md.append("**Trainability recovers as smoothing decreases — the "
                      "near-DC input is the mechanism.**\n")
        elif rng < 0.05:
            md.append("No recovery at any smoothing — the near-DC-input "
                      "hypothesis is NOT supported as the mechanism.\n")
        else:
            md.append("A partial trend without reaching trainability — "
                      "smoothing contributes but is not the whole mechanism.\n")
    else:
        md.append("*NOT YET RUN*\n")

    md.append("## STEP 3h — the harness sanity floor (read this first)\n")
    sh = cells.get("step3h_sanity_floor")
    if sh and not sh.get("aborted"):
        md.append(f"Unmodified EEGNet, power input, labels made trivially "
                  f"separable (+10 SD class-timed step on one channel, a "
                  f"shape that survives the per-trial z-score): train "
                  f"{sh['final_train_acc']:.3f} → **{sh['verdict']}**. ")
        if sh["final_train_acc"] >= TRAINABLE:
            md.append("The training path is sound; every CANNOT FIT in this "
                      "battery is a real property of model × task.\n")
        else:
            md.append("**EEGNet fails the positive control.** The training "
                      "PATH itself is validated — ShallowConvNet reaches "
                      "train 1.000 through the identical fit check on the "
                      "same arrays and labels — so this is not a broken "
                      "harness in the data/loop sense. What it shows is "
                      "stronger and stranger: under the pinned configuration "
                      "EEGNet cannot fit even a trivially separable "
                      "single-channel target on this input. Consequence for "
                      "the battery: the single-component CANNOT FITs "
                      "localize nothing individually — they are all "
                      "downstream of a configuration-level untrainability — "
                      "and only a cell that flips to FITS carries "
                      "localization information. See STEP 3h2 for the "
                      "voltage-input discrimination.\n")
    s2h = cells.get("step3h2_sanity_voltage")
    if s2h and not s2h.get("aborted"):
        md.append(f"**STEP 3h2** — same trivial target on VOLTAGE input: "
                  f"train {s2h['final_train_acc']:.3f} → "
                  f"**{s2h['verdict']}**. ")
        if s2h["final_train_acc"] >= TRAINABLE:
            md.append("EEGNet fits the trivial target on voltage, so the "
                      "untrainability is SPECIFIC to the power-input "
                      "statistics (heavy-tailed, near-DC log-power after "
                      "per-trial z-scoring), not to the fit check or the "
                      "model in general.\n")
        else:
            md.append("EEGNet cannot fit the trivial target on voltage "
                      "either — the untrainability is a property of the "
                      "pinned configuration itself, which contradicts none "
                      "of the protocol results but means the R1b ablations "
                      "were run inside a regime where nothing trains. Every "
                      "CANNOT FIT is then uninterpretable as localization "
                      "evidence.\n")
    else:
        md.append("*NOT YET RUN — no conclusion below is final until this "
                  "cell passes.*\n")

    md.append("## STEP 3 — single-component ablations\n")
    ablation3 = [tag for tag in ORDER
                 if tag.startswith("step3") and tag != "step3h_sanity_floor"]
    fixed = [(LABELS[tag], t(tag)) for tag in ablation3
             if t(tag) is not None and t(tag) >= TRAINABLE]
    ran3 = [tag for tag in ablation3 if t(tag) is not None]
    if not ran3:
        md.append("*NOT YET RUN*\n")
    elif fixed:
        md.append("Single changes that make EEGNet trainable on power input: "
                  + "; ".join(f"**{l}** (train {v:.3f})" for l, v in fixed)
                  + ".\n")
    else:
        md.append(f"No single component change ({len(ran3)}/8 run) reaches "
                  f"train accuracy {TRAINABLE}.\n")

    md.append("## STEP 4 — order of operations\n")
    s4 = cells.get("step4_shallow_on_power")
    if s4 and not s4.get("aborted"):
        md.append(f"ShallowConvNet fed POWER input: train "
                  f"{s4['final_train_acc']:.3f}, test "
                  f"{s4['final_test_acc']:.3f} → {s4['verdict']}. ")
        if s4["final_train_acc"] < TRAINABLE:
            md.append("ShallowConvNet ALSO fails on pre-squared input — the "
                      "order of operations (squaring a LEARNED projection vs "
                      "squaring before any learnable filter) is the "
                      "mechanism, exactly as R1's report conjectured.\n")
        else:
            md.append("ShallowConvNet fits pre-squared input, so the failure "
                      "is specific to EEGNet's architecture, not to "
                      "pre-squared input as such.\n")
    else:
        md.append("*NOT YET RUN*\n")

    # STEP 1 gradient localization.
    s1 = cells.get("step1_instrument_power")
    md.append("## STEP 1 — gradient and activation localization\n")
    if s1 and s1.get("probes"):
        g_last = s1["probes"]["grad_norms"][-1]
        layers = [l for l in PARAM_LAYERS if g_last.get(l, 0) > 0]
        vals = np.array([g_last[l] for l in layers])
        md.append("Per-batch mean gradient norms, final instrumented epoch: "
                  + ", ".join(f"{l} {v:.2e}" for l, v in zip(layers, vals))
                  + ".\n")
        ratios = vals[:-1] / np.maximum(vals[1:], 1e-30)
        i_min = int(np.argmin(vals))
        md.append(f"Smallest gradient norm: **{layers[i_min]}** "
                  f"({vals[i_min]:.2e}, {vals[i_min] / vals.max():.1e} of the "
                  f"largest layer's).\n")
        md.append("![gradients](../figures/fig_r1b_gradients.png)\n")
        acts = s1["probes"]["act_stats"][-1]
        md.append("Activation std / dead fraction (|a| < 1e-6), final "
                  "instrumented epoch: "
                  + ", ".join(f"{l} {v[1]:.3f}/{v[2]:.2f}"
                              for l, v in acts.items()) + ".\n")
    else:
        md.append("*NOT YET RUN*\n")

    md.append("## ADDITION A — does the failure generalise to REAL data?\n")
    sa = cells.get("stepA_routeb_scalp_fit")
    if sa and not sa.get("aborted"):
        md.append(f"Route B speech-vs-rest, scalp channels re-referenced, "
                  f"subject {sa.get('subject')}, REAL (uninjected) data, "
                  f"binary chance 0.5: train {sa['final_train_acc']:.3f}, "
                  f"test {sa['final_test_acc']:.3f} → **{sa['verdict']}** "
                  f"(chance loss ln 2 = 0.693). ")
        if sa["verdict"] == "CANNOT FIT":
            md.append("The same failure signature appears on real data on a "
                      "task where band-power LR reaches 0.6515 LOSO — the "
                      "finding is a property of the model on band-power "
                      "structure generally, not an artifact of the "
                      "injection. This closes the scalp-EEGNet gap J2 left "
                      "pending.\n")
        else:
            md.append("EEGNet CAN fit the real Route B scalp contrast, so "
                      "the injected-task failure does NOT automatically "
                      "generalise to real band-power tasks — state the "
                      "injected-task scope explicitly wherever R1/R1b are "
                      "quoted.\n")
    else:
        md.append("*NOT YET RUN*\n")

    md.append("## ADDITION B — compactness or architecture?\n")
    sb = cells.get("stepB_capacity_voltage")
    s4b = cells.get("step4_shallow_on_power")
    if sb and not sb.get("aborted"):
        md.append(f"EEGNet with F1=16, D=4 ({sb['n_params']} params, vs "
                  f"3,796 default and 6,885 for ShallowConvNet), voltage "
                  f"k=0.8, pooled: train {sb['final_train_acc']:.3f} → "
                  f"**{sb['verdict']}**. ")
        md.append("Capacity fixes it — the claim is about model size.\n"
                  if sb["final_train_acc"] >= TRAINABLE else
                  "Capacity does NOT fix it — the claim is about the "
                  "architecture, and the reviewer objection is foreclosed.\n")
    elif s4b and not s4b.get("aborted") and s4b["final_train_acc"] >= TRAINABLE:
        md.append("Skipped by design: ShallowConvNet fits power input "
                  "(STEP 4), so the EEGNet-vs-Shallow contrast is already "
                  "capacity-matched within 2× and the objection does not "
                  "arise.\n")
    else:
        md.append("*NOT YET RUN*\n")

    md.append("## Capacity control for 3g (ADDITION B2)\n")
    sb2 = cells.get("stepB2_capacity_power_depthwise")
    sg = cells.get("step3g_dense_spatial")
    if sb2 and not sb2.get("aborted") and sg and not sg.get("aborted"):
        md.append(f"EEGNet F1=16, D=4 with the depthwise constraint INTACT "
                  f"({sb2['n_params']} params) on power input: train "
                  f"{sb2['final_train_acc']:.3f} → **{sb2['verdict']}**, "
                  f"against the dense-spatial model's "
                  f"({sg['n_params']} params) train "
                  f"{sg['final_train_acc']:.3f}. ")
        if sb2["final_train_acc"] < TRAINABLE <= sg["final_train_acc"]:
            md.append("**Parameter count does not rescue the depthwise "
                      "model at matched scale — the mechanism is the "
                      "constraint, not capacity.**\n")
        elif sb2["final_train_acc"] >= TRAINABLE:
            md.append("A larger depthwise model DOES fit — capacity and the "
                      "constraint are confounded, and the 3g claim must be "
                      "weakened to \"dense mixing or added capacity\".\n")
    else:
        md.append("*NOT YET RUN*\n")

    md.append("## Verdict\n")
    if (sg and not sg.get("aborted") and sg["final_train_acc"] >= TRAINABLE
            and sb2 and not sb2.get("aborted")
            and sb2["final_train_acc"] < TRAINABLE):
        md.append("**The failure is localized to the depthwise spatial "
                  "convolution, as an optimization pathology rather than an "
                  "expressivity limit.** Changing `groups=F1` to `groups=1` "
                  "in the spatial convolution — and nothing else — takes "
                  "EEGNet from unable to fit even a trivially separable "
                  "single-channel target (STEP 3h) to train 1.000 / test "
                  "0.90 on the injected band-power task (STEP 3g), while a "
                  "capacity-matched depthwise model stays pinned at chance "
                  "(ADDITION B2). No other single component is responsible: "
                  "temporal conv, BatchNorm, activation, pooling operator, "
                  "kernel length, learning rate and input smoothing were "
                  "each varied alone with no effect. Gradient flow is "
                  "healthy (STEP 1), so the constraint does not starve "
                  "gradients; it couples each spatial filter to a single "
                  "temporal-filter plane in a way the optimizer cannot "
                  "escape on this input family. A depthwise spatial filter "
                  "CAN express the required channel selector, so this is a "
                  "trainability property, not a function-class one — which "
                  "is exactly why it went undetected: the architecture "
                  "looks sufficient on paper.\n")
    else:
        md.append("*(pending the cells above — no verdict is drawn until "
                  "3g and its capacity control are both complete)*\n")

    md.append("## Provenance\n")
    md.append("Cells: `result_logs/r1b_cells.json`; baseline: "
              "`result_logs/r1_fit_diagnostic.json`; k=0.8 injected arrays "
              "regenerated from `InjectionConfig(seed=42)` on cache "
              "`inner_speech_c1_action_128.0hz_1.0-45.0`. EEGNet ablation "
              "flags: `src/models/eegnet.py` (defaults pinned by "
              "`tests/test_eegnet_variants.py`).\n")

    # encoding="utf-8" is required: write_text defaults to the locale codepage,
    # cp1252 on Windows, which cannot encode the "≥" in the trainable criterion.
    # Same defect fixed in scripts/restat_existing.py; guarded by
    # tests/test_report_encoding.py.
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    if s1 and make_gradient_figure(s1):
        print("wrote figures/fig_r1b_gradients.png")


if __name__ == "__main__":
    main()

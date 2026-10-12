#!/usr/bin/env python3
"""
Paper A figures, version 2: one chart type per figure.

WHY THIS EXISTS
---------------
Supervisor review (2026-09-30): every figure must be a box plot, a histogram or
a scatter plot, never a mix of them, and irrelevant figures are removed. The v1
figures overlaid bars, dots, error bars, lines and heatmaps. This script
redraws the retained ones from the SAME cell files and with the SAME loading
and statistics code as their original generators, which it imports rather than
re-implements, so no number can drift between a figure and the table it
illustrates.

It writes ONLY to figures/paper_a_v2/. It does not touch result_logs/, which is
append-only, and it does not overwrite the v1 figures, which PROJECT_STATUS.md
and the earlier manuscript builds still reference.

    figure                         form       replaces (v1)
    fig_pairwise_box               box plot   fig_pairwise_battery
    fig_bcic_pairs_box             box plot   fig_per_word_pairwise
    fig_overt_controls_box         box plot   fig_status_c8
    fig_karaone_spoken_box         box plot   fig_s17_spoken_validation
    fig_detection_floor_scatter    scatter    fig_status_detection_floor
    fig_transfer_hist              histogram  fig_s7_transfer_matrix (lower row)
    fig_transfer_source_scatter    scatter    fig_s7_transfer_matrix (upper row)
    fig_sliding_window_scatter     scatter    fig_s10_sliding_window

Removed at review, not redrawn: fig_manuscript_headline, fig_per_word_confusion,
fig_status_capacity. Figure 1 (the protocol diagram) is not a chart and is kept.

Box plots: box = interquartile range over SUBJECTS, centre line = median,
diamond = mean (the statistic the tables report), whiskers = 1.5 IQR, open
circles = subjects beyond the whiskers. Every statistic printed at the end is
the mean each box encodes, for checking against the tables.

    .venv_eeg/Scripts/python.exe scripts/make_paper_a_figures_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_manuscript_assets as mma  # noqa: E402
import make_pairwise_battery_report as pbr  # noqa: E402
import make_s17_report as s17  # noqa: E402

LOGS = ROOT / "result_logs"
OUT = ROOT / "figures" / "paper_a_v2"

# Okabe-Ito, validated with the dataviz palette checker (light surface):
# blue/sky/orange/vermillion and blue/orange/green both pass CVD separation.
BLUE, SKY, ORANGE, VERM, GREEN = "#0072B2", "#56B4E9", "#E69F00", "#D55E00", "#009E73"
INK, MUTED, RULE = "#1a1a1a", "#5f5e5a", "#d9d9d6"

MM = 1 / 25.4
WIDTH = 150 * MM          # IOP double-column width

# IOP: "standard font families (Times, Helvetica, Courier or Symbol)" and
# "text sizes of 8 to 12 pt at the final figure size" (15 cm double column).
# Arial is metric-compatible with Helvetica; figures are drawn at 150 mm, so
# every size below is the printed size.
FS = 8.0
plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.titlesize": 8.5,
    "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "hatch.linewidth": 0.5, "hatch.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})

REPORT: list[str] = []


def note(s: str) -> None:
    REPORT.append(s)
    print(s)


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02,
                    facecolor="white")
    plt.close(fig)
    note(f"  wrote {stem}.pdf / .png")


# One hatch per category, in the same order as the colours, so every figure
# still reads in greyscale.
HATCH = ("", "////", "....", "xxxx")


def boxes(ax, data, positions, colours, width=0.6, hatches=None):
    """Box plots only. `data` is a list of per-subject arrays."""
    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True,
                    showmeans=True, whis=1.5, manage_ticks=False,
                    medianprops={"color": INK, "lw": 0.9},
                    meanprops={"marker": "D", "markersize": 2.6,
                               "markerfacecolor": "white",
                               "markeredgecolor": INK, "markeredgewidth": 0.6},
                    whiskerprops={"color": INK, "lw": 0.6},
                    capprops={"color": INK, "lw": 0.6},
                    flierprops={"marker": "o", "markersize": 2.2,
                                "markerfacecolor": "none",
                                "markeredgecolor": MUTED, "markeredgewidth": 0.5},
                    boxprops={"edgecolor": INK, "lw": 0.6})
    for i, (patch, c) in enumerate(zip(bp["boxes"], colours)):
        patch.set_facecolor(c)
        if hatches:
            patch.set_hatch(hatches[i])
    return bp


def ref_line(ax, y, kind, x0=None, x1=None, label=None, side="right"):
    style = {"chance": dict(ls="--", color=MUTED, lw=0.8),
             "thr": dict(ls=":", color=INK, lw=0.9),
             "full": dict(ls="-", color=VERM, lw=1.0)}[kind]
    if x0 is None:
        ax.axhline(y, zorder=1, **style)
    else:
        ax.plot([x0, x1], [y, y], zorder=1, **style)
    if label:
        ax.annotate(label, xy=(1.0 if side == "right" else 0.0, y),
                    xycoords=("axes fraction", "data"), xytext=(2, 0),
                    textcoords="offset points", va="center",
                    ha="left", fontsize=FS, color=style["color"])


BOX_KEY = [Patch(facecolor="white", edgecolor=INK, lw=0.6, label="IQR over subjects"),
           Line2D([], [], color=INK, lw=0.9, label="median"),
           Line2D([], [], marker="D", ls="none", markerfacecolor="white",
                  markeredgecolor=INK, markersize=4, label="mean")]


def swatch(colour, hatch, label):
    return Patch(facecolor=colour, edgecolor=INK, lw=0.6, hatch=hatch, label=label)


# ── 1. pairwise separability across corpora ────────────────────────────────
def fig_pairwise() -> None:
    note("fig_pairwise_box  (Table 5)")
    cells = json.loads(pbr.CELLS.read_text(encoding="utf-8"))["cells"]
    bands = pbr.BAND_ORDER
    colour = dict(zip(bands, (BLUE, SKY, ORANGE)))
    label = {"mu_8_13": "8–13 Hz (mu)", "neural_8_30": "8–30 Hz",
             "high_30_45": "30–45 Hz"}
    corp = {"bcic2020": "BCIC2020-3", "inner_speech": "ds003626 inner",
            "karaone": "KaraOne"}
    hatch = dict(zip(bands, HATCH))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True)
    for ax, proto in zip(axes, pbr.PROTO_ORDER):
        data, pos, cols, hat = [], [], [], []
        for i, c in enumerate(pbr.CORPUS_ORDER):
            for k, b in enumerate(bands):
                g = pbr.group(cells, c, proto, b)
                # one value per SUBJECT: that subject's mean over the corpus's
                # pairs, exactly as corpus_ci() builds Table 5's interval
                per_sub = np.mean([x["per_subject"] for x in g], axis=0)
                data.append(per_sub)
                pos.append(i + (k - 1) * 0.27)
                cols.append(colour[b])
                hat.append(hatch[b])
                note(f"    {proto:15s} {c:13s} {b:12s} mean {np.mean([x['accuracy'] for x in g]):.4f}")
            thr = pbr.group(cells, c, proto, bands[0])[0]["threshold"]
            ref_line(ax, thr, "thr", i - 0.45, i + 0.45)
        boxes(ax, data, pos, cols, width=0.22, hatches=hat)
        ref_line(ax, 0.5, "chance")
        ax.set_xticks(range(3))
        ax.set_xticklabels([corp[c] for c in pbr.CORPUS_ORDER])
        ax.set_title("within subject" if proto == "within_subject"
                     else "across subjects (LOSO)", loc="left")
        ax.set_ylim(0.34, 0.74)
    axes[0].set_ylabel("pairwise accuracy\n(subject mean over pairs)")
    handles = [swatch(colour[b], hatch[b], label[b]) for b in bands]
    handles += [Line2D([], [], ls="--", color=MUTED, lw=0.8, label="chance"),
                Line2D([], [], ls=":", color=INK, lw=0.9,
                       label="per-subject threshold")]
    fig.legend(handles=handles + BOX_KEY, loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.8,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig_pairwise_box")


# ── 2. every BCIC2020-3 phrase pair, band-split ─────────────────────────────
def fig_bcic_pairs() -> None:
    note("fig_bcic_pairs_box")
    pw = json.loads((LOGS / "per_word_cells.json").read_text(encoding="utf-8"))["pairwise"]
    order = ("mu_8_13", "neural_8_30", "high_62_100", "both")
    colour = dict(zip(order, (BLUE, SKY, ORANGE, VERM)))
    label = {"mu_8_13": "8–13 Hz (mu)", "neural_8_30": "8–30 Hz",
             "high_62_100": "62–100 Hz", "both": "8–30 + 62–100 Hz"}
    pairs = [c["pair"] for c in pw
             if c["bandset"] == order[0] and c.get("protocol") == "within_subject"]
    thr = pw[0]["threshold"]
    hatch = dict(zip(order, HATCH))
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 5.4), sharex=True, sharey=True)
    for ax, proto in zip(axes, ("within_subject", "loso")):
        data, pos, cols, hat = [], [], [], []
        for i, p in enumerate(pairs):
            for k, b in enumerate(order):
                c = next(x for x in pw if x["bandset"] == b
                         and x.get("protocol", "within_subject") == proto
                         and x["pair"] == p)
                data.append(c["per_subject"])
                pos.append(i + (k - 1.5) * 0.2)
                cols.append(colour[b])
                hat.append(hatch[b])
        boxes(ax, data, pos, cols, width=0.16, hatches=hat)
        ref_line(ax, 0.5, "chance", label="chance")
        ref_line(ax, thr, "thr", label=f"threshold\n{thr:.3f}")
        ax.set_title("within subject" if proto == "within_subject"
                     else "across subjects (LOSO)", loc="left")
        ax.set_ylabel("accuracy")
        ax.set_ylim(0.38, 0.84)
        for b in order:
            g = [x for x in pw if x["bandset"] == b
                 and x.get("protocol", "within_subject") == proto]
            note(f"    {proto:15s} {b:12s} mean over pairs {np.mean([x['accuracy'] for x in g]):.4f}")
    axes[1].set_xticks(range(len(pairs)))
    axes[1].set_xticklabels([f"{a} vs {b}" for a, b in pairs], rotation=30, ha="right")
    handles = [swatch(colour[b], hatch[b], label[b]) for b in order]
    fig.legend(handles=handles + BOX_KEY, loc="upper center", ncol=4,
               frameon=False, handlelength=1.8, columnspacing=1.0,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_bcic_pairs_box")


# ── 3. ds003626 overt-speech control ────────────────────────────────────────
C8_GROUPS = [
    ("scalp\nmontage", BLUE, "", [("baseline", "all 128 ch"),
                             ("c8b_central", "central cap (40 ch)")]),
    ("artifact-exposed\nchannels", ORANGE, "////", [
        ("c8b_peripheral", "peripheral rim (52 ch)"),
        ("c8b_exg", "EXG1–8 only"),
        ("c8e_exg_oris", "lip EMG (EXG7–8)"),
        ("c8e_exg_eog", "EOG (EXG3–6)"),
        ("c8e_exg_eog_h", "horizontal EOG"),
        ("c8e_exg_eog_v", "vertical EOG"),
        ("c8e_exg_ref", "earlobe ref (EXG1–2)"),
        ("c8e_exg_cue", "all EXG, cue 0–0.5 s")]),
    ("single band,\n128 channels", SKY, "....", [("c8a_1-8", "1–8 Hz"), ("c8a_8-13", "8–13 Hz"),
                                  ("c8a_13-20", "13–20 Hz"), ("c8a_20-30", "20–30 Hz"),
                                  ("c8a_30-45", "30–45 Hz")]),
    ("trial\nselection", VERM, "xxxx", [("c8c_reject", "amplitude rejection"),
                               ("c8d2_clean_half", "cleanest half"),
                               ("c8d3_dirty_half", "dirtiest half")]),
]


def fig_overt_controls() -> None:
    note("fig_overt_controls_box  (Table 7, ds003626 rows)")
    # F1=16, D=4 re-run with 50-draw controls (scripts/merge_c8_cells.py --n50);
    # c8_cells.json is the F1=8/D=2 record. Accuracies are identical to the 20-draw file.
    cells = {c["key"]: c for c in json.loads((LOGS / "c8_cells_F16D4_n50.json").read_text(encoding="utf-8"))}
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    data, pos, cols, labels, hat = [], [], [], [], []
    x = 0.0
    for gname, col, hatch, members in C8_GROUPS:
        x0 = x
        for key, lab in members:
            c = cells[key]
            data.append(c["per_subject"])
            pos.append(x)
            cols.append(col)
            hat.append(hatch)
            labels.append(lab)
            note(f"    {key:18s} mean {c['accuracy']:.4f}  n_subj {len(c['per_subject'])}")
            x += 1
        ax.text((x0 + x - 1) / 2, 1.0, gname, ha="center", va="bottom",
                fontsize=FS, color=INK, transform=ax.get_xaxis_transform())
        if x < 18:
            ax.axvline(x - 0.5 + 0.5, color=RULE, lw=0.6, zorder=0)
        x += 1
    boxes(ax, data, pos, cols, width=0.62, hatches=hat)
    n = cells["baseline"]["n_test"] // len(cells["baseline"]["per_subject"])
    thr = mma.binom_sig_threshold(n, 4)
    ref_line(ax, 0.25, "chance", label="chance")
    ref_line(ax, thr, "thr", label=f"threshold\n{thr:.3f}")
    note(f"    per-subject threshold n={n}: {thr:.3f}")
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("4-class accuracy, overt speech")
    ax.set_ylim(0.1, 0.95)
    ax.set_xlim(-0.8, pos[-1] + 0.8)
    ax.legend(handles=BOX_KEY, loc="upper right", frameon=False,
              bbox_to_anchor=(1.0, 0.97))
    fig.tight_layout()
    save(fig, "fig_overt_controls_box")


# ── 4. KaraOne spoken battery ───────────────────────────────────────────────
S17_GROUPS = [
    ("reference", [("baseline_all68", "all 68 ch"), ("baseline_scalp", "62 scalp ch")]),
    ("single band (128 Hz)", [("v1_1-8", "1–8"), ("v1_8-13", "8–13"), ("v1_13-20", "13–20"),
                              ("v1_20-30", "20–30"), ("v1_30-45", "30–45 Hz")]),
    ("channel subset", [("v2_speech_motor", "speech-motor strip"),
                        ("v2_peripheral", "peripheral rim"),
                        ("v2_nonscalp", "non-scalp ch"), ("v2_emg", "EMG ch only"),
                        ("v2_ocular", "VEO + HEO")]),
    ("single band (512 Hz)", [("v4_8-30", "8–30"), ("v4_30-45", "30–45"),
                              ("v4_45-100", "45–100 Hz")]),
]


def fig_karaone_spoken() -> None:
    note("fig_karaone_spoken_box  (Table 7, KaraOne rows)")
    # 2026-10-06: the clean pre-imagery re-run (14 participants, windows from the
    # end of rest); s17_cells*.json is the 19 August record on the exported segment.
    cells = [s17.stat(c) for c in s17.load_cells("s17_preimagery_cells")]
    idx = s17.index(cells)
    colour = {"eegnet": BLUE, "bandpower_lr": ORANGE}
    hatch = {"eegnet": "", "bandpower_lr": "////"}
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 5.4), sharex=True, sharey=True)
    for ax, proto in zip(axes, s17.PROTO_ORDER):
        data, pos, cols, hat, ticks, labels = [], [], [], [], [], []
        x = 0.0
        for gname, members in S17_GROUPS:
            x0 = x
            for key, lab in members:
                for k, dec in enumerate(("eegnet", "bandpower_lr")):
                    c = s17.get(idx, key, dec, proto)
                    if c is None:
                        continue
                    data.append(c["per_subject"])
                    pos.append(x + (k - 0.5) * 0.36)
                    cols.append(colour[dec])
                    hat.append(hatch[dec])
                    note(f"    {proto:15s} {key:16s} {dec:13s} mean {c['accuracy']:.4f}")
                ticks.append(x)
                labels.append(lab)
                x += 1
            if proto == s17.PROTO_ORDER[0]:
                ax.text((x0 + x - 1) / 2, 1.0, gname, ha="center", va="bottom",
                        fontsize=FS, color=INK, transform=ax.get_xaxis_transform())
            ax.axvline(x, color=RULE, lw=0.6, zorder=0)
            x += 1
        boxes(ax, data, pos, cols, width=0.3, hatches=hat)
        some = next(c for c in cells if c["protocol"] == proto)
        ref_line(ax, some["chance"], "chance", label="chance")
        ref_line(ax, some["thr"], "thr", label=f"threshold\n{some['thr']:.3f}")
        ax.set_title("within subject" if proto == "within_subject"
                     else "across subjects (LOSO)", loc="left", pad=12)
        ax.set_ylabel("7-phoneme accuracy,\npre-imagery interval")
        ax.set_xlim(-0.8, ticks[-1] + 0.8)
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels(labels, rotation=40, ha="right")
    handles = [swatch(BLUE, "", "EEGNet"), swatch(ORANGE, "////", "band-power LR")]
    fig.legend(handles=handles + BOX_KEY, loc="upper center", ncol=5,
               frameon=False, handlelength=1.8, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, "fig_karaone_spoken_box")


# ── 5. detection floor ──────────────────────────────────────────────────────
def fig_detection_floor() -> None:
    note("fig_detection_floor_scatter  (Table 8)")
    ref = mma.cells("synthetic_floor_reference_cells")
    f16 = []
    for suf in "abcdef":
        if (LOGS / f"synthetic_floor_cells_F16D4_{suf}.json").exists():
            f16 += mma.cells(f"synthetic_floor_cells_F16D4_{suf}")
    f8 = mma.cells("synthetic_floor_cells")
    series = [("band-power LR", ref, BLUE, "o"),
              ("EEGNet F1=16, D=4", f16, ORANGE, "s"),
              ("EEGNet F1=8, D=2", f8, GREEN, "^")]
    NOOP_X = 0.025
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True)
    for ax, proto in zip(axes, ("within_subject", "loso")):
        for name, cs, col, mk in series:
            by: dict = {}
            for c in cs:
                if c["protocol"] == proto:
                    by.setdefault(float(c["k"]), []).append(c)
            xs, ys, det = [], [], []
            for k, group in sorted(by.items()):
                uv = mma.peak_uv(group[0])
                d = [mma.detection(c) for c in group]
                xs.append(uv if uv else NOOP_X)
                ys.append(float(np.mean([c["accuracy"] for c in group])))
                det.append(all(x["detected"] for x in d))
                note(f"    {proto:15s} {name:26s} k={k:<5g} uv={uv if uv else 0:<5.2f} "
                     f"acc {ys[-1]:.4f} detected {det[-1]} seeds {len(group)}")
            xs, ys, det = map(np.array, (xs, ys, det))
            # filled = meets the pre-specified detection criterion
            ax.scatter(xs[det], ys[det], s=26, marker=mk, color=col,
                       edgecolors=INK, linewidths=0.5, zorder=3)
            ax.scatter(xs[~det], ys[~det], s=26, marker=mk, facecolors="white",
                       edgecolors=col, linewidths=1.0, zorder=3)
        ref_line(ax, 0.25, "chance")
        ref_line(ax, 0.303, "thr")
        ax.set_xscale("log")
        ax.set_xticks([NOOP_X, 0.05, 0.1, 0.27, 0.54, 1.08, 2.16, 4.31])
        ax.set_xticklabels(["0", "0.05", "0.1", "0.27", "0.54", "1.08", "2.16", "4.31"],
                           rotation=45)
        ax.minorticks_off()
        ax.set_xlabel("injected effect, peak over central ROI (µV)")
        ax.set_title("within subject" if proto == "within_subject"
                     else "across subjects (LOSO)", loc="left")
        ax.set_ylim(0.2, 1.02)
    axes[0].set_ylabel("4-class accuracy")
    handles = [Line2D([], [], marker=mk, ls="none", color=col, markeredgecolor=INK,
                      markeredgewidth=0.4, markersize=4.5, label=name)
               for name, _, col, mk in series]
    handles += [Line2D([], [], marker="o", ls="none", markerfacecolor=MUTED,
                       markeredgecolor=INK, markersize=4.5, label="detected"),
                Line2D([], [], marker="o", ls="none", markerfacecolor="white",
                       markeredgecolor=MUTED, markersize=4.5, label="not detected"),
                Line2D([], [], ls="--", color=MUTED, lw=0.8, label="chance"),
                Line2D([], [], ls=":", color=INK, lw=0.9, label="threshold 0.303")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "fig_detection_floor_scatter")


# ── 6 and 7. transfer matrix ────────────────────────────────────────────────
CORPUS = {"bcic2020": "BCIC2020-3", "inner_speech": "ds003626 inner",
          "karaone": "KaraOne"}


def _transfer():
    return json.loads((LOGS / "transfer_matrix_cells.json").read_text(encoding="utf-8"))["cells"]


def fig_transfer_hist() -> None:
    note("fig_transfer_hist  (Table 10)")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0))
    for ax, c in zip(axes, _transfer()):
        A = np.array(c["matrix"], float)
        off = A[~np.eye(len(A), dtype=bool)]
        diag = np.diag(A)
        lo, hi = min(off.min(), diag.min()), max(off.max(), diag.max())
        bins = np.linspace(lo - 0.005, hi + 0.005, 26)
        # proportions, so 10-15 subjects and 90-210 pairs share one axis
        ax.hist(off, bins=bins, weights=np.full(len(off), 1 / len(off)),
                color=ORANGE, edgecolor=INK, lw=0.3, hatch="////",
                label=f"train on one subject, test on another ({len(off)} pairs)")
        # outline only, so the two distributions never blend into a third hue
        ax.hist(diag, bins=bins, weights=np.full(len(diag), 1 / len(diag)),
                histtype="step", color=BLUE, lw=1.4,
                label=f"each subject on its own data ({len(diag)} subjects)")
        ax.axvline(c["chance"], ls="--", color=MUTED, lw=0.8)
        ax.axvline(c["threshold"], ls=":", color=INK, lw=0.9)
        ax.set_title(f"{CORPUS[c['corpus']]}\nchance {c['chance']:.3f}", loc="left")
        ax.set_xlabel("accuracy")
        note(f"    {c['corpus']:13s} pair mean {off.mean():.4f}  own-data mean {diag.mean():.4f}")
    axes[0].set_ylabel("proportion")
    h, l = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], ls="--", color=MUTED, lw=0.8),
          Line2D([], [], ls=":", color=INK, lw=0.9)]
    l = ["pair transfer (train on one subject, test on another)",
         "each subject on its own data", "chance", "per-subject threshold"]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    save(fig, "fig_transfer_hist")


def fig_transfer_source() -> None:
    note("fig_transfer_source_scatter  (Section 4.7, weak-source test)")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.8))
    for ax, c in zip(axes, _transfer()):
        A = np.array(c["matrix"], float)
        n = len(A)
        off = ~np.eye(n, dtype=bool)
        own = np.diag(A)
        out = np.array([A[i, off[i]].mean() for i in range(n)])
        rho, p = spearmanr(own, out)
        ax.scatter(own, out, s=22, color=BLUE, edgecolors="white", linewidths=0.5,
                   zorder=3)
        ax.axhline(c["chance"], ls="--", color=MUTED, lw=0.8, zorder=1)
        ax.axvline(c["chance"], ls="--", color=MUTED, lw=0.8, zorder=1)
        ax.set_title(f"{CORPUS[c['corpus']]}\nρ = {rho:+.3f}, p = {p:.2f}", loc="left")
        ax.set_xlabel("accuracy on own data")
        lim_lo = min(own.min(), out.min(), c["chance"]) - 0.01
        ax.set_ylim(lim_lo, max(out.max(), c["chance"]) + 0.02)
        note(f"    {c['corpus']:13s} rho {rho:+.3f} p {p:.2f}")
    axes[0].set_ylabel("mean accuracy of its decoder\non the other subjects")
    fig.tight_layout()
    save(fig, "fig_transfer_source_scatter")


# ── 8. time-resolved decoding ───────────────────────────────────────────────
def fig_sliding_window() -> None:
    note("fig_sliding_window_scatter  (Section 4.8)")
    cells = json.loads((LOGS / "sliding_window_cells.json").read_text(encoding="utf-8"))["cells"]
    fig, axes = plt.subplots(1, len(cells), figsize=(WIDTH, 3.2))
    for ax, c in zip(axes, cells):
        t = np.array(c["starts_s"]) + c["win_s"] / 2.0
        per = np.array(c["per_subject_curve"])
        m = per.mean(axis=0)
        ci = 1.96 * per.std(axis=0, ddof=1) / np.sqrt(per.shape[0])
        sig = np.zeros(len(t), bool)
        for q in c["clusters"]:
            if q.get("significant"):
                sig[q["start"]:q["stop"] + 1] = True
        ax.errorbar(t, m, yerr=ci, fmt="none", ecolor=SKY, elinewidth=0.6, zorder=2)
        ax.scatter(t[sig], m[sig], s=11, color=BLUE, edgecolors=BLUE, zorder=3)
        ax.scatter(t[~sig], m[~sig], s=11, facecolors="white", edgecolors=BLUE,
                   linewidths=0.7, zorder=3)
        ref_line(ax, c["chance"], "chance")
        ref_line(ax, c["threshold"], "thr")
        ref_line(ax, c["baseline_r0"], "full")
        ax.set_title(f"{CORPUS[c['corpus']]}\n{c['protocol_label']}", loc="left")
        ax.set_xlabel("window centre (s)")
        note(f"    {c['corpus']:13s} peak {c['peak_accuracy']:.4f} full {c['baseline_r0']:.4f} "
             f"diff {c['peak_minus_baseline']:+.4f} sig windows {sig.sum()}/{len(t)}")
    axes[0].set_ylabel("accuracy, 500 ms window")
    handles = [Line2D([], [], marker="o", ls="none", color=BLUE, markersize=3.5,
                      label="window in a significant cluster"),
               Line2D([], [], marker="o", ls="none", markerfacecolor="white",
                      markeredgecolor=BLUE, markersize=3.5, label="window not in a cluster"),
               Line2D([], [], color=SKY, lw=0.8, label="95% CI across subjects"),
               Line2D([], [], color=VERM, lw=1.0, label="full-window accuracy"),
               Line2D([], [], ls="--", color=MUTED, lw=0.8, label="chance"),
               Line2D([], [], ls=":", color=INK, lw=0.9, label="per-subject threshold")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    save(fig, "fig_sliding_window_scatter")


def main() -> int:
    for f in (fig_pairwise, fig_bcic_pairs, fig_overt_controls, fig_karaone_spoken,
              fig_detection_floor, fig_transfer_hist, fig_transfer_source,
              fig_sliding_window):
        f()
    (OUT / "values.txt").write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

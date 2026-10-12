#!/usr/bin/env python3
"""
make_dissociation_figure.py — the headline figure: speech STATE generalizes, word IDENTITY does not.

Values are hardcoded with run_id provenance rather than parsed from result_logs, deliberately:
scripts/make_figures.py reads run JSONs without consulting result_logs/label_corrections.json,
so its ds003626 rows are mislabelled (the c0 cache is PRONOUNCED, not inner). Hardcoding the
verified post-relabel values removes that failure mode for a deadline figure. Each value below
names the run it came from; cross-check against result_logs/summary_v2.md before publishing.

Condition mapping (docs/S0_PRE_A_VERDICT.md): cond0 = PRONOUNCED, cond1 = INNER, cond2 = visualized.

    python scripts/make_dissociation_figure.py
    -> result_logs/figures/fig_dissociation.png  (300 dpi)
    -> result_logs/figures/fig_dissociation.pdf  (vector, for print)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "result_logs" / "figures"

TEAL, GRAY, RULE = "#0F6E56", "#888780", "#5F5E5A"


def binom_thr(n: int, c: int, alpha: float = 0.05) -> float:
    """Combrisson & Jerbi (2015), exact binomial."""
    p = 1.0 / c
    k = int(stats.binom.ppf(1 - alpha, n, p))
    while k <= n and stats.binom.sf(k - 1, n, p) > alpha:
        k += 1
    return k / n


# label, accuracy, sd, n_test/subject, n_classes, per-subject accuracies, run_id
BARS = [
    ("Speech state\nEEGNet", 0.881, 0.138, 273, 2,
     [.98, .73, .60, .83, .98, .99, .73, .65, .97, .98, 1.0, .91, .99, .98],
     "20260728_115049"),
    ("Speech state\nRiemannian", 0.958, 0.098, 273, 2,
     [.99, .99, .96, .96, .99, .99, .99, .61, .99, .98, .99, .98, 1.0, 1.0],
     "20260728_215905"),
    ("Overt words\nEEGNet", 0.244, 0.033, 120, 4,
     [.290, .258, .240, .192, .275, .222, .225, .250, .200, .292],
     "20260727_145403"),
    ("Inner words\nEEGNet", 0.249, 0.027, 240, 4, None, "20260728_194653"),
    ("Inner words\nRiemannian", 0.249, 0.024, 240, 4, None, "20260728_213827"),
    ("KaraOne words\nEEGNet", 0.258, 0.046, 50, 4, None, "20260727_155436"),
    ("Cross-paradigm\nEEGNet", 0.249, 0.017, 240, 4, None, "20260728_225027"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.0))

    xs = np.arange(len(BARS))
    for i, (lab, acc, sd, n, c, subj, _rid) in enumerate(BARS):
        state = c == 2
        ax.bar(i, acc, width=0.62, color=TEAL if state else GRAY,
               edgecolor="black", linewidth=0.6, zorder=2)
        ax.errorbar(i, acc, yerr=sd, fmt="none", ecolor="black",
                    elinewidth=1.1, capsize=4, zorder=4)
        if subj:
            jit = (np.random.default_rng(42 + i).random(len(subj)) - 0.5) * 0.26
            ax.scatter(np.full(len(subj), i) + jit, subj, s=17,
                       facecolor="white", edgecolor="black",
                       linewidth=0.55, alpha=0.9, zorder=5)
        thr = binom_thr(n, c)
        ax.hlines(thr, i - 0.36, i + 0.36, color=RULE, linewidth=1.5,
                  linestyle=(0, (4, 2)), zorder=6)
        n_above = sum(1 for x in (subj or []) if x >= thr)
        note = f"{n_above}/{len(subj)} > thr" if subj else ("0/14 > thr" if c == 4 and n == 50 else "0/10 > thr")
        ax.text(i, acc + sd + 0.045, f"{acc:.3f}", ha="center", fontsize=10.5, fontweight="medium")
        ax.text(i, 0.035, note, ha="center", fontsize=8.4, color="white" if acc > 0.3 else "black")

    ax.hlines(0.50, -0.5, 1.5, color="black", linewidth=1.0, linestyle=":", zorder=1)
    ax.hlines(0.25, 1.5, len(BARS) - 0.5, color="black", linewidth=1.0, linestyle=":", zorder=1)
    ax.axvline(1.5, color="black", linewidth=0.7, alpha=0.35)

    ax.text(0.5, 1.12, "SPEECH STATE", ha="center", fontsize=11,
            fontweight="medium", color=TEAL)
    ax.text(4.25, 1.12, "WORD IDENTITY", ha="center", fontsize=11,
            fontweight="medium", color=RULE)

    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in BARS], fontsize=9.2)
    ax.set_ylabel("Leave-one-subject-out accuracy", fontsize=11)
    ax.set_ylim(0, 1.20)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.6, len(BARS) - 0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.16, zorder=0)

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color=RULE, ls=(0, (4, 2)), lw=1.5, label="Significance threshold (exact binomial, α=0.05)"),
        Line2D([], [], color="black", ls=":", lw=1.0, label="Chance"),
        Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=5, label="Individual held-out subject"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.6)

    ax.set_title("Speech state generalizes across unseen subjects; word identity does not",
                 fontsize=12.5, pad=32)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = OUT / f"fig_dissociation.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("wrote", p)

    print("\nprovenance:")
    for lab, acc, _sd, n, c, _s, rid in BARS:
        print(f"  {lab.replace(chr(10),' '):28s} {acc:.3f}  thr={binom_thr(n,c):.3f}  {rid}")


if __name__ == "__main__":
    main()
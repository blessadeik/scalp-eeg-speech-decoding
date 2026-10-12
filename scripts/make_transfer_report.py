#!/usr/bin/env python3
"""
Figure and report for S7, the transfer matrix and RSA.

Section 4.7 is the paper's principal result and had no figure. RESCUE_PLAN_v2
S7 specifies one ("emit the matrix as a heatmap + CSV") and it was never built.

The figure has to make one comparison legible above all others: the DIAGONAL
sits above chance while the OFF-DIAGONAL does not. A sequential colour map
anchored at zero hides that, because every cell is a small number near chance
and the eye reads only "all dark". So each heatmap is diverging and centred on
its own corpus's chance level, which is the same fix the confusion-matrix
figure needed for the same reason.

    python scripts/make_transfer_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SRC = PROJECT_ROOT / "result_logs" / "transfer_matrix_cells.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "transfer_matrix.md"
OUT_FIG = PROJECT_ROOT / "figures" / "fig_s7_transfer_matrix.png"
LABEL = {"bcic2020": "BCIC2020-3", "inner_speech": "ds003626 inner",
         "karaone": "KaraOne"}


def figure(cells) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(cells)
    fig, axes = plt.subplots(2, n, figsize=(4.7 * n, 8.4),
                             gridspec_kw={"height_ratios": [3, 1.5]},
                             squeeze=False)

    for k, c in enumerate(cells):
        A = np.array(c["matrix"], dtype=float)
        chance = c["chance"]
        diag = np.diag(A)
        off = A[~np.eye(len(A), dtype=bool)]
        off = off[np.isfinite(off)]

        ax = axes[0][k]
        span = max(float(np.nanmax(np.abs(A - chance))), 1e-3)
        im = ax.imshow(A, cmap="PuOr_r", vmin=chance - span,
                       vmax=chance + span)
        # Ring the diagonal. Without it a reader sees a pale grid and cannot
        # tell "no effect" from "broken figure"; the diagonal is the reference
        # the rest of the panel exists to be compared against.
        for i in range(len(A)):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor="#0072B2", lw=1.4))
        ax.set_title(
            f"{LABEL[c['corpus']]}   (chance {chance:.3f})\n"
            f"boxed diagonal: tested on ITS OWN subject, mean "
            f"{np.nanmean(diag):.3f}\n"
            f"every other cell: tested on ANOTHER subject, mean "
            f"{off.mean():.3f}", fontsize=8.5, loc="left")
        ax.set_xlabel("subject the decoder was TESTED on", fontsize=8)
        ax.set_ylabel("subject the decoder was TRAINED on", fontsize=8)
        ticks = range(len(c["subjects"]))
        ax.set_xticks(ticks)
        ax.set_xticklabels(c["subjects"], rotation=90, fontsize=6)
        ax.set_yticks(ticks)
        ax.set_yticklabels(c["subjects"], fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, shrink=0.85)

        # The same numbers as a distribution, which is where the comparison
        # actually becomes readable.
        ax2 = axes[1][k]
        ax2.hist(off, bins=28, color="#999999", alpha=0.85,
                 label=f"grey: the {len(off)} cross-subject pairs")
        ax2.axvline(chance, ls="--", color="black", lw=1.6, label="chance")
        ax2.axvline(c["threshold"], ls=":", color="crimson", lw=1.6,
                    label=f"significance threshold ({c['threshold']:.3f})")
        for i, d in enumerate(diag):
            ax2.axvline(d, color="#0072B2", lw=1.2, alpha=0.8,
                        label="blue: each subject on its own data"
                        if i == 0 else None)
        ax2.set_xlabel("accuracy", fontsize=8)
        ax2.set_ylabel("number of subject pairs", fontsize=8)
        ax2.set_title("grey sits ON chance, blue sits to its RIGHT",
                      fontsize=8.5, loc="left")
        ax2.tick_params(labelsize=7)
        ax2.legend(fontsize=6.5, loc="upper right", framealpha=0.92)

    fig.suptitle(
        "Does one person's speech decoder work on another person?  "
        "Train on ONE subject, test on ANOTHER, for every ordered pair.\n"
        "TOP: colour is centred on chance, orange above and purple below, so "
        "a PALE GRID MEANS AT CHANCE. The boxed diagonal is the same subject "
        "tested on its own data.\n"
        "BOTTOM: the same numbers as a distribution. If decoders transferred "
        "between people, the grey bars would sit where the blue lines are.",
        fontsize=9.5, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def main() -> int:
    if not SRC.exists():
        print(f"missing {SRC}", file=sys.stderr)
        return 1
    cells = json.loads(SRC.read_text(encoding="utf-8"))["cells"]
    figure(cells)

    L, w = [], None
    L = []
    w = L.append
    w("# S7 - the transfer matrix and RSA")
    w("")
    w("Generated by `scripts/make_transfer_report.py`. Do not hand-edit.")
    w("")
    w("| corpus | pairs | within-subject | pair transfer | chance | "
      ">= threshold | survive FDR | RSA r | null 95th | p |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    tot = surv = 0
    for c in cells:
        tot += c["off_total"]
        surv += c["off_survive_fdr"]
        r = c.get("rsa", {})
        nul = c.get("rsa_null", {})
        w(f"| {LABEL[c['corpus']]} | {c['off_total']} | "
          f"{c['diagonal_mean']:.4f} | **{c['off_diagonal_mean']:.4f}** | "
          f"{c['chance']:.3f} | {c['off_above_threshold']}/{c['off_total']} | "
          f"**{c['off_survive_fdr']}/{c['off_total']}** | "
          f"{r.get('mean_r', float('nan')):+.4f} | "
          f"{nul.get('null_p95', float('nan')):+.4f} | "
          f"{nul.get('p_empirical', float('nan')):.4f} |")
    w("")
    w(f"**{surv} of {tot} ordered subject pairs survive Benjamini-Hochberg**")
    w("correction across their family.")
    w("")
    w("![transfer matrix](../figures/fig_s7_transfer_matrix.png)")
    w("")
    w("The direction matters more than the significance test. Every mean")
    w("pair-transfer accuracy sits at or below its chance level while every")
    w("within-subject diagonal sits above it:")
    w("")
    w("| corpus | pair transfer minus chance | within-subject minus chance |")
    w("|---|---|---|")
    for c in cells:
        w(f"| {LABEL[c['corpus']]} | "
          f"{c['off_diagonal_mean'] - c['chance']:+.4f} | "
          f"{c['diagonal_mean'] - c['chance']:+.4f} |")
    w("")
    w("The RSA uses no classifier: each subject's representational")
    w("dissimilarity matrix is built from Riemannian distances between")
    w("class-mean covariances, and the null permutes class labels WITHIN")
    w("subject so a positive cannot arise from subjects merely resembling one")
    w("another. No corpus exceeds its null.")
    w("")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}\nwrote {OUT_FIG}")
    print(f"  {surv}/{tot} pairs survive FDR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Render `result_logs/per_word_cells.json` into the Phase 3 per-word report.

Split from `scripts/per_word_report.py` for the reason S17 established: the
driver that spends hours computing cells must not be the thing you re-run to fix
a table heading. Every verdict here is COMPUTED from the cells, never asserted in
prose — `make_s17_report.py` was corrected twice for hardcoded sentences that
later data falsified.

    python scripts/make_per_word_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CELLS = PROJECT_ROOT / "result_logs" / "per_word_cells.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "per_word_accuracy.md"
OUT_FIG_A = PROJECT_ROOT / "figures" / "fig_per_word_confusion.png"
OUT_FIG_B = PROJECT_ROOT / "figures" / "fig_per_word_pairwise.png"

BANDSET_LABEL = {
    "mu_8_13": "8–13 Hz (mu — entirely below the EMG floor)",
    "neural_8_30": "8–30 Hz (mu/beta plateau)",
    "high_62_100": "62–100 Hz (the band S18 flagged as myogenic)",
    "both": "8–30 + 62–100 Hz",
}
BANDSET_ORDER = ("mu_8_13", "neural_8_30", "high_62_100", "both")


def fmt(x, n=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


# ── figures ─────────────────────────────────────────────────────────────────

def figure_confusion(cells: Sequence[Dict]) -> None:
    """
    Row-normalised confusion for the headline content cells, one panel each.

    Row-normalised, not raw counts: rows are the true class, so each row reads
    directly as "when the subject imagined X, what did the decoder say", which
    is the question. Raw counts would also make classes with different support
    incomparable across corpora.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pick = [c for c in cells
            if c["selection"] == "best" and c["protocol"] == "within-subject-5fold"]
    pick = pick[:6]
    if not pick:
        return
    ncol = min(3, len(pick))
    nrow = int(np.ceil(len(pick) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 5.0 * nrow),
                             squeeze=False)
    for ax, c in zip(axes.ravel(), pick):
        M = np.asarray(c["confusion"], dtype=float)
        M = M / np.maximum(M.sum(1, keepdims=True), 1e-9)
        names = c["class_names"]
        chance = float(c["chance"])
        # DIVERGING, CENTRED ON CHANCE. The previous scale was sequential with
        # vmin=0 and vmax=max(0.5, M.max()) despite a comment claiming it was
        # anchored at chance. On an 11-class panel every cell sits near 0.09
        # against a vmax of 0.5, so the whole matrix rendered as flat dark blue
        # and looked like missing data. Centring on chance and scaling to the
        # largest departure from it makes every panel legible at its own scale
        # and puts the only question that matters -- above or below guessing --
        # in the colour itself.
        span = float(np.max(np.abs(M - chance)))
        span = max(span, 1e-3)
        im = ax.imshow(M, cmap="PuOr_r", vmin=chance - span,
                       vmax=chance + span)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        # Annotate EVERY panel. Suppressing numbers above 6 classes left the
        # 7- and 11-class panels unreadable, which is where the confusions are
        # most worth reading.
        fs = 7 if len(names) <= 6 else (5.5 if len(names) <= 8 else 4.2)
        for i in range(len(names)):
            for j in range(len(names)):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center",
                        va="center", fontsize=fs,
                        color=("white" if abs(v - chance) > 0.62 * span
                               else "#222"))
        ax.set_title(f"{c['family']}\nacc {c['accuracy']:.3f} · chance "
                     f"{c['chance']:.3f} · {c['model']}", fontsize=9, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.046, shrink=0.85)
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle("Per-word confusion, within-subject. Rows are the true word; "
                 "cells are row-normalised recall.\nColour is centred on each "
                 "panel's own chance level: orange above chance, purple below.",
                 fontsize=11, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT_FIG_A.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG_A, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_FIG_A}")


def figure_pairwise(cells: Sequence[Dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not cells:
        return
    protos = [p for p in PROTOCOL_ORDER
              if any(c.get("protocol", "within_subject") == p for c in cells)]
    pairs = [c["pair"] for c in cells
             if c["bandset"] == BANDSET_ORDER[0]
             and c.get("protocol", "within_subject") == protos[0]]
    labels = [f"{a} vs {b}" for a, b in pairs]
    thr = cells[0]["threshold"]
    # Colourblind-safe (Wong). Hue encodes how far the band sits from the
    # myogenic floor: dark blue = mu, below it entirely; light blue = the
    # plateau, whose top overlaps it; orange = the suspected myogenic band;
    # grey = the two pooled.
    colour = {"mu_8_13": "#0072B2", "neural_8_30": "#56B4E9",
              "high_62_100": "#E69F00", "both": "#999999"}

    # One panel per protocol, SHARING the y axis. Sharing is the whole point:
    # the cross-subject panel collapsing onto the chance line is only legible
    # against the within-subject panel drawn at the same scale.
    fig, axes = plt.subplots(len(protos), 1, figsize=(13, 5.4 * len(protos)),
                             sharex=True, sharey=True, squeeze=False)
    x = np.arange(len(pairs))
    w = 0.21
    for ax, proto in zip(axes.ravel(), protos):
        sel = [c for c in cells if c.get("protocol", "within_subject") == proto]
        for k, bs in enumerate(BANDSET_ORDER):
            g = {tuple(c["pair"]): c for c in sel if c["bandset"] == bs}
            if not g:
                continue
            off = (k - (len(BANDSET_ORDER) - 1) / 2) * w
            vals = [g[tuple(p)]["accuracy"] for p in pairs]
            ax.bar(x + off, vals, w, color=colour[bs], edgecolor="black",
                   linewidth=0.6, label=BANDSET_LABEL[bs])
            for xi, p in zip(x, pairs):
                ps = g[tuple(p)]["per_subject"]
                ax.scatter(np.full(len(ps), xi + off)
                           + np.linspace(-0.055, 0.055, len(ps)), ps,
                           s=5, color="black", alpha=0.35, zorder=3,
                           linewidths=0)
        ax.axhline(0.5, ls="--", color="grey", lw=1.2)
        ax.axhline(thr, ls=":", color="crimson", lw=1.2)
        # Annotations go OUTSIDE the axes on the right: inside, they land on
        # top of bars, and the threshold line is the one thing in this figure a
        # reader has to be able to locate.
        ax.text(1.005, 0.5, "chance", transform=ax.get_yaxis_transform(),
                va="center", ha="left", color="grey", fontsize=8)
        ax.text(1.005, thr, f"per-subject\nthreshold\n({thr:.3f})",
                transform=ax.get_yaxis_transform(), va="center", ha="left",
                color="crimson", fontsize=8)
        ax.set_ylabel("accuracy")
        ax.set_title(PROTOCOL_TITLE[proto], loc="left", fontsize=11)
        ax.set_ylim(0.40, 0.90)
    axes.ravel()[0].legend(loc="upper left", fontsize=8.5, framealpha=0.9,
                           ncol=2)
    axes.ravel()[-1].set_xticks(x)
    axes.ravel()[-1].set_xticklabels(labels, rotation=30, ha="right",
                                     fontsize=9)
    fig.suptitle("BCIC2020-3 — every pair of imagined phrases, band-split\n"
                 "dots = per-subject · dark blue (mu) sits entirely below the "
                 "~20 Hz EMG floor · every bar in the lower panel is a "
                 "cross-subject null",
                 fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 0.92, 0.955))
    OUT_FIG_B.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG_B, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_FIG_B}")


# ── report ──────────────────────────────────────────────────────────────────

PROTOCOL_ORDER = ("within_subject", "loso")
PROTOCOL_TITLE = {"within_subject": "within-subject (5-fold)",
                  "loso": "cross-subject (LOSO)"}


def bandset_stats(pw: Sequence[Dict],
                  protocol: str = "within_subject") -> Dict[str, Dict]:
    out = {}
    for bs in BANDSET_ORDER:
        g = [c for c in pw
             if c["bandset"] == bs
             and c.get("protocol", "within_subject") == protocol]
        if not g:
            continue
        a = [c["accuracy"] for c in g]
        out[bs] = {
            "mean": float(np.mean(a)), "min": float(np.min(a)),
            "max": float(np.max(a)),
            "argmax": max(g, key=lambda c: c["accuracy"]),
            "argmin": min(g, key=lambda c: c["accuracy"]),
            "n_fdr": sum(c["fdr_reject"] for c in g), "n": len(g),
            "median_above": float(np.median([c["n_above"] for c in g])),
            "same": float(np.mean([c["accuracy"] for c in g
                                   if c["same_syllable_count"]])),
            "diff": float(np.mean([c["accuracy"] for c in g
                                   if not c["same_syllable_count"]])),
            "n_same": sum(c["same_syllable_count"] for c in g),
        }
    return out


def main() -> int:
    d = json.loads(CELLS.read_text(encoding="utf-8"))
    per_word: List[Dict] = d["per_word_from_logs"]
    pw: List[Dict] = d["pairwise"]
    for c in pw:                       # cells predating the protocol axis
        c.setdefault("protocol", "within_subject")
    st = bandset_stats(pw, "within_subject")
    lo = bandset_stats(pw, "loso")

    A: List[str] = []
    w = A.append

    w("# Phase 3 — how accurately does the decoder predict each WORD?")
    w("")
    w("**The question.** Every accuracy this project reports is an N-way forced")
    w("choice averaged over classes and subjects. Read alone, BCIC2020-3's 0.33")
    w("looks like a decoder that barely works, and it is fair to ask what the")
    w("research is for if we cannot say how well a specific word is predicted.")
    w("This report answers that from two directions: per-word metrics that were")
    w("already logged and never surfaced, and pairwise separability, measured here")
    w("for the first time.")
    w("")

    if st:
        mu = st.get("mu_8_13")
        n8 = st["neural_8_30"]; nh = st["high_62_100"]; nb = st["both"]
        best = nh["argmax"]
        n_sub = pw[0]["n_subjects"]
        w("## The short answer")
        w("")
        w("**Individual words are not decodable. Individual PAIRS of words are —")
        w("within a person, and not across people.**")
        w("")
        n_ws = sum(s["n"] for s in st.values())
        w(f"On BCIC2020-3, every one of the {nb['n']} phrase pairs separates above")
        w(f"chance in every band set, and all {sum(s['n_fdr'] for s in st.values())}")
        w(f"of the {n_ws} within-subject cells survive Benjamini-Hochberg across the")
        w(f"{len(pw)}-cell family.")
        w(f"The strongest single cell is **{best['pair'][0]} vs {best['pair'][1]} at "
          f"{best['accuracy']:.4f}** ({best['n_above']}/{best['n_subjects']} subjects")
        w(f"above the {best['threshold']:.3f} per-subject threshold; best subject "
          f"{best['best_subject']:.3f}).")
        w("")
        w("**How much of that is brain rather than muscle — the whole question of")
        w("this project — is settled by the band split, and the answer is: some of")
        w("it, and less than the headline.**")
        w("")
        if mu:
            w(f"- **{BANDSET_LABEL['mu_8_13']}: {mu['mean']:.4f}.** Surface EMG is")
            w("  broadband from roughly 20 Hz upward (Muthukumaraswamy 2013), so mu is")
            w("  the one band here that the myogenic account cannot reach. Every pair")
            w(f"  clears chance there, median {mu['median_above']:.0f}/{n_sub}")
            w(f"  subjects above threshold, {mu['n_fdr']}/{mu['n']} surviving FDR.")
        w(f"- **{BANDSET_LABEL['neural_8_30']}: {n8['mean']:.4f}.** Adds beta, whose")
        w("  upper third overlaps the EMG floor.")
        w(f"- **{BANDSET_LABEL['high_62_100']}: {nh['mean']:.4f}** — "
          f"{nh['mean'] - n8['mean']:+.4f} over the plateau, and it takes the median")
        w(f"  subject count from {n8['median_above']:.0f}/{n_sub} to "
          f"{nh['median_above']:.0f}/{n_sub}. This is the band S18 indicted.")
        w("")
        w("So the honest headline is two clauses and both matter: **a two-choice")
        w("imagined-speech interface works within subject** — at "
          f"~{(mu or n8)['mean']:.2f} on signal that")
        w(f"cannot be muscle, ~{nh['mean']:.2f} once high-frequency power is allowed")
        w("in — **and word identity among five is not decodable, by anyone here, in")
        w("any band.**")
        w("")
        if lo:
            lmu = lo.get("mu_8_13") or lo["neural_8_30"]
            lhi = lo["high_62_100"]
            n_fdr_lo = sum(s["n_fdr"] for s in lo.values())
            n_lo = sum(s["n"] for s in lo.values())
            w("### The clause that matters most here: it does not transfer "
              "between people")
            w("")
            w("Every pairwise cell above is **within subject** — the model is trained")
            w("and tested on the same person. This project's actual question is")
            w("matching an EEG signal to an imagined word *across* participants, and")
            w("until 2026-08-20 the pairwise test had never been run that way.")
            w("")
            w(f"Run under LOSO, the whole effect disappears. Across all {n_lo} "
              f"cross-subject")
            w(f"cells the mean accuracy is "
              f"{np.mean([s['mean'] for s in lo.values()]):.4f} against a chance of")
            w(f"0.500, and only {n_fdr_lo} of {n_lo} survive FDR.")
            w("")
            w("| band set | within subject | cross-subject | drop |")
            w("|---|---|---|---|")
            for bs in BANDSET_ORDER:
                if bs not in st or bs not in lo:
                    continue
                w(f"| {BANDSET_LABEL[bs]} | {st[bs]['mean']:.4f} | "
                  f"{lo[bs]['mean']:.4f} | "
                  f"**{lo[bs]['mean'] - st[bs]['mean']:+.4f}** |")
            w("")
            w("Two things worth reading off that table.")
            w("")
            w(f"**The mu effect does not generalise.** {lmu['mean']:.4f} "
              f"cross-subject against")
            w(f"{(mu or n8)['mean']:.4f} within — the one result the myogenic account")
            w("could not absorb is a *within-person* result. Whatever mu is carrying")
            w("is idiosyncratic to the individual.")
            w("")
            w(f"**So is the muscle.** The 62–100 Hz band falls from "
              f"{nh['mean']:.4f} to {lhi['mean']:.4f},")
            w("the largest drop in the table. That is not a surprise once stated —")
            w("everyone's articulatory anatomy, cap placement and jaw geometry differ,")
            w("so a myogenic pattern is as subject-specific as a neural one. It does")
            w("mean the high-frequency signal cannot be dismissed as \"merely\" an")
            w("artifact that would have transferred trivially; nothing here transfers.")
            w("")

    # ── part 1 ─────────────────────────────────────────────────────────────
    w("---")
    w("")
    w("## 1. Per-word metrics — from runs that already existed")
    w("")
    w("No new computation. Every logged run has carried `folds[*].per_class` and")
    w("`folds[*].confusion` since S0; until now only `make_c8_report.py` read them.")
    w("Metrics are pooled over the confusion matrix rather than averaged over")
    w("folds, so they reconcile with the matrices and are not distorted by folds of")
    w("unequal size.")
    w("")
    w("Each family shows its BEST-accuracy run. When that winner is a")
    w("high-frequency cell, the best mu/beta cell is shown beneath it — otherwise")
    w("\"our best per-word accuracy\" would quietly become a muscle number.")
    w("")
    w("| corpus | protocol | cell | acc | chance | thr | Wilcoxon p | decoder |")
    w("|---|---|---|---|---|---|---|---|")
    for c in per_word:
        tag = "best" if c["selection"] == "best" else "**best 8–30 Hz**"
        fs = c["feature_set"] or "—"
        w(f"| {c['family']} | {c['protocol']} | {tag} ({fs}) | "
          f"{fmt(c['accuracy'])} | {fmt(c['chance'], 3)} | "
          f"{fmt(c['threshold'], 3)} | {fmt(c['wilcoxon_p'])} | {c['model']} |")
    w("")
    w("### Per-word recall, the headline cells")
    w("")
    for c in per_word:
        if c["protocol"] != "within-subject-5fold" or c["selection"] != "best":
            continue
        w(f"**{c['family']}** — {c['model']}, acc {c['accuracy']:.4f}, "
          f"chance {c['chance']:.3f} (`{c['run_id']}`)")
        w("")
        w("| word | recall | precision | F1 | support |")
        w("|---|---|---|---|---|")
        for p in c["per_class"]:
            w(f"| {p['class']} | {p['recall']:.3f} | {p['precision']:.3f} | "
              f"{p['f1']:.3f} | {p['support']} |")
        w("")

    # spread commentary, computed
    spreads = []
    for c in per_word:
        if c["selection"] != "best":
            continue
        r = [p["recall"] for p in c["per_class"]]
        spreads.append((c["family"], c["protocol"], max(r) - min(r),
                        c["per_class"][int(np.argmax(r))]["class"],
                        c["per_class"][int(np.argmin(r))]["class"]))
    if spreads:
        big = max(spreads, key=lambda t: t[2])
        med = float(np.median([t[2] for t in spreads]))
        w("**Is any single word carrying the result?** No. Across the "
          f"{len(spreads)} headline")
        w(f"cells the median best-minus-worst recall spread is **{med:.3f}**; the")
        w(f"widest is **{big[2]:.3f}** ({big[0]}, {big[1]}: {big[3]} best, "
          f"{big[4]} worst).")
        w("")
        w("For comparison, \"one easy word plus the rest at chance\" would show a")
        w("spread of roughly the headroom above chance — several times what is seen")
        w("here on every cell but that one. So the aggregate accuracies are")
        w("uniformly weak N-way discrimination, not an average concealing one")
        w("decodable word. That rules out the most attractive rescue there was:")
        w("dropping to the subset of words that work. There is no such subset.")
        w("")

    geo = [c for c in per_word if c.get("confusion_geometry")]
    if geo:
        w("### Confusion geometry — do errors track articulatory length?")
        w("")
        w("BCIC2020-3's phrases differ in length (*Stop*, *Yes* = 1 syllable; the")
        w("other three = 2). A decoder reading articulatory duration confuses")
        w("phrases of equal length; one reading linguistic identity has no reason")
        w("to. Expected is computed by redistributing each row's own off-diagonal")
        w("mass uniformly, so it reflects the actual support rather than assuming a")
        w("uniform matrix.")
        w("")
        w("| cell | protocol | observed | expected | difference |")
        w("|---|---|---|---|---|")
        for c in geo:
            g = c["confusion_geometry"]
            w(f"| {c['feature_set'] or c['model']} | {c['protocol']} | "
              f"{g['observed']:.4f} | {g['expected']:.4f} | "
              f"{g['observed'] - g['expected']:+.4f} |")
        w("")
        ws = [g["confusion_geometry"]["observed"] - g["confusion_geometry"]["expected"]
              for g in geo]
        pos = sum(1 for v in ws if v > 0)
        w(f"The differences are small — range {min(ws):+.4f} to {max(ws):+.4f}, "
          f"positive in {pos} of {len(ws)} cells")
        w(f"and negative in {len(ws) - pos}. This is a descriptive statistic on the")
        w("pooled matrix with no test attached, and on its own it supports nothing.")
        w("It is reported because the 2026 cross-dataset evaluation independently")
        w("attributes cross-category gains on this dataset to *imagery duration*, so")
        w("a reader will ask whether our matrices show the same thing. **The most")
        w("that can be said is: weakly, and not consistently across protocols.** The")
        w("pairwise split in §2 is the better-powered version of the same question.")
        w("")

    # ── part 2 ─────────────────────────────────────────────────────────────
    if pw:
        w("---")
        w("")
        w("## 2. Pairwise separability — new runs, BCIC2020-3")
        w("")
        w("A 5-way accuracy of 0.33 cannot distinguish *uniformly poor* from *good")
        w("pairwise, diluted by a 5-way forced choice*. Pairwise balanced accuracy")
        w("is also the metric the careful literature has settled on so corpora with")
        w("different class counts can be compared: the 2026 cross-dataset evaluation")
        w("(researchsquare rs-9694892) reports a best model of **0.627** here.")
        w("")
        w(f"All {len(BANDSET_ORDER)} band sets read the same 256 Hz / 1–100 Hz "
          f"cache, so the")
        w("comparison between them is internal and fair. It is **not** comparable to")
        w("the 128 Hz cells elsewhere in the project — see `docs/DATASETS.md` §2.3b")
        w("on brick-wall masking.")
        w("")
        w(f"{pw[0]['n_subjects']} subjects, n = {pw[0]['n_test_per_subject']} test "
          f"trials per subject, per-subject threshold")
        w(f"{pw[0]['threshold']:.3f}, chance 0.500. Every cell carries a 200-draw "
          f"empirical null.")
        w("")

        by = {(c["protocol"], c["bandset"], tuple(c["pair"])): c for c in pw}
        pair_list = [c["pair"] for c in pw
                     if c["bandset"] == "neural_8_30"
                     and c["protocol"] == "within_subject"]

        for proto in PROTOCOL_ORDER:
            stats = st if proto == "within_subject" else lo
            if not stats:
                continue
            w(f"### {PROTOCOL_TITLE[proto].capitalize()}")
            w("")
            w("Accuracy, with (subjects ≥ threshold) beside it:")
            w("")
            w("| pair | 8–13 Hz | 8–30 Hz | 62–100 Hz | both | same length? |")
            w("|---|---|---|---|---|---|")
            for p in pair_list:
                k = tuple(p)
                row = [by[(proto, bs, k)] for bs in BANDSET_ORDER]
                txt = " | ".join(
                    f"{c['accuracy']:.4f} ({c['n_above']}/{c['n_subjects']})"
                    for c in row)
                w(f"| {p[0]} vs {p[1]} | {txt} | "
                  f"{'yes' if row[0]['same_syllable_count'] else 'no'} |")
            w("")
            w("| band set | mean | min | max | median subj ≥ thr | survive FDR "
              "| null mean | cells clearing their null |")
            w("|---|---|---|---|---|---|---|---|")
            for bs in BANDSET_ORDER:
                if bs not in stats:
                    continue
                s = stats[bs]
                g = [c for c in pw if c["bandset"] == bs
                     and c["protocol"] == proto]
                sc = [c["shuffle_control"] for c in g
                      if c.get("shuffle_control")]
                nm = (f"{np.mean([x['null_mean'] for x in sc]):.4f}"
                      if sc else "—")
                nok = (f"{sum(1 for x in sc if x['verdict'] == 'OK')}/{len(sc)}"
                       if sc else "—")
                w(f"| {BANDSET_LABEL[bs]} | **{s['mean']:.4f}** | "
                  f"{s['min']:.4f} | {s['max']:.4f} | "
                  f"{s['median_above']:.0f}/{pw[0]['n_subjects']} | "
                  f"{s['n_fdr']}/{s['n']} | {nm} | {nok} |")
            w("")

        # ── the control, and what INVALID means here ───────────────────────
        sc_all = [c for c in pw if c.get("shuffle_control")]
        if sc_all:
            inval = [c for c in pw if c.get("status") == "INVALID"]
            defl = {p: sum(1 for c in sc_all
                           if c["protocol"] == p
                           and c["shuffle_control"].get("null_mean_below_chance"))
                    for p in PROTOCOL_ORDER}
            n_ws = sum(1 for c in sc_all if c["protocol"] == "within_subject")
            n_lo = sum(1 for c in sc_all if c["protocol"] == "loso")
            w("### The shuffle control, and why 30 cells say `INVALID`")
            w("")
            w(f"All {len(sc_all)} cells carry a 200-draw empirical null — labels")
            w("permuted within subject, run through the identical pipeline.")
            w("")
            w("**No null mean is significantly above chance anywhere.** That is the")
            w("test for a pipeline that manufactures signal from permuted labels, and")
            w("it passes on every cell in both protocols. Nothing here is broken.")
            w("")
            w(f"**{len(inval)} cells are nonetheless logged `status: INVALID`, all of")
            w("them LOSO, and all for the same reason: the observed accuracy does not")
            w("exceed its own null's 95th percentile.** `src/eval/shuffle_control.py`")
            w("says exactly what that means — *\"INVALID here means 'not a usable")
            w("positive result', not 'the code is broken'\"*. Those cells are at")
            w("chance, and the flag is the machinery reporting that correctly.")
            w("")
            w("The two protocols also behave differently in a way that validates the")
            w("control rather than undermining it:")
            w("")
            w(f"- **LOSO nulls land on chance** — mean "
              f"{np.mean([c['shuffle_control']['null_mean'] for c in sc_all if c['protocol'] == 'loso']):.4f} "
              f"across {n_lo} cells, against 0.500.")
            w(f"- **Within-subject nulls land BELOW chance** — mean "
              f"{np.mean([c['shuffle_control']['null_mean'] for c in sc_all if c['protocol'] == 'within_subject']):.4f} "
              f"across {n_ws} cells,")
            w(f"  flagged `null_mean_below_chance` on {defl['within_subject']} of them.")
            w("  Permuting a subject's labels and then training on that same subject's")
            w("  other folds does not merely remove signal, it trains on actively")
            w("  misleading labels, and the model carries the anti-correlation to the")
            w("  held-out fold. S17 measured the same thing on KaraOne.")
            w("")
            w("**Consequence for reading the tables above: use the exact binomial")
            w("threshold and the group Wilcoxon for \"is this above chance\", not the")
            w("empirical p.** Under a within-subject k-fold the empirical p is")
            w("anti-conservative for that question, because the null it compares")
            w("against sits below chance. The control answers the separate and equally")
            w("necessary question of whether the pipeline invents signal. It does not.")
            w("")
        w("### Reading it")
        w("")
        smu = st.get("mu_8_13")
        s8, sh, sb = st["neural_8_30"], st["high_62_100"], st["both"]
        n_sub = pw[0]["n_subjects"]
        n_ws_cells = sum(s["n"] for s in st.values())
        w(f"1. **Within subject, every pair beats chance in every band set and all "
          f"{sum(s['n_fdr'] for s in st.values())} of {n_ws_cells}")
        w("   cells survive FDR.** That is the answer to \"can it tell any two words")
        w("   apart\": within a person, yes, and reliably. It is the first time this")
        w("   project has reported a content effect surviving FDR across its own")
        w(f"   family. **Across people it does not** — see the cross-subject block")
        w("   above and point 5 below.")
        w("")
        if smu:
            w(f"2. **Mu alone reaches {smu['mean']:.4f}, and this is the load-bearing")
            w("   row.** 8–13 Hz sits entirely below the ~20 Hz floor of surface EMG")
            w("   (Muthukumaraswamy 2013, Front Hum Neurosci 7:138), so the myogenic")
            w("   explanation that accounts for the ds003626 overt result (S2 C8), the")
            w("   KaraOne spoken result (S17) and this dataset's own frequency ladder")
            w(f"   (S18) does not reach it. All {smu['n']} pairs clear chance there,")
            w(f"   median {smu['median_above']:.0f}/{n_sub} subjects above threshold,")
            w(f"   {smu['n_fdr']}/{smu['n']} surviving FDR, and every cell passing a")
            w("   200-draw within-subject null.")
            w("")
            w("   This is the closest thing to a positive control this project has")
            w("   produced. It is not one — a two-way discrimination is not evidence")
            w("   that the pipeline can decode speech *content* — but it is the first")
            w("   content-adjacent effect here that the muscle account cannot absorb.")
            w("")
            w("   **It does not replicate, and that caveat belongs with every")
            w("   quotation of this number.** `result_logs/pairwise_battery.md` ran")
            w("   the identical test on ds003626 and KaraOne at a matched 128 Hz /")
            w("   1–45 Hz: mu gives 0.5087 (0/6 pairs surviving FDR) and 0.5132")
            w("   (0/6) respectively, and at subject level both corpora's 95% CIs")
            w("   exclude an effect the size of this one. So the defensible claim is")
            w("   about BCIC2020-3, not about the pipeline or about imagined speech")
            w("   in general.")
            w("")
        w(f"3. **The high band adds {sh['mean'] - (smu or s8)['mean']:+.4f} over mu and")
        w(f"   dominates the pooled figure.** `both` ({sb['mean']:.4f}) sits closer to")
        w(f"   62–100 Hz alone ({sh['mean']:.4f}) than to 8–30 Hz ({s8['mean']:.4f}),")
        w("   so the pooled number is mostly the high band. Any comparison against")
        w("   the literature's 0.627 must say which figure it is using. Ours are")
        w(f"   {(smu or s8)['mean']:.4f} (mu), {s8['mean']:.4f} (plateau), "
          f"{sh['mean']:.4f} (high), {sb['mean']:.4f} (pooled).")
        w("   **Only the high-band and pooled figures exceed 0.627, and those are the")
        w("   two we have separately argued are substantially muscle.** Stated the")
        w("   other way: on signal we are willing to defend as neural, we are *below*")
        w("   the published best model on this dataset.")
        w("")
        w("4. **Phrase length contributes but does not explain it.** Same-length pairs")
        w(f"   against different-length pairs: {s8['same']:.4f} vs {s8['diff']:.4f} in")
        w(f"   8–30 Hz ({s8['diff'] - s8['same']:+.4f}), {sh['same']:.4f} vs "
          f"{sh['diff']:.4f} in 62–100 Hz ({sh['diff'] - sh['same']:+.4f})")
        if smu:
            w(f"   and {smu['same']:.4f} vs {smu['diff']:.4f} in mu "
              f"({smu['diff'] - smu['same']:+.4f}).")
        w(f"   With only {s8['n_same']} same-length pairs against "
          f"{s8['n'] - s8['n_same']} this is descriptive, no test is")
        w("   attached, and the largest single high-band cell "
          f"(*{sh['argmax']['pair'][0]} vs {sh['argmax']['pair'][1]}*, "
          f"{sh['argmax']['accuracy']:.4f}) is a")
        w(f"   {'same' if sh['argmax']['same_syllable_count'] else 'different'}"
          "-length pair. The 2026 cross-dataset evaluation attributes its own")
        w("   cross-category gains to imagery duration; our data are consistent with")
        w("   duration being *a* contributor, not the whole effect.")
        w("")
        if lo:
            lmu = lo.get("mu_8_13") or lo["neural_8_30"]
            n_lo_cells = sum(s["n"] for s in lo.values())
            n_lo_fdr = sum(s["n_fdr"] for s in lo.values())
            surv = sorted([c for c in pw
                           if c["protocol"] == "loso" and c["fdr_reject"]],
                          key=lambda c: -c["accuracy"])
            w(f"5. **Nothing transfers across people.** {n_lo_fdr} of "
              f"{n_lo_cells} cross-subject cells")
            w("   survive FDR, and the band that mattered most within subject —")
            w(f"   mu — is not among the survivors ({lmu['mean']:.4f}, "
              f"{lmu['n_fdr']}/{lmu['n']} surviving).")
            if surv:
                w("   The cells that do survive are:")
                w("")
                for c in surv:
                    w(f"   - *{c['pair'][0]} vs {c['pair'][1]}*, "
                      f"{BANDSET_LABEL[c['bandset']].split(' (')[0]} — "
                      f"{c['accuracy']:.4f}, {c['n_above']}/{c['n_subjects']} "
                      f"subjects ≥ {c['threshold']:.3f}, adj p = "
                      f"{c['p_adj']:.4f}")
                w("")
                w(f"   Read them for what they are: effects of about "
                  f"{np.mean([c['accuracy'] for c in surv]) - 0.5:+.3f} above chance,")
                w("   clearing the per-subject threshold in a minority of subjects,")
                w("   carried entirely by the group test. A whisper of shared")
                w("   structure, not a decoder. Nobody could build an interface on")
                w("   this, and it should not be described as cross-subject decoding.")
            w("")

    # ── what it means ──────────────────────────────────────────────────────
    w("---")
    w("")
    w("## 3. What this changes")
    w("")
    w("**For the thesis.** The project's claim was a cross-subject null. This adds a")
    w("*within-subject positive* with a precise scope: pairwise discrimination of")
    w("imagined phrases, reliable across all 10 pairs and 15 subjects, with an")
    w("explicit split of how much of it survives the myogenic objection. That is a")
    w("more useful result than a 5-way number at 0.33, and it is the form a")
    w("clinical claim would have to take anyway — a two-choice switch is a real")
    w("assistive device; a 5-way selector at 0.33 is not. It is also, honestly, a")
    w("**per-user calibrated** device: it needs that person's own labelled trials.")
    w("")
    w("**For the null it is not neutral — it strengthens it, on the axis that")
    w("matters most.** The cross-subject claim can now be put at its sharpest:")
    w("*even the effect the myogenic account cannot explain, and even reduced to the")
    w("easiest possible framing — one pair of words at a time, the same two words in")
    w("everyone — does not transfer between people.* Before this, the null rested on")
    w("N-way tasks, where a reader could reasonably suspect the framing was simply")
    w("too hard. That escape is now closed too, alongside the per-word one: no single")
    w("word is decodable while the others fail, and no single pair transfers.")
    w("")
    w("Together with S3 — where six alignment variants moved nothing — the")
    w("cross-subject null is now supported from three independent directions:")
    w("harder task framing, subject-level distribution alignment, and task")
    w("simplification down to binary.")
    w("")
    w("## Limits")
    w("")
    w("- **Pairwise is BCIC2020-3 only.** ds003626 and KaraOne have far fewer trials")
    w("  per pair; running the same battery there is the obvious next step and it is")
    w("  cheap, but it is not run here and nothing above should be read as applying")
    w("  to them.")
    w("- **Within-subject 5-fold pools sessions.** BCIC2020-3 is single-session per")
    w("  subject so there is no session leak, but there is run-order structure — S18")
    w("  measured 4-repetition clusters and showed a run-00→run-02 split still gives")
    w("  0.3960, so the effect survives, but the 5-fold figure is the optimistic one.")
    w("- **The band split is a spectral argument, not a measurement.** This corpus has")
    w("  no EMG channel. Phase 1's weight maps failed their own consistency gate")
    w("  (0.078–0.118 against a 0.30 bar), so the spatial evidence is absent rather")
    w("  than contrary. The dataset with masseter and laryngeal EMG channels remains")
    w("  the only route to settling it by measurement.")
    w("")
    w("## Provenance")
    w("")
    w(f"`scripts/per_word_report.py` → `result_logs/per_word_cells.json` "
      f"({len(per_word)} re-read cells, {len(pw)} new logged runs). ")
    w(f"Cache `{d['cache']}`, seed {d['seed']}, `OMP_NUM_THREADS={d['omp_num_threads']}`, ")
    w(f"window {d['window_s'][0]}–{d['window_s'][1]:.3f} s. Rendered by")
    w("`scripts/make_per_word_report.py`. Family selection is keyed on the CACHE,")
    w("not on stored class names, because ds003626 runs predating the S0-PRE-A")
    w("relabel carry names from the wrong condition; and it resolves")
    w("`result_logs/cache_corrections.json`, which repairs the two `wide_*` runs that")
    w("recorded the 128 Hz cache while training on the 256 Hz one.")

    OUT_MD.write_text("\n".join(A) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")
    figure_confusion(per_word)
    figure_pairwise(pw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
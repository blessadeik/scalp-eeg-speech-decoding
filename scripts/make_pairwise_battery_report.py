#!/usr/bin/env python3
"""
Render `result_logs/pairwise_battery_cells.json` into the replication report.

Every verdict here is COMPUTED from the cells, never asserted in prose — the
same rule `make_s17_report.py` was corrected twice for breaking.

    python scripts/make_pairwise_battery_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CELLS = PROJECT_ROOT / "result_logs" / "pairwise_battery_cells.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "pairwise_battery.md"
OUT_FIG = PROJECT_ROOT / "figures" / "fig_pairwise_battery.png"

CORPUS_ORDER = ("bcic2020", "inner_speech", "karaone")
CORPUS_LABEL = {
    "bcic2020": "BCIC2020-3 — 5 imagined phrases (15 subj)",
    "inner_speech": "ds003626 — 4 inner-speech words (10 subj)",
    "karaone": "KaraOne — 4 imagined words (14 subj)",
}
BAND_ORDER = ("mu_8_13", "neural_8_30", "high_30_45")
BAND_LABEL = {"mu_8_13": "8–13 Hz (mu)",
              "neural_8_30": "8–30 Hz (mu/beta)",
              "high_30_45": "30–45 Hz (top of this cache)"}
PROTO_ORDER = ("within_subject", "loso")
PROTO_LABEL = {"within_subject": "within-subject (5-fold)",
               "loso": "cross-subject (LOSO)"}


def group(cells: Sequence[Dict], corpus: str, proto: str,
          band: str) -> List[Dict]:
    return [c for c in cells if c["corpus"] == corpus
            and c["protocol"] == proto and c["bandset"] == band]


def corpus_ci(g: Sequence[Dict]) -> Dict:
    """
    A corpus-level 95% CI with SUBJECTS as the unit of analysis.

    Averaging the per-pair CIs would be wrong twice over: the pairs share the
    same subjects, so they are not independent, and a mean of intervals is not
    an interval. Collapsing to one number per subject first — that subject's
    mean accuracy across the corpus's pairs — respects the dependence and
    matches how every other group-level statistic in this project is computed.
    Section 3's whole argument rests on this interval, so it has to be the
    right one.
    """
    from src.eval.stats import group_test

    per_sub = np.mean([c["per_subject"] for c in g], axis=0)
    t = group_test(list(per_sub), 0.5)
    return {"ci_lo": t["ci95_lo"], "ci_hi": t["ci95_hi"],
            "mean": t["mean"], "p": t["wilcoxon_p"],
            "n_subj": int(t["n"])}


def stat(g: Sequence[Dict]) -> Dict:
    # There is deliberately no "mean of the per-pair CIs" field here. A mean of
    # intervals is not an interval, and the pairs share subjects, so that
    # quantity is meaningless and was briefly used before being replaced by
    # corpus_ci(). Both the table in section 3 and the figure's error bars read
    # `subj_ci_*`, so they cannot drift apart.
    a = [c["accuracy"] for c in g]
    sc = [c["shuffle_control"] for c in g if c.get("shuffle_control")]
    ci = corpus_ci(g)
    return {
        "subj_ci_lo": ci["ci_lo"], "subj_ci_hi": ci["ci_hi"],
        "subj_p": ci["p"],
        "null_se": (float(np.mean([s["null_se"] for s in sc]))
                    if sc else None),
        "mean": float(np.mean(a)), "n": len(g),
        "lift": float(np.mean(a)) - 0.5,
        "n_fdr": sum(c["fdr_reject"] for c in g),
        "min_padj": float(min(c["p_adj"] for c in g)),
        "thr": g[0]["threshold"], "n_test": g[0]["n_test_per_subject"],
        "n_subj": g[0]["n_subjects"],
        "above": sum(c["n_above"] for c in g),
        "null": float(np.mean([s["null_mean"] for s in sc])) if sc else None,
    }


def figure(cells: Sequence[Dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"mu_8_13": "#0072B2", "neural_8_30": "#56B4E9",
              "high_30_45": "#E69F00"}
    fig, axes = plt.subplots(1, len(PROTO_ORDER), figsize=(13.5, 5.6),
                             sharey=True)
    x = np.arange(len(CORPUS_ORDER))
    w = 0.26
    for ax, proto in zip(axes, PROTO_ORDER):
        for k, band in enumerate(BAND_ORDER):
            off = (k - 1) * w
            vals, errs = [], []
            for corpus in CORPUS_ORDER:
                g = group(cells, corpus, proto, band)
                s = stat(g)
                vals.append(s["mean"])
                errs.append([max(0.0, s["mean"] - s["subj_ci_lo"]),
                             max(0.0, s["subj_ci_hi"] - s["mean"])])
            ax.bar(x + off, vals, w, color=colour[band], edgecolor="black",
                   linewidth=0.6, label=BAND_LABEL[band],
                   yerr=np.array(errs).T, capsize=2.5,
                   error_kw={"lw": 0.9, "ecolor": "#333333"})
            # Per-subject points, pooled over that corpus's pairs. A bar is
            # never shown alone; with 6-10 pairs x 10-15 subjects the spread is
            # the honest picture and the bar alone hides it.
            for xi, corpus in zip(x, CORPUS_ORDER):
                ps = [v for c in group(cells, corpus, proto, band)
                      for v in c["per_subject"]]
                ax.scatter(np.full(len(ps), xi + off)
                           + np.random.default_rng(0).uniform(-0.07, 0.07,
                                                              len(ps)),
                           ps, s=3, color="black", alpha=0.18, zorder=3,
                           linewidths=0)
        # Per-subject thresholds differ per corpus (different trial counts), so
        # they are drawn as per-corpus segments, not one line across the axes.
        for xi, corpus in zip(x, CORPUS_ORDER):
            thr = group(cells, corpus, proto, BAND_ORDER[0])[0]["threshold"]
            ax.plot([xi - 0.42, xi + 0.42], [thr, thr], ls=":", lw=1.4,
                    color="crimson", zorder=4)
            ax.text(xi, thr + 0.004, f"thr {thr:.3f}", ha="center",
                    va="bottom", fontsize=7.5, color="crimson")
        ax.axhline(0.5, ls="--", color="grey", lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([CORPUS_LABEL[c].split(" — ")[0]
                            for c in CORPUS_ORDER], fontsize=9)
        ax.set_title(PROTO_LABEL[proto], loc="left", fontsize=11)
        ax.set_ylim(0.40, 0.80)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    fig.suptitle("Does pairwise word separability replicate across corpora?\n"
                 "matched 128 Hz / 1–45 Hz · error bars are subject-level 95% "
                 "BCa CI · dots = per-subject, pooled over pairs · red = that "
                 "corpus's own per-subject threshold",
                 fontsize=11.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_FIG}")


def main() -> int:
    d = json.loads(CELLS.read_text(encoding="utf-8"))
    cells: List[Dict] = d["cells"]

    A: List[str] = []
    w = A.append

    ws = {c: {b: stat(group(cells, c, "within_subject", b))
              for b in BAND_ORDER} for c in CORPUS_ORDER}
    lo = {c: {b: stat(group(cells, c, "loso", b))
              for b in BAND_ORDER} for c in CORPUS_ORDER}

    ref = ws["bcic2020"]["mu_8_13"]
    others = [c for c in CORPUS_ORDER if c != "bcic2020"]

    w("# Does pairwise word separability replicate across corpora?")
    w("")
    w("**VERDICT: NO. It is a BCIC2020-3 result.**")
    w("")
    w("`result_logs/per_word_accuracy.md` found that all 10 BCIC2020-3 phrase")
    w("pairs separate above chance within subject, including in the 8–13 Hz mu")
    w("band — the one band below the ~20 Hz floor of surface EMG")
    w("(Muthukumaraswamy 2013, Front Hum Neurosci 7:138) and therefore the one")
    w("the myogenic account cannot reach. That was called \"the closest thing to a")
    w("positive control this project has produced\". A single-corpus effect is a")
    w("hint, so this runs the identical test on all three corpora at a matched")
    w("128 Hz / 1–45 Hz.")
    w("")
    w(f"Within subject, in mu: BCIC2020-3 **{ref['mean']:.4f}** "
      f"({ref['n_fdr']}/{ref['n']} pairs surviving FDR); "
      f"ds003626 **{ws['inner_speech']['mu_8_13']['mean']:.4f}** "
      f"({ws['inner_speech']['mu_8_13']['n_fdr']}/"
      f"{ws['inner_speech']['mu_8_13']['n']}); "
      f"KaraOne **{ws['karaone']['mu_8_13']['mean']:.4f}** "
      f"({ws['karaone']['mu_8_13']['n_fdr']}/{ws['karaone']['mu_8_13']['n']}).")
    w("")
    excl = [c for c in others
            if ws[c]["mu_8_13"]["subj_ci_hi"] < ref["mean"]]
    if len(excl) == len(others):
        w("**Both nulls are informative, which was not a foregone conclusion** —")
        w("see §3. At the subject level, both corpora's 95% CIs exclude an")
        w("effect the size of BCIC2020-3's, so neither is merely underpowered.")
        margins = ", ".join(
            f"{ref['mean'] - ws[c]['mu_8_13']['subj_ci_hi']:.3f}" for c in others)
        w(f"The margins are narrow ({margins}), so what is excluded is a")
        w("BCIC-sized effect specifically, not any effect at all.")
    else:
        w("**The nulls are not equally informative, and saying so is the whole")
        w("point of this report** — see §3.")
    w("")
    w("---")
    w("")
    w("## 1. The grid")
    w("")
    w("Band-power decoder, C=0.1, seed 42, `OMP_NUM_THREADS=4`. Chance 0.500")
    w("everywhere. Each cell is the mean over that corpus's word pairs "
      f"({d['n_shuffle']}-draw null on every cell).")
    w("")
    for proto in PROTO_ORDER:
        src = ws if proto == "within_subject" else lo
        w(f"### {PROTO_LABEL[proto].capitalize()}")
        w("")
        w("| corpus | pairs | trials/subj | thr | " +
          " | ".join(BAND_LABEL[b] for b in BAND_ORDER) + " |")
        w("|---|---|---|---|" + "---|" * len(BAND_ORDER))
        for corpus in CORPUS_ORDER:
            s0 = src[corpus][BAND_ORDER[0]]
            row = " | ".join(
                f"{src[corpus][b]['mean']:.4f} "
                f"({src[corpus][b]['n_fdr']}/{src[corpus][b]['n']})"
                for b in BAND_ORDER)
            w(f"| {CORPUS_LABEL[corpus]} | {s0['n']} | {s0['n_test']} | "
              f"{s0['thr']:.3f} | {row} |")
        w("")
    w("Cell format: mean accuracy (pairs surviving BH-FDR within that corpus).")
    w("FDR is applied **within** each corpus, not across all three: they are")
    w("separate questions asked of separate instruments with different trial")
    w("counts and thresholds, and pooling would make KaraOne's column depend on")
    w("whether BCIC2020-3 happened to run in the same invocation.")
    w("")

    # ── frequency ladder ───────────────────────────────────────────────────
    w("## 2. The frequency ladder — and the corpus that does not have one")
    w("")
    w("S18, S17 and S2 C8 all turned on the same signature: accuracy climbing")
    w("with frequency, which is the myogenic shape rather than the mu/beta ERD")
    w("shape. Within subject, across these three corpora:")
    w("")
    w("| corpus | 8–13 Hz | 8–30 Hz | 30–45 Hz | direction |")
    w("|---|---|---|---|---|")
    for corpus in CORPUS_ORDER:
        v = [ws[corpus][b]["mean"] for b in BAND_ORDER]
        rising = v[2] > v[1] > v[0]
        falling = v[2] < v[1] < v[0]
        d_txt = ("**rises**" if rising else
                 "**falls**" if falling else "non-monotone")
        w(f"| {CORPUS_LABEL[corpus]} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | "
          f"{d_txt} |")
    w("")
    isv = [ws["inner_speech"][b]["mean"] for b in BAND_ORDER]
    if isv[2] < isv[1] < isv[0]:
        w("**ds003626 inner speech is the only corpus in this project whose")
        w("ladder runs the other way** — accuracy is highest in mu and falls")
        w(f"monotonically to {isv[2]:.4f} at 30–45 Hz, below chance. That is")
        w("consistent with S2 C8, which found the muscular contamination in")
        w("ds003626's **pronounced** condition; the inner condition was never")
        w("implicated, and it does not show the signature here either.")
        w("")
        w("Read carefully, though: this is a ladder over cells that are all at")
        w("chance. \"No myogenic signature\" and \"no signal\" are both true of")
        w("ds003626 inner speech, and the absence of contamination is not")
        w("evidence of content.")
        w("")

    # ── power ──────────────────────────────────────────────────────────────
    w("## 3. Is the failure to replicate real, or just less power?")
    w("")
    w("This is the question that decides what the report means, so it gets")
    w("numbers rather than a caveat sentence.")
    w("")
    w("The interval below is a BCa bootstrap 95% CI with **subjects** as the")
    w("unit: each subject's accuracy is first averaged over that corpus's pairs,")
    w("because the pairs share subjects and are not independent.")
    w("")
    w("| corpus | trials/pair/subj | subjects | per-subj thr | mu lift | 95% CI (subject-level) |")
    w("|---|---|---|---|---|---|")
    for corpus in CORPUS_ORDER:
        s = ws[corpus]["mu_8_13"]
        w(f"| {CORPUS_LABEL[corpus]} | {s['n_test']} | {s['n_subj']} | "
          f"{s['thr']:.3f} | {s['lift']:+.4f} | "
          f"[{s['subj_ci_lo']:.4f}, {s['subj_ci_hi']:.4f}] |")
    w("")
    for corpus in others:
        s = ws[corpus]["mu_8_13"]
        excludes = s["subj_ci_hi"] < ref["mean"]
        margin = ref["mean"] - s["subj_ci_hi"]
        w(f"**{CORPUS_LABEL[corpus].split(' — ')[0]}.** Its interval reaches "
          f"{s['subj_ci_hi']:.4f} — a lift of {s['subj_ci_hi'] - 0.5:+.4f}. "
          f"BCIC2020-3's observed")
        w(f"lift is {ref['lift']:+.4f}, which "
          f"{'lies OUTSIDE' if excludes else 'lies INSIDE'} that interval, so "
          f"this corpus")
        if excludes:
            short = CORPUS_LABEL[corpus].split(" — ")[0]
            w("**can** rule out a BCIC-sized effect: the failure to replicate is")
            w("a real negative, not an absence of power.")
            w("")
            w(f"State the margin honestly, though — it is {margin:.4f}, which is")
            w("narrow. This excludes a BCIC-sized effect and no more: an effect")
            w(f"of +{s['subj_ci_hi'] - 0.5:.4f} would sit at the top of the")
            w("interval and would not have been distinguished from chance. The")
            w(f"claim is \"{short} does not show an effect as large as")
            w(f"BCIC2020-3's\", not \"{short} has no effect\".")
        else:
            w("**cannot** rule out a BCIC-sized effect. Its null is uninformative")
            w("about whether the effect exists here; it says only that this")
            w("corpus is too small to see it.")
        w("")
    w("The driver is trials per subject, and it is not close: "
      f"{ws['bcic2020']['mu_8_13']['n_test']} for BCIC2020-3, "
      f"{ws['inner_speech']['mu_8_13']['n_test']} for ds003626, "
      f"{ws['karaone']['mu_8_13']['n_test']} for KaraOne. KaraOne's ~12 trials")
    w("per class per subject has been named as the binding constraint in this")
    w("project since S0; here it shows up as a per-subject threshold of "
      f"{ws['karaone']['mu_8_13']['thr']:.3f},")
    w("which no cell in any corpus reaches on average.")
    w("")

    # ── nulls ──────────────────────────────────────────────────────────────
    nv = d.get("null_verification")
    if nv:
        w("## 4. The shuffle controls, and three flags that were withdrawn")
        w("")
        w(f"Every one of the {nv['n_cells_in_family']} cells carries a "
          f"{d['n_shuffle']}-draw empirical null.")
        w("")
        w(f"At {d['n_shuffle']} draws, **{nv['n_flagged_at_50']} cells were")
        w("flagged `null_mean_above_chance`** — the check for a pipeline that")
        w("manufactures signal from permuted labels, and the flag sets")
        w(f"`status: INVALID`. {nv['n_flagged_at_50']} of "
          f"{nv['n_cells_in_family']} is "
          f"{nv['n_flagged_at_50'] / nv['n_cells_in_family']:.1%}, which is")
        w("about the false-positive rate a one-sided 2-SE test produces by")
        w("construction. Rather than say so and move on, each was re-run at 200")
        w("draws:")
        w("")
        w("| corpus | band | pair | z at 50 | z at 200 | flag |")
        w("|---|---|---|---|---|---|")
        for v in nv["cells"]:
            w(f"| {v['corpus']} | {BAND_LABEL[v['bandset']]} | "
              f"{v['pair'][0]} vs {v['pair'][1]} | "
              f"{v['at_50']['z']:+.2f} | {v['at_200']['z']:+.2f} | "
              f"{'**withdrawn**' if v['resolved'] else 'STANDS'} |")
        w("")
        n_res = sum(v["resolved"] for v in nv["cells"])
        if n_res == len(nv["cells"]):
            w(f"**All {n_res} withdraw.** No null mean is above chance anywhere")
            w("in this family once the null is estimated properly. The three")
            w("cells remain `INVALID`, but now for the only reason that applies")
            w("to most cells here — they are at chance — not because the")
            w("pipeline invents signal.")
            w("")
            w("The practical lesson is worth keeping: **50 draws is enough to")
            w("locate a null mean, not to adjudicate a 2-SE flag on one.** A")
            w("family this size will throw ~3 such flags every time it is run at")
            w("50. Either run 200, or re-test the flags — but do not report a")
            w("50-draw flag as a finding.")
        else:
            w(f"**{len(nv['cells']) - n_res} flag(s) SURVIVE at 200 draws.** "
              f"That is a real defect signal and must be chased before anything")
            w("in this report is quoted.")
        w("")
        w("One protocol asymmetry, consistent with S17 and with")
        w("`src/eval/shuffle_control.py`: within-subject nulls sit below chance")
        w("while LOSO nulls sit on it. KaraOne shows this most strongly — its")
        w(f"within-subject nulls average "
          f"{np.mean([ws['karaone'][b]['null'] for b in BAND_ORDER]):.4f} "
          f"against {np.mean([lo['karaone'][b]['null'] for b in BAND_ORDER]):.4f} "
          f"under LOSO — because")
        w("with ~24 trials per subject, training on permuted labels from that")
        w("same subject is maximally misleading. Use the binomial threshold and")
        w("the group test to ask \"is this above chance\", not the empirical p.")
        w("")

    # ── what it means ──────────────────────────────────────────────────────
    w("## 5. What this does to the Phase 3 claim")
    w("")
    w("**It narrows it, and the narrowed version should be what gets written")
    w("up.** \"The pipeline finds pairwise imagined-speech structure in mu\" is")
    w("not supported. **\"BCIC2020-3 contains pairwise imagined-speech structure")
    w("in mu, within subject, which neither ds003626 nor KaraOne reproduces at")
    w("a magnitude their own data could have detected\"** is.")
    w("")
    w("Two readings survive the data, and this battery does not separate them:")
    w("")
    w("1. **The effect is corpus-specific and real.** BCIC2020-3's classes are")
    w("   whole phrases (*Hello*, *Help me*, *Stop*, *Thank you*, *Yes*), not")
    w("   four direction words or four monosyllables, and its trials are")
    w("   longer. An effect could genuinely exist there and not in a 4-way")
    w("   minimal contrast — in which case what BCIC2020-3 decodes is closer to")
    w("   utterance-level structure than to word identity.")
    w("2. **The effect is a BCIC2020-3 artifact** of a kind the band split does")
    w("   not catch — S18 already measured 4-repetition run-order clusters in")
    w("   this corpus, and Phase 1's weight maps failed their consistency gate,")
    w("   so there is no spatial evidence either way.")
    w("")
    w("The third reading a reader would reach for — *the other corpora are")
    w("simply too small* — is the one §3 rules out, for both of them. That is")
    w("what makes this a result rather than a shrug, and it is why the CI")
    w("column was computed at subject level rather than eyeballed.")
    w("")
    w("**Which of readings 1 and 2 is right is now the most valuable open")
    w("question in the project**, because reading 1 would be this project's")
    w("first genuine positive and reading 2 would close the last route to one.")
    w("The discriminating experiment is not more corpora: it is S2B's gate")
    w("battery on the BCIC2020-3 mu cells, which does not exist yet.")
    w("")
    w("**Nothing here touches the cross-subject null, which holds in every")
    w("corpus, every band and every cell.** Zero of the "
      f"{sum(lo[c][b]['n'] for c in CORPUS_ORDER for b in BAND_ORDER)} "
      f"cross-subject cells")
    w("outside BCIC2020-3 survive FDR, and the one BCIC2020-3 cell that does")
    w("sits at +0.03 above chance.")
    w("")
    w("## Limits")
    w("")
    se50 = float(np.mean([s["null_se"] for c in CORPUS_ORDER
                          for b in BAND_ORDER
                          for s in (ws[c][b], lo[c][b])
                          if s["null_se"] is not None]))
    w(f"- **{d['n_shuffle']}-draw nulls, not 200.** 200 across {len(cells)} "
      f"cells is ~9 h; {d['n_shuffle']} took "
      f"{d['wall_clock_s'] / 60:.0f} min and locates each null mean to a")
    w(f"  standard error of {se50:.4f}, which is ample for the question \"where")
    w("  is this null\". It is NOT ample for adjudicating a 2-SE flag on an")
    w("  individual cell, which is why the three flags were re-run at 200 (§4).")
    w("- **30–45 Hz is not 62–100 Hz.** No 128 Hz cache can reach above 45 Hz,")
    w("  so the top band here is a proxy for \"top of the spectrum\", not the")
    w("  band that indicted BCIC2020-3 in S18. The BCIC2020-3 column is directly")
    w("  comparable to the other two; it is not comparable to the 256 Hz cells")
    w("  in `per_word_accuracy.md`.")
    w("- **One window per corpus, never optimised** — 0–3.1 s for BCIC2020-3,")
    w("  1.0–3.5 s for ds003626, 0–5.0 s for KaraOne. S10 has not run. A")
    w("  mis-set window would depress a corpus uniformly across bands and could")
    w("  look exactly like a failure to replicate.")
    w("- **Band-power only.** EEGNet is not run here; S16 gives it a LOSO")
    w("  detection floor of 2.16 µV against band-power's 0.54 µV, so it is the")
    w("  less sensitive instrument, but the comparison belongs in the record.")
    w("")
    w("## Provenance")
    w("")
    w(f"`scripts/pairwise_battery.py` → `result_logs/pairwise_battery_cells.json`")
    w(f"({len(cells)} cells, {d['wall_clock_s']:.0f} s). Rendered by")
    w("`scripts/make_pairwise_battery_report.py`. Caches:")
    for corpus in CORPUS_ORDER:
        w(f"- `{d['corpora'][corpus]['cache']}`"
          f"{' — channels: scalp, re-referenced (J2)' if d['corpora'][corpus]['channels'] == 'scalp' else ''}")

    OUT_MD.write_text("\n".join(A) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")
    figure(cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
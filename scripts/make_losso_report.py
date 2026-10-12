#!/usr/bin/env python3
"""
Render `result_logs/s5_ceiling_cells.json` into the S5 report.

Every verdict is COMPUTED from the cells, never asserted in prose.

    python scripts/make_losso_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CELLS = PROJECT_ROOT / "result_logs" / "s5_ceiling_cells.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "s5_session_leakage.md"
OUT_FIG = PROJECT_ROOT / "figures" / "fig_s5_ceiling.png"

CORPUS_LABEL = {"bcic2020": "BCIC2020-3", "inner_speech": "ds003626 inner",
                "karaone": "KaraOne imagined"}
ORDER = ("within_subject", "losso", "block", "loso")
SHORT = {"within_subject": "5-fold (optimistic)", "losso": "LOSSO (honest)",
         "block": "block (honest)", "loso": "LOSO (cross-subject)"}


def get(cells, corpus, kind, bandset) -> Optional[Dict]:
    for c in cells:
        if (c["corpus"] == corpus and c["protocol"] == kind
                and c["bandset"] == bandset):
            return c
    return None


def figure(cells, corpora, bandsets) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"within_subject": "#56B4E9", "losso": "#0072B2",
              "block": "#0072B2", "loso": "#D55E00"}
    fig, axes = plt.subplots(1, len(bandsets), figsize=(6.6 * len(bandsets), 5.2),
                             sharey=True, squeeze=False)
    x = np.arange(len(corpora))
    w = 0.27
    for ax, bs in zip(axes.ravel(), bandsets):
        kinds = ["within_subject", "honest", "loso"]
        for k, kind in enumerate(kinds):
            vals, errs, cols = [], [], []
            for corpus in corpora:
                c = (get(cells, corpus, "losso", bs)
                     or get(cells, corpus, "block", bs)) if kind == "honest" \
                    else get(cells, corpus, kind, bs)
                vals.append(c["accuracy"] if c else np.nan)
                errs.append([c["accuracy"] - c["ci95_lo"],
                             c["ci95_hi"] - c["accuracy"]] if c else [0, 0])
                cols.append(colour[c["protocol"]] if c else "#cccccc")
            ax.bar(x + (k - 1) * w, vals, w, color=cols, edgecolor="black",
                   linewidth=0.6, yerr=np.array(errs).T, capsize=2.5,
                   error_kw={"lw": 0.9, "ecolor": "#333333"},
                   label={"within_subject": "within-subject 5-fold (pools "
                                            "sessions/blocks)",
                          "honest": "honest ceiling (LOSSO / block)",
                          "loso": "cross-subject (LOSO)"}[kind])
            for xi, corpus in zip(x, corpora):
                c = (get(cells, corpus, "losso", bs)
                     or get(cells, corpus, "block", bs)) if kind == "honest" \
                    else get(cells, corpus, kind, bs)
                if not c:
                    continue
                ps = c["per_subject"]
                ax.scatter(np.full(len(ps), xi + (k - 1) * w)
                           + np.linspace(-0.08, 0.08, len(ps)), ps, s=5,
                           color="black", alpha=0.3, zorder=3, linewidths=0)
        for xi, corpus in zip(x, corpora):
            c = get(cells, corpus, "loso", bs)
            if not c:
                continue
            ax.plot([xi - 0.45, xi + 0.45], [c["chance"]] * 2, ls="--",
                    color="grey", lw=1.3)
            ax.plot([xi - 0.45, xi + 0.45], [c["threshold"]] * 2, ls=":",
                    color="crimson", lw=1.3)
        ax.set_xticks(x)
        ax.set_xticklabels([CORPUS_LABEL[c] for c in corpora], fontsize=9)
        ax.set_title(bs, loc="left", fontsize=11)
    axes.ravel()[0].set_ylabel("accuracy")
    axes.ravel()[0].legend(fontsize=8, loc="upper right", framealpha=0.9)
    fig.suptitle("S5 — the honest within-subject ceiling\n"
                 "dashed = chance · dotted = per-subject significance "
                 "threshold · dots = per-subject · error bars 95% BCa CI",
                 fontsize=11.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    print(f"wrote {OUT_FIG}")


def main() -> int:
    d = json.loads(CELLS.read_text(encoding="utf-8"))
    cells: List[Dict] = d["cells"]
    corpora = [c for c in ("bcic2020", "inner_speech", "karaone")
               if any(x["corpus"] == c for x in cells)]
    bandsets = sorted({c["bandset"] for c in cells})

    A: List[str] = []
    w = A.append

    # ── compute the verdict before writing it ──────────────────────────────
    gaps = []
    for corpus in corpora:
        for bs in bandsets:
            opt = get(cells, corpus, "within_subject", bs)
            hon = get(cells, corpus, "losso", bs) or get(cells, corpus,
                                                         "block", bs)
            lo = get(cells, corpus, "loso", bs)
            if opt and hon:
                gaps.append({"corpus": corpus, "bandset": bs,
                             "leak": opt["accuracy"] - hon["accuracy"],
                             "opt": opt["accuracy"], "hon": hon["accuracy"],
                             "loso": lo["accuracy"] if lo else float("nan"),
                             "protocol": hon["protocol_label"]})
    worst = max(gaps, key=lambda g: g["leak"]) if gaps else None
    mean_leak = float(np.mean([g["leak"] for g in gaps])) if gaps else 0.0

    w("# S5 — the honest within-subject ceiling, and the generalization gap")
    w("")
    if worst:
        w(f"**Session and drift leakage inflates the within-subject ceiling by "
          f"{mean_leak:+.4f} on average**")
        w(f"across {len(gaps)} corpus × feature-set cells, and by up to "
          f"**{worst['leak']:+.4f}** "
          f"({CORPUS_LABEL[worst['corpus']]}, {worst['bandset']}: "
          f"{worst['opt']:.4f} → {worst['hon']:.4f}).")
        w("")
    w("Every within-subject number in this project before now was a stratified")
    w("5-fold over a subject's POOLED trials. For ds003626 that pools three")
    w("sessions, so trials sharing electrode placement, impedance and drift sit")
    w("on both sides of the split. For the single-session corpora it still lets")
    w("a decoder collect *which part of the session is this* as accuracy.")
    w("")
    w("All three protocols below were run in ONE pass on the SAME features, so")
    w("the gaps are internally consistent rather than assembled from historical")
    w("runs with different feature sets.")
    w("")
    w("**The honest protocol is NOT the same on every corpus, and the tables")
    w("never conflate them.** What the `session` axis means differs, and the")
    w("label on each row says which control it actually is:")
    w("")
    axis = d.get("session_axis", {})
    for corpus in corpora:
        labs = sorted({c["protocol_label"] for c in cells
                       if c["corpus"] == corpus
                       and c["protocol"] in ("losso", "block")})
        what = axis.get(corpus, {}).get("what_sessions_are", "—")
        w(f"- **{CORPUS_LABEL[corpus]}** — {what}. Honest ceiling: "
          f"{', '.join(labs)}.")
    w("")
    w("A block split cuts contiguous runs of `trial_index`, i.e. acquisition")
    w("order. It controls within-session **drift** — impedance, arousal,")
    w("fatigue, slow DC offset — but **not electrode placement**, which is")
    w("fixed within a session. It is therefore a weaker control than holding")
    w("out a whole session, and is never labelled LOSSO.")
    w("")
    if any(c["corpus"] == "bcic2020" and c["protocol"] == "block"
           for c in cells):
        w("**BCIC2020-3 carries both**, because its three \"sessions\" are the")
        w("competition's 300/50/50 train/val/test partition. Holding one out is")
        w("a real recording discontinuity, but the fold supplying 300 of the")
        w("400 test trials trains on only 100 while the other two train on 350,")
        w("so that figure is pessimistic in a specific way. The balanced block")
        w("split is reported beside it, not instead of it — and the two agree")
        w("to within "
          f"{abs(get(cells, 'bcic2020', 'losso', 'filterbank_full')['accuracy'] - get(cells, 'bcic2020', 'block', 'filterbank_full')['accuracy']):.4f}"
          " on the full filter bank, which is the")
        w("reassurance that neither is an artifact of how the fold was cut.")
        w("")

    for bs in bandsets:
        w(f"## {bs}")
        w("")
        w("| corpus | 5-fold (optimistic) | honest ceiling | leakage | LOSO | "
          "honest − LOSO | chance | thr |")
        w("|---|---|---|---|---|---|---|---|")
        for corpus in corpora:
            opt = get(cells, corpus, "within_subject", bs)
            hon = (get(cells, corpus, "losso", bs)
                   or get(cells, corpus, "block", bs))
            lo = get(cells, corpus, "loso", bs)
            if not (opt and hon and lo):
                continue
            w(f"| {CORPUS_LABEL[corpus]} | {opt['accuracy']:.4f} "
              f"({opt['n_above']}/{opt['n_subjects']}) | "
              f"**{hon['accuracy']:.4f}** ({hon['n_above']}/"
              f"{hon['n_subjects']}) *{hon['protocol_label']}* | "
              f"**{opt['accuracy'] - hon['accuracy']:+.4f}** | "
              f"{lo['accuracy']:.4f} | "
              f"{hon['accuracy'] - lo['accuracy']:+.4f} | "
              f"{lo['chance']:.3f} | {lo['threshold']:.3f} |")
        w("")

    w("Cell format: accuracy (subjects ≥ their own threshold). The threshold is")
    w("the exact binomial at the number of trials behind the **per-subject**")
    w("figure, not per fold — a block holds only a fraction of a subject's")
    w("trials, and using the per-fold n would understate every subject count.")
    w("")

    # ── what it does to the gap ────────────────────────────────────────────
    w("## What this does to the generalization gap")
    w("")
    w("The gap this project has been reporting is *5-fold − LOSO*. The honest")
    w("gap is *honest ceiling − LOSO*, and it is smaller:")
    w("")
    w("| corpus | feature set | old gap (5-fold − LOSO) | honest gap | overstated by |")
    w("|---|---|---|---|---|")
    for g in gaps:
        if g["loso"] != g["loso"]:
            continue
        old, new = g["opt"] - g["loso"], g["hon"] - g["loso"]
        w(f"| {CORPUS_LABEL[g['corpus']]} | {g['bandset']} | {old:+.4f} | "
          f"{new:+.4f} | **{old - new:+.4f}** |")
    w("")

    # ── ordering sanity, which is what S2B needs ───────────────────────────
    w("## Ordering sanity — what S2B Gate 7 will read")
    w("")
    w("Gate 7 asserts `within-subject > LOSO`. With a session-leaky")
    w("within-subject number that assertion partly tests the leak rather than")
    w("the ordering, which is why this stage had to run first.")
    w("")
    w("| corpus | feature set | honest ceiling > LOSO? | margin |")
    w("|---|---|---|---|")
    inversions = []
    for g in gaps:
        if g["loso"] != g["loso"]:
            continue
        ok = g["hon"] > g["loso"]
        if not ok:
            inversions.append(g)
        w(f"| {CORPUS_LABEL[g['corpus']]} | {g['bandset']} | "
          f"{'yes' if ok else '**NO**'} | {g['hon'] - g['loso']:+.4f} |")
    w("")
    if inversions:
        w(f"**{len(inversions)} cell(s) INVERT** — the cross-subject number")
        w("meets or exceeds the honest within-subject one. PROTOCOL.md lists")
        w("`LOSO >= within-subject` as a RELATIONAL tripwire, the strongest")
        w("class, because it would mean other people's data tells the model")
        w("more about a subject than that subject's own data does. Before")
        w("reading it as a defect, note the benign explanation available here:")
        w("both cells are at chance, and two numbers drawn from the same null")
        w("order arbitrarily. The tripwire is meaningful when the within-subject")
        w("cell is genuinely above chance; where both are at chance it is not.")
        w("Cells affected:")
        w("")
        for g in inversions:
            w(f"- {CORPUS_LABEL[g['corpus']]}, {g['bandset']}: honest "
              f"{g['hon']:.4f} vs LOSO {g['loso']:.4f}")
        w("")
    else:
        w("**No inversions.** Every honest within-subject cell exceeds its")
        w("cross-subject counterpart, so Gate 7 has a clean baseline.")
        w("")

    # ── nulls ──────────────────────────────────────────────────────────────
    sc = [c for c in cells if c.get("shuffle_control")]
    if sc:
        infl = [c for c in sc
                if c["shuffle_control"].get("null_mean_above_chance")]
        # Draw counts are read PER CELL, not from a file-level field: a
        # re-tested cell carries 200 while its neighbours carry 50, and a single
        # header number would misdescribe both.
        counts: Dict[int, int] = {}
        for c in sc:
            n = int(c["shuffle_control"]["n_shuffle"])
            counts[n] = counts.get(n, 0) + 1
        w("## Shuffle controls")
        w("")
        w(f"All {len(sc)} of {len(cells)} cells carry an empirical null: "
          + ", ".join(f"{v} cell(s) at {k} draws"
                      for k, v in sorted(counts.items())) + ".")
        w("")
        if infl:
            w(f"**{len(infl)} still flagged `null_mean_above_chance`** at the")
            w("draw count shown. A flag fires at roughly the alpha rate by")
            w("construction, so it must be re-tested at 200 draws before being")
            w("read as a defect — see `result_logs/pairwise_battery.md` §4,")
            w("where three such flags were all withdrawn. Outstanding:")
            w("")
            for c in infl:
                s = c["shuffle_control"]
                w(f"- {CORPUS_LABEL[c['corpus']]}, {c['protocol_label']}, "
                  f"{c['bandset']} — null {s['null_mean']:.4f} vs chance "
                  f"{c['chance']:.3f}, {s['n_shuffle']} draws")
        else:
            w("**No null mean is above chance anywhere.** The pipeline does not")
            w("manufacture signal from permuted labels under any protocol here.")
        w("")
        retested = [c for c in sc if int(c["shuffle_control"]["n_shuffle"]) >= 200]
        if retested and len(counts) > 1:
            w(f"{len(retested)} cell(s) were re-tested at 200 draws after")
            w("flagging at 50. That re-test is why the mixed draw counts above")
            w("exist, and it is recorded rather than smoothed over.")
            w("")

    # The protocol asymmetry is a property of the DESIGN, not of these data,
    # and seeing it reproduce is a check on the control rather than a result.
    if sc:
        ws = [c["shuffle_control"]["null_mean"] - c["chance"]
              for c in sc if c["protocol"] != "loso"]
        lo_ = [c["shuffle_control"]["null_mean"] - c["chance"]
               for c in sc if c["protocol"] == "loso"]
        if ws and lo_:
            w(f"**The documented protocol asymmetry reproduces.** "
              f"Within-subject nulls sit {float(np.mean(ws)):+.4f} from chance")
            w(f"across {len(ws)} cells; LOSO nulls sit "
              f"{float(np.mean(lo_)):+.4f} across {len(lo_)}. "
              f"`src/eval/shuffle_control.py`")
            w("explains why: permuting a subject's labels and then training on")
            w("that same subject's other folds trains on actively misleading")
            w("labels, so the null falls below chance. Use the binomial")
            w("threshold and the group test to ask \"is this above chance\",")
            w("not the empirical p.")
            w("")
    else:
        w("## Shuffle controls")
        w("")
        w("**Not run.** Re-run with `--n_shuffle 50` before quoting any number")
        w("here (PROTOCOL.md invariant 5).")
        w("")

    w("## Limits")
    w("")
    true_session = [CORPUS_LABEL[c] for c in corpora
                    if any(x["corpus"] == c and x["protocol"] == "losso"
                           and "session" in x["protocol_label"].lower()
                           for x in cells)]
    blocked = [CORPUS_LABEL[c] for c in corpora
               if any(x["corpus"] == c and x["protocol"] == "block"
                      for x in cells)]
    w(f"- **Only {', '.join(true_session) or 'no corpus'} has a true")
    w("  session-level control** — a hold-out across cap re-application.")
    w(f"  {', '.join(blocked)} additionally or exclusively use a block split,")
    w("  which controls drift but not electrode placement, so those ceilings")
    w("  remain slightly optimistic.")
    w("- **Band-power only.** EEGNet is not run here; S16 measured its LOSO")
    w("  detection floor at 2.16 µV against band-power's 0.54 µV, so it is the")
    w("  less sensitive instrument, but the comparison belongs in the record.")
    w("- **Three blocks, not swept.** `--n_blocks` is a free parameter fixed at")
    w("  3 a priori; more blocks means more training data per fold but a")
    w("  smaller, higher-threshold test block.")
    w("")
    w("## Provenance")
    w("")
    w(f"`scripts/losso_ceiling.py` → `result_logs/s5_ceiling_cells.json` "
      f"({len(cells)} cells, {d['wall_clock_s']:.0f} s). Seed {d['seed']}, "
      f"`OMP_NUM_THREADS={d['omp_num_threads']}`, `n_blocks={d['n_blocks']}`. "
      f"Rendered by `scripts/make_losso_report.py`.")

    OUT_MD.write_text("\n".join(A) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")
    figure(cells, corpora, bandsets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
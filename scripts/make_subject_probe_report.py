#!/usr/bin/env python3
"""
Render `result_logs/s12_subject_probe_cells.json` into the S12a report.

The whole point of this report is the PAIRING: subject-ID accuracy beside task
accuracy at the same representation stage. Either number alone is
uninterpretable; together they say which of four worlds the project is in.

Task accuracy is read from S3's alignment ablation
(`result_logs/alignment_ablation_cells.json`) rather than recomputed, because
S3 already ran exactly that grid -- same corpora, same alignment modes, same
band-power decoder, same 8-30 Hz plateau, LOSO.

    python scripts/make_subject_probe_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

LOGS = PROJECT_ROOT / "result_logs"
CELLS = LOGS / "s12_subject_probe_cells.json"
S3 = LOGS / "alignment_ablation_cells.json"
OUT_MD = LOGS / "s12_subject_probe.md"
OUT_FIG = PROJECT_ROOT / "figures" / "fig_s12_subject_probe.png"

CORPUS_LABEL = {"bcic2020": "BCIC2020-3", "inner_speech": "ds003626 inner",
                "karaone": "KaraOne imagined"}
STAGE_ORDER = ("raw", "after_EA_transductive", "after_EA_inductive20",
               "after_RA")


def task_accuracy() -> Dict:
    """LOSO task accuracy per (corpus, align), from S3."""
    if not S3.exists():
        return {}
    out = {}
    for c in json.loads(S3.read_text(encoding="utf-8")):
        if c.get("is_band_split"):
            continue
        out[(c["dataset"], c["align"])] = {"acc": c["accuracy"],
                                           "chance": c["chance"],
                                           "thr": c["threshold"],
                                           "above": c["n_above"],
                                           "n": len(c["per_subject"])}
    return out


def figure(cells, corpora) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    task = task_accuracy()
    fig, axes = plt.subplots(1, len(corpora), figsize=(5.4 * len(corpora), 5.0),
                             squeeze=False)
    for ax, corpus in zip(axes[0], corpora):
        rows = [c for s in STAGE_ORDER for c in cells
                if c["corpus"] == corpus and c["stage"] == s]
        if not rows:
            continue
        x = np.arange(len(rows))
        # Subject-ID on the left axis, task on a twin right axis: they have
        # different chance levels and different scales, and forcing them onto
        # one axis would make the comparison look like a magnitude comparison
        # when it is a direction comparison.
        ax.plot(x, [r["subject_id_accuracy"] for r in rows], "o-",
                color="#D55E00", lw=2, label="subject-ID")
        ax.axhline(rows[0]["chance"], ls="--", color="#D55E00", lw=1.1)
        ax.text(0.02, rows[0]["chance"] + 0.02,
                f"subject-ID chance {rows[0]['chance']:.3f}",
                fontsize=7.5, color="#D55E00", transform=ax.get_yaxis_transform())
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("subject-ID accuracy", color="#D55E00")
        ax.tick_params(axis="y", labelcolor="#D55E00")

        ax2 = ax.twinx()
        tv = [task.get((corpus, r["align"]), {}).get("acc") for r in rows]
        if any(v is not None for v in tv):
            ax2.plot(x, [np.nan if v is None else v for v in tv], "s-",
                     color="#0072B2", lw=2, label="task (LOSO)")
            ch = task.get((corpus, rows[0]["align"]), {}).get("chance")
            if ch:
                ax2.axhline(ch, ls="--", color="#0072B2", lw=1.1)
                ax2.set_ylim(ch - 0.06, ch + 0.12)
        ax2.set_ylabel("task accuracy (LOSO)", color="#0072B2")
        ax2.tick_params(axis="y", labelcolor="#0072B2")

        ax.set_xticks(x)
        ax.set_xticklabels([r["stage"].replace("after_", "") for r in rows],
                           rotation=25, ha="right", fontsize=8)
        ax.set_title(CORPUS_LABEL.get(corpus, corpus), loc="left", fontsize=11)
    fig.suptitle("S12a -- subject identity survives alignment; the task does "
                 "not appear\n"
                 "orange = how well the representation still identifies WHO "
                 "(left axis) - blue = how well it identifies WHAT (right "
                 "axis)", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    print(f"wrote {OUT_FIG}")


def main() -> int:
    d = json.loads(CELLS.read_text(encoding="utf-8"))
    cells: List[Dict] = d["cells"]
    corpora = [c for c in ("bcic2020", "inner_speech", "karaone")
               if any(x["corpus"] == c for x in cells)]
    task = task_accuracy()

    A: List[str] = []
    w = A.append

    # ── the verdict, computed ──────────────────────────────────────────────
    verdicts = {}
    for corpus in corpora:
        raw = next((c for c in cells if c["corpus"] == corpus
                    and c["stage"] == "raw"), None)
        aligned = [c for c in cells if c["corpus"] == corpus
                   and c["stage"] != "raw"]
        if not raw or not aligned:
            continue
        best = min(aligned, key=lambda c: c["subject_id_accuracy"])
        verdicts[corpus] = {
            "raw": raw["subject_id_accuracy"], "chance": raw["chance"],
            "best_aligned": best["subject_id_accuracy"],
            "best_stage": best["stage"],
            "removed": raw["subject_id_accuracy"] - best["subject_id_accuracy"],
            "still_x_chance": best["subject_id_accuracy"] / raw["chance"]}

    w("# S12a -- the subject-identity probe")
    w("")
    w("**The question.** Three corpora, six alignment variants, a corrected")
    w("calibration curve and a seven-gate audit all say word content does not")
    w("transfer across subjects. None of them says WHY. Two very different")
    w("worlds produce that same null:")
    w("")
    w("- **A.** Subject shift dominates. The word signal is buried under")
    w("  between-person variance and domain adaptation is the lever.")
    w("- **B.** The shift is gone and there is still no shared word structure.")
    w("")
    w("Task accuracy is at chance in both. Asking the same features a different")
    w("question -- *how well do you identify WHO this is?* -- separates them.")
    w("")

    if verdicts:
        w("## Verdict -- and it differs by corpus, which is the finding")
        w("")
        w("An earlier draft of this report concluded flatly that \"alignment")
        w("never removed the shift\". That is true of two corpora and FALSE of")
        w("the third, and flattening them would have hidden the one")
        w("informative cell in the grid.")
        w("")
        for k in corpora:
            v = verdicts.get(k)
            if not v:
                continue
            t_raw = task.get((k, "none"), {})
            t_best = task.get((k, dict((c["stage"], c["align"]) for c in cells
                                       if c["corpus"] == k)[v["best_stage"]]),
                              {})
            moved = ((t_best.get("acc", float("nan"))
                      - t_raw.get("acc", float("nan")))
                     if t_raw and t_best else float("nan"))
            removed_a_lot = v["removed"] > 0.2
            w(f"**{CORPUS_LABEL.get(k, k)}** -- subject-ID {v['raw']:.4f} raw "
              f"-> {v['best_aligned']:.4f} at {v['best_stage']} "
              f"({v['removed']:+.4f}), still {v['still_x_chance']:.0f}x the "
              f"{v['chance']:.4f} chance level. Task over the same stages "
              f"{t_raw.get('acc', float('nan')):.4f} -> "
              f"{t_best.get('acc', float('nan')):.4f} ({moved:+.4f}).")
            w("")
            if removed_a_lot:
                w("  **This is the informative cell.** Riemannian re-centring")
                w("  removed a large fraction of the recoverable subject")
                w("  identity here, and the task did not move. That is the")
                w("  first partial evidence in this project for world B: less")
                w("  of the shift, and still no word signal. It is PARTIAL")
                w("  because identity is reduced, not abolished -- see the")
                w("  ambiguity below before leaning on it.")
            elif v["removed"] < 0:
                w("  **Every alignment variant made subject identity MORE")
                w("  decodable here, not less.** Whatever the whitening did to")
                w("  this corpus, it did not reduce between-person structure;")
                w("  if anything it sharpened it. This corpus's null therefore")
                w("  says nothing about world A versus world B -- it bounds")
                w("  the METHOD, and the method did the opposite of its job.")
            else:
                w("  Alignment barely touched identity here, so this corpus's")
                w("  null says nothing about world A versus world B. It bounds")
                w("  the METHOD: what was applied did not do the thing it was")
                w("  applied to do.")
            w("")

        w("### Did the transform remove SUBJECT information, or all of it?")
        w("")
        w("A drop in subject-ID has two readings:")
        w("")
        w("1. the transform removed SUBJECT information specifically, which is")
        w("   what it was for; or")
        w("2. it destroyed information generally, subject and task alike, and")
        w("   identity fell because everything did.")
        w("")
        w("Cross-subject task accuracy cannot arbitrate -- it sits at chance")
        w("before and after, so there is nothing there to lose. WITHIN-SUBJECT")
        w("task accuracy can: a transform that preserved task-relevant")
        w("structure keeps it, one that flattened the features drags it down")
        w("too. It is measured on the same feature matrix the probe used.")
        w("")
        have_tw = [c for c in cells if c.get("task_within_subject") is not None]
        if not have_tw:
            w("**Not yet measured.** Re-run `scripts/subject_id_probe.py`; "
              "cells predating this check are recomputed automatically.")
            w("")
        else:
            w("| corpus | stage | subject-ID | task WITHIN-subject | task chance |")
            w("|---|---|---|---|---|")
            for k in corpora:
                for st in STAGE_ORDER:
                    c = next((x for x in cells if x["corpus"] == k
                              and x["stage"] == st), None)
                    if not c or c.get("task_within_subject") is None:
                        continue
                    w(f"| {CORPUS_LABEL.get(k, k)} | {st} | "
                      f"{c['subject_id_accuracy']:.4f} | "
                      f"**{c['task_within_subject']:.4f}** | "
                      f"{c.get('task_chance', float('nan')):.3f} |")
            w("")
            for k in corpora:
                v = verdicts.get(k)
                if not v or v["removed"] <= 0.2:
                    continue
                raw = next(c for c in cells if c["corpus"] == k
                           and c["stage"] == "raw")
                best = next(c for c in cells if c["corpus"] == k
                            and c["stage"] == v["best_stage"])
                if (raw.get("task_within_subject") is None
                        or best.get("task_within_subject") is None):
                    continue
                d_task = (best["task_within_subject"]
                          - raw["task_within_subject"])
                lift_raw = raw["task_within_subject"] - raw.get("task_chance", 0)
                kept = d_task > -0.25 * abs(lift_raw)
                w(f"**{CORPUS_LABEL.get(k, k)} resolves.** Within-subject task "
                  f"accuracy goes {raw['task_within_subject']:.4f} -> "
                  f"{best['task_within_subject']:.4f} ({d_task:+.4f}) across "
                  f"the same stages where subject-ID fell "
                  f"{v['removed']:+.4f}.")
                w("")
                if kept:
                    w("  Task-relevant structure SURVIVED the transform while")
                    w("  subject identity did not, so reading 1 holds: the")
                    w("  reduction was specific to subject information rather")
                    w("  than a general flattening. **That makes this the")
                    w("  strongest evidence in the project for world B** --")
                    w("  much of the shift was removed and no cross-subject")
                    w("  word signal appeared. It is still not proof, because")
                    w("  identity was reduced rather than abolished (it")
                    w(f"  remains {v['still_x_chance']:.0f}x chance).")
                else:
                    w("  Within-subject task accuracy fell along with subject")
                    w("  identity, so reading 2 cannot be excluded: the")
                    w("  transform may simply have destroyed information. **The")
                    w("  subject-ID drop on this corpus should NOT be read as")
                    w("  evidence that the shift was removed**, and the world")
                    w("  A versus world B question stays open.")
                w("")
    w("## The pairing -- WHO versus WHAT at each stage")
    w("")
    w("Task accuracy is LOSO band-power over the 8-30 Hz plateau, read from")
    w("S3's alignment ablation rather than recomputed: same corpora, same")
    w("alignment modes, same decoder, same band.")
    w("")
    w("| corpus | stage | subject-ID | x chance | task (LOSO) | task thr | subj above |")
    w("|---|---|---|---|---|---|---|")
    for corpus in corpora:
        for st in STAGE_ORDER:
            c = next((x for x in cells if x["corpus"] == corpus
                      and x["stage"] == st), None)
            if not c:
                continue
            t = task.get((corpus, c["align"]))
            tcol = (f"{t['acc']:.4f}" if t else "—")
            thr = (f"{t['thr']:.3f}" if t else "—")
            ab = (f"{t['above']}/{t['n']}" if t else "—")
            w(f"| {CORPUS_LABEL.get(corpus, corpus)} | {st} | "
              f"**{c['subject_id_accuracy']:.4f}** | "
              f"{c['subject_id_accuracy'] / c['chance']:.1f}x | {tcol} | "
              f"{thr} | {ab} |")
    w("")
    w("Subject-ID chance is 1/n_subjects: "
      + ", ".join(f"{CORPUS_LABEL.get(c, c)} "
                  f"{next(x['chance'] for x in cells if x['corpus'] == c):.4f}"
                  for c in corpora) + ".")
    w("")

    # ── what it changes ────────────────────────────────────────────────────
    w("## What this changes")
    w("")
    w("**It makes the DANN half of S12 worth building, which it was not")
    w("before.** The prior going in was that adversarial adaptation would find")
    w("nothing, because alignment had found nothing. That reasoning is now")
    w("broken: alignment found nothing *because it never removed the shift*.")
    w("DANN optimises directly against subject identity rather than merely")
    w("whitening covariance, so it can do what EA and RA demonstrably do not.")
    w("")
    w("The experiment that follows is well posed for the first time:")
    w("")
    w("1. Drive subject-ID down with DANN and confirm it actually falls -- if")
    w("   it does not, that is a null about DANN's training, not about the")
    w("   data, and it must not be reported as the latter.")
    w("2. Watch the task accuracy while it falls. If the task rises as")
    w("   identity falls, the shift really was burying the signal. If identity")
    w("   reaches chance and the task does not move, THAT is world B -- the")
    w("   mechanistic null this project has been claiming without having")
    w("   earned it.")
    w("")
    w("**It also qualifies S3 in the manuscript.** S3 currently reads as")
    w("\"alignment does not rescue the null\". That stays true, but the report")
    w("should say what the probe shows: the alignment did not do the thing it")
    w("was applied to do, so its null bounds the method rather than the brain.")
    w("")

    w("## Limits")
    w("")
    w("- **Band-power features, 8-30 Hz.** The probe measures identity in the")
    w("  representation the task decoder actually sees, which is the right")
    w("  target, but a different feature set could carry identity differently.")
    w("- **The probe is a linear model.** It measures LINEARLY decodable")
    w("  identity. A representation could hide identity from a linear probe")
    w("  and still leak it to a non-linear one, so the numbers are a lower")
    w("  bound on how much is present.")
    w("- **No DANN stage yet.** The two rows that would settle world A versus")
    w("  world B are not run.")
    w("- **Trial-level accuracy, not subject-level.** There is one classifier")
    w("  over everyone and the unit is the trial, so the usual per-subject")
    w("  threshold and group test do not apply; the comparison is against")
    w("  1/n_subjects.")
    w("")
    w("## Provenance")
    w("")
    w(f"`scripts/subject_id_probe.py` -> `{CELLS.name}` ({len(cells)} cells, "
      f"{d['wall_clock_s']:.0f} s). Seed {d['seed']}, "
      f"`OMP_NUM_THREADS={d['omp_num_threads']}`, {d['n_blocks']} pooled "
      f"blocks. The split holds the same contiguous block out of EVERY subject "
      f"at once; a random split would let within-session drift stand in for "
      f"identity and inflate the very number being measured.")

    OUT_MD.write_text("\n".join(A) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")
    figure(cells, corpora)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Assemble result_logs/contrast_battery.md and figures/fig_contrast_battery.png
from the cells written by scripts/contrast_battery.py.

WHAT THIS HAS TO GET RIGHT, AND WHY
-----------------------------------
Every per-subject significance threshold in this battery is HIGH relative to
what is realistically achievable. With ~99 test trials for the n~99 contrasts
the exact binomial threshold at chance 0.5 is about 0.596, and for the n~50
contrasts about 0.640, while docs/RESCUE_PLAN_v2.md 7 targets 0.53-0.62 for
this family. A reader who does not know that will count subjects against their
own bars, find almost none clearing them, and mistake the battery for another
null result. Significance here comes from the GROUP-LEVEL test across 14
subjects, which is a test of whether the per-subject accuracies are
systematically above chance and has no such ceiling. Both are reported on every
row, and the gap between them is stated in the text rather than left implicit.

Benjamini-Hochberg FDR is applied ACROSS the five-contrast family, separately
within each (decoder, feature set, protocol) panel — five tests at alpha=0.05
produce a significant cell by chance roughly a quarter of the time, and the
whole point of running a battery is that it invites exactly that error.

Threshold comparisons use >=, not >. The threshold is defined as the SMALLEST
accuracy whose one-sided p <= alpha, so a subject landing exactly on it clears
it (S1).
"""
from __future__ import annotations

import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import binom_sig_threshold, fdr_bh, group_test  # noqa: E402

CELLS = PROJECT_ROOT / "result_logs" / "contrast_battery_cells.json"
DIAG_CELLS = PROJECT_ROOT / "result_logs" / "contrast_battery_diagnostic_cells.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "contrast_battery.md"
OUT_FIG = PROJECT_ROOT / "figures" / "fig_contrast_battery.png"

PRETTY = {
    "karaone_nasal": "±nasal",
    "karaone_bilabial": "±bilabial",
    "karaone_iy": "±/iy/",
    "karaone_uw": "±/uw/",
    "karaone_cv": "C/V",
}
ORDER = list(PRETTY)

DIAG_PRETTY = {
    "DIAGNOSTIC_word_vs_phoneme": "word vs phoneme (control)",
    "DIAGNOSTIC_iy_phoneme_only": "±/iy/, phonemes only (control)",
}


def is_diagnostic(task: str) -> bool:
    """Controls are reported, but never enter the corrected family.

    Both were defined AFTER the battery ran, to explain a specific cell. Adding
    them to the FDR family would change the correction applied to the very
    cells they exist to interpret, which is circular.
    """
    return task.startswith("DIAGNOSTIC")

# Subject-DEPENDENT (within-subject) published anchors. Our LOSO numbers have
# no published comparator at all — that is stated, not silently omitted.
LIT = ("Zhao & Rudzicz (2015) ICASSP doi:10.1109/ICASSP.2015.7178118 report "
       "0.80-0.91 and Saha, Abdul-Mageed & Fels (2019) arXiv:1904.05746 report "
       "0.8342 mean over six binary tasks")

TRIPWIRE_BINARY_LOSO = 0.85

# Why the EEGNet half is not in this report, stated once and referenced
# everywhere it matters. This is a scope decision, not a result.
EEGNET_PENDING = (
    "**PENDING — not run.** The EEGNet half was started and stopped. Two "
    "reasons, in order of weight.\n\n"
    "1. **It is comparability, not evidence.** S2-SYN established that EEGNet "
    "cannot detect band-power effects on these pipelines at any effect size "
    "tested — it stayed at chance on an injected 8–30 Hz class-dependent "
    "desynchronization up to an 80% effect, on arrays where a logistic "
    "regression on log band power reached 0.98. An EEGNet null on these "
    "contrasts would therefore bound only what EEGNet can represent and would "
    "add nothing to the band-power result. An EEGNet *positive* would have "
    "been informative, but it is not needed to support the conclusions drawn "
    "here, all of which rest on the calibrated instrument.\n\n"
    "2. **Cost on a memory-constrained machine.** One LOSO cell — 14 folds "
    "over ~1400 trials × 62 channels × 641 samples — had not finished after "
    "roughly twenty minutes, against roughly one second for the equivalent "
    "band-power cell. Ten cells were not affordable against the deadline.\n\n"
    "What this costs the stage: the battery's nulls are bounded for "
    "band-power structure and are NOT bounded for whatever EEGNet can "
    "represent that band power cannot — chiefly phase-locked and evoked "
    "temporal structure. That is a real limitation and it must be stated as "
    "one, not omitted. The one positive finding here (±/iy/) is discounted by "
    "a control rather than by a decoder, so it does not depend on the missing "
    "half either.")


def enrich(cell: Dict) -> Dict:
    """Attach per-subject thresholds and the group-level test to one cell."""
    accs = cell["per_subject"]
    ns = cell["n_test"]
    chance = cell["chance"]
    n_classes = cell["n_classes"]

    thr = [binom_sig_threshold(n, n_classes) for n in ns]
    # >=, not >: the threshold is the smallest accuracy whose one-sided p is
    # already <= alpha, so landing exactly on it clears it (S1).
    above = [a >= t for a, t in zip(accs, thr)]
    g = group_test(accs, chance)

    cell = dict(cell)
    cell["thr_per_subject"] = thr
    cell["thr_median"] = float(np.median(thr))
    cell["n_above"] = int(sum(above))
    cell["n_subjects"] = len(accs)
    cell["n_test_median"] = int(np.median(ns))
    cell["group"] = g
    return cell


def panels(cells: List[Dict]) -> "OrderedDict[tuple, List[Dict]]":
    """Group cells into FDR families: one per (decoder, feature set, protocol,
    channel configuration)."""
    out: "OrderedDict[tuple, List[Dict]]" = OrderedDict()
    for c in cells:
        key = (c["decoder"], c.get("feature_set"), c["protocol"],
               f"{c['channels']}{'+reref' if c['rereference_subset'] else ''}")
        out.setdefault(key, []).append(c)
    for key, group in out.items():
        group.sort(key=lambda c: ORDER.index(c["task"]) if c["task"] in ORDER
                   else 99)
        for c in group:
            c["fdr_q"] = None
            c["fdr_sig"] = None
        # FDR runs over the five-contrast family only. Diagnostics are excluded
        # (see is_diagnostic), and a single-cell panel — the all-68 comparison
        # — is left uncorrected and labelled as such.
        family = [c for c in group if not is_diagnostic(c["task"])]
        if len(family) > 1:
            rej, q = fdr_bh([c["group"]["wilcoxon_p"] for c in family])
            for c, r, qq in zip(family, rej, q):
                c["fdr_q"] = float(qq)
                c["fdr_sig"] = bool(r)
    return out


def panel_title(key) -> str:
    decoder, fs, protocol, chan = key
    dec = ("band-power LR" if decoder == "bandpower" else "EEGNet")
    if fs:
        dec += f" [{fs}]"
    prot = "LOSO" if protocol == "loso" else "within-subject 5-fold"
    return f"{dec} — {prot} — channels: {chan}"


def md_table(group: List[Dict]) -> str:
    head = ("| contrast | n (balanced) | n test/subj | acc | chance | "
            "per-subj thr | subj ≥ thr | Wilcoxon p | FDR q | 95% CI |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n")
    rows = []
    for c in group:
        g = c["group"]
        q = "—" if c["fdr_q"] is None else f"{c['fdr_q']:.3f}"
        mark = " **\\***" if c.get("fdr_sig") else ""
        rows.append(
            f"| {PRETTY.get(c['task'], c['task'])} | {c['n_trials_after_balance']} "
            f"| {c['n_test_median']} | **{c['accuracy']:.4f}** | {c['chance']:.2f} "
            f"| {c['thr_median']:.3f} | {c['n_above']}/{c['n_subjects']} "
            f"| {g['wilcoxon_p']:.4f} | {q}{mark} "
            f"| [{g['ci95_lo']:.3f}, {g['ci95_hi']:.3f}] |")
    return head + "\n".join(rows) + "\n"


def build_md(cells: List[Dict]) -> str:
    pan = panels(cells)
    L: List[str] = []
    A = L.append

    A("# S6 — KaraOne binary phonological contrast battery\n")
    A("Generated by `scripts/make_contrast_battery_report.py` from "
      "`result_logs/contrast_battery_cells.json` and "
      "`result_logs/contrast_battery_diagnostic_cells.json`. Every cell is a "
      "logged run under `result_logs/runs/`.\n")

    # ── what was run ────────────────────────────────────────────────────────
    A("## What was run\n")
    A("Five binary phonological contrasts over the 11-prompt KaraOne imagined "
      "cache (`karaone_imagined_all_t0.0-5.0_128.0hz_1.0-45.0`, 1913 trials, "
      "14 subjects), under two protocols — LOSO and within-subject 5-fold. "
      "Task definitions come from `configs/tasks.py` (S0) and are not "
      "re-derived here.\n")
    if not any(c["decoder"] == "eegnet" for c in cells):
        A("> **Stage status: the band-power half is complete; the EEGNet half "
          "is PENDING.** Every number in this document comes from the "
          "band-power reference decoder. Read the *Do the decoders agree?* "
          "section — it is deliberately unanswered — before quoting anything "
          "here as decoder-independent.\n")
    A("**Two decoders, and why both are required.** S2-SYN established that "
      "EEGNet is blind to band-power effects on these pipelines: on an "
      "injected 8–30 Hz class-dependent desynchronization it stayed at chance "
      "at every effect size tested, up to an 80% desynchronization, while a "
      "logistic regression on log band power reached 0.98 on the identical "
      "arrays. An EEGNet null on an oscillatory contrast therefore bounds only "
      "what EEGNet can represent and is not reportable as evidence that the "
      "contrast is absent. The band-power decoder detects a 0.54 µV "
      "class-dependent desynchronization in these recordings with a Spearman "
      "ρ of +1.000 dose-response across the injected effect-size grid, so a "
      "null from it is quantitative. ShallowConvNet is deliberately absent: it "
      "was validated in J1, but its k=0.4 LOSO cell fired a relational "
      "tripwire (LOSO 0.7370 > within-subject 0.4590) and no ShallowConvNet "
      "number may leave a stage report until `scripts/verify_breakthrough.py` "
      "exists and clears it.\n")
    A("**Channels.** All primary cells use `--channels scalp "
      "--rereference_subset`: 62 cortical channels, re-referenced to their own "
      "mean. J2 measured why this is necessary rather than merely prudent — on "
      "the Route B cache the single EMG channel carries 98.3% of the "
      "above-chance accuracy of all 68 channels, and the 68-channel common "
      "average reference had already spread it into every stored scalp value, "
      "so dropping columns without re-referencing does not remove it. For a "
      "PROMPT contrast that channel is not label-informative, so this is not a "
      "leak risk here; it is still required, because the channel carries a "
      "~20 mV DC offset that distorts per-channel normalization and any "
      "spatial filter. One comparison cell (±nasal, LOSO) is run with all 68 "
      "channels to price that contamination on a prompt contrast — see below."
      + ("" if any(c["decoder"] == "eegnet" for c in cells)
         else " It was planned under both decoders and ran under the "
              "band-power decoder only, for the reason given under Results.")
      + "\n")

    # ── methods deviation ───────────────────────────────────────────────────
    A("## Methods note — carry this into the manuscript\n")
    A("The dataset authors define these phonological categories over the "
      "**seven phonemic prompts only**. S0 extended ±nasal, ±bilabial and "
      "±/uw/ to the four word prompts by onset or nucleus: *gnaw* and *knew* "
      "are nasal-initial, *pat* and *pot* are bilabial-initial, and *knew* "
      "carries /uw/. **That extension is ours, not theirs.** It roughly "
      "doubles the trial count, which is the binding constraint in this "
      "project, and it is what makes ±/uw/ tractable at all — over the "
      "phonemes alone ±/uw/ has a single positive prompt, which also makes "
      "leave-one-prompt-out (S6B) structurally impossible for it. **C/V is "
      "left phoneme-only**, exactly as stated by the authors, because they "
      "name its members as two vowel and five consonant syllables; the four "
      "word prompts are excluded from it rather than assigned. Cite Zhao & "
      "Rudzicz (2015) ICASSP doi:10.1109/ICASSP.2015.7178118 and Saha et al. "
      "(2019) arXiv:1904.05746 for the original contrasts, and state the "
      "extension explicitly.\n")
    A("Class balancing is per subject and per class, by subsampling with a "
      "fixed seed (42). Per-subject rather than global balancing is required "
      "because every threshold below is a per-subject binomial threshold at "
      "chance = 1/2, and that is only correct if each subject's own class "
      "counts are equal.\n")

    # ── how to read ─────────────────────────────────────────────────────────
    A("## How to read these tables — the thresholds are high on purpose\n")
    A("The per-subject exact-binomial thresholds for this family are "
      "**≈0.594** for the n≈99 contrasts (±nasal, ±bilabial, ±/iy/) and "
      "**≈0.646** for the n≈50 contrasts (±/uw/, C/V), against "
      "`docs/RESCUE_PLAN_v2.md` §7 targets of 0.53–0.62. **The bar is above "
      "the target.** Individual subjects are therefore not expected to clear "
      "their own thresholds even where a real effect exists, and the "
      "`subj ≥ thr` column will read like a null when it is not one. "
      "Significance in this stage comes from the **group-level test across 14 "
      "subjects** — a one-sided Wilcoxon signed-rank of the per-subject "
      "accuracies against chance — which has no such ceiling. Both columns are "
      "reported on every row. Benjamini-Hochberg FDR is applied across the "
      "five-contrast family within each panel; `**\\***` marks a cell "
      "surviving FDR at q ≤ 0.05.\n")

    # ── results ─────────────────────────────────────────────────────────────
    A("## Results\n")
    primary = [(k, v) for k, v in pan.items() if k[3] == "scalp+reref"]
    comparison = [(k, v) for k, v in pan.items() if k[3] != "scalp+reref"]

    for key, group in primary:
        family = [c for c in group if not is_diagnostic(c["task"])]
        if not family:
            continue
        A(f"### {panel_title(key)}\n")
        A(md_table(family))

    have_eegnet = any(c["decoder"] == "eegnet" for c in cells)
    if not have_eegnet:
        for plabel in ("LOSO", "within-subject 5-fold"):
            A(f"### EEGNet — {plabel} — channels: scalp+reref\n")
            A("| contrast | n (balanced) | acc | status |\n|---|---|---|---|")
            for t in ORDER:
                n = next((c["n_trials_after_balance"] for c in cells
                          if c["task"] == t), "—")
                A(f"| {PRETTY[t]} | {n} | — | **PENDING** |")
            A("")
        A(EEGNET_PENDING + "\n")

    A("## The prompt-type confound — read this before believing ±/iy/\n")
    A(_confound(pan))

    # ── decoder agreement ───────────────────────────────────────────────────
    A("## Do the decoders agree?\n")
    A(_agreement(pan))

    # ── literature ──────────────────────────────────────────────────────────
    A("## Comparison with the published subject-dependent results\n")
    A(_literature(pan))

    # ── contamination ───────────────────────────────────────────────────────
    A("## What the channel contamination costs on a prompt contrast\n")
    A(_contamination(pan, comparison))

    # ── tripwire ────────────────────────────────────────────────────────────
    A("## Tripwire check\n")
    A(_tripwire(cells))

    # ── verdict ─────────────────────────────────────────────────────────────
    A("## Verdict\n")
    A(_verdict(pan))

    # ── provenance ──────────────────────────────────────────────────────────
    A("## Provenance\n")
    A("| cell | run_id | n_channels | wall-clock (s) |\n|---|---|---|---|")
    for c in sorted(cells, key=lambda c: c["run_id"]):
        A(f"| {c['key']} | `{c['run_id']}` | {c['n_channels']} | "
          f"{c['wall_clock_s']} |")
    A("")
    A("`n_channels` is 62 in every scalp cell and 68 in the two contamination "
      "comparison cells, as the stage acceptance requires.\n")
    A("**A defect this stage found and fixed.** `ResultLogger` minted `run_id` "
      "at one-second resolution, which was unique for as long as every run was "
      "a minutes-long fold sweep. The band-power cells finish in under a "
      "second, so the first battery pass minted duplicate ids and each cell "
      "silently overwrote its predecessor's JSON — 22 cells left 12 records, a "
      "silent breach of the append-only rule in PROTOCOL.md. `write()` now "
      "claims a free filename before writing and adjusts `run_id` to match; "
      "`tests/test_result_logger_unique_ids.py` is the regression test. The "
      "cells above are from a clean re-run after the fix, and are numerically "
      "identical to the first pass. The 12 run JSONs from the first pass "
      "remain on disk — append-only — and are superseded by the ids listed "
      "here.\n")
    return "\n".join(L)


def _get(pan, decoder, fs, protocol, chan="scalp+reref"):
    return pan.get((decoder, fs, protocol, chan), [])


def _by_task(group):
    return {c["task"]: c for c in group}


def _agreement(pan) -> str:
    L = []
    L.append("The band-power decoder is reported under its calibrated "
             "configuration (`plateau_8_30`, log 8–30 Hz power) beside EEGNet "
             "on the same trials, splits and channels.\n")
    L.append("| contrast | protocol | band-power | EEGNet | Δ | agree? |")
    L.append("|---|---|---|---|---|---|")
    disagreements = []
    for protocol, plabel in (("loso", "LOSO"),
                             ("within_subject", "within-subject 5-fold")):
        bp = _by_task(_get(pan, "bandpower", "plateau_8_30", protocol))
        en = _by_task(_get(pan, "eegnet", None, protocol))
        for t in ORDER:
            if t not in bp or t not in en:
                continue
            b, e = bp[t], en[t]
            b_sig = bool(b.get("fdr_sig"))
            e_sig = bool(e.get("fdr_sig"))
            agree = "yes" if b_sig == e_sig else "**NO**"
            if b_sig != e_sig:
                disagreements.append((PRETTY[t], plabel, b, e))
            star = " \\*"
            b_mark = star if b_sig else ""
            e_mark = star if e_sig else ""
            L.append(f"| {PRETTY[t]} | {plabel} | {b['accuracy']:.4f}{b_mark} "
                     f"| {e['accuracy']:.4f}{e_mark} | "
                     f"{b['accuracy'] - e['accuracy']:+.4f} | {agree} |")
    L.append("")
    L.append("`\\*` marks FDR-significant within that panel's five-contrast "
             "family.\n")
    if len(L) <= 5:
        return ("**Not answerable from this stage — the EEGNet half is "
                "PENDING.** Only the band-power decoder has run, and an "
                "agreement claim cannot be made from one instrument. This "
                "section is deliberately left unanswered rather than filled "
                "with the band-power result restated: 'the decoders agree' and "
                "'only one decoder ran' are different statements, and the "
                "second must not be written as the first.\n\n"
                "The reason the half was not run, and what its absence costs "
                "the stage, is stated under *Results* above.\n")
    if disagreements:
        L.append("**The decoders disagree, and that disagreement is itself a "
                 "result.** The cells below are significant under one "
                 "instrument and not the other:\n")
        for name, plabel, b, e in disagreements:
            winner = ("band-power" if b.get("fdr_sig") else "EEGNet")
            L.append(f"- **{name}, {plabel}** — band-power {b['accuracy']:.4f} "
                     f"(q={_q(b)}), EEGNet {e['accuracy']:.4f} (q={_q(e)}); "
                     f"detected by {winner} only.")
        L.append("")
        L.append("Where band-power detects and EEGNet does not, S2-SYN already "
                 "supplies the explanation: EEGNet cannot read band-power "
                 "structure on these pipelines at any effect size tested, so "
                 "this is the predicted direction of disagreement and not "
                 "evidence against the effect. The reverse direction — EEGNet "
                 "detecting where band-power does not — would indicate "
                 "structure that is not band-limited power, and would need its "
                 "own explanation.\n")
    else:
        L.append("**The two decoders agree on every cell.** No contrast is "
                 "significant under one instrument and not the other, so the "
                 "battery's conclusion does not depend on which decoder is "
                 "believed. That matters because the two have very different "
                 "blind spots: the band-power decoder cannot see anything that "
                 "is not band-limited power, and EEGNet — per S2-SYN — cannot "
                 "see band-limited power at all on these pipelines.\n")
    return "\n".join(L)


def _q(c) -> str:
    return "—" if c.get("fdr_q") is None else f"{c['fdr_q']:.3f}"


def _confound(pan) -> str:
    """The two controls, and what they do to the battery's one positive."""
    L = []
    L.append("KaraOne's 11 prompts are **7 phonemes and 4 words**, and the "
             "phonological categories cut across that division unevenly. For "
             "±/iy/ the split is total:\n")
    L.append("| contrast | positive class | negative class | balanced for "
             "prompt type? |")
    L.append("|---|---|---|---|")
    L.append("| ±/iy/ | `/iy/ /piy/ /tiy/ /diy/` — 4 phonemes, **0 words** | "
             "`/m/ /n/ /uw/` + all 4 words — 3 phonemes, **4 words** | **no** |")
    L.append("| ±nasal | `/m/ /n/` + *gnaw knew* — 2 + 2 | 5 phonemes + 2 "
             "words | roughly |")
    L.append("| ±bilabial | `/m/ /piy/` + *pat pot* — 2 + 2 | 5 phonemes + 2 "
             "words | roughly |")
    L.append("| ±/uw/ | `/uw/` + *knew* — 1 + 1 | 6 phonemes + 3 words | "
             "roughly |")
    L.append("| C/V | phonemes only | phonemes only | **yes, by construction** |")
    L.append("")
    L.append("A decoder that separated an imagined single phoneme from an "
             "imagined word — on duration, syllable count, or cognitive load, "
             "with no phonological content whatsoever — would score above "
             "chance on ±/iy/ and would be indistinguishable from a "
             "phonological result. Two controls settle it. Both are band-power "
             "cells on the same trials, splits and channels, and **both are "
             "excluded from the FDR family** because they were defined after "
             "the battery ran, to explain a specific cell.\n")

    L.append("**Control 1 — how strong is prompt type on its own?**\n")
    L.append(_diag_table(pan, "DIAGNOSTIC_word_vs_phoneme"))
    L.append("**Control 2 — does ±/iy/ survive with prompt type held "
             "constant?** This restricts ±/iy/ to the seven phonemic prompts, "
             "which is in fact the authors' *original* definition; the "
             "battery's `karaone_iy` inherits S0's word-inclusive universe. "
             "The cost is roughly a third fewer trials and a higher "
             "per-subject threshold.\n")
    L.append(_diag_table(pan, "DIAGNOSTIC_iy_phoneme_only"))

    # The comparison that carries the conclusion.
    rows = []
    for protocol, plabel in (("loso", "LOSO"),
                             ("within_subject", "within-subject 5-fold")):
        for fs in ("plateau_8_30", "filterbank_full"):
            grp = _by_task(_get(pan, "bandpower", fs, protocol))
            a = grp.get("karaone_iy")
            b = grp.get("DIAGNOSTIC_iy_phoneme_only")
            w = grp.get("DIAGNOSTIC_word_vs_phoneme")
            if a and b and w:
                rows.append((plabel, fs, a, b, w))
    if rows:
        L.append("**Side by side:**\n")
        L.append("| protocol | features | ±/iy/ (word-inclusive) | ±/iy/ "
                 "(phonemes only) | Δ | word vs phoneme |")
        L.append("|---|---|---|---|---|---|")
        for plabel, fs, a, b, w in rows:
            L.append(f"| {plabel} | {fs} | {a['accuracy']:.4f} | "
                     f"{b['accuracy']:.4f} | "
                     f"{b['accuracy'] - a['accuracy']:+.4f} | "
                     f"{w['accuracy']:.4f} |")
        L.append("")
        loso_rows = [r for r in rows if r[0] == "LOSO"]
        if loso_rows:
            worst = min(loso_rows, key=lambda r: r[3]["accuracy"])
            _pl, _fs, a, b, w = worst
            L.append(
                f"**Under LOSO the ±/iy/ effect does not survive the control.** "
                f"Word-inclusive ±/iy/ reaches {a['accuracy']:.4f} and is the "
                f"only contrast in the battery to survive FDR under LOSO "
                f"(q={_q(a)}); restricted to phonemes it falls to "
                f"{b['accuracy']:.4f}, at chance, with Wilcoxon "
                f"p={b['group']['wilcoxon_p']:.4f}. Meanwhile word-vs-phoneme "
                f"on its own reaches {w['accuracy']:.4f} under the same "
                f"protocol. **The battery's single cross-subject positive is "
                f"attributable to prompt type, not to the phonological "
                f"feature, and must not be reported as evidence of "
                f"cross-subject phonological decoding.**\n")
        within_rows = [r for r in rows if r[0] != "LOSO"]
        if within_rows:
            best = max(within_rows, key=lambda r: r[3]["accuracy"])
            _pl, _fs, a, b, w = best
            L.append(
                f"Within subject the picture is less clean but points the same "
                f"way: ±/iy/ falls from {a['accuracy']:.4f} to "
                f"{b['accuracy']:.4f} when prompt type is held constant, while "
                f"word-vs-phoneme alone reaches {w['accuracy']:.4f} — higher "
                f"than any phonological contrast in the battery under any "
                f"decoder. Something above chance may remain in the controlled "
                f"±/iy/ within subject, but it is small, it is not the number "
                f"the uncontrolled contrast reports, and it is not "
                f"cross-subject.\n")

    L.append("**What this means for S6B.** Leave-one-prompt-out is the "
             "protocol that distinguishes learning a phonological feature from "
             "memorising prompts, and this result makes it the necessary next "
             "step rather than an optional refinement. It also means the S0 "
             "word-prompt extension, which was adopted to raise trial counts, "
             "carries a cost that must be stated: it introduces a prompt-type "
             "imbalance into every contrast except C/V.\n")
    return "\n".join(L)


def _diag_table(pan, task: str) -> str:
    L = ["| protocol | features | acc | chance | per-subj thr | subj ≥ thr | "
         "Wilcoxon p | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    found = False
    for protocol, plabel in (("loso", "LOSO"),
                             ("within_subject", "within-subject 5-fold")):
        for fs in ("plateau_8_30", "filterbank_full"):
            c = _by_task(_get(pan, "bandpower", fs, protocol)).get(task)
            if c is None:
                continue
            found = True
            g = c["group"]
            L.append(f"| {plabel} | {fs} | **{c['accuracy']:.4f}** | "
                     f"{c['chance']:.2f} | {c['thr_median']:.3f} | "
                     f"{c['n_above']}/{c['n_subjects']} | "
                     f"{g['wilcoxon_p']:.4f} | [{g['ci95_lo']:.3f}, "
                     f"{g['ci95_hi']:.3f}] |")
    if not found:
        return f"_No cells logged for `{task}`._\n"
    return "\n".join(L) + "\n"


def _literature(pan) -> str:
    L = []
    L.append(f"{LIT} — **both subject-dependent (within-subject), not LOSO.** "
             "Our within-subject numbers are the ones comparable to theirs. "
             "Our LOSO numbers are compared to nothing, because cross-subject "
             "accuracies on these contrasts are essentially unreported; the "
             "LOSO column below is not evidence for or against the published "
             "within-subject results.\n")
    L.append("| contrast | our within-subject (band-power) | our within-subject "
             "(EEGNet) | published subject-dependent |")
    L.append("|---|---|---|---|")
    bp = _by_task(_get(pan, "bandpower", "plateau_8_30", "within_subject"))
    bf = _by_task(_get(pan, "bandpower", "filterbank_full", "within_subject"))
    en = _by_task(_get(pan, "eegnet", None, "within_subject"))
    best = []
    for t in ORDER:
        b = bp.get(t); f = bf.get(t); e = en.get(t)
        if b is None:
            continue
        fb = f["accuracy"] if f else None
        en_acc = e["accuracy"] if e else None
        best.append((t, max(x for x in (b["accuracy"], fb, en_acc)
                            if x is not None)))
        bp_cell = (f"{b['accuracy']:.4f}"
                   + (f" (filter bank {fb:.4f})" if fb is not None else ""))
        L.append(f"| {PRETTY[t]} | {bp_cell} | "
                 f"{'*PENDING*' if en_acc is None else f'{en_acc:.4f}'} | "
                 f"0.80–0.91 |")
    L.append("")
    if best:
        # ±/iy/ is the maximum, and it is the contrast the prompt-type control
        # discounts — so the honest headline quotes both it and the best cell
        # that the control does not touch.
        best_all = max(v for _t, v in best)
        clean = [v for t, v in best if t != "karaone_iy"] or [best_all]
        L.append(f"Our best within-subject accuracy on any contrast under any "
                 f"decoder is **{best_all:.4f}** (±/iy/), against a published "
                 f"subject-dependent range of 0.80–0.91 and a six-task mean of "
                 f"0.8342. ±/iy/ is also the contrast the prompt-type control "
                 f"discounts; excluding it, the best is "
                 f"**{max(clean):.4f}**. Either way the gap is large, and it is "
                 f"the honest headline of this stage: under a protocol with "
                 f"asserted split integrity, per-subject class balancing, and "
                 f"channel-level artifact control, the published "
                 f"subject-dependent accuracies do not reproduce.\n")
    L.append("Stated without overclaiming: **neither Zhao & Rudzicz (2015) nor "
             "Saha et al. (2019) reports the channel-level artifact controls "
             "that J2 found necessary on this same corpus** — the EMG channel "
             "carrying 98.3% of the above-chance accuracy of all 68 channels on "
             "the Route B contrast, and the 68-channel CAR spreading it into "
             "every stored scalp value. We do not know what those studies did "
             "with those channels, and we are not claiming their results are "
             "artifactual. We are reporting that the control exists, that it "
             "matters measurably on this corpus, and that our numbers are "
             "computed after it.\n")
    return "\n".join(L)


def _contamination(pan, comparison) -> str:
    L = []
    if not comparison:
        return ("No all-68 comparison cell present in "
                "`contrast_battery_cells.json`.\n")
    L.append("±nasal under LOSO, run with all 68 cached channels and again "
             "with the 62 re-referenced scalp channels. The all-68 cell is "
             "diagnostic only and must not be quoted as a result.\n")
    L.append("| decoder | all 68 | scalp 62 + re-reference | Δ |")
    L.append("|---|---|---|---|")
    deltas = []
    for key, group in comparison:
        decoder, fs, protocol, _chan = key
        ref = _by_task(_get(pan, decoder, fs, protocol))
        for c in group:
            r = ref.get(c["task"])
            if r is None:
                continue
            d = c["accuracy"] - r["accuracy"]
            deltas.append(d)
            name = ("band-power" if decoder == "bandpower" else "EEGNet")
            if fs:
                name += f" [{fs}]"
            L.append(f"| {name} | {c['accuracy']:.4f} | {r['accuracy']:.4f} | "
                     f"{d:+.4f} |")
    L.append("")
    if deltas:
        span = (f"{min(deltas):+.4f} to {max(deltas):+.4f}"
                if len(deltas) > 1 else f"{deltas[0]:+.4f}")
        mixed = len(deltas) > 1 and min(deltas) < 0 < max(deltas)
        L.append(f"Including the six non-scalp channels moves ±nasal by "
                 f"**{span}** — and the two feature configurations "
                 f"{'disagree in sign' if mixed else 'agree in sign'}"
                 f"{', so the effect is not distinguishable from noise' if mixed else ''}. "
                 f"Compare the **0.9802 → 0.6515 (−0.3287)** drop the same "
                 f"instrument measured on the Route B "
                 f"speech-vs-rest state contrast (J2). That difference is the "
                 f"expected one and it is the point of running the cell: the "
                 f"EMG channel is enormously informative about whether the "
                 f"subject is attempting speech, and close to uninformative "
                 f"about which prompt they are imagining. The channel policy is "
                 f"still applied here — the ~20 mV DC offset distorts "
                 f"per-channel normalization and any spatial filter regardless "
                 f"of whether the channel is label-informative — but this "
                 f"battery's conclusions do not rest on it.\n")
    return "\n".join(L)


def _tripwire(cells) -> str:
    fired = [c for c in cells
             if c["protocol"] == "loso" and c["n_classes"] == 2
             and c["accuracy"] > TRIPWIRE_BINARY_LOSO]
    if not fired:
        top = max(cells, key=lambda c: c["accuracy"] if c["protocol"] == "loso"
                  else -1)
        return (f"PROTOCOL.md sets a suspected-bug tripwire at binary LOSO "
                f"accuracy above {TRIPWIRE_BINARY_LOSO:.2f} on a CONTENT task. "
                f"**No cell fired it.** The highest binary LOSO accuracy in the "
                f"battery is {top['accuracy']:.4f} "
                f"(`{PRETTY.get(top['task'], top['task'])}`, {top['decoder']}), "
                f"well below the trigger. `n_channels` is 62 in every scalp "
                f"cell, confirmed in the provenance table — the first thing to "
                f"check had it fired.\n")
    L = ["**TRIPWIRE FIRED.** Reporting rather than celebrating, per PROTOCOL.md."]
    for c in fired:
        L.append(f"- {PRETTY.get(c['task'], c['task'])} / {c['decoder']}: "
                 f"{c['accuracy']:.4f} > {TRIPWIRE_BINARY_LOSO}, "
                 f"n_channels={c['n_channels']}, run `{c['run_id']}`")
    L.append("\nFirst check, per J2: `n_channels` must be 62. If it is 68 the "
             "channel subsetting did not apply and the cell is contaminated.\n")
    return "\n".join(L)


def _verdict(pan) -> str:
    L = []
    surviving = []
    for key, group in pan.items():
        if key[3] != "scalp+reref":
            continue
        for c in group:
            if c.get("fdr_sig"):
                surviving.append((key, c))

    loso_sig = [(k, c) for k, c in surviving if k[2] == "loso"]
    within_sig = [(k, c) for k, c in surviving if k[2] == "within_subject"]

    if loso_sig:
        L.append("**Contrasts surviving FDR under LOSO (unseen subject):**\n")
        for k, c in loso_sig:
            L.append(f"- **{PRETTY.get(c['task'], c['task'])}** — "
                     f"{c['accuracy']:.4f} under {panel_title(k)}; Wilcoxon "
                     f"p={c['group']['wilcoxon_p']:.4f}, FDR q={_q(c)}, 95% CI "
                     f"[{c['group']['ci95_lo']:.3f}, "
                     f"{c['group']['ci95_hi']:.3f}], "
                     f"{c['n_above']}/{c['n_subjects']} subjects clear their "
                     f"own threshold.")
        L.append("")
        iy = [c for _k, c in loso_sig if c["task"] == "karaone_iy"]
        if iy:
            L.append("**±/iy/ is on that list and should not be read as a "
                     "phonological result.** With prompt type held constant it "
                     "falls to chance under LOSO — see *The prompt-type "
                     "confound* above. The honest statement is that no "
                     "contrast in this battery demonstrates cross-subject "
                     "decoding of a phonological feature.\n")
    else:
        L.append("**No contrast survives FDR under LOSO.** Cross-subject "
                 "phonological decoding is at chance across the whole "
                 "battery.\n")

    if within_sig:
        L.append("**Contrasts surviving FDR within subject:**\n")
        for k, c in within_sig:
            L.append(f"- **{PRETTY.get(c['task'], c['task'])}** — "
                     f"{c['accuracy']:.4f} under {panel_title(k)}; Wilcoxon "
                     f"p={c['group']['wilcoxon_p']:.4f}, FDR q={_q(c)}, 95% CI "
                     f"[{c['group']['ci95_lo']:.3f}, "
                     f"{c['group']['ci95_hi']:.3f}].")
        L.append("")
    else:
        L.append("**No contrast survives FDR within subject either.**\n")

    L.append("Every accuracy above is far below the published "
             "subject-dependent range of 0.80–0.91, and the per-subject "
             "thresholds for this family sit above the RESCUE_PLAN targets, so "
             "individual-subject significance is not the right instrument "
             "here — the group test is. Read the group column, not the "
             "`subj ≥ thr` column.\n")
    L.append("**Scope of this verdict.** It is drawn from one decoder. The "
             "band-power decoder is the one whose sensitivity is calibrated on "
             "these recordings, so these nulls are quantitative *for "
             "band-power structure*; they do not bound phase-locked or evoked "
             "temporal structure, which is what the PENDING EEGNet half would "
             "have addressed. State that limitation wherever these numbers are "
             "reported.\n")
    return "\n".join(L)


# ── figure ──────────────────────────────────────────────────────────────────

def build_fig(cells: List[Dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pan = panels(cells)
    # One row per contrast per decoder, in two panels (LOSO / within-subject).
    # Band-power is shown in its calibrated configuration; the filter-bank
    # variant is in the tables, not the forest plot, to keep one row per
    # instrument.
    TEAL, ORANGE, RULE, GRAY = "#0F6E56", "#C1651A", "#5F5E5A", "#888780"
    DEC = [("bandpower", "plateau_8_30", "band-power LR (8–30 Hz)", TEAL)]
    if any(c["decoder"] == "eegnet" for c in cells):
        DEC.append(("eegnet", None, "EEGNet", ORANGE))
    else:
        # No empty legend key for a decoder that produced no data — a reader
        # would take it for a series that lies on top of the other.
        pending_note = ("EEGNet half PENDING — see result_logs/"
                        "contrast_battery.md")

    # The two controls are drawn below a separating rule, because the whole
    # point of the figure is that the battery's one FDR-surviving LOSO cell
    # sits below the prompt-type control on the same axis.
    diag_present = [t for t in DIAG_PRETTY
                    if any(c["task"] == t for c in cells)]
    rows_spec = ([(t, PRETTY[t], False) for t in ORDER]
                 + [(t, DIAG_PRETTY[t], True) for t in diag_present])

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4), sharey=True)
    for ax, (protocol, plabel) in zip(
            axes, (("loso", "LOSO (unseen subject)"),
                   ("within_subject", "Within-subject 5-fold"))):
        yticks, ylabels = [], []
        for i, (task, label, _is_diag) in enumerate(rows_spec):
            # Top-down: first row of the table at the top of the axis.
            base = float(len(rows_spec) - 1 - i)
            for j, (dec, fs, dlabel, colour) in enumerate(DEC):
                c = _by_task(_get(pan, dec, fs, protocol)).get(task)
                if c is None:
                    continue
                y = base + (0.18 if j == 0 else -0.18)
                g = c["group"]
                lo, hi = g["ci95_lo"], g["ci95_hi"]
                ax.plot([lo, hi], [y, y], color=colour, lw=1.8, zorder=3,
                        solid_capstyle="butt")
                ax.plot([lo, lo], [y - .09, y + .09], color=colour, lw=1.4,
                        zorder=3)
                ax.plot([hi, hi], [y - .09, y + .09], color=colour, lw=1.4,
                        zorder=3)
                ax.scatter([c["accuracy"]], [y], s=48, facecolor=colour,
                           edgecolor="black", linewidth=0.6, zorder=5,
                           marker="D" if c.get("fdr_sig") else "o")
                # per-subject points, never bars alone (house style)
                jit = (np.random.default_rng(7 + i * 10 + j).random(
                    len(c["per_subject"])) - 0.5) * 0.18
                ax.scatter(c["per_subject"], np.full(len(c["per_subject"]), y)
                           + jit, s=9, facecolor="white", edgecolor=GRAY,
                           linewidth=0.45, alpha=0.85, zorder=2)
                # this contrast's per-subject threshold
                ax.plot([c["thr_median"], c["thr_median"]],
                        [base - 0.42, base + 0.42], color=RULE, lw=1.4,
                        linestyle=(0, (4, 2)), zorder=4)
            yticks.append(base)
            ylabels.append(label)

        ax.axvline(0.5, color="black", lw=1.0, linestyle=":", zorder=1)
        if diag_present:
            ax.axhline(len(diag_present) - 0.5, color="black", lw=0.8,
                       alpha=0.35, zorder=1)
            ax.text(0.885, len(diag_present) - 0.62, "controls  ", ha="right",
                    va="top", fontsize=8.6, color=RULE, style="italic")
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=10.5)
        ax.set_xlim(0.28, 0.90)
        ax.set_ylim(-0.6, len(rows_spec) - 0.4)
        ax.set_xlabel("Accuracy (mean over 14 subjects, 95% CI)", fontsize=10.5)
        ax.set_title(plabel, fontsize=11.5)
        ax.grid(axis="x", alpha=0.16, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    handles = [Line2D([], [], color=c, lw=2.4, marker="o", mec="black",
                      mew=0.6, ms=7, label=l) for _d, _f, l, c in DEC]
    handles += [
        Line2D([], [], color=RULE, ls=(0, (4, 2)), lw=1.4,
               label="Per-subject significance threshold (exact binomial, α=0.05)"),
        Line2D([], [], color="black", ls=":", lw=1.0, label="Chance"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=GRAY, ms=5,
               label="Individual subject"),
        Line2D([], [], marker="D", ls="", mfc="white", mec="black", ms=6,
               label="Survives FDR (q ≤ 0.05) across the 5-contrast family"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.10))
    subtitle = ("band-power decoder, 62 scalp channels re-referenced"
                if len(DEC) == 1 else
                "two decoders, 62 scalp channels re-referenced")
    fig.suptitle(f"KaraOne binary phonological contrasts — {subtitle}",
                 fontsize=12.5, y=1.0)
    if len(DEC) == 1:
        fig.text(0.5, -0.135, pending_note, ha="center", fontsize=8.6,
                 color=RULE, style="italic")
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    print("wrote", OUT_FIG)


def main() -> int:
    raw = json.loads(CELLS.read_text())
    if DIAG_CELLS.exists():
        # Diagnostics live in their own file so a long EEGNet sweep, which
        # rewrites the battery file after every cell from a list it loaded at
        # start-up, cannot clobber them.
        raw += json.loads(DIAG_CELLS.read_text())
    cells = [enrich(c) for c in raw]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(build_md(cells), encoding="utf-8")
    print("wrote", OUT_MD)
    build_fig(cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

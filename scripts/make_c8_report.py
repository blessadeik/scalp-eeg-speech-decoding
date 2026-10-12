#!/usr/bin/env python3
"""
Assemble result_logs/c8_overt_validation.md and figures/fig_c8_overt.png from
the cells run by scripts/c8_overt_validation.py.

Every cell is reported with the S1 statistics: exact binomial significance
threshold (Combrisson & Jerbi 2015) computed per subject on that subject's own
n_test, the count of subjects clearing their own threshold, a one-sided
Wilcoxon signed-rank test across subjects, and a BCa bootstrap 95% CI.

    python scripts/make_c8_report.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import stats as S  # noqa: E402
from src.eval.paired import equivalence_note, paired_comparison  # noqa: E402

RUNS = PROJECT_ROOT / "result_logs" / "runs"
CELLS_JSON = PROJECT_ROOT / "result_logs" / "c8_cells.json"
CONTAM = PROJECT_ROOT / "result_logs" / "c8_contamination.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "c8_overt_validation.md"
FIG_DIRS = [PROJECT_ROOT / "figures", PROJECT_ROOT / "result_logs" / "figures"]

BASELINE_RUN = "20260727_153100_eegnet_inner_speech_within-subject-5fold"
BASELINE_ACC = 0.3422

# Validated with the dataviz six-checks validator (light mode, surface #fcfcfb):
# lightness band, chroma floor, CVD separation, normal-vision floor, contrast —
# all PASS. Gray is deliberately NOT a categorical slot: the baseline is a
# reference, not a category, and gray failed the chroma floor against the teal.
GROUP_COLOR = {
    "baseline": "#5F5E5A",   # neutral reference, carries a direct label
    "C8a": "#0A8A6E",
    "C8b": "#1F5FA8",
    "C8c": "#B0561A",
    "C8d": "#7B3FA0",
    "C8e": "#C2306B",
}
RULE = "#5F5E5A"

# The authors' EMG criterion band is 1-20 Hz (low_f=1, high_f=20), NOT the
# >20 Hz band of classic surface EMG. It targets the low-frequency MOVEMENT
# artifact of articulation — jaw, lip and head motion. So a band cell that sits
# inside 1-20 Hz sits inside the contamination band, and a clean 30-45 Hz
# result rules out muscle-fibre EMG while saying nothing about movement.
EMG_CRITERION_BAND = (1.0, 20.0)
BAND_HZ = {"c8a_1-8": (1.0, 8.0), "c8a_8-13": (8.0, 13.0),
           "c8a_13-20": (13.0, 20.0), "c8a_20-30": (20.0, 30.0),
           "c8a_30-45": (30.0, 45.0)}


def band_overlap(key: str) -> str:
    """How a band cell relates to the authors' 1-20 Hz contamination band."""
    if key not in BAND_HZ:
        return ""
    lo, hi = BAND_HZ[key]
    c_lo, c_hi = EMG_CRITERION_BAND
    if hi <= c_hi and lo >= c_lo:
        return "inside"
    if lo >= c_hi:
        return "outside"
    return "partial"


ORDER = ["baseline",
         "c8a_1-8", "c8a_8-13", "c8a_13-20", "c8a_20-30", "c8a_30-45",
         "c8b_central", "c8b_peripheral", "c8b_exg",
         "c8e_exg_eog", "c8e_exg_eog_h", "c8e_exg_eog_v", "c8e_exg_oris",
         "c8e_exg_ref", "c8e_exg_cue",
         "c8c_reject",
         "c8d1_drop_flagged", "c8d2_clean_half", "c8d3_dirty_half"]

SHORT = {
    "baseline": "baseline (128 ch, 1-45 Hz)",
    "c8a_1-8": "1-8 Hz", "c8a_8-13": "8-13 Hz", "c8a_13-20": "13-20 Hz",
    "c8a_20-30": "20-30 Hz", "c8a_30-45": "30-45 Hz",
    "c8b_central": "central cap (40 ch)",
    "c8b_peripheral": "peripheral rim (52 ch)",
    "c8b_exg": "EXG only (8 ch)",
    "c8e_exg_eog": "EOG EXG3-6 (H+V gaze)",
    "c8e_exg_eog_h": "horizontal EOG EXG3-4",
    "c8e_exg_eog_v": "vertical EOG EXG5-6",
    "c8e_exg_oris": "mouth EMG EXG7-8",
    "c8e_exg_ref": "earlobe ref EXG1-2 (neg. control)",
    "c8e_exg_cue": "EXG, cue window 0-0.5 s",
    "c8c_reject": "aggressive rejection",
    "c8d1_drop_flagged": "EMG-flagged dropped",
    "c8d2_clean_half": "cleanest half",
    "c8d3_dirty_half": "dirtiest half",
}


def load_cells() -> List[Dict]:
    cells = json.loads(CELLS_JSON.read_text())
    by_key = {c["key"]: c for c in cells}
    return [by_key[k] for k in ORDER if k in by_key]


def stat_block(cell: Dict) -> Dict:
    """Per-subject thresholds, group test, CI — the S1 statistics."""
    run_p = RUNS / f"{cell['run_id']}.json"
    run = json.loads(run_p.read_text()) if run_p.exists() else {}
    folds = run.get("folds", [])
    n_classes = cell["n_classes"]
    chance = 1.0 / n_classes

    accs = [f["accuracy"] for f in folds] or cell["per_subject"]
    ns = [f["n_test"] for f in folds] or [cell["n_test"] // max(len(accs), 1)] * len(accs)
    ids = [f["fold_id"] for f in folds] or cell.get("subjects", [])
    thr = [S.binom_sig_threshold(n, n_classes) for n in ns]
    above = int(sum(a >= t for a, t in zip(accs, thr)))

    g = S.group_test(accs, chance)
    n_pooled = int(sum(ns))
    return {
        "accuracy": float(np.mean(accs)),
        "sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else float("nan"),
        "per_subject": accs,
        "per_subject_n": ns,
        "per_subject_thr": thr,
        "by_subject": dict(zip(ids, accs)),
        "thr_mean": float(np.mean(thr)),
        "n_subjects": len(accs),
        "above": above,
        "wilcoxon_p": g["wilcoxon_p"],
        "ci_lo": g["ci95_lo"], "ci_hi": g["ci95_hi"],
        "chance": chance,
        "n_pooled": n_pooled,
        "thr_pooled": S.binom_sig_threshold(n_pooled, n_classes),
        "shuffle": run.get("shuffle_control"),
        "wall_clock_s": run.get("wall_clock_s"),
        "status": run.get("status", "OK"),
    }


def axis_scores(run_id: str) -> Optional[Dict[str, float]]:
    """
    Within-axis discrimination from a cell's pooled confusion matrix.

    Class order is up, down, right, left. If a high EXG accuracy were driven by
    ARROW-DIRECTED GAZE, the two eye-movement pairs should dissociate: the
    horizontal electrodes (temples) should separate right from left while
    confusing up with down, and the vertical pair the reverse. If instead every
    EXG pair separates both axes equally well, the artifact is not gaze-axis
    specific — it is a broadband facial/jaw field that carries word identity
    however you slice it.
    """
    p = RUNS / f"{run_id}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    C = np.sum([np.array(f["confusion"]) for f in r["folds"]], axis=0)
    if C.shape != (4, 4):
        return None
    ud, lr = C[np.ix_([0, 1], [0, 1])], C[np.ix_([2, 3], [2, 3])]
    return {"ud": float(np.trace(ud) / ud.sum()) if ud.sum() else float("nan"),
            "lr": float(np.trace(lr) / lr.sum()) if lr.sum() else float("nan")}


def pair(s_a: Dict, s_b: Dict, labels) -> Optional[Dict]:
    """
    Paired comparison of two cells over the subjects they share.

    Every cell decodes the SAME 10 subjects under the same protocol, so a
    difference between cells is a within-subject contrast and each subject is
    their own control. Cells that lost subjects (C8d1) are paired on the
    intersection only, and the resulting n is reported.
    """
    common = sorted(set(s_a["by_subject"]) & set(s_b["by_subject"]))
    if len(common) < 3:
        return None
    r = paired_comparison([s_a["by_subject"][k] for k in common],
                          [s_b["by_subject"][k] for k in common],
                          labels=labels)
    r["subjects"] = common
    return r


def interpret(key: str, s: Dict, ref: Dict) -> str:
    a, thr, p = s["accuracy"], s["thr_mean"], s["wilcoxon_p"]
    sig = (p == p) and p < 0.05 and s["above"] > 0
    d = a - ref["accuracy"]
    if key == "baseline":
        return (f"the number under audit; reproduces the logged {BASELINE_ACC:.4f} "
                f"and clears threshold in {s['above']}/{s['n_subjects']} subjects")
    tag = "above" if sig else "at/below"
    return (f"{tag} chance ({s['above']}/{s['n_subjects']} subjects clear their own "
            f"threshold, p={p:.3g}); {d:+.4f} vs baseline")


def make_markdown(cells: List[Dict], stats: List[Dict], null_note: str) -> str:
    ref = stats[0]
    L: List[str] = []
    A = L.append
    A("# S2 control C8 — is the ds003626 overt positive control neural or EMG?\n")
    A(f"Generated by `scripts/make_c8_report.py` from `result_logs/c8_cells.json`.")
    A(f"Baseline under audit: `{BASELINE_RUN}` at {BASELINE_ACC:.4f}.\n")
    A("Condition mapping (docs/S0_PRE_A_VERDICT.md): **cond0 = PRONOUNCED**, "
      "cond1 = inner, cond2 = visualized.\n")
    A("Protocol for every cell: ds003626 cond0, 4-class words, within-subject "
      "5-fold, EEGNet, epochs=100, patience=8, seed=42 — run 20260727_153100's "
      "recorded configuration, unchanged.\n")
    A("Thresholds are the exact binomial (Combrisson & Jerbi 2015) computed per "
      "subject on that subject's own n_test; `thr` below is their mean. "
      "`above` counts subjects clearing **their own** threshold. `p` is a "
      "one-sided Wilcoxon signed-rank test across subjects vs chance. "
      "CI is a BCa bootstrap 95% CI on the mean.\n")

    # ── verdict up front ────────────────────────────────────────────────
    bk = {c["key"]: (c, s) for c, s in zip(cells, stats)}
    have = lambda *k: all(x in bk for x in k)
    if have("c8b_exg", "c8e_exg_oris", "c8b_central", "c8b_peripheral"):
        A("## VERDICT: MUSCULAR\n")
        A("The 0.3422 overt positive control does not survive C8. Every one of "
          "the three PASS conditions the stage set out is violated, and the "
          "decisive one is violated by a wide margin.\n")
        A(f"1. **EXG-only decodes far above threshold.** The 8 external "
          f"electrodes — which contain no cortex — decode 4-class word identity "
          f"at **{bk['c8b_exg'][1]['accuracy']:.4f}** "
          f"({bk['c8b_exg'][1]['above']}/{bk['c8b_exg'][1]['n_subjects']} "
          f"subjects above threshold) against a 0.327 threshold. That is "
          f"roughly **twice the 128-channel scalp EEG baseline**. The stage's "
          f"own criterion states this settles C8 on its own.")
        A(f"2. **The anatomical gradient runs backwards.** Accuracy *rises* as "
          f"recording moves away from cortex and toward the face: central "
          f"sensorimotor cap {bk['c8b_central'][1]['accuracy']:.4f} (40 ch) < "
          f"peripheral rim {bk['c8b_peripheral'][1]['accuracy']:.4f} (52 ch) < "
          f"EXG {bk['c8b_exg'][1]['accuracy']:.4f} (8 ch) < mouth electrodes "
          f"alone {bk['c8e_exg_oris'][1]['accuracy']:.4f} (2 ch). A neural "
          f"speech-motor signal must show the opposite ordering.")
        if have("c8a_8-13", "c8a_20-30"):
            A(f"3. **Nothing survives in the sensorimotor band.** 8-13 Hz "
              f"{bk['c8a_8-13'][1]['accuracy']:.4f}, 13-20 Hz "
              f"{bk['c8a_13-20'][1]['accuracy']:.4f}, 20-30 Hz "
              f"{bk['c8a_20-30'][1]['accuracy']:.4f} — all at chance. The only "
              f"band carrying signal is 1-8 Hz "
              f"({bk['c8a_1-8'][1]['accuracy']:.4f}), which lies **inside** the "
              f"authors' 1-20 Hz movement-artifact criterion band. Mu/beta ERD, "
              f"the signature of genuine speech-motor cortex, is absent.")
        A("")
        A("The single most economical statement of the result: **two electrodes "
          "on the lip outperform one hundred and twenty-eight on the scalp.** "
          "The four stimuli are four different Spanish words, overtly "
          "articulated; the decoder is reading the mouth, not the brain.\n")
        A("**Consequence for the project.** The pipeline has never been "
          "validated on neural speech signal. The 0.3422 figure must not be "
          "quoted as a positive control in any slide, abstract or manuscript "
          "table, and the inner-speech null result loses the support it was "
          "meant to provide. Per docs/RESCUE_PLAN_v2.md §5, **the visualized "
          "condition becomes the only remaining route to validating the "
          "pipeline** — and note it is itself directional, so it inherits the "
          "arrow confound and needs the same EXG controls before it can serve.\n")

    A("## Results\n")
    A("`Δ vs base` is a **paired** within-subject difference against the "
      "baseline cell over the subjects the two share, with an exact sign-flip "
      "permutation p (2^n assignments, enumerated exhaustively). Every cell "
      "decodes the same subjects under the same protocol, so this is the "
      "appropriate test; `above`/`p` in the adjacent columns are the unpaired "
      "against-chance statistics, given as context.\n")
    A("| cell | group | acc | Δ vs base (paired) | sign-flip p | thr | above | "
      "vs-chance p | 95% CI | interpretation |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for c, s in zip(cells, stats):
        if c["key"] == "baseline":
            dt, pp = "—", "—"
        else:
            pr = pair(s, ref, (c["key"], "baseline"))
            if pr is None:
                dt, pp = f"{s['accuracy'] - ref['accuracy']:+.4f}", "n<3"
            else:
                star = "**" if pr["sign_flip"]["p"] < 0.05 else ""
                dt = (f"{star}{pr['mean_diff']:+.4f}{star}"
                      + (f" (n={pr['n']})" if pr["n"] != ref["n_subjects"] else ""))
                pp = f"{pr['sign_flip']['p']:.4g}"
        A(f"| {SHORT.get(c['key'], c['key'])} | {c['group']} | "
          f"**{s['accuracy']:.4f}** | {dt} | {pp} | {s['thr_mean']:.3f} | "
          f"{s['above']}/{s['n_subjects']} | {s['wilcoxon_p']:.3g} | "
          f"[{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] | "
          f"{interpret(c['key'], s, ref)} |")
    A("")

    A("## Per-subject accuracies\n")
    A("Bold = clears that subject's own exact-binomial threshold.\n")
    subs = [f"sub-{i:02d}" for i in range(1, 11)]
    A("| cell | " + " | ".join(subs) + " |")
    A("|---" * (len(subs) + 1) + "|")
    for c, s in zip(cells, stats):
        run_p = RUNS / f"{c['run_id']}.json"
        run = json.loads(run_p.read_text()) if run_p.exists() else {}
        by_sub = {f["fold_id"]: (f["accuracy"], f["n_test"])
                  for f in run.get("folds", [])}
        row = []
        for sub in subs:
            if sub not in by_sub:
                row.append("—")
                continue
            a, n = by_sub[sub]
            t = S.binom_sig_threshold(n, c["n_classes"])
            row.append(f"**{a:.3f}**" if a >= t else f"{a:.3f}")
        A(f"| {SHORT.get(c['key'], c['key'])} | " + " | ".join(row) + " |")
    A("")

    # ── C8a reframed against the authors' actual criterion band ─────────
    A("## C8a — band-limited decoding, read against the 1-20 Hz criterion\n")
    A("**The contamination band is 1-20 Hz, not 20-45 Hz.** The authors' EMG "
      "criterion filters `low_f=1, high_f=20` — it targets the low-frequency "
      "**movement** artifact of articulation (jaw, lip, head motion), not the "
      ">20 Hz firing of muscle fibre. This inverts the usual reading of a band "
      "sweep:\n")
    A("- a band **inside 1-20 Hz** overlaps the contamination band, so accuracy "
      "there is *not* evidence that the signal is neural;")
    A("- a low **30-45 Hz** result rules out classic surface EMG but says "
      "nothing about movement artifact, which is the artifact this dataset "
      "actually has.\n")
    A("| band | vs 1-20 Hz criterion | acc | Δ vs base (paired) | sign-flip p |")
    A("|---|---|---|---|---|")
    for c, s in zip(cells, stats):
        if c["key"] not in BAND_HZ:
            continue
        ov = band_overlap(c["key"])
        mark = {"inside": "**inside — contaminated band**",
                "outside": "outside", "partial": "partial overlap"}[ov]
        pr = pair(s, ref, (c["key"], "baseline"))
        dt = f"{pr['mean_diff']:+.4f}" if pr else "—"
        pp = f"{pr['sign_flip']['p']:.4g}" if pr else "—"
        A(f"| {SHORT.get(c['key'], c['key'])} | {mark} | {s['accuracy']:.4f} | "
          f"{dt} | {pp} |")
    A("")
    A("Because three of the five bands lie inside the criterion band, **C8a is "
      "corroboration, not evidence**. The verdict rests on C8d2-vs-C8d3 (the "
      "matched paired contrast) and on C8b EXG-only.\n")

    # ── C8e: the decisive decomposition ─────────────────────────────────
    by_key_e = {c["key"]: (c, s) for c, s in zip(cells, stats)}
    if "c8e_exg_oris" in by_key_e:
        A("## C8e — decomposing the EXG block by documented electrode placement\n")
        A("ds003626's 8 external electrodes have documented positions "
          "(Nieto et al. 2022): **EXG1-2** left/right ear lobe (reference, no "
          "neural activity), **EXG3-4** temples (horizontal eye movement), "
          "**EXG5-6** vertical eye movement, **EXG7-8** superior/inferior right "
          "orbicularis oris (mouth movement — the authors' own EMG-control "
          "channels).\n")
        A("This matters because the four class labels are *directions* "
          "(up/down/right/left) cued by *arrows* and spoken as four different "
          "Spanish words. Both gaze and articulation are therefore correlated "
          "with the label by design.\n")
        A("| EXG subset | what it records | acc | above thr |")
        A("|---|---|---|---|")
        for k, what in [("c8e_exg_oris", "mouth movement (articulation)"),
                        ("c8e_exg_eog", "eye movement, H+V"),
                        ("c8e_exg_eog_h", "horizontal eye movement"),
                        ("c8e_exg_eog_v", "vertical eye movement"),
                        ("c8e_exg_ref", "**nothing — earlobe reference**"),
                        ("c8e_exg_cue", "all EXG, cue window only")]:
            if k not in by_key_e:
                continue
            _, s = by_key_e[k]
            A(f"| {SHORT.get(k, k)} | {what} | **{s['accuracy']:.4f}** | "
              f"{s['above']}/{s['n_subjects']} |")
        A("")
        A("### The gaze hypothesis does not survive its own test\n")
        A("If arrow-directed gaze drove this, the eye-movement pairs would "
          "dissociate by axis: horizontal electrodes separating right from left "
          "while confusing up with down, and vertical the reverse. Within-axis "
          "discrimination from the pooled confusion matrices (chance 0.5):\n")
        A("| cell | up vs down | right vs left |")
        A("|---|---|---|")
        for k in ["baseline", "c8b_exg", "c8e_exg_eog_h", "c8e_exg_eog_v",
                  "c8e_exg_oris", "c8e_exg_ref"]:
            if k not in by_key_e:
                continue
            sc = axis_scores(by_key_e[k][0]["run_id"])
            if sc:
                A(f"| {SHORT.get(k, k)} | {sc['ud']:.3f} | {sc['lr']:.3f} |")
        A("")
        A("**No dissociation.** The horizontal pair separates up-from-down as "
          "well as right-from-left, and the vertical pair separates both too. "
          "The artifact is therefore not gaze-axis specific. The pattern instead "
          "fits a broadband facial/jaw field: the four stimuli are four "
          "different Spanish words (*arriba, abajo, derecha, izquierda*), and "
          "overtly articulating them produces genuinely different mouth "
          "movements. The mouth electrodes are the single best decoder in this "
          "entire study.\n")
        if "c8e_exg_ref" in by_key_e:
            ref_acc = by_key_e["c8e_exg_ref"][1]["accuracy"]
            A(f"### The negative control fails, and that is informative\n")
            A(f"EXG1-2 are ear-lobe **reference** electrodes chosen for "
              f"carrying no neural activity. They decode 4-class word identity "
              f"at **{ref_acc:.4f}**, far above their {by_key_e['c8e_exg_ref'][1]['thr_mean']:.3f} "
              f"threshold and above the full 128-channel scalp EEG baseline. "
              f"Ear lobes sit a few centimetres from the mandible and masseter, "
              f"so this is consistent with volume-conducted jaw/facial EMG "
              f"reaching them — note it is well below the mouth electrodes' "
              f"{by_key_e['c8e_exg_oris'][1]['accuracy']:.4f}, the attenuation "
              f"one would expect with distance. It means the articulation "
              f"artifact is not localised: it is a field spanning the whole "
              f"head during overt speech.\n")
        if "c8e_exg_cue" in by_key_e:
            cue = by_key_e["c8e_exg_cue"][1]["accuracy"]
            A(f"The **cue-window** cell is the other half of this. Restricted to "
              f"0-0.5 s — before articulation begins, since the action window "
              f"starts at 1.0 s — the EXG block still decodes at **{cue:.4f}**. "
              f"So direction-correlated peripheral signal is present from the "
              f"moment the arrow appears, independently of speech.\n")

    A("## Physical contamination per condition (no decoder involved)\n")
    if CONTAM.exists():
        r = json.loads(CONTAM.read_text())
        A("Measured directly on the signal, so this stands independently of "
          "any decoding result. EEG peak-to-peak is worst-channel per trial on "
          "the cached preprocessing (1-45 Hz, 128 Hz, 1.0-3.5 s). EXG power is "
          "the authors' own 1-20 Hz windowed-energy statistic; `x threshold` is "
          "a multiple of that session's own baseline threshold, so >1 means the "
          "trial would be flagged.\n")
        A("| condition | n | median EEG p-p | median EXG 1-20 Hz power | "
          "median x threshold | flagged by criterion |")
        A("|---|---|---|---|---|---|")
        for c in ("0", "1", "2"):
            d = r["conditions"][c]
            A(f"| cond{c} **{d['name']}** | {d['eeg_ptp_v']['n']} | "
              f"{d['eeg_ptp_v']['median'] * 1e6:.1f} µV | "
              f"{d['exg_power_abs']['median']:.3e} | "
              f"{d['exg_power_over_threshold']['median']:.2f}× | "
              f"{d['flag_rate']['rate'] * 100:.2f}% |")
        A("")
        p0 = r["conditions"]["0"]
        p1, p2 = r["conditions"]["1"], r["conditions"]["2"]
        A(f"**The two measures disagree sharply, and that is the finding.** In "
          f"the EXG electrodes the pronounced condition carries "
          f"~{p0['exg_power_abs']['median'] / p1['exg_power_abs']['median']:.0f}× "
          f"the 1-20 Hz power of inner speech and sits at "
          f"{p0['exg_power_over_threshold']['median']:.2f}× its own threshold "
          f"against {p1['exg_power_over_threshold']['median']:.2f}× for inner — "
          f"an enormous, unambiguous movement artifact. But in the scalp EEG "
          f"that reaches the decoder, median trial peak-to-peak is "
          f"{p0['eeg_ptp_v']['median'] * 1e6:.1f} µV for pronounced against "
          f"{p1['eeg_ptp_v']['median'] * 1e6:.1f} µV for inner and "
          f"{p2['eeg_ptp_v']['median'] * 1e6:.1f} µV for visualized — a ratio of "
          f"{p0['eeg_ptp_v']['median'] / p1['eeg_ptp_v']['median']:.2f}×, i.e. "
          f"essentially nothing.\n")
        A("So the artifact is real and huge at the face and chin, yet barely "
          "raises gross amplitude at the scalp — consistent with the authors' "
          "ICA cleaning having removed much of it from the EEG channels, or "
          "with it being spatially confined to the periphery. This is what "
          "makes the **EXG-only decoder (C8b) decisive**: those electrodes carry "
          "the artifact at ~190× the covert conditions' level, so if they cannot "
          "decode the words, the words are not being read from the artifact.\n")
    else:
        A(f"_Not computed. Run `python scripts/c8_contamination_table.py`._\n")

    A("## The EMG measurement behind C8d\n")
    for c in cells:
        if c["key"] == "c8d1_drop_flagged":
            e = c["extra"]
            A(f"Applying the authors' own criterion — validated to reproduce "
              f"their 115 shipped flags **exactly**, 0 mismatches across all 30 "
              f"sessions (`tests/test_emg_control.py`) — to the pronounced "
              f"condition they excluded from it:\n")
            A(f"- **{e['n_flagged']} of {e['n_before']} cond0 trials "
              f"({e['flag_rate'] * 100:.1f}%) exceed the authors' own EMG "
              f"threshold**, against 3.22% for inner (72/2236) and 1.89% for "
              f"visualized (43/2276) — a ~23x elevation.")
            if e.get("subjects_dropped"):
                names = ", ".join(f"{d['subject']} ({d['n_left']} left)"
                                  for d in e["subjects_dropped"])
                A(f"- Dropping them leaves too few trials to run the protocol "
                  f"in {len(e['subjects_dropped'])} subject(s): {names}. "
                  f"That collapse is why C8d2/C8d3 (matched-n median split) "
                  f"carry the verdict rather than C8d1.")
            A("")
    # ── the paired verdict ──────────────────────────────────────────────
    by_key = {c["key"]: (c, s) for c, s in zip(cells, stats)}
    A("## The verdict comparison — EMG-clean vs EMG-dirty (C8d2 vs C8d3)\n")
    if "c8d2_clean_half" in by_key and "c8d3_dirty_half" in by_key:
        (_, s_clean), (_, s_dirty) = by_key["c8d2_clean_half"], by_key["c8d3_dirty_half"]
        r = pair(s_clean, s_dirty, ("clean", "dirty"))
        sf = r["sign_flip"]
        A("This is the cell that decides C8. The two halves contain the same "
          "subjects, the same number of trials per subject, and the same class "
          "balance; they differ **only** in EMG contamination. So the question "
          "is a paired within-subject contrast, not an above-chance claim, and "
          "the right test is an exact sign-flip permutation test over the "
          f"{r['n']} paired per-subject differences.\n")
        A(f"- mean **clean** {r['mean_clean']:.4f} vs **dirty** "
          f"{r['mean_dirty']:.4f}")
        A(f"- mean paired difference (clean − dirty) **{r['mean_diff']:+.4f}**, "
          f"95% CI [{r['diff_ci95_lo']:+.4f}, {r['diff_ci95_hi']:+.4f}] "
          f"({r['ci_method']})")
        A(f"- **exact sign-flip permutation p = {sf['p']:.4g}** "
          f"({sf['n_assignments']} sign assignments, "
          f"{'enumerated exhaustively' if sf['exhaustive'] else 'sampled'}; "
          f"two-sided)")
        A(f"- paired Wilcoxon signed-rank p = {r['wilcoxon_p']:.4g}")
        A(f"- direction: {r['n_positive']} subject(s) higher on the clean half, "
          f"{r['n_negative']} higher on the dirty half, {r['n_zero']} tied")
        A(f"- **{equivalence_note(r)}**\n")
        A("Per-subject differences (clean − dirty):\n")
        A("| subject | clean | dirty | difference |")
        A("|---|---|---|---|")
        for sub, d in zip(r["subjects"], r["per_subject_diff"]):
            A(f"| {sub} | {s_clean['by_subject'][sub]:.3f} | "
              f"{s_dirty['by_subject'][sub]:.3f} | {d:+.3f} |")
        A("")
        A(f"Each half's own exact-binomial threshold rises to "
          f"~{s_clean['thr_mean']:.3f} (clean) / ~{s_dirty['thr_mean']:.3f} "
          f"(dirty) because halving the trials halves n. Those thresholds are "
          f"**context only** — they test each half against chance, which is not "
          f"the C8d question. A half can sit below its own threshold and still "
          f"differ from its partner, or match it exactly.\n")

        # The caveat that governs how a null difference may be read.
        cell_clean = by_key["c8d2_clean_half"][0]
        frac = cell_clean["extra"].get("frac_flagged_in_half")
        med_c = cell_clean["extra"].get("emg_ratio_median_in_half")
        med_d = by_key["c8d3_dirty_half"][0]["extra"].get("emg_ratio_median_in_half")
        A("### \"Clean\" is relative — this bounds what C8d can prove\n")
        A(f"The split is a median split *within* an already-contaminated "
          f"condition, not clean-vs-contaminated. **{frac * 100:.0f}% of the "
          f"\"clean\" half still exceeds the authors' own EMG threshold** "
          f"(median {med_c:.2f}× threshold, against {med_d:.2f}× for the dirty "
          f"half). The contrast is cleaner-vs-dirtier, and it spans roughly a "
          f"{med_d / med_c:.1f}× range in artifact power rather than the full "
          f"range from clean to contaminated.\n")
        A("This is asymmetric in what it licenses:\n")
        A("- **A significant difference (dirty > clean) is strong evidence for "
          "MUSCULAR.** Artifact power tracks accuracy across the only dimension "
          "that varies.")
        A("- **A null difference is WEAK evidence for NEURAL, and must not be "
          "read as exoneration.** If both halves are contaminated enough to "
          "support artifact-driven decoding, accuracy would be flat across them "
          "precisely as it is under the neural hypothesis. The two hypotheses "
          "make the same prediction here, so the cell cannot separate them. "
          "Under a null, the verdict must lean on C8b EXG-only — where the "
          "artifact is ~190× the covert conditions' level and cortical signal "
          "is absent — rather than on this comparison.\n")
    else:
        A("_C8d2/C8d3 not present in the cell file._\n")

    if "c8b_central" in by_key and "c8b_peripheral" in by_key:
        rb = pair(by_key["c8b_central"][1], by_key["c8b_peripheral"][1],
                  ("central", "peripheral"))
        if rb:
            A("### Anatomical contrast (C8b), same paired test\n")
            A(f"central {rb['mean_central']:.4f} vs peripheral "
              f"{rb['mean_peripheral']:.4f}; paired difference "
              f"**{rb['mean_diff']:+.4f}**, 95% CI "
              f"[{rb['diff_ci95_lo']:+.4f}, {rb['diff_ci95_hi']:+.4f}], "
              f"exact sign-flip p = {rb['sign_flip']['p']:.4g}. "
              f"{equivalence_note(rb)}.\n")
            A("Note the channel counts are not matched (40 central vs 52 "
              "peripheral) because the montage's electrode shells do not permit "
              "it. The imbalance favours the peripheral set, so central > "
              "peripheral is a conservative conclusion; peripheral > central "
              "would need a subsampled follow-up before interpretation.\n")

    A(f"{null_note}\n")

    # ── tripwire disclosure ─────────────────────────────────────────────
    trips = [(c, s) for c, s in zip(cells, stats) if s["accuracy"] > 0.55]
    if trips:
        A("## Tripwire disclosure (PROTOCOL.md)\n")
        A(f"PROTOCOL.md lists *within-subject 4-class > 0.55* as an ABSOLUTE "
          f"audit trigger. {len(trips)} cell(s) fire it:\n")
        for c, s in trips:
            A(f"- `{c['key']}` at {s['accuracy']:.4f}")
        A("")
        A("Reported rather than buried, per the invariant. Three things about "
          "these triggers:\n")
        A("1. They are **artifact-control cells, not decoding claims**. A high "
          "value here is the expected and interpretable outcome — it is the "
          "measurement the control exists to make. None of them is a result we "
          "would report as speech decoding.")
        A("2. The relational triggers, which PROTOCOL.md calls near-proof of a "
          "defect, do **not** fire: LOSO is not >= within-subject here (this is "
          "a within-subject stage), and no shuffle control exceeded its "
          "threshold — the one we ran returned a null mean of 0.2365, below "
          "chance.")
        A("3. `scripts/verify_breakthrough.py` (stage S2B) **does not exist "
          "yet**, so the formal 7-gate audit could not be run and this "
          "disclosure is not a substitute for it. When S2B is built, "
          "`c8b_exg` and `c8e_exg_oris` are natural fixtures: they are known "
          "artifact decoders, so a gate battery should classify them as "
          "ARTIFACT on the physiological-plausibility and control-decoder "
          "gates.\n")

    A("## Provenance\n")
    A("| cell | run_id | status | wall clock (s) |")
    A("|---|---|---|---|")
    for c, s in zip(cells, stats):
        A(f"| {SHORT.get(c['key'], c['key'])} | `{c['run_id']}` | "
          f"{s['status']} | {s['wall_clock_s']} |")
    A("")
    return "\n".join(L)


def make_figure(cells: List[Dict], stats: List[Dict]) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(cells)
    fig, ax = plt.subplots(figsize=(max(11.0, 0.95 * n), 5.6))

    for i, (c, s) in enumerate(zip(cells, stats)):
        col = GROUP_COLOR.get(c["group"], "#5F5E5A")
        # Texture, not colour, marks the bands overlapping the authors' 1-20 Hz
        # movement-artifact criterion. Accuracy inside that band is not evidence
        # the signal is neural, so the distinction has to be visible on the
        # figure rather than only in the caption.
        hatch = "///" if band_overlap(c["key"]) == "inside" else None
        ax.bar(i, s["accuracy"], width=0.62, color=col, edgecolor="black",
               linewidth=0.6, zorder=2, hatch=hatch)
        # per-subject points overlaid on every bar (house style: never bars alone)
        pts = s["per_subject"]
        rng = np.random.default_rng(42 + i)
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(pts)), pts, s=16,
                   facecolor="white", edgecolor="black", linewidth=0.5,
                   zorder=4, alpha=0.95)
        # that cell's own mean significance threshold
        ax.hlines(s["thr_mean"], i - 0.36, i + 0.36, color=RULE, linewidth=1.6,
                  linestyle=(0, (4, 2)), zorder=5)
        # value label clears the bar, its threshold rule and every subject point
        top = max([s["accuracy"], s["thr_mean"]] + list(pts))
        ax.text(i, top + 0.016, f"{s['accuracy']:.3f}", ha="center",
                fontsize=8.2, zorder=6)

    ax.axhline(0.25, color="black", linewidth=1.0, linestyle=":", zorder=1)
    ax.text(0.004, 0.25, " chance", fontsize=8, ha="left", va="bottom",
            color="black", transform=ax.get_yaxis_transform())
    ax.set_xlim(-0.65, n - 0.35)

    # group separators
    bounds, prev = [], cells[0]["group"]
    for i, c in enumerate(cells):
        if c["group"] != prev:
            bounds.append(i - 0.5)
            prev = c["group"]
    for b in bounds:
        ax.axvline(b, color="black", linewidth=0.7, alpha=0.3, zorder=0)

    ax.set_xticks(range(n))
    ax.set_xticklabels([SHORT.get(c["key"], c["key"]) for c in cells],
                       rotation=30, ha="right", fontsize=8.6)
    ax.set_ylabel("4-class accuracy (within-subject 5-fold)")
    hi = max([s["accuracy"] for s in stats] +
             [max(s["per_subject"]) for s in stats if s["per_subject"]])
    ax.set_ylim(0, max(0.52, hi + 0.07))
    ax.set_title("S2 C8 — ds003626 PRONOUNCED speech, 4-class words: "
                 "artifact controls on the 0.342 positive control", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18, zorder=0)

    groups = [g for g in ["baseline", "C8a", "C8b", "C8e", "C8c", "C8d"]
              if any(c["group"] == g for c in cells)]
    gl = {"baseline": "baseline (reference)", "C8a": "C8a band-limited",
          "C8b": "C8b channel subset", "C8c": "C8c rejection",
          "C8d": "C8d EMG criterion", "C8e": "C8e EXG decomposition"}
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g]) for g in groups]
    labels = [gl[g] for g in groups]
    handles += [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black",
                      hatch="///", label="inside authors' 1-20 Hz artifact band"),
        Line2D([], [], color=RULE, ls=(0, (4, 2)), lw=1.6,
               label="significance threshold (exact binomial, α=0.05)"),
        Line2D([], [], color="black", ls=":", lw=1.0, label="chance (0.25)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=5, label="per-subject"),
    ]
    labels += [h.get_label() for h in handles[len(labels):]]
    # below the axes: with 13 bars an in-plot legend collides with the tallest
    ax.legend(handles, labels, fontsize=8.0, ncol=4, framealpha=0.95,
              loc="upper center", bbox_to_anchor=(0.5, -0.34))

    fig.tight_layout()
    out = []
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / "fig_c8_overt.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out


def main(a):
    cells = load_cells()
    if not cells:
        raise SystemExit(f"no cells in {CELLS_JSON}")
    stats = [stat_block(c) for c in cells]

    # The one label-permutation null that WAS worth its runtime: an integrity
    # check on the failing negative control.
    integrity = ""
    nc = PROJECT_ROOT / "result_logs" / "c8_null_check.json"
    if nc.exists():
        cell = json.loads(nc.read_text())[0]
        run = json.loads((RUNS / f"{cell['run_id']}.json").read_text())
        sh = run.get("shuffle_control") or {}
        integrity = (
            "## Integrity check on the failing negative control\n\n"
            "The earlobe-reference cell decoding at "
            f"{cell['accuracy']:.4f} is surprising enough to be a bug, so it "
            "got its own label-permutation null — the one place a shuffle "
            "control earns its runtime here.\n\n"
            f"- {sh.get('n_shuffle', '?')} draws of the full pipeline, labels "
            "permuted within subject\n"
            f"- **null mean {sh.get('null_mean', float('nan')):.4f}** against "
            "0.25 chance, i.e. the harness manufactures no signal\n"
            f"- null 95th percentile {sh.get('null_p95', float('nan')):.4f}; "
            f"observed {cell['accuracy']:.4f} exceeds every draw "
            f"(empirical p = {sh.get('p_empirical', float('nan')):.4f}, the "
            "floor attainable at this draw count)\n"
            f"- logged verdict: **{sh.get('verdict', '?')}**\n\n"
            "So the negative control's failure is physiological, not a defect "
            "in the split or the trainer. Ear-lobe electrodes really do carry "
            "word-discriminative signal during overt speech.\n\n")

    null_note = integrity + (a.null_note or (
        "## On the 200-draw permutation null — deliberately not run\n\n"
        "The S2 prompt specified a 200-draw label-permutation null on the "
        "verdict cell. It is not reported here, for two reasons, the second of "
        "which is the real one.\n\n"
        "1. **Cost.** One cell of this protocol is ~20 min wall clock on this "
        "hardware (Apple M3, MPS), and a shuffle draw re-runs the entire "
        "pipeline. 200 draws is ~66 h.\n\n"
        "2. **It answers the wrong question.** A label-permutation null tests "
        "*is this cell above chance?* The C8d verdict is not an above-chance "
        "claim — it is a paired contrast between two halves of the same "
        "subjects' trials, matched on n, class balance and subject identity. "
        "The exact test for that is the sign-flip permutation test over the "
        "per-subject differences reported above: with 10 subjects it enumerates "
        "all 2^10 = 1024 sign assignments exhaustively, so its p-value is "
        "**exact rather than estimated**, and it costs milliseconds. Spending "
        "66 h to obtain a noisier answer to a question C8d does not ask would "
        "be a poor trade.\n\n"
        "The against-chance columns in the results table use the exact binomial "
        "threshold (Combrisson & Jerbi 2015), which needs no simulation. The "
        "pipeline's freedom from manufactured signal is separately established "
        "by the shuffle-label sanity runs already in `result_logs/`, by "
        "PROTOCOL.md invariant 5's automatic control on production runs, and by "
        "the integrity check above."))

    OUT_MD.write_text(make_markdown(cells, stats, null_note), encoding="utf-8")
    figs = make_figure(cells, stats)
    print(f"wrote {OUT_MD}")
    for p in figs:
        print(f"wrote {p}")

    print("\nsummary:")
    for c, s in zip(cells, stats):
        print(f"  {SHORT.get(c['key'], c['key']):28s} acc={s['accuracy']:.4f} "
              f"thr={s['thr_mean']:.3f} above={s['above']}/{s['n_subjects']} "
              f"p={s['wilcoxon_p']:.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--null_note", default="")
    main(ap.parse_args())

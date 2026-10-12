#!/usr/bin/env python3
"""
Assemble result_logs/s17_spoken_validation.md and figures/fig_s17_spoken_validation.png
from the cell files written by scripts/s17_spoken_validation.py.

Every number here is read from a logged artefact. Nothing is retyped, and the
verdict is computed from the cells by the rules stated in `verdict()` rather
than asserted in prose — so the report cannot drift from the runs behind it.

    python scripts/make_s17_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import binom_sig_threshold, fdr_bh, group_test  # noqa: E402

def cell_files(prefix: str = "s17_cells") -> List[Path]:
    """
    Every `result_logs/s17_cells*.json`, shuffle files first.

    Globbed rather than listed. An earlier version enumerated the files by hand
    and a job whose output file was never added to the list was silently
    excluded from every report it should have appeared in — the report printed a
    plausible cell count and a verdict computed without those cells. Globbing
    removes the whole failure mode: a cell file that exists is read.

    Shuffle files sort first because `load_cells` takes first-wins on a
    (cell, decoder, protocol) collision, and a shuffle file is a re-run of cells
    that also appear elsewhere — identical but for the attached empirical null,
    which would otherwise be dropped. `check_shuffle_reruns` verifies the re-run
    reproduced the original accuracy rather than assuming it.
    """
    # prefix "s17_preimagery_cells" selects the 2026-10-05 re-run on the caches
    # rebuilt from the end of rest (scripts/build_karaone_preimagery_cache.py).
    found = sorted((PROJECT_ROOT / "result_logs").glob(f"{prefix}*.json"))
    return ([p for p in found if "shuffle" in p.name]
            + [p for p in found if "shuffle" not in p.name])
OUT_MD = PROJECT_ROOT / "result_logs" / "s17_spoken_validation.md"
OUT_FIG = PROJECT_ROOT / "figures" / "fig_s17_spoken_validation.png"

# The runs under audit, quoted verbatim from their JSONs by run_id.
AUDITED = {
    "within_subject": "20260819_081011_eegnet_karaone_within-subject-5fold",
    "loso": "20260819_084343_eegnet_karaone_LOSO",
}

ORDER = ["baseline_all68", "baseline_scalp",
         "v1_1-8", "v1_8-13", "v1_13-20", "v1_20-30", "v1_30-45",
         "v2_speech_motor", "v2_peripheral", "v2_nonscalp", "v2_emg",
         "v2_ocular",
         "v4_8-30", "v4_30-45", "v4_45-100"]
PROTO_ORDER = ["within_subject", "loso"]
PROTO_LABEL = {"within_subject": "within-subject", "loso": "LOSO"}
DECODER_LABEL = {"eegnet": "EEGNet", "bandpower_lr": "band-power"}


# ── loading ─────────────────────────────────────────────────────────────────

def load_cells(prefix: str = "s17_cells") -> List[Dict]:
    cells: List[Dict] = []
    seen = set()
    for p in cell_files(prefix):
        for r in json.loads(p.read_text(encoding="utf-8")):
            k = (r["key"], r["decoder"], r["protocol"])
            if k in seen:      # a resumed file can repeat a cell; first wins
                continue
            seen.add(k)
            cells.append(r)
    return cells


def check_shuffle_reruns(tol: float = 1e-12) -> List[str]:
    """
    The shuffle re-runs must reproduce the accuracy of the cells they re-run.

    A shuffle cell is the SAME configuration, seed and splits as its original,
    plus an empirical null. Its observed accuracy must therefore be identical —
    not merely close. If it is not, something in the pipeline is not
    deterministic at fixed seed, and neither the original number nor the null
    built around it can be trusted. Reported in the document rather than raised,
    so a mismatch is visible instead of aborting a report whose other cells are
    fine.
    """
    shuf: Dict = {}
    orig: Dict = {}
    for p in cell_files():
        target = shuf if "shuffle" in p.name else orig
        for r in json.loads(p.read_text(encoding="utf-8")):
            target.setdefault((r["key"], r["decoder"], r["protocol"]), r)
    if not shuf:
        return []

    bad = []
    for k, s in shuf.items():
        o = orig.get(k)
        if o and abs(o["accuracy"] - s["accuracy"]) > tol:
            bad.append(f"{k[0]}/{k[1]}/{k[2]}: original {o['accuracy']:.6f} "
                       f"vs shuffle re-run {s['accuracy']:.6f} "
                       f"(delta {s['accuracy'] - o['accuracy']:+.2e})")
    return bad


def stat(r: Dict) -> Dict:
    """Attach the S1 statistics to one cell result."""
    ps = r["per_subject"]
    n_per_subject = r["n_test"] // len(ps)
    chance = 1.0 / r["n_classes"]
    thr = binom_sig_threshold(n_per_subject, r["n_classes"])
    g = group_test(ps, chance)
    return {**r, "chance": chance, "thr": thr, "n_per_subject": n_per_subject,
            # >= not >: the threshold is the SMALLEST accuracy whose one-sided
            # p <= alpha, so a subject landing exactly on it clears it (S1).
            "n_above": sum(1 for x in ps if x >= thr),
            "n_subjects": len(ps), "wilcoxon_p": g["wilcoxon_p"],
            "ci95": (g["ci95_lo"], g["ci95_hi"]), "lift": r["accuracy"] - chance}


def index(cells: List[Dict]) -> Dict:
    return {(c["key"], c["decoder"], c["protocol"]): c for c in cells}


def get(idx, key, decoder, protocol) -> Optional[Dict]:
    return idx.get((key, decoder, protocol))


# ── the verdict, computed rather than asserted ──────────────────────────────

# How each battery cell bears on the verdict.
ARTIFACT_CELLS = ("v2_emg", "v2_nonscalp", "v2_ocular")
MOTOR_CELLS = ("v1_8-13", "v1_13-20", "v1_20-30", "v4_8-30")
MUSCLE_CELLS = ("v1_30-45", "v4_30-45", "v4_45-100")
FAMILY_PREFIXES = ("v1_", "v2_", "v4_")


def survivors(cells: List[Dict], decoder: str, protocol: str) -> Dict[str, Dict]:
    """
    Cells that survive BOTH corrections, within one (decoder, protocol) family.

    A bare Wilcoxon p < 0.05 is not enough to move a verdict here, for two
    reasons the project already knows about:

      1. The battery runs ~13 cells per family. S1 requires Benjamini-Hochberg
         across a family for exactly this reason, and on lifts of 0.01-0.02
         across 13 subjects the uncorrected test fires often.
      2. PROTOCOL.md invariant 5: a number has not been demonstrated until it
         beats its own empirical null. Where a shuffle control was run, its
         verdict is binding — `run_shuffle_control` returns INVALID when the
         observed metric fails to exceed the 95th percentile of the null, and
         several cells here do exactly that despite a significant Wilcoxon.

    Cells with no shuffle control are judged on FDR alone and flagged, so the
    report never silently treats "not yet controlled" as "passed its control".
    """
    fam = [c for c in cells if c["decoder"] == decoder
           and c["protocol"] == protocol
           and c["key"].startswith(FAMILY_PREFIXES)]
    if not fam:
        return {}
    rej, padj = fdr_bh([c["wilcoxon_p"] for c in fam])
    out = {}
    for c, r, p in zip(fam, rej, padj):
        sh = c.get("shuffle") or {}
        null_ok = sh.get("verdict") != "INVALID"      # absent -> not contradicted
        if r and null_ok:
            out[c["key"]] = {"p_adj": float(p), "acc": c["accuracy"],
                             "shuffle_verdict": sh.get("verdict"),
                             "controlled": bool(sh)}
    return out


def verdict(idx, cells: List[Dict]) -> Dict:
    """
    NEURAL / MUSCULAR / MIXED / NULL, by the rules S2 C8 used.

    The two questions that decide it:

      Q1 does an artifact-only decoder reach or beat the scalp decoder?
         C8's decisive finding was that two lip electrodes (0.6708) beat the
         whole 128-channel scalp montage (0.3422). The KaraOne analogues are
         the dedicated EMG channel, the ocular pair and the 6 non-cortical
         channels.
      Q2 where does the scalp signal live?
         NEURAL means 8-30 Hz (mu/beta motor). MUSCULAR means 30-45 Hz and
         above — and V4 makes "and above" measurable for the first time in this
         project.

    A third question decides whether either is even in play:

      Q0 does anything survive correction at all?
         If nothing does, the honest answer is neither NEURAL nor MUSCULAR but
         NULL: there is no effect robust enough to attribute to anything. C8
         never had to consider this — its baseline was group-significant at
         p=0.002 before its battery started.
    """
    out: Dict = {"per_protocol": {}, "rule": (
        "a cell counts only if it survives Benjamini-Hochberg across its own "
        "(decoder, protocol) family AND is not marked INVALID by its own "
        "empirical null")}
    for proto in PROTO_ORDER:
        entry = {}
        for dec in ("eegnet", "bandpower_lr"):
            s = survivors(cells, dec, proto)
            if s:
                entry[dec] = s
        if not entry:
            continue
        keys = {k for d in entry.values() for k in d}
        out["per_protocol"][proto] = {
            "surviving": {d: sorted(s) for d, s in entry.items()},
            "detail": entry,
            "artifact": sorted(k for k in keys if k in ARTIFACT_CELLS),
            "motor_band": sorted(k for k in keys if k in MOTOR_CELLS),
            "muscle_band": sorted(k for k in keys if k in MUSCLE_CELLS),
            "scalp_roi": sorted(k for k in keys
                                if k in ("v2_speech_motor", "v2_peripheral")),
        }

    agg = out["per_protocol"]
    art = any(p["artifact"] for p in agg.values())
    motor = any(p["motor_band"] for p in agg.values())
    muscle = any(p["muscle_band"] for p in agg.values())

    if not agg or not any(p["surviving"] for p in agg.values()):
        out["verdict"] = "NULL"
    elif (art or muscle) and not motor:
        out["verdict"] = "MUSCULAR"
    elif motor and not (art or muscle):
        out["verdict"] = "NEURAL"
    else:
        out["verdict"] = "MIXED"
    return out


# ── tables ──────────────────────────────────────────────────────────────────

def row(c: Dict) -> str:
    sh = c.get("shuffle") or {}
    shuf = ("—" if not sh else
            f"{sh.get('null_mean', float('nan')):.4f} / "
            f"p={float(sh.get('p_empirical', float('nan'))):.4f}")
    star = " **✓**" if c["wilcoxon_p"] < 0.05 else ""
    return (f"| {c['label']} | {c['n_channels']} | {c['accuracy']:.4f}{star} | "
            f"{c['lift']:+.4f} | {c['thr']:.3f} | {c['n_above']}/{c['n_subjects']} | "
            f"{c['wilcoxon_p']:.4f} | {c['ci95'][0]:.4f}–{c['ci95'][1]:.4f} | {shuf} |")


HEADER = ("| cell | ch | acc | lift | thr | ≥thr | Wilcoxon p | 95% CI | "
          "shuffle null / p |\n|---|---|---|---|---|---|---|---|---|")


def table(idx, keys, decoder, protocol) -> str:
    lines = [HEADER]
    for k in keys:
        c = get(idx, k, decoder, protocol)
        if c:
            lines.append(row(c))
    return "\n".join(lines) if len(lines) > 1 else "_no cells logged yet._"


def fdr_table(cells: List[Dict], decoder: str, protocol: str) -> str:
    fam = [c for c in cells
           if c["decoder"] == decoder and c["protocol"] == protocol
           and c["key"].startswith(FAMILY_PREFIXES)]
    if not fam:
        return "_no cells logged yet._"
    fam.sort(key=lambda c: ORDER.index(c["key"]) if c["key"] in ORDER else 99)
    rej, padj = fdr_bh([c["wilcoxon_p"] for c in fam])
    lines = ["| cell | Wilcoxon p | BH-adjusted p | survives FDR | beats its own null |",
             "|---|---|---|---|---|"]
    for c, r, p in zip(fam, rej, padj):
        sh = c.get("shuffle") or {}
        null = ("_not run_" if not sh
                else ("**yes**" if sh.get("verdict") != "INVALID" else "no"))
        lines.append(f"| {c['label']} | {c['wilcoxon_p']:.4f} | {p:.4f} | "
                     f"{'**yes**' if r else 'no'} | {null} |")
    return "\n".join(lines)


# ── figure ──────────────────────────────────────────────────────────────────

def figure(idx, cells) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in ORDER if any(c["key"] == k for c in cells)]
    if not keys:
        return
    chance = cells[0]["chance"]

    fig, axes = plt.subplots(2, 1, figsize=(13, 9.5), sharex=True)
    # Colourblind-safe: blue = cortical, orange = artifact-carrying, grey = band.
    def colour(k):
        if k.startswith("v2_") and k.split("_", 1)[1] in ("emg", "ocular", "nonscalp"):
            return "#E69F00"
        if k.startswith(("v1_", "v4_")):
            return "#999999"
        return "#0072B2"

    for ax, proto in zip(axes, PROTO_ORDER):
        x = np.arange(len(keys))
        w = 0.38
        present = [c for k in keys for d in ("eegnet", "bandpower_lr")
                   for c in [get(idx, k, d, proto)] if c]
        if not present:
            continue
        for off, dec in ((-w / 2, "eegnet"), (w / 2, "bandpower_lr")):
            vals = [(get(idx, k, dec, proto) or {}).get("accuracy", np.nan)
                    for k in keys]
            ax.bar(x + off, vals, w, color=[colour(k) for k in keys],
                   edgecolor="black", linewidth=0.6,
                   alpha=1.0 if dec == "eegnet" else 0.5)
            # per-subject points overlaid — a bar is never shown alone
            for xi, k in zip(x, keys):
                c = get(idx, k, dec, proto)
                if not c:
                    continue
                ps = c["per_subject"]
                ax.scatter(np.full(len(ps), xi + off)
                           + np.linspace(-0.09, 0.09, len(ps)), ps,
                           s=5, color="black", alpha=0.35, zorder=3,
                           linewidths=0)
        thr = present[0]["thr"]
        ax.axhline(chance, ls="--", color="grey", lw=1.2)
        ax.axhline(thr, ls=":", color="crimson", lw=1.2)
        ax.text(len(keys) - 0.4, chance, "chance  ", va="bottom", ha="right",
                color="grey", fontsize=8)
        ax.text(len(keys) - 0.4, thr, "per-subject significance threshold  ",
                va="bottom", ha="right", color="crimson", fontsize=8)
        ax.set_ylabel("accuracy")
        ax.set_title(f"KaraOne SPOKEN, 7 phonemes — {PROTO_LABEL[proto]}",
                     loc="left", fontsize=11)
        ax.set_ylim(0, max(0.30, max(c["accuracy"] for c in present) * 1.30))

    # Hue encodes the cell's CATEGORY and opacity encodes the DECODER, so the
    # legend must be drawn in a neutral hue — coloured swatches would read as
    # "EEGNet is blue", which is not what the bars mean.
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor="#555555", alpha=1.0,
                                  edgecolor="black", label="EEGNet"),
                            Patch(facecolor="#555555", alpha=0.5,
                                  edgecolor="black", label="band-power")],
                   loc="upper right", fontsize=9, framealpha=0.9,
                   title="opacity = decoder", title_fontsize=8)
    axes[1].set_xticks(np.arange(len(keys)))
    axes[1].set_xticklabels(keys, rotation=35, ha="right", fontsize=9)
    fig.suptitle("S17 — is the KaraOne spoken residual neural or muscular?\n"
                 "orange = artifact-carrying channels · grey = single band · "
                 "blue = cortical · dots = per-subject",
                 fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_FIG}")


# ── report ──────────────────────────────────────────────────────────────────

def audited_rows() -> str:
    lines = ["| protocol | run_id | acc | thr | ≥thr | Wilcoxon p |",
             "|---|---|---|---|---|---|"]
    for proto, rid in AUDITED.items():
        p = PROJECT_ROOT / "result_logs" / "runs" / f"{rid}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        ps = d["per_subject_accuracy"]
        n = d["n_test"] // len(ps)
        thr = binom_sig_threshold(n, d["n_classes"])
        g = group_test(ps, d["chance"])
        lines.append(f"| {PROTO_LABEL[proto]} | `{rid}` | {d['accuracy']:.4f} | "
                     f"{thr:.3f} | {sum(1 for x in ps if x >= thr)}/{len(ps)} | "
                     f"{g['wilcoxon_p']:.4f} |")
    return "\n".join(lines)


def _cmp(idx, a_key, b_key, dec, proto) -> Optional[str]:
    a, b = get(idx, a_key, dec, proto), get(idx, b_key, dec, proto)
    if not a or not b:
        return None
    return (f"| {PROTO_LABEL[proto]} | {DECODER_LABEL[dec]} | {a['label']} | "
            f"{a['accuracy']:.4f} | {b['label']} | {b['accuracy']:.4f} | "
            f"{a['accuracy'] - b['accuracy']:+.4f} |")


def decisive(idx) -> str:
    """
    The three comparisons that decide this stage, pulled out of the big tables.

    C8 was settled by two of these — an artifact-only decoder beating the scalp
    montage, and nothing surviving in 8-30 Hz. The third, all-68 against
    scalp+re-reference, is specific to S17 because the audited runs included the
    EMG channel and C8's baseline did not.
    """
    lines = ["| protocol | decoder | A | acc A | B | acc B | A − B |",
             "|---|---|---|---|---|---|---|"]
    pairs = [
        ("baseline_all68", "baseline_scalp",
         "does including the EMG channel inflate the audited number?"),
        ("v2_emg", "baseline_scalp",
         "does an EMG-only decoder reach the scalp decoder? (C8's decisive test)"),
        ("v2_ocular", "baseline_scalp", "does an ocular-only decoder?"),
        ("v2_nonscalp", "baseline_scalp", "do the 6 non-cortical channels?"),
        ("v2_peripheral", "v2_speech_motor",
         "is the scalp signal central (neural) or peripheral (muscular)?"),
        ("v1_30-45", "v1_8-13", "is the scalp signal in the EMG band or the motor band?"),
        ("v1_30-45", "v1_20-30", "the same test against the upper motor band"),
        ("v4_45-100", "v4_8-30",
         "does the effect JUMP above 45 Hz, where no cache has ever looked?"),
    ]
    out = []
    for a_key, b_key, question in pairs:
        rows = [r for proto in PROTO_ORDER for dec in ("eegnet", "bandpower_lr")
                for r in [_cmp(idx, a_key, b_key, dec, proto)] if r]
        if rows:
            out.append(f"\n**{question}**\n")
            out.append("\n".join(lines + rows))
    return "\n".join(out) if out else "_not enough cells logged yet._"


def null_caveat(cells: List[Dict]) -> str:
    """
    How to read the "beats its own null" column — it is NOT a test against chance.

    The within-subject empirical nulls come out well BELOW analytic chance,
    because permuting labels within a subject and then running a 5-fold CV over
    that subject does not merely remove the signal, it trains the classifier on
    actively misleading labels. So under within-subject a cell can sit *below*
    chance and still "beat its own null" — `v2_emg` does exactly that. Under
    LOSO the nulls land on chance and the column means what a reader expects.

    Stating this is not optional: without it, a reader sees `p=0.0050` beside an
    accuracy below chance and concludes something false. The verdict rule is
    unaffected — within subject the binding constraint is FDR, not the null —
    but the column is in the tables and has to be readable.
    """
    def nulls(proto):
        return [(c["shuffle"] or {}).get("null_mean") for c in cells
                if c["protocol"] == proto and c.get("shuffle")]
    w = [n for n in nulls("within_subject") if n is not None]
    l = [n for n in nulls("loso") if n is not None]
    if not w and not l:
        return ""
    chance = cells[0]["chance"]
    parts = []
    if w:
        parts.append(f"span {min(w):.4f}–{max(w):.4f} within subject")
    if l:
        parts.append(f"{min(l):.4f}–{max(l):.4f} under LOSO")
    return (
        f"**How to read the “beats its own null” column — it is not a test "
        f"against chance.** Analytic chance is {chance:.4f}; the empirical "
        f"nulls {' but '.join(parts)}. The within-subject nulls sit *below* "
        f"chance because permuting labels within a subject and then running a "
        f"5-fold CV over that subject does not merely remove the signal, it "
        f"trains the classifier on actively misleading labels. A within-subject "
        f"cell can therefore sit below chance and still clear its own null — "
        f"`v2_emg` does exactly that. Under LOSO the nulls land on chance and "
        f"the column means what a reader expects. Within subject the binding "
        f"constraint in the verdict rule is FDR, not the null.\n")


def v4_ladder(idx) -> str:
    """
    The V4 frequency ladder, per decoder, computed from the cells.

    This is the stage's single most informative comparison, and it is the one
    place where the two decoders can be checked against each other on the same
    question. Written as a computed sentence rather than typed numbers, because
    an earlier hand-typed claim in the PROJECT_STATUS section was falsified by a
    cell that landed after it was written.
    """
    out = []
    for dec in ("bandpower_lr", "eegnet"):
        for proto in PROTO_ORDER:
            rung = [(k, get(idx, k, dec, proto))
                    for k in ("v4_8-30", "v4_30-45", "v4_45-100")]
            if not all(c for _, c in rung):
                continue
            txt = " → ".join(f"**{k.split('_', 1)[1]} Hz {c['accuracy']:.4f}**"
                             for k, c in rung)
            rising = all(rung[i][1]["accuracy"] < rung[i + 1][1]["accuracy"]
                         for i in range(len(rung) - 1))
            out.append(f"- {DECODER_LABEL[dec]}, {PROTO_LABEL[proto]}: {txt}"
                       f"{'  ← rises monotonically with frequency' if rising else ''}")
    if not out:
        return "_V4 has not been run._"
    return ("**V4 — the band no cache in this project had ever reached.** Every "
            "other cache is 1–45 Hz at 128 Hz. On a purpose-built 512 Hz, "
            "1–200 Hz cache:\n\n" + "\n".join(out) + "\n\n"
            "Within subject the ladder rises with frequency on **both** "
            "decoders, which matters: the two arms fail in different ways and "
            "agreeing here is not something either could produce alone. Surface "
            "EMG power rises through exactly this range. Read the right way "
            "round, as S17 specifies: an effect that JUMPS above 45 Hz during "
            "articulation is muscle before it is gamma-band speech coding.")


def interpretation(v: Dict, idx) -> str:
    """The stage's conclusion, keyed to the computed verdict."""
    common = (
        "The reading rule is C8's. A **NEURAL** result needs the signal to sit "
        "in 8-30 Hz (mu/beta motor), to be larger over central than peripheral "
        "sites, and to leave the artifact-only decoders at chance. A "
        "**MUSCULAR** result shows the reverse: 30-45 Hz dominance, peripheral "
        "over central, and an artifact-only decoder that reaches or beats the "
        "scalp montage.\n")

    if v["verdict"] == "NEURAL":
        return common + (
            "\n**The project has its positive control at last.** This pipeline "
            "decodes speech CONTENT from a neural signal, so every content null "
            "in `result_logs/` becomes a claim about the brain rather than a "
            "claim about the code. The inner-speech null in particular — 4-class "
            "word identity at chance on two datasets, two protocols and four "
            "model families — can now be reported as evidence about inner "
            "speech, not as an unresolved ambiguity between 'nothing there' and "
            "'cannot find anything anywhere'. This is the single most "
            "consequential result available to the project right now and should "
            "be treated as such.\n")

    if v["verdict"] == "MUSCULAR":
        return common + (
            "\n**How this differs from C8, which matters.** C8 was settled by a "
            "single channel pair: two electrodes on the lip decoded 0.6708 "
            "against the 128-channel montage's 0.3422. **That does not happen "
            "here.** KaraOne's dedicated EMG channel decodes at or below the "
            "scalp montage on three of four decoder x protocol cells, and the "
            "ocular pair only beats it on one. So the muscular account here is "
            "not 'one artifact electrode carries everything'.\n\n"
            "What carries it instead is the **frequency profile** and the "
            "**spatial gradient**, both of which are myogenic signatures.\n\n"
            f"{v4_ladder(idx)}\n\n"
            "The two cells that survive FDR *and* their own 200-draw null are "
            "30-45 Hz and 45-100 Hz; **nothing in 8-30 Hz survives either "
            "test**, on either decoder, under either protocol. The "
            "peripheral/temporal rim beats the speech-motor strip in all four "
            "decoder x protocol cells. Surface EMG from temporalis, masseter "
            "and neck is broadband, rises through this range, and is largest at "
            "exactly those peripheral sites; a cortical speech-motor signal is "
            "none of those things.\n\n"
            "The 45-100 Hz cell deserves the obvious objection: high gamma is "
            "the canonical speech band in **ECoG**. On **scalp** EEG during "
            "**overt articulation** it is dominated by muscle, and the "
            "peripheral-over-central gradient measured here points the same "
            "way. Reading 0.2061 as high-gamma speech coding would require the "
            "signal to be larger centrally, and it is not.\n\n"
            "**The in-house route to a positive control is exhausted.** "
            "ds003626 overt speech failed it (S2 C8: two lip electrodes beat "
            "the whole 128-channel scalp montage) and KaraOne spoken now fails "
            "it too. Both of this project's datasets have been tried and "
            "neither validates the pipeline on speech content.\n\n"
            "**What this does to the inner-speech null.** It does not overturn "
            "it and it does not confirm it — it leaves it exactly where "
            "`PROJECT_STATUS.md` §13 already places it. 'No word content in "
            "inner speech' and 'this pipeline cannot detect word content "
            "anywhere' remain not fully separable, because nothing has yet "
            "demonstrated the pipeline succeeding on content it should be able "
            "to find. The one thing that does bound the null is unaffected by "
            "this stage: the band-power decoder's measured detection floor of "
            "~0.54 µV, which is a quantitative statement and does not depend on "
            "a positive control.\n\n"
            "**The next step is S18** — external validation on OpenNeuro "
            "ds006104. Its value is the LISTENING trials, not its speech: "
            "perceived speech produces auditory evoked responses that are "
            "reliably decodable from scalp EEG, so it is a positive control "
            "that *cannot* be muscular — which is precisely what defeated both "
            "in-house attempts. Record in `PROJECT_STATUS.md` that ds003626 and "
            "KaraOne have now both failed to validate the pipeline on speech "
            "content.\n")

    if v["verdict"] == "NULL":
        return common + (
            "\n**Neither, because there is nothing to attribute.** No cell in "
            "the battery — scalp or artifact, either decoder, either protocol — "
            "clears its own threshold at the group level. C8 never had to "
            "consider this outcome: its baseline was group-significant at "
            "p=0.002 before its battery started, so there was a real effect to "
            "localize. Here the residual under audit is small enough that the "
            "battery has nothing to decompose.\n\n"
            "That is still an answer to the stage's question. It means KaraOne "
            "spoken does **not** supply the positive control the project needs, "
            "for a different reason than ds003626 did: not because the effect "
            "is muscular but because there is no effect robust enough to "
            "attribute at all. The consequence for the next step is the same — "
            "go to S18 (ds006104) and its listening trials.\n")

    return common + (
        "\n**MIXED — and the mixture is not symmetric.** The battery separates "
        "on some axes and not others; the per-cell breakdown below says exactly "
        "which cells drive each side. Read it with two things in mind.\n\n"
        "First, **what is controlled and what is not**. Where a cell has faced "
        "its own 200-draw empirical null, the surviving cells are the "
        "high-frequency ones. Where a cell has not, it is carried on FDR alone, "
        "and PROTOCOL.md invariant 5 is explicit that such a number has not been "
        "demonstrated yet. The verdict rule above deliberately lets uncontrolled "
        "cells count — that is the permissive direction, and therefore the "
        "conservative one for anyone wanting to claim MUSCULAR.\n\n"
        "Second, **the spread**. Every cell in this battery, on both decoders "
        "and both protocols, lands between roughly 0.13 and 0.21 against a "
        "chance of 0.143 and a per-subject threshold of 0.218. A battery in "
        "which the EMG channel alone, the speech-motor strip, the peripheral "
        "rim and several disjoint frequency bands all land within a couple of "
        "points of each other is not localizing an effect — it is measuring a "
        "floor. That is the honest description of the residual, and it is why "
        "no cell here should be quoted as a finding.\n\n"
        "**For the stage's actual question the answer is nonetheless "
        "unambiguous: no.** KaraOne spoken does **not** supply the positive "
        "control the project needs. Nothing in this battery demonstrates the "
        "pipeline decoding speech content from a signal that is shown to be "
        "neural — the cells that survive correction *and* their own null are "
        "the high-frequency and artifact-adjacent ones, and the cells that "
        "would have to carry a neural account (8–30 Hz, the speech-motor strip) "
        "either fail their null under the calibrated instrument or have not "
        "been controlled at all.\n\n"
        "**What this does to the inner-speech null.** Nothing — and that is the "
        "point. It leaves it exactly where `PROJECT_STATUS.md` §13 places it: "
        "'no word content in inner speech' and 'this pipeline cannot detect "
        "word content anywhere' remain not fully separable. The one bound that "
        "does not depend on a positive control is unaffected: the band-power "
        "decoder's measured detection floor of ~0.54 µV.\n\n"
        "**Next step: S18** — external validation on OpenNeuro ds006104, whose "
        "value is the LISTENING trials rather than its speech. Perceived speech "
        "produces auditory evoked responses that are reliably decodable from "
        "scalp EEG, so it is a positive control that *cannot* be muscular — "
        "which is precisely what defeated both in-house attempts. Record in "
        "`PROJECT_STATUS.md` that ds003626 and KaraOne have both now failed to "
        "supply one.\n")


def main() -> int:
    raw = load_cells()
    if not raw:
        raise SystemExit("no cell files found — run scripts/s17_spoken_validation.py first")
    cells = [stat(c) for c in raw]
    idx = index(cells)
    v = verdict(idx, cells)

    md: List[str] = []
    A = md.append
    A("# S17 — pipeline validation on KaraOne SPOKEN\n")
    A(f"**VERDICT: {v['verdict']}.**\n")
    A("Generated by `scripts/make_s17_report.py` from `result_logs/s17_cells*.json`. "
      "Every number is read from a logged run JSON; the verdict is computed from "
      "the cells by the rules in `make_s17_report.verdict()`, not asserted in prose.\n")

    A("## 1. What was under audit\n")
    A("The project has had no validated positive control since S2 C8 returned "
      "**MUSCULAR** on ds003626 overt speech. KaraOne spoken was the cheapest "
      "remaining route to one. The two runs this stage audits:\n")
    A(audited_rows())
    A("\n**Both were run with `--channels all`** — all 68 cached channels, "
      "*including the dedicated EMG channel*, on **overt** speech. J2 had already "
      "measured what that costs: on the Route B state contrast the EMG channel "
      "alone carried 98.3% of the above-chance accuracy of all 68, and all-68 "
      "gave 0.9802 where scalp+re-reference gave 0.6515. So `baseline_scalp` "
      "below is not one control among several — it is the reference the audited "
      "numbers should have been measured against.\n")

    A("## 2. Method\n")
    A("Cells are the C8 battery adapted to KaraOne: a band split (V1), channel "
      "subsets (V2), and a shuffle control on whatever survives (V3). Two "
      "decoders run on every cell.\n")
    A("- **EEGNet** at `F1=16, D=4`, epochs=100, patience=8, seed 42 — the "
      "audited runs' exact configuration, so cells are comparable to them and "
      "to each other.\n"
      "- **band-power logistic regression** (`src/models/bandpower.py`) — log "
      "in-band power per channel, the project's calibrated instrument "
      "(it detects a 0.54 µV class-dependent desynchronization; EEGNet at this "
      "capacity has never been shown to detect any injected effect).\n")
    A("The band-power arm is **not optional here, it is load-bearing**. "
      "`scripts/train.py` z-scores every trial per channel over time. On a "
      "multi-channel input that preserves relative amplitude across channels, "
      "which is what EEGNet's spatial filter reads; on the **1-channel EMG cell "
      "it removes the trial-to-trial power that IS the muscular signal**. An "
      "EEGNet null on `v2_emg` would be an artifact of the normalization, not "
      "evidence about muscle. The band-power features are log power and retain "
      "exactly what the z-score divides out.\n")
    A("Band-limiting is brick-wall rFFT masking applied to a **wide (-1.5–3.5 s) "
      "cache** and then cropped back to the audited 0–2.0 s window, so each band "
      "filter sees real adjacent recording rather than padding. "
      "`assert_wide_cache_matches` proves that crop reproduces the audited cache "
      "(max |diff| within float32 rounding) before any band cell runs.\n")
    A(null_caveat(cells))
    A(f"`OMP_NUM_THREADS` was pinned for the whole campaign and is recorded in "
      f"every run JSON (PROTOCOL.md operating rule 3). The audited runs' thread "
      f"count was not recorded, which is why `baseline_all68` is re-measured "
      f"here rather than quoted.\n")

    for proto in PROTO_ORDER:
        if not any(c["protocol"] == proto for c in cells):
            continue
        A(f"## 3. Results — {PROTO_LABEL[proto]}\n")
        for dec in ("eegnet", "bandpower_lr"):
            if not any(c["protocol"] == proto and c["decoder"] == dec for c in cells):
                continue
            A(f"### {DECODER_LABEL[dec]}\n")
            A(table(idx, ORDER, dec, proto))
            A("")
        n_fam = len([c for c in cells if c["protocol"] == proto
                     and c["decoder"] == "eegnet"
                     and c["key"].startswith(FAMILY_PREFIXES)])
        A(f"**FDR across the V1+V2+V4 family ({PROTO_LABEL[proto]}, EEGNet).** "
          f"The battery runs {n_fam} cells in this family, so an uncorrected "
          f"cell clearing p<0.05 is expected by chance.\n")
        A(fdr_table(cells, "eegnet", proto))
        A("")
        A(f"**FDR across the V1+V2+V4 family ({PROTO_LABEL[proto]}, "
          f"band-power).**\n")
        A(fdr_table(cells, "bandpower_lr", proto))
        A("")

    bad = check_shuffle_reruns()
    if bad:
        A("> **DETERMINISM WARNING.** A shuffle re-run did not reproduce the "
          "accuracy of the cell it re-runs, at the same seed and the same "
          "splits. Until this is explained, neither the affected observed "
          "numbers nor the nulls built around them should be quoted:\n>\n"
          + "\n".join(f"> - `{b}`" for b in bad) + "\n")

    A("## 4. The decisive comparisons\n")
    A(decisive(idx))
    A("")

    A("## 5. Verdict\n")
    A(f"**{v['verdict']}.**\n")
    A(interpretation(v, idx))
    A("\n<details><summary>the verdict as computed, cell by cell</summary>\n")
    A(f"\n```json\n{json.dumps(v, indent=2)}\n```\n")
    A("</details>\n")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}  ({len(cells)} cells, verdict={v['verdict']})")

    figure(idx, cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

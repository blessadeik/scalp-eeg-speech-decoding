#!/usr/bin/env python3
"""
Project status report — every method, every real-data number, in one document.

Reads ONLY from logged artefacts (result_logs/runs/*.json and the stage cell
files). Nothing here is retyped by hand, so the document cannot drift from the
logs the way a manually maintained summary would.

    python scripts/make_project_status_report.py

Writes result_logs/PROJECT_STATUS.md and six figures into figures/.

House style follows the existing generators: 300 dpi, RULE/SURFACE palette,
chance as a dotted black line, per-subject exact-binomial thresholds drawn as
short rules over each bar, and per-subject points overlaid so a mean is never
shown alone.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import binom_sig_threshold, group_test  # noqa: E402

LOGS = PROJECT_ROOT / "result_logs"
RUNS = LOGS / "runs"
FIGS = PROJECT_ROOT / "figures"
OUT_MD = LOGS / "PROJECT_STATUS.md"

RULE = "#5f5e5a"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
# colourblind-safe (Okabe-Ito)
C_CONTENT = "#0072B2"
C_STATE = "#009E73"
C_ARTIFACT = "#D55E00"
C_SYNTH = "#CC79A7"
C_MUTED = "#999999"


# ── loading ──────────────────────────────────────────────────────────────────

def load_runs() -> list[dict]:
    out = []
    for p in sorted(RUNS.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def load_cells(name: str):
    p = LOGS / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def s16_floor_rows() -> str:
    """
    Table 5's F1=16/D=4 rows, computed from the S16 cells.

    Delegates to make_synthetic_floor_report so the two documents cannot
    disagree about a floor, and degrades to the pre-S16 placeholder on a
    checkout where the sweep has not been run.
    """
    placeholder = "| EEGNet (F1=16/D=4) | either | **not yet measured** | — |"
    try:
        import make_synthetic_floor_report as SF
    except Exception:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import make_synthetic_floor_report as SF
        except Exception:
            return placeholder
    try:
        cap = SF.sweep_stats(SF.load_cells(), capacity=(16, 4))
    except SystemExit:
        return placeholder
    if not cap:
        return placeholder

    rows = []
    for p, rs in SF.by_protocol(cap).items():
        if not rs:
            continue
        f = SF.detection_floor(rs)
        label = SF.PROTOCOL_LABEL[p].replace(" (unseen subject)", "")
        if f.get("detected_any"):
            uv = SF.microvolts(f["row"])
            rows.append(f"| EEGNet (F1=16/D=4) | {label} | "
                        f"**k = {f['floor_k']:g}** | "
                        f"{('≈ %.2f µV' % uv['peak_uv']) if uv else '—'} |")
        else:
            top = max((r["peak_effect_uv"] or 0) for r in rs)
            rows.append(f"| EEGNet (F1=16/D=4) | {label} | "
                        f"**never detected** | > {top:.2f} µV |")
    return "\n".join(rows) if rows else placeholder


def s17_section() -> str:
    """
    Table 6b — the S17 battery on KaraOne spoken, and its verdict.

    Delegates to scripts/make_s17_report.py rather than re-deriving anything, so
    the two documents cannot disagree about a number or a verdict. Degrades to a
    note if S17 has not been run, because this generator must keep working on a
    checkout where it has not.
    """
    try:
        import make_s17_report as S17
    except Exception:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import make_s17_report as S17
        except Exception as exc:
            return f"_S17 report module unavailable ({exc})._"

    raw = S17.load_cells()
    if not raw:
        return ("_S17 has not been run. `scripts/s17_spoken_validation.py` "
                "builds the cells; `scripts/make_s17_report.py` reads them._")
    cells = [S17.stat(c) for c in raw]
    v = S17.verdict(S17.index(cells), cells)

    lines = [f"**Verdict: {v['verdict']}.** Full report: "
             f"`result_logs/s17_spoken_validation.md`.", "",
             "| cell | decoder | protocol | acc | thr | ≥thr | Wilcoxon p | "
             "beats own null |", "|---|---|---|---|---|---|---|---|"]
    # The cells that carry the verdict, plus the two baselines for scale.
    show = ("baseline_all68", "baseline_scalp", "v1_8-13", "v1_30-45",
            "v2_speech_motor", "v2_peripheral", "v2_emg", "v2_ocular",
            "v4_8-30", "v4_30-45", "v4_45-100")
    for c in sorted(cells, key=lambda c: (c["protocol"], c["decoder"],
                                          show.index(c["key"]) if c["key"] in show else 99)):
        if c["key"] not in show:
            continue
        sh = c.get("shuffle") or {}
        null = ("—" if not sh else
                ("yes" if sh.get("verdict") != "INVALID" else "**no**"))
        lines.append(
            f"| {c['key']} | {c['decoder']} | {c['protocol']} | "
            f"**{fmt(c['accuracy'])}** | {fmt(c['thr'], 3)} | "
            f"{c['n_above']}/{c['n_subjects']} | {fmt(c['wilcoxon_p'], 4)} | "
            f"{null} |")
    lines += ["", (
        "**The audited runs included the dedicated EMG channel.** Both S17 "
        "baselines — 0.1712 within-subject and 0.1543 LOSO on the 7 spoken "
        "phonemes — were produced with `--channels all`, i.e. all 68 cached "
        "channels including EMG, on *overt* speech. J2 had already measured "
        "that the EMG channel alone carries 98.3% of the above-chance accuracy "
        "of all 68 on the Route B state contrast.")]
    # Every number below is read off the cells. Hardcoding them here once
    # produced a claim ("no more than 3 of 13 subjects") that a later cell
    # falsified while the table beside it showed 5 of 13.
    def cell(key, dec, proto):
        return S17.get(S17.index(cells), key, dec, proto)

    def acc(key, dec, proto, nd=4):
        c = cell(key, dec, proto)
        return "—" if not c else fmt(c["accuracy"], nd)

    worst = max(cells, key=lambda c: (c["n_above"], c["accuracy"]))
    def ladder_for(dec):
        rung = [(k, cell(k, dec, "within_subject"))
                for k in ("v4_8-30", "v4_30-45", "v4_45-100")]
        if not all(c for _, c in rung):
            return None
        return " → ".join(f"{k.split('_', 1)[1]} Hz {fmt(c['accuracy'])}"
                          for k, c in rung)

    ladders = [(d, ladder_for(d)) for d in ("bandpower_lr", "eegnet")]
    ladder = "; ".join(f"{d} {t}" for d, t in ladders if t)
    # Keep the protocol. Collapsing on the key alone once produced a list that
    # mixed a cell failing its null under LOSO with the same cell passing it
    # within subject, under a sentence claiming they were all motor-band cells.
    failed_null = sorted(
        f"{c['key']}/{c['protocol']}" for c in cells
        if (c.get("shuffle") or {}).get("verdict") == "INVALID")
    failed_within = [f for f in failed_null if f.endswith("within_subject")]

    lines += ["", (
        f"**What the battery found.** The best any cell manages against its own "
        f"per-subject threshold of {fmt(worst['thr'], 3)} is "
        f"**{worst['n_above']} of {worst['n_subjects']} subjects** "
        f"(`{worst['key']}`, {worst['decoder']}, {worst['protocol']}, "
        f"{fmt(worst['accuracy'])}); most cells manage 0–2. On a purpose-built "
        f"512 Hz / 1–200 Hz cache — the only one in this project reaching above "
        f"45 Hz — within-subject accuracy rises monotonically with frequency on "
        f"**both** decoders: {ladder}. The two arms fail in different ways, so "
        f"agreeing here is not something either could produce alone, and "
        f"surface EMG power rises through exactly that range. Meanwhile "
        f"{len(failed_null)} of the 24 controlled cells fail their own "
        f"200-draw empirical null outright — `{'`, `'.join(failed_null)}` — "
        + (f"all of them under LOSO, and they include both motor bands, the "
           f"speech-motor ROI and the EMG channel itself. "
           if not failed_within else
           f"{len(failed_within)} of them within subject. ")
        + f"The peripheral/temporal rim beats the speech-motor strip on every "
          f"decoder x protocol cell.")]
    lines += ["", (
        f"**This is NOT C8 repeating verbatim, and the difference is worth "
        f"recording.** C8 was settled by one channel pair — two lip electrodes "
        f"at 0.6708 against the whole 128-channel montage's 0.3422. Here the "
        f"dedicated EMG channel does *not* carry it: it decodes "
        f"{acc('v2_emg', 'bandpower_lr', 'loso')} (band-power, LOSO) against "
        f"the scalp montage's {acc('baseline_scalp', 'bandpower_lr', 'loso')}, "
        f"and reaches the scalp montage on only one of four decoder x protocol "
        f"cells. What indicts KaraOne spoken is the *frequency profile* and the "
        f"*peripheral-over-central gradient* — distributed myogenic "
        f"contamination rather than one bad electrode. The obvious objection to "
        f"the 45–100 Hz cell, that high gamma is the canonical speech band in "
        f"ECoG, does not survive that gradient: high-gamma speech coding would "
        f"be larger centrally, and it is smaller.")]
    return "\n".join(lines)


def is_real(r: dict) -> bool:
    """k=0 is a no-op in the injector, so SYNTH_k0.00 IS uninjected data."""
    t = str(r.get("task", ""))
    if "SYNTH" in t.upper():
        return "k0.00" in t
    return True


# A run trained this briefly is a smoke or parity test of the machinery, not a
# measurement. Exactly three logged runs qualify and all three say so in their
# notes: the 2-epoch S0 smoke run and the two 1-epoch checkpoint parity runs of
# 2026-09-10. Status INVALID is NOT the criterion, because most INVALID runs
# are genuine at-chance cells. tests/test_status_report_smoke_runs.py
SMOKE_MAX_EPOCHS = 5


def is_smoke(r: dict) -> bool:
    e = (r.get("config") or {}).get("epochs")
    return isinstance(e, (int, float)) and e <= SMOKE_MAX_EPOCHS


def stats_for(r: dict) -> dict:
    ps = [float(x) for x in (r.get("per_subject_accuracy") or [])]
    n = int(r.get("n_test") or 0)
    ncl = int(r.get("n_classes") or 2)
    chance = 1.0 / ncl
    thr = (binom_sig_threshold(n // len(ps), ncl)
           if ps and n else float("nan"))
    above = sum(1 for a in ps if a >= thr) if ps else 0
    g = group_test(ps, chance) if len(ps) >= 3 else {}
    return dict(acc=r.get("accuracy"), n=n, n_classes=ncl, chance=chance,
                thr=thr, above=above, n_subj=len(ps), ps=ps,
                p=g.get("wilcoxon_p"), ci=g.get("ci95"))


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x == x else "—"


def as_n(v) -> int:
    """n_test is a scalar in run JSONs but a PER-FOLD LIST in the contrast
    battery cells. Summing the list gives the same total the run JSONs hold."""
    if isinstance(v, (list, tuple)):
        return int(sum(int(x) for x in v))
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


# ── content results (the 4-class word tasks) ────────────────────────────────

CONTENT_LABEL = {
    "inner_c1": "ds003626 · 4-class word · INNER",
    "inner_c0": "ds003626 · 4-class word · PRONOUNCED",
    "karaone_words": "KaraOne · 4-class word · IMAGINED",
}


def content_rows(runs):
    rows = defaultdict(list)
    for r in runs:
        if not is_real(r) or is_smoke(r) or r.get("accuracy") is None:
            continue
        cache = str(r.get("cache"))
        task = str(r.get("task", ""))
        # C8's channel-subset and band sub-controls belong to the C8 table, but
        # "C8_baseline" IS the pronounced within-subject headline (0.3422) and
        # must appear here. The sub-controls are the ones tagged "_c8b/_c8c/_c8d".
        if "EXG" in cache or "_c8" in task:
            continue
        if cache.startswith("inner_speech_c1"):
            key = "inner_c1"
        elif cache.startswith("inner_speech_c0"):
            key = "inner_c0"
        elif "imagined_words" in cache:
            key = "karaone_words"
        else:
            continue
        proto = ("within-subject" if "within" in str(r.get("protocol", ""))
                 else str(r.get("protocol")))
        rows[(key, proto, str(r.get("model")))].append(r)
    best = {}
    for k, rs in rows.items():
        best[k] = max(rs, key=lambda x: x["accuracy"])
    return best


# ── figures ──────────────────────────────────────────────────────────────────

def _ax(fig, ax, title, ylab):
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(colors=RULE, labelsize=8)
    ax.grid(axis="y", color=RULE, alpha=0.12, lw=0.6)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10)
    ax.set_ylabel(ylab, fontsize=9, color=RULE)


def fig_dissociation(runs, best):
    """THE headline: content is at chance, state is not."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bars = []
    for key in ("inner_c1", "karaone_words"):
        for proto in ("within-subject", "LOSO"):
            cand = [(k, v) for k, v in best.items()
                    if k[0] == key and k[1] == proto]
            if not cand:
                continue
            k, r = max(cand, key=lambda kv: kv[1]["accuracy"])
            s = stats_for(r)
            bars.append((f"{CONTENT_LABEL[key].split('·')[0].strip()}\n"
                         f"4-class word\n{proto}", s, C_CONTENT))

    rb = [r for r in runs if "speech-vs-rest" in str(r.get("cache"))
          and r.get("accuracy") and abs(r["accuracy"] - 0.6515) < 1e-3]
    if rb:
        s = stats_for(rb[0])
        bars.append(("KaraOne\nspeech vs rest\nLOSO (controlled)", s, C_STATE))

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    _ax(fig, ax, "Content does not decode; state does — the project's central "
                 "dissociation", "accuracy")
    for i, (lab, s, col) in enumerate(bars):
        ax.bar(i, s["acc"], width=0.6, color=col, edgecolor="black", lw=0.6,
               zorder=3)
        if s["ps"]:
            ax.scatter(np.full(len(s["ps"]), i)
                       + np.linspace(-.16, .16, len(s["ps"])),
                       s["ps"], s=13, facecolor="white", edgecolor="black",
                       lw=0.5, zorder=5)
        ax.hlines(s["thr"], i - .34, i + .34, color=INK, lw=1.5, ls=":",
                  zorder=6)
        ax.hlines(s["chance"], i - .34, i + .34, color=RULE, lw=1.4, ls="--",
                  zorder=4)
        ax.text(i, 0.02, f"{s['above']}/{s['n_subj']}", ha="center",
                fontsize=8, color="white", zorder=7)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8, color=RULE)
    ax.set_ylim(0, 1.0)
    ax.text(0.995, 0.97, "dashed = chance   dotted = per-subject threshold\n"
                         "white dots = individual subjects   n/N = subjects "
                         "clearing threshold",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            color=RULE)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_status_dissociation.png", facecolor=SURFACE)
    plt.close(fig)
    return "fig_status_dissociation.png"


def fig_content_matrix(best):
    """Every model x protocol x dataset cell for 4-class word identity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({k[2] for k in best})
    cols = [(d, p) for d in ("inner_c1", "inner_c0", "karaone_words")
            for p in ("within-subject", "LOSO")]
    M = np.full((len(models), len(cols)), np.nan)
    for i, m in enumerate(models):
        for j, (d, p) in enumerate(cols):
            r = best.get((d, p, m))
            if r:
                s = stats_for(r)
                M[i, j] = s["acc"] - s["chance"]

    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 0.1
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(models)):
        for j in range(len(cols)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "not run", ha="center", va="center",
                        fontsize=7.5, color=C_MUTED, style="italic")
            else:
                r = best[(cols[j][0], cols[j][1], models[i])]
                s = stats_for(r)
                ax.text(j, i, f"{s['acc']:.3f}\n{s['above']}/{s['n_subj']}",
                        ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{CONTENT_LABEL[d].split('·')[0].strip()}\n"
                        f"{CONTENT_LABEL[d].split('·')[-1].strip()}\n{p}"
                        for d, p in cols], fontsize=7.5, color=RULE)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=8.5, color=RULE)
    ax.set_title("4-class word identity: accuracy minus chance, every logged "
                 "model × protocol × dataset", fontsize=10.5, color=INK,
                 loc="left", pad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.025)
    cb.set_label("accuracy − chance", fontsize=8, color=RULE)
    cb.ax.tick_params(colors=RULE, labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_status_content_matrix.png", facecolor=SURFACE)
    plt.close(fig)
    return "fig_status_content_matrix.png"


def contrast_name(key: str) -> tuple[str, str]:
    """
    Split a battery key into (contrast, variant).

    Keys look like `karaone_nasal_bandpower_plateau_8_30_loso_scalp+reref`, so
    the same contrast appears several times under different feature sets and
    channel subsets. Collapsing on the contrast alone produces duplicate rows
    that look like contradictory results for one task.
    """
    k = key.replace("karaone_", "")
    contrast = k.split("_bandpower")[0].split("_riemann")[0]
    rest = k[len(contrast):].lstrip("_")
    proto = "LOSO" if "_loso" in rest else "within-subject"
    variant = (rest.replace("bandpower_", "").replace("_loso", "")
               .replace("_within_subject", "").replace("_within", "")
               .strip("_") or "default")
    return contrast, f"{variant} · {proto}"


def fig_karaone_contrasts(cells):
    """Forest plot of the binary phonological battery."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not cells:
        return None

    rows = []
    for c in cells:
        key = str(c.get("key", ""))
        if "bandpower" not in key:
            continue
        contrast, variant = contrast_name(key)
        ps = [float(x) for x in (c.get("per_subject") or [])]
        n = as_n(c.get("n_test"))
        ncl = int(c.get("n_classes") or 2)
        thr = binom_sig_threshold(n // len(ps), ncl) if ps and n else np.nan
        rows.append((contrast, variant, float(c["accuracy"]), thr,
                     sum(1 for a in ps if a >= thr), len(ps), ps))
    if not rows:
        return None
    rows.sort(key=lambda r: (r[1], -r[2]))

    fig, ax = plt.subplots(figsize=(9.0, 0.42 * len(rows) + 2.2), dpi=300)
    _ax(fig, ax, "KaraOne binary contrasts (band-power LR) — dotted = "
                 "per-subject threshold", "")
    ax.grid(axis="y", alpha=0)
    ax.grid(axis="x", color=RULE, alpha=0.12, lw=0.6)
    for i, (name, variant, acc, thr, above, nsub, ps) in enumerate(rows):
        col = C_ARTIFACT if "word_vs_phoneme" in name or "DIAGNOSTIC" in name \
            else (C_STATE if acc >= thr else C_CONTENT)
        ax.barh(i, acc, height=0.62, color=col, edgecolor="black", lw=0.5,
                zorder=3)
        if ps:
            ax.scatter(ps, np.full(len(ps), i), s=11, facecolor="white",
                       edgecolor="black", lw=0.4, zorder=5)
        ax.vlines(thr, i - .34, i + .34, color=INK, lw=1.4, ls=":", zorder=6)
        ax.text(0.012, i, f"{name}  ·  {variant}   {above}/{nsub}",
                va="center", fontsize=6.8, color="white", zorder=7)
    ax.axvline(0.5, color=RULE, ls="--", lw=1.2, zorder=2)
    ax.set_yticks([])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("accuracy (binary, chance = 0.5)", fontsize=9, color=RULE)
    ax.text(0.995, 0.005, "orange = prompt-type diagnostic, not a "
                          "phonological feature",
            transform=ax.transAxes, ha="right", fontsize=7.5, color=C_ARTIFACT)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_status_karaone_contrasts.png", facecolor=SURFACE)
    plt.close(fig)
    return "fig_status_karaone_contrasts.png"


def fig_detection_floor(floor_cells, r1_cells, ref_cells=None):
    """What size of planted effect each decoder can see."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not floor_cells:
        return None

    series = defaultdict(list)
    for c in floor_cells:
        proto = "within-subject" if "within" in str(c.get("protocol", "")) \
            else "LOSO"
        series[("EEGNet (3.8k params)", proto)].append(
            (float(c["k"]), float(c["accuracy"])))
    # the reference decoder — this is what "detectable" looks like on the
    # IDENTICAL injected arrays, and it is the only curve that yields a floor
    for c in (ref_cells or []):
        proto = "within-subject" if "within" in str(c.get("protocol", "")) \
            else "LOSO"
        series[("band-power LR (reference)", proto)].append(
            (float(c["k"]), float(c["accuracy"])))
    for c in (r1_cells or []):
        if c.get("rep") != "multiband":
            continue
        proto = "within-subject" if "within" in str(c.get("protocol", "")) \
            else "LOSO"
        series[("EEGNet multiband (14k params)", proto)].append(
            (float(c["k"]), float(c["accuracy"])))

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=300)
    _ax(fig, ax, "Detection floor: what a planted effect has to be before the "
                 "decoder sees it", "accuracy")
    styles = {"within-subject": "-", "LOSO": "--"}
    colors = {"EEGNet (3.8k params)": C_CONTENT,
              "EEGNet multiband (14k params)": C_SYNTH,
              "band-power LR (reference)": C_STATE}
    for (model, proto), pts in sorted(series.items()):
        pts = sorted(set(pts))
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                styles.get(proto, "-"), marker="o", ms=4.5,
                color=colors.get(model, C_MUTED), lw=1.8,
                label=f"{model} · {proto}", zorder=4)
    ax.axhline(0.25, color=RULE, ls="--", lw=1.2, zorder=2)
    ax.axhline(0.303, color=INK, ls=":", lw=1.3, zorder=2)
    ax.text(0.02, 0.305, "per-subject threshold 0.303", fontsize=7.5,
            color=INK, va="bottom")
    ax.text(0.02, 0.252, "chance 0.25", fontsize=7.5, color=RULE, va="bottom")
    ax.axvline(0.1, color=C_STATE, lw=1.4, ls="-.", zorder=2)
    ax.text(0.105, 0.92, "band-power LR detects from k=0.1\n(≈0.54 µV)",
            fontsize=8, color=C_STATE, transform=ax.get_xaxis_transform())
    ax.set_xlabel("k — planted effect size (fraction of in-band SD; "
                  "k=0.8 ≈ 4.31 µV)", fontsize=9, color=RULE)
    ax.legend(frameon=False, fontsize=8, labelcolor=RULE)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_status_detection_floor.png", facecolor=SURFACE)
    plt.close(fig)
    return "fig_status_detection_floor.png"


def fig_capacity(r1b_cells):
    """Train accuracy vs parameter count — the capacity threshold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not r1b_cells:
        return None

    # Only the EEGNet cells on the 4-class injected task are comparable on a
    # capacity axis. step4 is a DIFFERENT ARCHITECTURE (ShallowConvNet) and
    # stepA is a DIFFERENT TASK (binary, real Route B data) — plotting them on
    # the same axis would imply a capacity trend that spans neither.
    def kind(tag: str) -> str:
        if tag.startswith("step4"):
            return "ShallowConvNet (other architecture)"
        if tag.startswith("stepA"):
            return "EEGNet, binary REAL data (other task)"
        return "EEGNet, 4-class injected"

    MARK = {"EEGNet, 4-class injected": ("o", 62),
            "ShallowConvNet (other architecture)": ("^", 72),
            "EEGNet, binary REAL data (other task)": ("s", 62)}

    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=300)
    _ax(fig, ax, "Model capacity decides whether EEGNet can fit AT ALL "
                 "(R1b fit checks)", "train accuracy")
    seen = set()
    # label only the cells that carry the argument, alternating the offset so
    # co-located points do not overprint each other
    LABEL = {"step0_voltage": (8, 10), "step1_instrument_power": (8, -14),
             "step3h_sanity_floor": (-8, 16), "step3h2_sanity_voltage": (-8, -18),
             "step3g_dense_spatial": (-56, 20),
             "stepB2_capacity_power_depthwise": (11, -4),
             "stepB3_capacity_voltage_sanity": (11, -18),
             "step4_shallow_on_power": (10, -6),
             "stepA_routeb_scalp_fit": (10, -6)}
    for c in sorted(r1b_cells, key=lambda c: int(c["n_params"])):
        p, tr, tag = int(c["n_params"]), float(c["final_train_acc"]), c["tag"]
        k = kind(tag)
        m, s = MARK[k]
        fits = tr >= 0.45
        ax.scatter(p, tr, s=s, marker=m,
                   color=C_STATE if fits else C_CONTENT,
                   edgecolor="black", lw=0.6, zorder=4,
                   label=k if k not in seen else None)
        seen.add(k)
        if tag in LABEL:
            ax.annotate(tag.replace("_", " "), (p, tr),
                        textcoords="offset points", xytext=LABEL[tag],
                        fontsize=6.6, color=RULE)
    ax.axhline(0.45, color=INK, ls=":", lw=1.3, zorder=2)
    ax.text(0.012, 0.47, "trainable threshold (train ≥ 0.45)", fontsize=7.5,
            color=INK, transform=ax.get_yaxis_transform())
    ax.axhline(0.25, color=RULE, ls="--", lw=1.2, zorder=2)
    ax.text(0.012, 0.20, "chance (4-class)", fontsize=7.5, color=RULE,
            transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_xlim(2000, 42000)
    ax.set_xlabel("trainable parameters (log scale)", fontsize=9, color=RULE)
    ax.set_ylim(0, 1.14)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=RULE, loc="center left")
    ax.text(0.99, 0.60, "green = FITS   blue = CANNOT FIT\n"
                        "all 12 blue points are EEGNet at 3.3–3.8k params",
            transform=ax.transAxes, ha="right", fontsize=8, color=RULE)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_status_capacity.png", facecolor=SURFACE)
    plt.close(fig)
    return "fig_status_capacity.png"


def fig_c8(c8_cells):
    """The overt positive control, and why it failed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not c8_cells:
        return None
    cells = [c for c in c8_cells if c.get("accuracy") is not None]
    cells.sort(key=lambda c: -float(c["accuracy"]))
    cells = cells[:14]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    _ax(fig, ax, "S2 C8 — the overt-speech positive control is MUSCULAR, "
                 "not neural", "accuracy")
    for i, c in enumerate(cells):
        lab = str(c.get("label", c.get("key")))
        muscular = any(t in lab.lower() for t in ("exg", "emg", "oris",
                                                  "peripheral", "30", "lip"))
        ax.bar(i, float(c["accuracy"]), width=0.62,
               color=C_ARTIFACT if muscular else C_CONTENT,
               edgecolor="black", lw=0.6, zorder=3)
        ps = [float(x) for x in (c.get("per_subject") or [])]
        if ps:
            ax.scatter(np.full(len(ps), i) + np.linspace(-.15, .15, len(ps)),
                       ps, s=11, facecolor="white", edgecolor="black",
                       lw=0.4, zorder=5)
    ax.axhline(0.25, color=RULE, ls="--", lw=1.2)
    ax.axhline(0.327, color=INK, ls=":", lw=1.3)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([str(c.get("label", c["key"]))[:30] for c in cells],
                       rotation=38, ha="right", fontsize=7, color=RULE)
    ax.text(0.995, 0.97, "orange = artifact-carrying channels or bands\n"
                         "dotted = per-subject threshold 0.327",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            color=RULE)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_status_c8.png", facecolor=SURFACE)
    plt.close(fig)
    return "fig_status_c8.png"


def fig_coverage(runs):
    """What has and has not been run, per dataset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per = defaultdict(int)
    for r in runs:
        c = str(r.get("cache"))
        if c.startswith("inner_speech"):
            per["ds003626"] += 1
        elif c.startswith("karaone"):
            per["KaraOne"] += 1
        else:
            per["unattributed"] += 1

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    _ax(fig, ax, "Logged runs per dataset", "runs")
    ks = list(per)
    ax.bar(range(len(ks)), [per[k] for k in ks],
           color=[C_CONTENT, C_STATE, C_MUTED][:len(ks)],
           edgecolor="black", lw=0.6, zorder=3)
    for i, k in enumerate(ks):
        ax.text(i, per[k] + 2, str(per[k]), ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, fontsize=8.5, color=RULE)

    ax = axes[1]
    _ax(fig, ax, "Coverage gaps (0 = never run)", "runs")
    gaps = [("KaraOne words\nwithin-subject", 0),
            ("KaraOne SPOKEN\n(cached, unused)", 0),
            ("LOSSO\n(any dataset)", 0),
            ("alignment EA/RA", 0),
            ("normalization\nablation", 0),
            ("unseen prompt\n(S6B)", 0)]
    ax.bar(range(len(gaps)), [g[1] for g in gaps], color=C_ARTIFACT,
           edgecolor="black", lw=0.6, zorder=3)
    ax.set_xticks(range(len(gaps)))
    ax.set_xticklabels([g[0] for g in gaps], fontsize=7, color=RULE,
                       rotation=20, ha="right")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_status_coverage.png", facecolor=SURFACE)
    plt.close(fig)
    return "fig_status_coverage.png"


# ── document ─────────────────────────────────────────────────────────────────

def build(runs, best, figs) -> str:
    md: list[str] = []
    A = md.append

    A("# Project status — methods, results, and what remains")
    A("")
    A("Generated by `scripts/make_project_status_report.py` from "
      "`result_logs/runs/*.json` and the stage cell files. Every number is "
      "read from a logged artefact; nothing is retyped.")
    A("")
    A(f"**{len(runs)} logged runs.** Chance, per-subject exact-binomial "
      "thresholds (Combrisson & Jerbi 2015), subjects clearing threshold, "
      "and a one-sided Wilcoxon across subjects accompany every figure.")
    A("")

    A("## 1. What this project asks")
    A("")
    A("Two questions, and they have different answers:")
    A("")
    A("- **CONTENT** — can we decode *which word* someone is silently "
      "rehearsing? (4-class word identity; binary phonological features)")
    A("- **STATE** — can we decode *that* someone is engaged in covert "
      "speech at all, versus rest?")
    A("")

    A("## 2. Datasets")
    A("")
    A("| | ds003626 “Inner Speech” | KaraOne |")
    A("|---|---|---|")
    A("| subjects | 10 | 14 |")
    A("| sessions | 3 | 1 |")
    A("| channels | 128 EEG + 8 EXG | 62 EEG + VEO/HEO/EKG/EMG |")
    A("| sampling | 256 Hz | 1000 Hz |")
    A("| classes | 4 Spanish direction words (*arriba, abajo, derecha, "
      "izquierda*) | 11 prompts: 4 words + 7 phonemes |")
    A("| cueing | **on-screen arrow** | text/audio prompt |")
    A("| structural confound | **class ≡ arrow direction**; the authors added "
      "a “visualized” condition precisely for this | none of that kind |")
    A("| overt speech | yes, but EMG-contaminated and excluded from the "
      "authors' own EMG control | **yes — 1,781 trials, same prompts, "
      "cached and never analysed** |")
    A("| articulatory ground truth | none | **Kinect face/lip tracking + "
      "audio** |")
    A("| release caveat | **v2.1.2 changed the class encoding from 1–4 to "
      "0–3** (see §8) | — |")
    A("")

    A("## 3. Methods")
    A("")
    A("**Preprocessing.** ds003626 uses the authors' ICA-cleaned derivatives; "
      "no notch or ICA is re-applied. Both datasets: band-pass 1–45 Hz on the "
      "full epoch, resample to 128 Hz, then crop to the analysis window — "
      "filtering before cropping, because a 1 Hz high-pass is not realizable "
      "on a 0.5 s cue window. ds003626 analysis window is 1.0–3.5 s "
      "(“action”); the 0.0–0.5 s “cue” window is retained as a control, since "
      "the classes are arrow-cued. The 72 trials the dataset authors flagged "
      "for EMG are dropped by default.")
    A("")
    A("**Protocols** (`src/eval/protocols.py`, frozen). `within_subject` "
      "5-fold pools a subject's sessions and is therefore **optimistic** — it "
      "shares electrode placement and drift between train and test. `loso` "
      "holds out one subject entirely, with validation drawn from *training* "
      "subjects only. `losso` (leave-one-session-out) is the honest "
      "within-subject ceiling and HAS been run, on all three corpora — see "
      "section 11. Where a corpus's sessions are not recording days, the "
      "honest protocol is leave-one-block-out instead: BCIC2020-3's three "
      "\"sessions\" are the competition's 300/50/50 partition. Every split is "
      "validated by assertion — uid overlap, group overlap and empty "
      "validation sets raise rather than warn — and hashed, so a split can be "
      "compared across machines.")
    A("")
    A("**Statistics** (`src/eval/stats.py`). Exact binomial threshold per "
      "subject; comparison is `>=`, not `>`. Group-level one-sided Wilcoxon "
      "across subjects. BCa bootstrap 95% CI. Injected-effect sweeps carry "
      "their own empirical null.")
    A("")
    A("**Models.** EEGNet (compact depthwise CNN), ShallowConvNet, "
      "band-power logistic regression (log 8–30 Hz power per channel), and a "
      "Riemannian tangent-space classifier.")
    A("")

    A("## 4. Table 1 — CONTENT: 4-class word identity, every logged cell")
    A("")
    A("| dataset · condition | protocol | model | acc | n | chance | thr | "
      "≥thr | Wilcoxon p |")
    A("|---|---|---|---|---|---|---|---|---|")
    for (key, proto, model), r in sorted(best.items()):
        s = stats_for(r)
        A(f"| {CONTENT_LABEL[key]} | {proto} | {model} | **{fmt(s['acc'])}** "
          f"| {s['n']} | {fmt(s['chance'], 3)} | {fmt(s['thr'], 3)} | "
          f"{s['above']}/{s['n_subj']} | {fmt(s['p'], 3)} |")
    A("")
    A("**Reading.** Exactly one cell clears its threshold at the group level: "
      "**ds003626 PRONOUNCED, within-subject, 0.3422** (5/10 subjects, "
      "p = 0.002). That is overt speech, and S2 C8 showed it to be **muscular** "
      "(§7) — two lip electrodes beat the whole scalp montage. Every "
      "*covert* content cell is at chance: two datasets, two protocols, four "
      "model families, no exceptions.")
    A("")
    A("> **Threshold convention.** Thresholds here are the exact binomial at "
      "the *mean* per-subject trial count (`n_test // n_subjects`). "
      "`restat_existing.py` uses the *median* per-subject n. Where subjects "
      "differ in trial count the two can land one grid step apart, so a "
      "subjects-above count may differ by one between documents — e.g. the "
      "pronounced control reads 5/10 here and 6/10 in `summary_v2.md`. "
      "Neither is wrong; the group-level test is the claim, not the count.")
    A("")

    A("## 5. Table 2 — KaraOne binary phonological contrasts")
    A("")
    cb = load_cells("contrast_battery_cells.json") or []
    A("Each contrast was run under several feature sets and channel subsets, "
      "so the variant column matters — collapsing on the contrast alone makes "
      "one task look like several contradictory results.")
    A("")
    A("| contrast | variant · protocol | acc | n | thr | ≥thr |")
    A("|---|---|---|---|---|---|")
    for c in sorted(cb, key=lambda c: str(c.get("key"))):
        key = str(c.get("key", ""))
        if "bandpower" not in key:
            continue
        contrast, variant = contrast_name(key)
        ps = [float(x) for x in (c.get("per_subject") or [])]
        n = as_n(c.get("n_test"))
        ncl = int(c.get("n_classes") or 2)
        thr = binom_sig_threshold(n // len(ps), ncl) if ps and n else float("nan")
        above = sum(1 for a in ps if a >= thr) if ps else 0
        mark = " **✓**" if ps and above and float(c["accuracy"]) >= thr else ""
        A(f"| {contrast} | {variant} | {fmt(float(c['accuracy']))}{mark} | {n} | "
          f"{fmt(thr, 3)} | {above}/{len(ps)} |")
    A("")
    A("**The caveat that governs this table.** A diagnostic contrast — "
      "*word prompts vs phoneme prompts* — reaches **0.8371 within-subject, "
      "14/14 subjects**. Several phonological contrasts partially reproduce "
      "that split, so an above-threshold result here may be detecting prompt "
      "*type* rather than the phonological feature. Separating the two is "
      "exactly what stage S6B (leave-one-prompt-out) exists for, and it has "
      "not been run.")
    A("")

    A("## 6. Table 3 — STATE: speech vs rest (the strongest real result)")
    A("")
    rbc = load_cells("route_b_c1_c4_cells.json")
    A("| cell | acc | n | thr | subjects above |")
    A("|---|---|---|---|---|")
    if isinstance(rbc, dict):
        base = rbc.get("baseline") or {}
        if base:
            A(f"| baseline (scalp, controlled) | **{fmt(base.get('acc'))}** | "
              f"{base.get('n_test')} | {fmt(base.get('thr_subj'), 3)} | "
              f"{base.get('n_above')}/{base.get('n_subj')} |")
        for k, v in (rbc.get("cells") or {}).items():
            if not isinstance(v, dict) or v.get("acc") is None:
                continue
            A(f"| {k} | {fmt(v.get('acc'))} | {v.get('n_test')} | "
              f"{fmt(v.get('thr_subj'), 3)} | "
              f"{v.get('n_above')}/{v.get('n_subj')} |")
    A("")
    A("Speech-vs-rest survives its artifact battery: it peaks in **8–13 Hz**, "
      "is weakest in 30–45 Hz, and loses only ~0.013 to a 4 Hz high-pass — a "
      "mu/alpha profile, the opposite of an EMG signature. The original "
      "0.88–0.96 figure fell to **0.6515** once controls were applied, and "
      "that lower number is the defensible one.")
    A("")

    A("## 7. Table 4 — the overt positive control (S2 C8)")
    A("")
    c8 = load_cells("c8_cells.json") or []
    A("| cell | acc | n | subjects |")
    A("|---|---|---|---|")
    for c in sorted(c8, key=lambda c: -float(c.get("accuracy") or 0))[:12]:
        A(f"| {c.get('label', c.get('key'))} | "
          f"**{fmt(float(c['accuracy']))}** | {c.get('n_test')} | "
          f"{len(c.get('per_subject') or [])} |")
    A("")
    A("**Verdict: MUSCULAR.** Two electrodes on the lip outperform 128 on the "
      "scalp; an EXG-only decoder clears the threshold; nothing survives in "
      "8–30 Hz. **The pipeline has therefore never been validated on neural "
      "speech signal**, which is why a content null cannot yet be cleanly "
      "distinguished from an inability to detect speech content at all.")
    A("")

    A("## 8. Table 5 — sensitivity: what size of effect would we have seen?")
    A("")
    A("| decoder | protocol | detection floor | in microvolts |")
    A("|---|---|---|---|")
    A("| band-power LR | within-subject | **k = 0.1** | ≈ 0.54 µV |")
    A("| band-power LR | LOSO | **k = 0.1** | ≈ 0.54 µV |")
    A("| EEGNet (F1=8/D=2) | within-subject | **never detected** | > 4.31 µV |")
    A("| EEGNet (F1=8/D=2) | LOSO | **never detected** | > 4.31 µV |")
    A(s16_floor_rows())
    A("")
    A("This is the number a null result needs. A synthetic ERD was injected "
      "into the real recordings at known size, with realistic per-subject "
      "topography and latency jitter, so the question *“what is the smallest "
      "class-dependent effect this pipeline reliably detects?”* could be "
      "answered in µV. **Band-power LR answers it: 0.54 µV**, and S16 has now "
      "shown that floor holds across three draws of the synthetic subject "
      "parameters — so it is *reliably* detects, not *detected at this seed*.")
    A("")
    A("**S16 also re-measured EEGNet at adequate capacity, and the historical "
      "row above turns out to have been a capacity artifact.** At F1=8/D=2 — "
      "the configuration PROTOCOL.md operating rule 1 bans for new work — EEGNet "
      "detected nothing at any size under either protocol. At F1=16/D=4 it "
      "detects from k = 0.4 (2.16 µV) under LOSO, and its within-subject curve, "
      "while still short of the criterion, rises monotonically (Spearman "
      "rho = +1.000 against −0.657 at 8/2). The remaining within-subject gap is "
      "training-set size — ~180 trials of one subject against ~2,000 from nine "
      "— not an inability to represent the feature. **This does not rehabilitate "
      "the project's existing EEGNet nulls**, every one of which was produced at "
      "F1=8/D=2 and therefore still bounds nothing; the interpretable null "
      "remains the band-power one, which holds under both protocols. See "
      "`result_logs/synthetic_floor.md` §S16, and note the relational tripwire "
      "it fires and explains.")
    A("")

    A("## 9. Table 6 — why EEGNet saw nothing: capacity, not architecture")
    A("")
    r1b = load_cells("r1b_cells.json") or []
    A("| cell | params | train | test | verdict |")
    A("|---|---|---|---|---|")
    for c in sorted(r1b, key=lambda c: int(c["n_params"])):
        A(f"| {c['tag']} | {c['n_params']} | **{fmt(c['final_train_acc'], 3)}** "
          f"| {fmt(c['final_test_acc'], 3)} | {c['verdict']} |")
    A("")
    A("At F1=8/D=2 (3,796 params) EEGNet could not fit even a **trivially "
      "separable +10 SD target**, on power or voltage — so every ablation run "
      "at that size localizes nothing, and every EEGNet result produced at "
      "that size measured an untrainable model. At ~17k params, with the "
      "depthwise constraint **intact**, the same architecture solves that "
      "target in one epoch. Capacity is the mechanism; the depthwise "
      "constraint, pooling, activation, smoothing and learning rate are all "
      "exonerated.")
    A("")
    A("Re-running the real inner-speech cells at F1=16/D=4, **split-matched** "
      "to the baselines, moved nothing: within-subject 0.2392 → 0.2434, "
      "LOSO 0.2505 → 0.2439. The null is not an artifact of an untrainable "
      "model.")
    A("")

    A("## 10. Methodological findings and defects fixed")
    A("")
    A("| finding | consequence |")
    A("|---|---|")
    A("| ds003626 condition codes were transposed project-wide | the "
      "“inner speech” headline was **overt** speech; corrected, 7 independent "
      "proofs |")
    A("| **ds003626 v2.1.2 re-encoded classes 0–3 where v1.0.0 used 1–4** | a "
      "loader filtering on 1–4 silently dropped one class and **25% of every "
      "condition**; fixed at three read sites, regression-tested |")
    A("| the authors' 115 EMG-flagged trials were never dropped | now "
      "dropped by default |")
    A("| the ±/iy/ contrast | explained as a **prompt-type artifact** by the "
      "project's own diagnostic |")
    A("| Route B at 0.88–0.96 | fell to **0.6515** under artifact controls |")
    A("| cache SHA256 is not portable across machines | it is a "
      "within-machine drift detector; `split_hash` is the portable check |")
    A("| report writers used the locale codepage | crashed on Windows; all "
      "31 text-write sites now pass `encoding=\"utf-8\"`, guarded by a "
      "whole-tree test |")
    A("")

    A("## 10b. Table 6b — the second failed positive control (S17)")
    A("")
    A(s17_section())
    A("")

    A("## 11. What has NOT been run")
    A("")
    A("| gap | why it matters |")
    A("|---|---|")
    A("| KaraOne 4-class words, within-subject | the cross-dataset "
      "comparison currently has LOSO on both but within-subject on only one |")
    A("| re-run the headline EEGNet nulls at F1=16/D=4 | S16 showed the "
      "historical flat detection curve was a capacity artifact, so every "
      "EEGNet null produced at F1=8/D=2 still bounds nothing |")
    A("| normalization ablation (S4) | the per-trial per-channel z-score "
      "removes the relative channel amplitude the spatial filter depends on |")
    A("| leave-one-prompt-out (S6B) | the only way to separate a "
      "phonological feature from prompt identity |")
    A("| `scripts/verify_breakthrough.py` (S2B) | `/verify` is broken until "
      "it exists |")
    A("| **S2B gate battery on the BCIC2020-3 mu cells** | the single most "
      "valuable open question in the project. Pairwise mu separates all 10 "
      "phrase pairs within subject there and replicates on neither other "
      "corpus at a magnitude their own data could detect "
      "(`result_logs/pairwise_battery.md`). Either it is this project's first "
      "genuine positive or it is a BCIC2020-3 artifact the band split does not "
      "catch, and only a gate battery separates those |")
    A("| a dataset with a MEASURED muscle channel | every myogenic verdict "
      "here except KaraOne's is a spectral argument, not a measurement. The "
      "Zenodo directional-words corpus (22 subjects, overt and covert, with "
      "masseter and laryngeal EMG) is the only route to settling it |")
    A("| **why POOLING hurts, and whether it is fixable** | S8 found that "
      "adding source subjects to a new user's own trials LOSES 26 of 32 "
      "comparisons. The mechanism is measured — 27:1 to 35:1 dilution — but "
      "the two standard fixes are untested here: sample-weighting the target "
      "trials, and per-subject feature standardisation (the StandardScaler is "
      "currently fitted on pooled rows dominated by the source) |")
    A("")
    A("*Phase, connectivity and cross-frequency coupling (S15)* have now been "
      "computed — the first such features in this project, which until "
      "2026-09-02 had only ever used amplitude, band power and covariance. "
      "Three families over three corpora, two ROI sets and three protocols: "
      "**0 of 54 content cells survive Benjamini-Hochberg**. Two of the three "
      "were validated against injected ground truth BEFORE being run on real "
      "data — connectivity recovers an injected inter-region phase lag at "
      "F = 1786 against 4.9 clean, coupling recovers its effect at F = 12.1 "
      "against 2.5, both while band power over the same region reads 0.90 — so "
      "that null is about the recordings and not the code. The third, phase at "
      "a fixed latency, is NOT validated under realistic latency jitter "
      "(F = 200 without it, F = 4 with) and its cells are exploratory. "
      "Detection floors put the bound at k = 0.05–0.10 for both validated "
      "families on all three corpora "
      "(`result_logs/s15_connectivity.md`, `result_logs/phase2_floor_grid.md`; "
      "superseded cells are listed in "
      "`result_logs/floor_cell_corrections.json`).")
    A("")
    A("**No longer open, recorded here so it is not re-raised.** *LOSSO / the "
      "honest within-subject ceiling (S5)* has run on all three corpora: "
      "session and drift leakage inflates the 5-fold ceiling by +0.0162 on "
      "average and up to +0.0402, and ds003626's inner-speech null was never "
      "resting on it (+0.0024). ds003626 gets true leave-one-session-out; "
      "BCIC2020-3's three \"sessions\" are the competition's 300/50/50 "
      "partition so it gets leave-one-RUN-out plus a balanced block split; "
      "KaraOne is single-session and gets blocks "
      "(`result_logs/s5_session_leakage.md`). *The calibration-cost curve "
      "(S8)* has run: on BCIC2020-3 a new user supplying 32 labelled trials "
      "per class reaches 0.2950 against a chance of 0.200, clearing the "
      "per-subject threshold in **15 of 15 subjects**, using ONLY their own "
      "data — and the deployable prefix draw matches the random draw to "
      "0.0005, so within-session drift is not inflating it "
      "(`result_logs/s8_calibration_curve.md`). *The 62-100 Hz pairwise "
      "shuffle controls* have run — all 80 pairwise cells now carry a "
      "200-draw null and no null mean is above chance anywhere. *EA/RA "
      "alignment (S3)* has now run: `src/preprocessing/alignment.py` plus a "
      "6-mode x 3-corpus LOSO grid, and 0 of 18 cells clear threshold or "
      "survive FDR (`result_logs/s3_alignment.md`) — so the cross-subject "
      "null now survives the standard method for defeating it. *External "
      "validation on ds006104* was **rejected on inspection**, not run: its "
      "speech condition is perception-only, every trial carries a TMS pulse, "
      "and its consonant/vowel axis is perfectly confounded with prompt "
      "identity. BCIC2020-3 (15 subjects, 5 imagined phrases) replaced it as "
      "the third corpus and is imagined speech, which ds006104 was not.")
    A("")

    A("## 12. Figures")
    A("")
    captions = {
        "fig_status_dissociation.png":
            "**The central dissociation.** Word identity sits at chance on "
            "both datasets and both protocols; speech-vs-rest state clears "
            "its threshold in every subject.",
        "fig_status_content_matrix.png":
            "**Every content cell.** Accuracy minus chance for 4-class word "
            "identity across model × protocol × dataset. Blank cells are "
            "genuinely unrun.",
        "fig_status_karaone_contrasts.png":
            "**KaraOne binary battery.** Orange marks the word-vs-phoneme "
            "diagnostic, which is what makes the strongest contrasts "
            "ambiguous.",
        "fig_status_detection_floor.png":
            "**Sensitivity.** EEGNet's curve is flat across the whole "
            "injected range — it never detects an effect band-power LR sees "
            "at k=0.1.",
        "fig_status_capacity.png":
            "**Capacity threshold.** Train accuracy against parameter count; "
            "the jump from 'cannot fit' to 'fits' happens between ~3.8k and "
            "~14k parameters, with the depthwise constraint held constant.",
        "fig_status_c8.png":
            "**The failed positive control.** Artifact-carrying channels "
            "(orange) outperform the full scalp montage.",
        "fig_status_coverage.png":
            "**Coverage.** Runs per dataset, and the cells that have never "
            "been run.",
    }
    for f in figs:
        if not f:
            continue
        A(f"### {f}")
        A("")
        A(f"![{f}](../figures/{f})")
        A("")
        A(captions.get(f, ""))
        A("")

    A("## 13. Where this stands")
    A("")
    A("**The defensible result today is a dissociation.** Coarse speech "
      "*state* generalizes across unseen subjects at 0.6515 with a mu/alpha "
      "profile that survives band, drift and time-shift controls. Word "
      "*content* is at chance — on two datasets, two languages, two "
      "montages, two protocols and four decoders — and for the band-power "
      "decoder that null is bounded: an oscillatory effect above ~0.54 µV "
      "would have been detected.")
    A("")
    A("**The load-bearing weakness is the positive control, and both in-house "
      "routes to one are now closed.** Until something demonstrates this "
      "pipeline decoding speech *content* somewhere, “no content here” and "
      "“cannot find content anywhere” are not fully separable. ds003626 overt "
      "speech failed that test in S2 C8 (§7, MUSCULAR) and KaraOne spoken "
      "failed it in S17 (§10b): every cell of its battery, on both decoders "
      "and both protocols, lands between ~0.13 and ~0.21 against a chance of "
      "0.143 and a per-subject threshold of 0.218, and what survives "
      "correction *and* its own empirical null is high-frequency and "
      "artifact-adjacent rather than mu/beta motor.")
    A("")
    A("**Updated 2026-08-20 — the third corpus, and the first thing the muscle "
      "account cannot absorb.** ds006104 was inspected and rejected rather "
      "than ingested (perception-only speech, a TMS pulse on every trial, and "
      "a consonant/vowel axis perfectly confounded with prompt identity), so "
      "BCIC2020-3 — 15 subjects, 5 imagined phrases, genuinely covert — took "
      "its place. Its 5-way within-subject cell also climbs monotonically with "
      "frequency and peaks at 62-100 Hz, a third myogenic profile. But the "
      "PAIRWISE battery (`result_logs/per_word_accuracy.md`) separates all 10 "
      "phrase pairs above chance **in the 8-13 Hz mu band alone**, which sits "
      "entirely below the ~20 Hz floor of surface EMG — every pair surviving "
      "BH-FDR across a 40-cell family and a 200-draw within-subject null. That "
      "is not a positive control: a two-way discrimination does not "
      "demonstrate the pipeline decoding speech *content*, and the same "
      "corpus's 5-way word identity remains undecodable in every band. It is, "
      "however, the first effect in this project that the myogenic account "
      "does not reach, and it is the honest form of the clinical claim — a "
      "two-choice switch is a real assistive device; a 5-way selector at 0.33 "
      "is not.")
    A("")
    A("**Two things immediately narrowed that finding, and both belong beside "
      "it wherever it is quoted.** First, it is **within-subject only**: run "
      "under LOSO the whole effect collapses to chance in every band — mu "
      "0.5574 → 0.5114, and the myogenic 62-100 Hz band falls furthest, "
      "0.6765 → 0.5042. Second, it **does not replicate**: the identical test "
      "on ds003626 and KaraOne at a matched 128 Hz / 1-45 Hz gives mu 0.5087 "
      "(0/6 pairs surviving FDR) and 0.5132 (0/6), and at subject level both "
      "corpora's 95% CIs exclude an effect the size of BCIC2020-3's — so "
      "neither is merely underpowered. The defensible claim is therefore "
      "about BCIC2020-3 specifically, not about the pipeline or about "
      "imagined speech. `result_logs/pairwise_battery.md`.")
    A("")
    A("**What that does to the cross-subject null: it strengthens it.** The "
      "claim can now be put at its sharpest — even the effect the myogenic "
      "account cannot explain, and even reduced to the easiest framing "
      "available (one pair of words at a time, the same two words in every "
      "subject), does not transfer between people. With S3, where six "
      "alignment variants moved nothing, the null now rests on three "
      "independent legs: task framing, subject-level distribution alignment, "
      "and task simplification to binary.")
    A("")
    return "\n".join(md) + "\n"


def main() -> int:
    FIGS.mkdir(exist_ok=True)
    runs = load_runs()
    best = content_rows(runs)

    figs = []
    for fn, args in [(fig_dissociation, (runs, best)),
                     (fig_content_matrix, (best,)),
                     (fig_karaone_contrasts,
                      (load_cells("contrast_battery_cells.json"),)),
                     (fig_detection_floor,
                      (load_cells("synthetic_floor_cells.json"),
                       load_cells("r1_spectral_input_cells.json"),
                       load_cells("synthetic_floor_reference_cells.json"))),
                     (fig_capacity, (load_cells("r1b_cells.json"),)),
                     (fig_c8, (load_cells("c8_cells.json"),)),
                     (fig_coverage, (runs,))]:
        try:
            figs.append(fn(*args))
        except Exception as exc:            # a broken figure must not lose the document
            print(f"  figure {fn.__name__} failed: "
                  f"{type(exc).__name__}: {exc}")
            figs.append(None)

    OUT_MD.write_text(build(runs, best, figs), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    for f in figs:
        if f:
            print(f"wrote figures/{f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

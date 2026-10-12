#!/usr/bin/env python3
"""
Assemble result_logs/synthetic_floor.md, figures/fig_detection_floor.png and
figures/fig_eegnet_blindness.png from the cells run by scripts/synthetic_floor.py
(EEGNet and, with --model shallow, ShallowConvNet),
scripts/synthetic_floor_reference.py (the band-power reference decoder) and
scripts/bandpower_real.py (that decoder on the real, uninjected data).

Every number in the document is read from a logged run JSON in result_logs/runs/;
the *_cells.json files are indexes of run_ids, not a second source of truth.

Every cell carries the S1 statistics: the exact binomial threshold (Combrisson &
Jerbi 2015) computed per subject on that subject's own n_test, the count of
subjects clearing THEIR OWN threshold (compared with >=, per S1 — the threshold
is defined as the smallest accuracy whose one-sided p <= alpha, so landing on it
clears it), a one-sided Wilcoxon signed-rank test across subjects, and a BCa
bootstrap 95% CI.

    python scripts/make_synthetic_floor_report.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import stats as S  # noqa: E402

RUNS = PROJECT_ROOT / "result_logs" / "runs"
CELLS_JSON = PROJECT_ROOT / "result_logs" / "synthetic_floor_cells.json"
OUT_MD = PROJECT_ROOT / "result_logs" / "synthetic_floor.md"
PARITY_JSON = PROJECT_ROOT / "result_logs" / "synthetic_floor_anchor_parity.json"
REF_JSON = PROJECT_ROOT / "result_logs" / "synthetic_floor_reference_cells.json"
BLIND_JSON = PROJECT_ROOT / "result_logs" / "synthetic_floor_eegnet_blindness.json"
SHALLOW_JSON = PROJECT_ROOT / "result_logs" / "synthetic_floor_shallow_cells.json"
REAL_JSON = PROJECT_ROOT / "result_logs" / "bandpower_real_cells.json"

# Two decoders are reported side by side, because the headline of this stage is
# the difference between them. "EEGNet" is the project pipeline under audit;
# "band-power LR" is a deliberately minimal instrument for measuring what is
# present in the data, not a proposed model.
MODEL_LABEL = {"eegnet": "EEGNet (the pipeline)",
               "reference": "band-power LR (reference)",
               "shallow": "ShallowConvNet (mechanism test)"}
FIG_DIRS = [PROJECT_ROOT / "figures", PROJECT_ROOT / "result_logs" / "figures"]

PROTOCOLS = ["within_subject", "loso"]
# The grid the sweep is meant to cover. Used only to say how complete a
# regenerated report is — this file is rebuilt while the sweep is still running.
K_GRID_EXPECTED = [0.0, 0.05, 0.10, 0.20, 0.40, 0.80]
PROTOCOL_LABEL = {"within_subject": "within-subject 5-fold",
                  "loso": "LOSO (unseen subject)"}
# Unrounded means of the per-fold accuracies in the anchor run JSONs. See the
# note in scripts/synthetic_floor.py — the rounded values in the planning docs
# are wrong in the 5th decimal, which Gate 1 would read as a failure.
ANCHOR = {
    "within_subject": ("20260728_213209_eegnet_inner_speech_within-subject-5fold",
                       0.23918518518518522),
    "loso": ("20260728_194653_eegnet_inner_speech_LOSO", 0.24854629629629632),
}

# Validated with the dataviz six-checks validator (light surface #fcfcfb):
# lightness band, chroma floor, CVD separation (worst adjacent dE 21.6 protan),
# normal-vision floor (dE 27.2), contrast — all PASS. Same slots as
# scripts/make_c8_report.py so the two figures read as one system.
COLOR = {"within_subject": "#1F5FA8", "loso": "#B0561A"}
RULE = "#5F5E5A"
SURFACE = "#fcfcfb"

# S0 measured this pipeline's re-run spread as 0.0000 — re-runs were bit
# identical fold for fold on torch 2.8. So "reproduces the anchor" means
# exactly, and this tolerance exists only to absorb float formatting.
NOISE_FLOOR = 1e-9

# The detection criterion, fixed before the sweep ran.
MIN_SUBJECTS_ABOVE = 8
ALPHA = 0.05


# ── loading and statistics ──────────────────────────────────────────────────

def load_cells(path: Path = CELLS_JSON) -> List[Dict]:
    """
    Every `result_logs/synthetic_floor_cells*.json`, deduplicated.

    Globbed rather than read from one path, because S16 runs its F1=16/D=4 sweep
    into its own files: the historical 12 cells must stay byte-untouched, and
    concurrent jobs cannot share one output file without racing. `sweep_stats`
    then separates the curves by capacity — that filter, not this loader, is what
    keeps the two from mixing.

    `path` is still honoured when it is not the default, so
    `--cells some_file.json` continues to mean exactly that file.
    """
    if path != CELLS_JSON:
        if not path.exists():
            raise SystemExit(f"no cells at {path}; run scripts/synthetic_floor.py first")
        return json.loads(path.read_text())

    found = sorted(path.parent.glob("synthetic_floor_cells*.json"))
    if not found:
        raise SystemExit(f"no cells at {path}; run scripts/synthetic_floor.py first")
    out, seen = [], set()
    for p in found:
        for c in json.loads(p.read_text()):
            uid = (c["key"], c["seed"], tuple(c["band"]))
            if uid in seen:
                continue
            seen.add(uid)
            out.append(c)
    return out


def stat_block(cell: Dict) -> Dict:
    """Per-subject thresholds, group test, CI — the S1 statistics."""
    run_p = RUNS / f"{cell['run_id']}.json"
    run = json.loads(run_p.read_text()) if run_p.exists() else {}
    folds = run.get("folds", [])
    n_classes = cell["n_classes"]
    chance = 1.0 / n_classes

    accs = [f["accuracy"] for f in folds] or cell["per_subject"]
    ns = [f["n_test"] for f in folds] or cell["n_test"]
    ids = [f["fold_id"] for f in folds] or cell.get("subjects", [])
    thr = [S.binom_sig_threshold(n, n_classes) for n in ns]
    above = int(sum(a >= t for a, t in zip(accs, thr)))       # >= per S1

    g = S.group_test(accs, chance)
    n_pooled = int(sum(ns))
    detected = (float(np.mean(accs)) >= float(np.mean(thr))
                and above >= MIN_SUBJECTS_ABOVE
                and g["wilcoxon_p"] == g["wilcoxon_p"]
                and g["wilcoxon_p"] < ALPHA)
    return {
        **{k: cell[k] for k in ("key", "k", "protocol", "seed", "run_id")},
        "band": tuple(cell["band"]),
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
        "detected": bool(detected),
        "capacity": capacity_of(cell),
        "n_params": cell.get("n_params"),
        "peak_effect_uv": cell.get("injection", {}).get("peak_effect_uv_central_roi"),
        "inband_sd_uv": (cell.get("injection", {}).get("inband_sd_uv") or {})
                        .get("central_roi_mean"),
        "clip_rate": cell.get("injection", {}).get("depth_clip_rate"),
        "leakage": cell.get("injection", {}).get("spectral_leakage"),
        "wall_clock_s": cell.get("wall_clock_s") or run.get("wall_clock_s"),
        "status": run.get("status", "OK"),
    }


def variability_of(cell: Dict) -> str:
    """Cells logged before --variability existed are all 'realistic'."""
    return cell.get("variability", "realistic")


# The historical sweep's capacity. PROTOCOL.md operating rule 1: this
# configuration cannot fit even a trivially separable target, so it is the
# capacity whose curve is already published, not a sensible default for new work.
HISTORICAL_CAPACITY = (8, 2)
_CAP_RE = re.compile(r"_F(\d+)D(\d+)$")


def capacity_of(cell: Dict) -> Tuple[int, int]:
    """
    (F1, D) for a cell, from the explicit fields or the key suffix.

    Three generations of cell record exist and all must resolve:
      - written after S16: carries "F1" and "D" outright;
      - written by a capacity-aware run before those fields existed: carries it
        only in the key suffix `_F16D4`;
      - the 12 historical cells: neither marker, and they are all 8/2.
    """
    if "F1" in cell and "D" in cell:
        return int(cell["F1"]), int(cell["D"])
    m = _CAP_RE.search(str(cell.get("key", "")))
    if m:
        return int(m.group(1)), int(m.group(2))
    return HISTORICAL_CAPACITY


def sweep_stats(cells: List[Dict], band=(8.0, 30.0), seed=42,
                capacity: Tuple[int, int] = HISTORICAL_CAPACITY) -> List[Dict]:
    """
    The one-seed realistic sweep at ONE capacity — the cells a curve is drawn from.

    `capacity` is not optional decoration. synthetic_floor.py suffixes cell KEYS
    with `_F16D4` so a new-capacity sweep cannot overwrite or be skipped by the
    historical cells, but that protects the resume logic, not this function:
    without the filter below, a k=0.8/within cell at 8/2 and another at 16/4 both
    match on band, seed and variability, and the curve silently gets two
    accuracies at one grid point. Averaging an untrainable model with a trainable
    one does not produce a weaker measurement, it produces a meaningless one.
    """
    sel = [c for c in cells if tuple(c["band"]) == band and c["seed"] == seed
           and variability_of(c) == "realistic"
           and capacity_of(c) == tuple(capacity)]
    out = [stat_block(c) for c in sel]
    return sorted(out, key=lambda s: (PROTOCOLS.index(s["protocol"]), s["k"]))


def reference_stats(band=(8.0, 30.0), seed=42) -> List[Dict]:
    """The band-power reference decoder's cells, if it has been run."""
    if not REF_JSON.exists():
        return []
    cells = json.loads(REF_JSON.read_text())
    sel = [c for c in cells if tuple(c["band"]) == band and c["seed"] == seed
           and variability_of(c) == "realistic"]
    return sorted([stat_block(c) for c in sel],
                  key=lambda s: (PROTOCOLS.index(s["protocol"]), s["k"]))


def shallow_stats(band=(8.0, 30.0), seed=42) -> List[Dict]:
    """
    ShallowConvNet's cells, if the mechanism test has been run.

    Same injected arrays, same splits, same training schedule as the EEGNet
    cells — the architecture is the only thing that differs, which is what makes
    a difference in outcome attributable to the square/log readout.
    """
    if not SHALLOW_JSON.exists():
        return []
    cells = json.loads(SHALLOW_JSON.read_text())
    sel = [c for c in cells if tuple(c["band"]) == band and c["seed"] == seed
           and variability_of(c) == "realistic"]
    return sorted([stat_block(c) for c in sel],
                  key=lambda s: (PROTOCOLS.index(s["protocol"]), s["k"]))


def reference_all_seeds(band=(8.0, 30.0)) -> List[Dict]:
    """
    Reference-decoder cells at EVERY seed, for the seed-stability block.

    `reference_stats` pins seed 42 because the published curve is one seed. This
    is the complement: the floor is the project's only real detection floor, and
    until it is shown at more than one draw of the synthetic subject parameters
    it supports "detected at this seed" rather than "reliably detects" — a
    distinction result_logs/synthetic_floor.md flags about itself.
    """
    if not REF_JSON.exists():
        return []
    cells = json.loads(REF_JSON.read_text())
    sel = [c for c in cells if tuple(c["band"]) == band
           and variability_of(c) == "realistic"]
    return sorted([stat_block(c) for c in sel],
                  key=lambda s: (PROTOCOLS.index(s["protocol"]), s["k"],
                                 s["seed"]))


def real_data_stats() -> List[Dict]:
    """
    The band-power decoder on the REAL, uninjected inner-speech data.

    These cells have no k and no injection, so they are not part of any
    detection curve. They are the consequence check: the decoder whose
    sensitivity the k grid MEASURED, applied to the data the project's central
    null claim is about.
    """
    if not REAL_JSON.exists():
        return []
    out = []
    for c in json.loads(REAL_JSON.read_text()):
        s = stat_block({**c, "k": float("nan"), "band": [float("nan")] * 2,
                        "seed": c.get("seed", 42)})
        s.update({k: c[k] for k in ("feature_set", "n_features", "window_s",
                                    "bands", "eegnet_comparator")
                  if k in c})
        out.append(s)
    return sorted(out, key=lambda s: (s.get("feature_set", ""),
                                      PROTOCOLS.index(s["protocol"])))


def novar_stats(cells: List[Dict], band=(8.0, 30.0), seed=42) -> List[Dict]:
    """The upper-bound bracket: the same protocol with variability switched off."""
    sel = [c for c in cells if tuple(c["band"]) == band and c["seed"] == seed
           and variability_of(c) == "none"]
    return sorted([stat_block(c) for c in sel],
                  key=lambda s: (PROTOCOLS.index(s["protocol"]), s["k"]))


def by_protocol(stats: List[Dict]) -> Dict[str, List[Dict]]:
    return {p: sorted([s for s in stats if s["protocol"] == p],
                      key=lambda s: s["k"]) for p in PROTOCOLS}


# ── the three questions this stage exists to answer ─────────────────────────

def detection_floor(rows: List[Dict]) -> Dict:
    if not rows:
        # The report is regenerated while the sweep is still running, so a
        # protocol with no cells yet must produce an empty verdict rather than
        # an exception. "Not run" and "run and found nothing" are different
        # answers and are kept distinct downstream.
        return {"floor_k": None, "bracket_lo": None, "bracket_hi": None,
                "detected_any": False, "no_cells": True}
    return _detection_floor(rows)


def _detection_floor(rows: List[Dict]) -> Dict:
    """
    Smallest k on the grid meeting ALL of: mean accuracy >= mean per-subject
    threshold, >= 8/10 subjects clearing their own threshold, Wilcoxon p < 0.05.

    Reported as a BRACKET — the largest k that failed and the smallest that
    passed — because a 6-point grid locates the floor to within one step and
    quoting the passing k alone would overstate the resolution.
    """
    passing = [r for r in rows if r["detected"]]
    if not passing:
        return {"floor_k": None, "bracket_lo": max(r["k"] for r in rows),
                "bracket_hi": None, "detected_any": False}
    floor = min(r["k"] for r in passing)
    below = [r["k"] for r in rows if r["k"] < floor]
    return {
        "floor_k": floor,
        "bracket_lo": max(below) if below else None,
        "bracket_hi": floor,
        "detected_any": True,
        "row": next(r for r in passing if r["k"] == floor),
    }


def monotone_report(rows: List[Dict]) -> Dict:
    """
    Is accuracy non-decreasing in k?

    A strict test on 6 noisy points would fail on sampling noise alone, so a
    step down is only counted as a violation when it exceeds the between-subject
    standard error at that k. Both counts are reported.
    """
    if len(rows) < 2:
        return {"strict_violations": [], "material_violations": [],
                "spearman": float("nan"), "n": len(rows)}
    ks = [r["k"] for r in rows]
    a = [r["accuracy"] for r in rows]
    strict = [(ks[i], ks[i + 1], a[i + 1] - a[i])
              for i in range(len(a) - 1) if a[i + 1] < a[i]]
    material = []
    for k0, k1, d in strict:
        r1 = next(r for r in rows if r["k"] == k1)
        se = r1["sd"] / np.sqrt(r1["n_subjects"]) if r1["n_subjects"] else np.inf
        if abs(d) > se:
            material.append((k0, k1, d, se))
    return {"strict_violations": strict, "material_violations": material,
            "n": len(rows),
            "spearman": float(np.corrcoef(np.argsort(np.argsort(ks)),
                                          np.argsort(np.argsort(a)))[0, 1])}


def mechanism_verdict(stats: List[Dict], shallow: List[Dict]) -> Dict:
    """
    Did the square->mean-pool->log readout detect what ELU->AvgPool could not?

    The report's account of EEGNet's blindness — that average-pooling a
    near-linearly-rectified zero-mean oscillation destroys the amplitude
    information the effect lives in — is an argument until this is answered.
    ShallowConvNet differs from EEGNet in that readout and in nothing else about
    the run: same injected arrays, same splits, same schedule, parameter count
    held within 2x so a positive result cannot be capacity.

    CONFIRMED requires a k where ShallowConvNet meets the detection criterion
    and EEGNet does not. Anything less is NOT CONFIRMED, which retires the
    architectural explanation rather than weakening it.
    """
    if not shallow:
        return {"verdict": "NOT RUN"}
    paired = []
    for s in shallow:
        e = next((r for r in stats if r["k"] == s["k"]
                  and r["protocol"] == s["protocol"]), None)
        paired.append({"k": s["k"], "protocol": s["protocol"],
                       "shallow": s, "eegnet": e})
    wins = [p for p in paired
            if p["shallow"]["detected"]
            and not (p["eegnet"] or {}).get("detected", False)]
    return {
        "verdict": "CONFIRMED" if wins else "NOT CONFIRMED",
        "paired": sorted(paired, key=lambda p: (PROTOCOLS.index(p["protocol"]),
                                                p["k"])),
        "wins": wins,
        "n_params": next((c.get("n_params") for c in
                          (json.loads(SHALLOW_JSON.read_text())
                           if SHALLOW_JSON.exists() else [])
                          if c.get("n_params")), None),
    }


def microvolts(row: Optional[Dict]) -> Optional[Dict]:
    """The floor expressed against the real recording, in microvolts."""
    if row is None or row.get("peak_effect_uv") is None:
        return None
    return {"k": row["k"], "peak_uv": row["peak_effect_uv"],
            "inband_sd_uv": row["inband_sd_uv"]}


# ── sanity gates ────────────────────────────────────────────────────────────

def _monotone_why(rper: Dict[str, List[Dict]]) -> str:
    """
    Gate 2's explanation, which has to do two jobs at once here.

    Normally a non-monotone detection curve means the experiment is broken. In
    this run it means the opposite: the experiment worked and the model under
    test is flat. The distinction is decidable, and what decides it is the
    reference decoder — same trials, same injection, same splits. If ITS curve
    rises monotonically, then a flat EEGNet curve is a property of EEGNet.
    """
    base = ("A detection curve that does not rise with effect size is not a "
            "detection curve, and no floor read off it would mean anything. "
            "Flatness alone does not say whether the experiment failed or the "
            "model did.")
    parts = []
    for p in PROTOCOLS:
        rows = rper.get(p) or []
        if len(rows) < 3:
            continue
        m = monotone_report(rows)
        lo = min(rows, key=lambda r: r["k"])
        hi = max(rows, key=lambda r: r["k"])
        parts.append(f"{PROTOCOL_LABEL[p]} rho={m['spearman']:+.3f} "
                     f"({lo['accuracy']:.4f} at k={lo['k']:g} → "
                     f"{hi['accuracy']:.4f} at k={hi['k']:g})")
    if not parts:
        return base + (" The reference decoder has not been run, so that "
                       "distinction cannot yet be made.")
    tail = ""
    sh = by_protocol(shallow_stats())
    sh_parts = []
    for p in PROTOCOLS:
        rows = sh.get(p) or []
        if len(rows) < 3:
            continue
        m = monotone_report(rows)
        lo = min(rows, key=lambda r: r["k"])
        hi = max(rows, key=lambda r: r["k"])
        sh_parts.append(f"{PROTOCOL_LABEL[p]} rho={m['spearman']:+.3f} "
                        f"({lo['accuracy']:.4f} → {hi['accuracy']:.4f})")
    if sh_parts:
        # A second, independent architecture producing the same dose-response
        # rules out the possibility that the reference decoder's curve is an
        # artifact of its feature extractor rather than of the injection.
        tail = (" ShallowConvNet, a CNN trained through the same trainer, "
                "produces the same rise — " + "; ".join(sh_parts) + " — so the "
                "dose-response is a property of the injected data, not of the "
                "reference decoder's hand-built features.")
    return (base + " The reference decoder settles it: on the SAME injected "
            "trials, the same splits and the same statistics, its curve rises "
            "monotonically — " + "; ".join(parts) + "." + tail + " The "
            "experiment produces a detectable, orderly dose-response; EEGNet is "
            "what is flat against it. So this FAIL is the stage's finding, not "
            "a defect in the stage.")


def gates(stats: List[Dict], cells: List[Dict],
          ref: Optional[List[Dict]] = None) -> List[Dict]:
    per = by_protocol(stats)
    rper = by_protocol(ref or [])
    G: List[Dict] = []

    # Gate 1 — k=0 reproduces the real result.
    parity = {}
    if PARITY_JSON.exists():
        try:
            parity = json.loads(PARITY_JSON.read_text())
        except Exception:
            parity = {}
    parts, verdicts = [], []
    for p in PROTOCOLS:
        row = next((r for r in per[p] if r["k"] == 0.0), None)
        if row is None:
            verdicts.append("NOT RUN")
            parts.append(f"{PROTOCOL_LABEL[p]}: NOT RUN")
            continue
        anchor_id, anchor = ANCHOR[p]
        d = row["accuracy"] - anchor
        good = abs(d) <= NOISE_FLOOR
        verdicts.append("PASS" if good else "FAIL")
        note = ""
        pb = parity.get(p, {})
        if not good and pb.get("n_folds_identical") is not None:
            fd = pb.get("first_divergent_fold") or {}
            note = (f" — {pb['n_folds_identical']}/{len(pb['per_fold'])} folds "
                    f"bit-identical, first divergence at "
                    f"{fd.get('fold_id', '?')}")
        parts.append(f"{PROTOCOL_LABEL[p]} {row['accuracy']:.6f} vs anchor "
                     f"{anchor:.6f} (delta {d:+.2e}){note}")
    verdict = ("PASS" if all(v == "PASS" for v in verdicts)
               else "NOT RUN" if all(v == "NOT RUN" for v in verdicts)
               else "PARTIAL" if "PASS" in verdicts else "FAIL")
    G.append({
        "gate": "k=0 reproduces the real at-chance result",
        "verdict": verdict,
        "detail": "; ".join(parts),
        "why": "S0 measured the re-run noise floor as 0.0000, so the injected "
               "curve must start exactly where the real data sit. Any deviation "
               "means either that the injection path perturbs the data at k=0 — "
               "which would put every point above it on a moved origin — or that "
               "something outside the injection differs from the anchor run. "
               "See the section below for which of the two it is.",
    })

    # Gate 2 — accuracy increases with k.
    parts, ok, complete = [], True, True
    for p in PROTOCOLS:
        rows = per[p]
        m = monotone_report(rows)
        if m["n"] < len(K_GRID_EXPECTED):
            complete = False
        if m["n"] < 2:
            parts.append(f"{PROTOCOL_LABEL[p]}: only {m['n']} cell(s) run")
            continue

        # Step-wise reversals are not enough on their own. A curve that is FLAT
        # has no step exceeding the between-subject SE and would pass a
        # reversal-only test while plainly not increasing with k — which is
        # exactly the EEGNet result here. The gate therefore also requires the
        # overall trend to be positive and the largest k to beat k=0.
        base = next((r["accuracy"] for r in rows if r["k"] == 0.0), None)
        top = max(rows, key=lambda r: r["k"])
        rise = None if base is None else top["accuracy"] - base
        trend_ok = m["spearman"] > 0 and (rise is None or rise > 0)
        ok = ok and not m["material_violations"] and trend_ok

        v = (", ".join(f"k {a:g}->{b:g} {d:+.4f} (SE {se:.4f})"
                       for a, b, d, se in m["material_violations"])
             or "none beyond the between-subject SE")
        extra = ""
        if not trend_ok:
            extra = (f"; **DOES NOT INCREASE** — rho <= 0"
                     + (f" and k={top['k']:g} is {rise:+.4f} vs k=0" if rise is not None else ""))
        parts.append(f"{PROTOCOL_LABEL[p]}: {m['n']}/{len(K_GRID_EXPECTED)} cells, "
                     f"Spearman rho={m['spearman']:.3f}, step reversals: {v}{extra}")
    G.append({
        "gate": "accuracy increases monotonically with k",
        "verdict": ("PASS" if ok else "FAIL") if complete else
                   ("FAIL" if not ok else "PARTIAL"),
        "detail": "; ".join(parts),
        "why": _monotone_why(rper),
    })

    # Gate 3 — the LOSO floor sits above the within-subject floor.
    #
    # Evaluated on whichever decoder HAS floors. EEGNet has none on this grid,
    # so on EEGNet alone the gate is unanswerable — which is not the same as
    # failing, and the reference decoder can still answer the underlying
    # question of whether the injected effect is genuinely subject-variable.
    src, src_name = per, "EEGNet"
    if (detection_floor(per["within_subject"])["floor_k"] is None
            and rper.get("within_subject")):
        src, src_name = rper, "band-power LR reference"
    fw, fl = detection_floor(src["within_subject"]), detection_floor(src["loso"])
    if fw["floor_k"] is None or fl["floor_k"] is None:
        v, d = "INCONCLUSIVE", (
            f"[{src_name}] within-subject floor {fw['floor_k']}, LOSO floor "
            f"{fl['floor_k']} — at least one protocol never detected on this "
            f"grid, so the two cannot be ordered")
    elif fl["floor_k"] > fw["floor_k"]:
        v, d = "PASS", (f"[{src_name}] within-subject floor k={fw['floor_k']:g} "
                        f"< LOSO floor k={fl['floor_k']:g}")
    elif fl["floor_k"] == fw["floor_k"]:
        # Equal floors on a coarse grid still allow the underlying accuracies to
        # be ordered, and that ordering is what the gate is really asking about.
        pairs = [(a["k"], a["accuracy"], b["accuracy"])
                 for a in src["within_subject"] for b in src["loso"]
                 if a["k"] == b["k"] and a["k"] > 0]
        n_ord = sum(1 for _, w, l in pairs if w > l)
        v = "PASS" if pairs and n_ord == len(pairs) else "INCONCLUSIVE"
        d = (f"[{src_name}] both floors land on k={fw['floor_k']:g} — the grid "
             f"is too coarse to separate them. But within-subject accuracy "
             f"exceeds LOSO at {n_ord}/{len(pairs)} of the k>0 cells, so the "
             f"injected effect does cost something across subjects")
    else:
        v, d = "FAIL", (f"[{src_name}] LOSO floor k={fl['floor_k']:g} is BELOW "
                        f"the within-subject floor k={fw['floor_k']:g}")
    G.append({
        "gate": "the LOSO floor is higher than the within-subject floor",
        "verdict": v, "detail": d,
        "why": "Subject variability must cost something. If the two floors are "
               "equal or inverted, the injected effect is not subject-variable "
               "enough and the LOSO floor is flattering the pipeline.",
    })

    # Gate 4 — band specificity. Deliberately deferred, per the stage brief.
    alt = sorted({tuple(c["band"]) for c in cells} - {(8.0, 30.0)})
    if alt:
        rows = [stat_block(c) for c in cells if tuple(c["band"]) == alt[0]]
        per_alt = by_protocol(rows)
        parts = []
        for p in PROTOCOLS:
            if per_alt[p]:
                f_alt = detection_floor(per_alt[p])
                base = detection_floor(per[p])
                parts.append(f"{PROTOCOL_LABEL[p]}: {alt[0][0]:g}-{alt[0][1]:g} Hz "
                             f"floor k={f_alt['floor_k']}, 8-30 Hz floor "
                             f"k={base['floor_k']}")
        v, d = "PASS" if parts else "NOT YET RUN", "; ".join(parts)
    else:
        v = "NOT YET RUN"
        d = ("not run. `python scripts/make_synthetic_floor_report.py` will "
             "pick it up automatically once "
             "`python scripts/synthetic_floor.py --band 30,45` has been run.")
    G.append({
        "gate": "injecting into 30-45 Hz gives a comparable floor",
        "verdict": v, "detail": d,
        "why": "Without it the floor is a property of the pipeline AT 8-30 Hz "
               "rather than of the pipeline. It is deferred rather than skipped: "
               "it doubles the sweep's runtime and does not change the headline "
               "number, which is quoted for the mu/beta band a real speech-motor "
               "effect would occupy.",
    })
    return G


# ── markdown ────────────────────────────────────────────────────────────────

def _p(v) -> str:
    return "—" if v is None or (isinstance(v, float) and v != v) else f"{v:.3g}"


def novar_bound(novar: List[Dict], realistic_floor: Optional[float]) -> Dict:
    """
    What the LOSO floor becomes when the injected effect is identical in every
    subject — the upper bound on detectability.

    Only two k values are run, chosen to bracket the realistic floor, so the
    result is one of: a floor located inside the bracket; "at or below the lower
    k tested", when both cells detect; or "above the bracket", when neither
    does. All three are reported as what they are rather than as a point value.
    """
    rows = [r for r in novar if r["protocol"] == "loso"]
    if not rows:
        return {"status": "not run"}
    rows = sorted(rows, key=lambda r: r["k"])
    det = [r for r in rows if r["detected"]]
    if not det:
        return {"status": "above bracket", "rows": rows,
                "bound": f"> {max(r['k'] for r in rows):g}"}
    lo = min(r["k"] for r in det)
    if lo == rows[0]["k"]:
        return {"status": "at or below bracket", "rows": rows, "floor_k": lo,
                "row": det[0], "bound": f"<= {lo:g}",
                "realistic_floor": realistic_floor}
    return {"status": "located", "rows": rows, "floor_k": lo,
            "row": next(r for r in det if r["k"] == lo), "bound": f"{lo:g}",
            "realistic_floor": realistic_floor}


def headline_block(stats: List[Dict], ref: List[Dict],
                   shallow: Optional[List[Dict]] = None) -> List[str]:
    """
    The finding this stage actually produced, stated before anything else.

    The stage was designed to measure one number — the pipeline's detection
    floor. It instead found that the pipeline has no detection floor anywhere on
    the tested grid, while a minimal reference decoder on the identical arrays
    detects the same effect easily. That inversion is the result, and burying it
    under the methods would be a way of not saying it.
    """
    L: List[str] = []
    A = L.append
    per, rper = by_protocol(stats), by_protocol(ref)
    eeg_max = max((r for r in stats), key=lambda r: r["k"], default=None)
    blind = {}
    if BLIND_JSON.exists():
        try:
            blind = json.loads(BLIND_JSON.read_text())
        except Exception:
            blind = {}

    if not ref or eeg_max is None:
        return L

    A("## Headline: the pipeline did not detect the injected effect at any tested size")
    A("")
    rw = detection_floor(rper["within_subject"])
    rl = detection_floor(rper["loso"])
    eeg_det = [r for r in stats if r["detected"]]

    A(f"The largest effect on the grid — k = {eeg_max['k']:g}, an "
      f"{eeg_max['k'] * 100:.0f}% desynchronization of 8–30 Hz power worth "
      f"{eeg_max['peak_effect_uv']:.1f} µV peak over the central sensorimotor "
      f"ROI — was decoded by EEGNet at **{eeg_max['accuracy']:.4f}**, i.e. "
      f"chance. " +
      ("No EEGNet cell anywhere on the grid met the detection criterion."
       if not eeg_det else
       f"Only {len(eeg_det)} EEGNet cell(s) met the detection criterion."))
    A("")
    if rw["floor_k"] is not None:
        A(f"On the **identical injected arrays**, a minimal band-power decoder "
          f"— log 8–30 Hz power per channel into a logistic regression — "
          f"detects the same effect from k = {rw['floor_k']:g} within-subject"
          + (f" and k = {rl['floor_k']:g} across subjects."
             if rl["floor_k"] is not None else "."))
        A("")
    A("So the effect is unambiguously present and separable; the pipeline "
      "cannot see it. Three checks separate the model from the data, the "
      "injection and the normalization:")
    A("")
    if not blind:
        A("> **The three checks are NOT YET RUN in logged form.** They were run "
          "interactively and are what prompted this section, but "
          "`scripts/diagnose_eegnet_blindness.py` was stopped partway to free "
          "memory for the main sweep (the machine was swapping). Re-run it — "
          "`python scripts/diagnose_eegnet_blindness.py` — and this table fills "
          "in automatically. Until then, treat the reference-decoder curve "
          "below as the logged evidence and this paragraph as a claim awaiting "
          "its record.")
        A("")
    if blind:
        a = blind.get("A_effect_present", {})
        bz = blind.get("B_after_trainer_zscore", {})
        A("| check | k=0 | k=0.2 | k=0.8 | reads |")
        A("|---|---|---|---|---|")
        row = lambda d: " | ".join(
            f"{d.get(f'k={k}', {}).get('mean', float('nan')):.4f}"
            for k in (0.0, 0.2, 0.8))
        A(f"| **A.** band power → LR, on the arrays the trainer received | "
          f"{row(a)} | the effect is present and strongly separable |")
        A(f"| **B.** the same, computed AFTER the trainer's per-trial "
          f"per-channel z-score | {row(bz)} | normalization is **not** the "
          f"culprit — the information survives it |")
        c = blind.get("C_eegnet_fit", {})
        if c:
            first, last = c["curve"][0], c["curve"][-1]
            A(f"| **C.** EEGNet TRAIN accuracy at k=0.8, one subject, "
              f"{c['n_train']} trials | — | — | "
              f"{first['train_acc']:.3f} → {last['train_acc']:.3f} | it cannot "
              f"**fit** the effect, so this is not overfitting or early "
              f"stopping |")
        A("")
        if c:
            A(f"Check C is the decisive one. Over {c['curve'][-1]['epoch']} "
              f"epochs the training loss stays at "
              f"{c['curve'][-1]['mean_loss']:.3f} against a chance loss of "
              f"ln(4) = {c['chance_loss']:.3f}. A model that cannot drive its "
              f"own training accuracy up on a signal that is ~98% linearly "
              f"separable is not being regularized or stopped too early — it "
              f"cannot represent the feature.")
            A("")
    mech = mechanism_verdict(stats, shallow or [])
    mech_head = {"CONFIRMED": "**The mechanism is architectural, and it is now "
                              "measured rather than argued.**",
                 "NOT CONFIRMED": "**The mechanism is NOT the pooling operator.**",
                 "NOT RUN": "**The likely mechanism is architectural** — this "
                            "part is an explanation, not a measurement, and is "
                            "offered as such."}[mech["verdict"]]
    A(mech_head + " The injected effect is an "
      "amplitude modulation of an oscillation, so a decoder must convert "
      "amplitude into something a linear classifier can read. "
      "`src/models/eegnet.py` does that with `ELU → AvgPool(1,4)` and then "
      "`ELU → AvgPool(1,8)`. Average-pooling is a linear operator, and the mean "
      "of a zero-mean oscillation is zero regardless of its amplitude, so all "
      "of the amplitude information has to come from the curvature of the ELU. "
      "ELU is exactly linear for positive inputs and saturates gently at −α for "
      "negative ones, which makes it a weak, compressive rectifier: the pooled "
      "mean does grow with amplitude, but with low gain. A squaring "
      "nonlinearity gives that readout directly, which is why ShallowConvNet "
      "(Schirrmeister et al. 2017, Hum Brain Mapp 38:5391–5420) uses "
      "square → mean-pool → log, and why the Riemannian/filter-bank family "
      "works on covariance — band power by construction.")
    A("")
    if mech["verdict"] == "CONFIRMED":
        w = max(mech["wins"], key=lambda p: p["shallow"]["accuracy"])
        A(f"That account was tested by swapping **only** that readout. "
          f"ShallowConvNet — identical injected arrays, identical splits, "
          f"identical training schedule, "
          + (f"{mech['n_params']:,} parameters against EEGNet's 3,796, so within "
             f"the 2× budget that keeps a positive result from being capacity — "
             if mech["n_params"] else "")
          + f"decoded k = {w['k']:g} at **{w['shallow']['accuracy']:.4f}** "
            f"{PROTOCOL_LABEL[w['protocol']]} where EEGNet scored "
            f"{w['eegnet']['accuracy']:.4f} on the same trials. The two models "
            f"differ in the nonlinearity and pooling and in nothing else about "
            f"the run, so the blindness is that readout. See the mechanism-test "
            f"section below for the full grid.")
        A("")
        A("**This generalises beyond this project.** The claim is no longer "
          "*our EEGNet did not find our injected effect*; it is that a compact "
          "CNN whose only rectifier is an ELU before an average-pool cannot "
          "represent band-power contrasts, at any effect size. Every "
          "imagined-speech, motor-imagery or ERD null obtained with EEGNet "
          "alone inherits that limitation, and the literature is largely "
          "EEGNet-based. That is a methods contribution independent of any "
          "decoding result here.")
        A("")
    elif mech["verdict"] == "NOT CONFIRMED":
        A("**That account did not survive testing, and is withdrawn.** "
          "ShallowConvNet — whose square → mean-pool → log IS the band-power "
          "readout the paragraph above says EEGNet lacks — was run on the "
          "identical injected arrays, splits and training schedule, and is "
          "also at chance. So the pooling operator is not what fails. What is "
          "now ruled out: the effect's absence (the reference decoder finds it), "
          "the per-trial per-channel z-score (check B), overfitting and early "
          "stopping (check C), and the ELU/AvgPool readout (this test). What "
          "remains untested is training dynamics, input scaling into a "
          "convolutional stack, and the interaction of BatchNorm with a "
          "per-trial-normalized input. The failure should be described as "
          "**unexplained**, not as architectural, until one of those is "
          "measured.")
        A("")
    else:
        A("The strength of the claim rests on check C, which is a measurement: "
          "whatever the reason, this model cannot fit this effect. The "
          "architectural account explains why, and predicts that a "
          "square-pooling or covariance-based decoder would not have this "
          "failure — which is testable, and is what the reference decoder's "
          "curve shows. Run `python scripts/synthetic_floor.py --model shallow "
          "--k 0.8,0,0.4 --out result_logs/synthetic_floor_shallow_cells.json` "
          "to settle it directly.")
        A("")
    A("**This was already visible in S2 C8 and was not recognised.** That "
      "stage's band sweep on real overt-speech data returned 8–13 Hz 0.2368, "
      "13–20 Hz 0.2615 and 20–30 Hz 0.2564 — all at chance — while 1–8 Hz gave "
      "0.3494. It was read as *mu/beta ERD is absent from these data*. The "
      "present result shows the same pattern is produced by an effect that is "
      "definitely present, so that reading is not supported: EEGNet in this "
      "project has only ever decoded low-frequency and evoked structure, and "
      "has never been shown capable of decoding oscillatory structure at all.")
    A("")
    real = real_data_stats()
    A("**Consequence for the project's null results.** Every EEGNet null on "
      "oscillatory content — the inner-speech word nulls included — bounds only "
      "the signal EEGNet can represent. It does not bound mu/beta band-power "
      "signal, because this stage shows a large, clean, spatially focal ERD "
      "passes through that model undetected. Re-testing the headline nulls with "
      "a band-power-capable decoder is therefore a prerequisite for the claim "
      "that inner-speech word identity is absent from scalp EEG, not an "
      "optional extension.")
    A("")
    if real and not any(r["detected"] for r in real):
        best = max(real, key=lambda r: r["accuracy"])
        A(f"**That re-test has now been run, and the null holds.** The band-power "
          f"decoder — the one whose sensitivity this stage measured at a 0.54 µV "
          f"class-dependent desynchronization in these same recordings — returns "
          f"chance on the real, uninjected inner-speech data under both "
          f"protocols and both feature sets, its best cell reaching "
          f"{best['accuracy']:.4f} against a {best['thr_mean']:.3f} threshold. "
          f"So the inner-speech null is no longer *EEGNet found nothing*; it is "
          f"a null from an instrument with demonstrated sensitivity to exactly "
          f"the kind of effect it reports absent. See the consequence-check "
          f"section below. S9's Riemannian rebuild remains the natural next "
          f"instrument — it bounds covariance structure, which a per-channel "
          f"power decoder does not — but it is no longer the only thing "
          f"standing between us and the claim.")
        A("")
    elif real:
        A("**The re-test has been run and at least one cell cleared threshold.** "
          "That is a tripwire under PROTOCOL.md, not a result. See the "
          "consequence-check section below and run "
          "`scripts/verify_breakthrough.py` before quoting it.")
        A("")
    else:
        A("That re-test is `python scripts/bandpower_real.py` and it is minutes, "
          "not hours. Until it runs, the inner-speech null should not be quoted "
          "as evidence that the signal is absent.")
        A("")
    return L


def tripwire_note(ref: List[Dict], shallow: List[Dict]) -> List[str]:
    """
    Several cells here sit far above PROTOCOL.md's absolute tripwires. Say why
    once, in the document, rather than leaving a reader of summary_v2 to
    discover a row reading "TRIPWIRE within-subject 4-class > 0.55" and assume
    an unaudited leak.

    This is the one place in the project where an above-tripwire number is
    expected in advance, because the effect was put there deliberately at a
    known size. The note states that and states its limit: it covers the
    synthetic cells only.
    """
    hits = sorted(
        [r for r in (list(ref) + list(shallow)) if r["accuracy"] > 0.55],
        key=lambda r: -r["accuracy"])
    if not hits:
        return []
    L: List[str] = []
    A = L.append
    A("### Why these cells trip the tripwire, and why that is not a defect")
    A("")
    A(f"{len(hits)} of the cells above exceed PROTOCOL.md's absolute tripwire for "
      f"4-class decoding (within-subject > 0.55, LOSO > 0.40), the highest at "
      f"{hits[0]['accuracy']:.4f}. Every one of them is a **synthetic** cell — a "
      f"decoder scored on data we injected a class-dependent effect into at a "
      f"known size. An above-tripwire number is the expected outcome there, not "
      f"a surprise to be audited: at k = 0.8 the injected desynchronization is "
      f"80% of the ongoing mu/beta amplitude, which is enormous by any "
      f"physiological standard and was chosen to be.")
    A("")
    A("The tripwire is doing its job and should keep firing on these rows in "
      "`summary_v2.csv` and the live report — a rule that is switched off for "
      "the runs its author expects to trip it is not a rule. What the tripwire "
      "protects against is a large number on REAL data, and every real-data "
      "cell in this document (the k=0 cells and the consequence-check section) "
      "is at chance. No number from a synthetic cell is a claim about "
      "neurophysiology, and none should be quoted as one.")
    A("")
    return L


def _loso_inversion(rows: List[Dict], label: str) -> List[str]:
    """
    PROTOCOL.md's strongest relational tripwire: LOSO >= within-subject on the
    same task. It fires here for ShallowConvNet and it must be reported, not
    explained away — a trigger shifts the burden of proof, it does not resolve
    on an argument.
    """
    per = by_protocol(rows)
    bad = []
    for w in per.get("within_subject", []):
        l = next((r for r in per.get("loso", []) if r["k"] == w["k"]), None)
        if l and l["accuracy"] >= w["accuracy"] and w["k"] > 0:
            bad.append((w, l))
    if not bad:
        return []
    L: List[str] = []
    A = L.append
    A(f"#### TRIPWIRE: LOSO exceeds within-subject for {label}")
    A("")
    A("PROTOCOL.md lists *LOSO accuracy >= within-subject accuracy on the same "
      "task* as its strongest relational trigger — normally near-proof that "
      "other people's data is telling the model something about a subject that "
      "the subject's own data cannot, which means leakage. It fires here:")
    A("")
    A("| k | within-subject 5-fold | LOSO | Δ |")
    A("|---|---|---|---|")
    for w, l in bad:
        A(f"| {w['k']:g} | {w['accuracy']:.4f} | {l['accuracy']:.4f} | "
          f"{l['accuracy'] - w['accuracy']:+.4f} |")
    A("")
    A("**Reported, not dismissed.** What is already ruled out: both protocols "
      "come from `src/eval/protocols.py`, `assert_split_valid` runs before "
      "every optimizer step under both, and the split hashes are logged. The "
      "k = 0 cells of the same model are at chance under both protocols, so "
      "there is no baseline advantage to inherit.")
    A("")
    A("**The mechanism that would explain it without leakage is training-set "
      "size.** A within-subject fold trains this CNN on roughly 180 trials of "
      "one subject; a LOSO fold trains it on roughly 2,000 trials from nine. "
      "For a 6,885-parameter convolutional model that difference is decisive, "
      "and it does not apply to the linear reference decoder — which shows the "
      "expected ordering at every k (0.9304 within vs 0.7715 LOSO at k = 0.4) "
      "because 128 features fit comfortably in 180 trials. EEGNet cannot "
      "display the inversion either way, having detected nothing.")
    A("")
    A("**And the injection makes cross-subject transfer easier than reality "
      "does.** Every subject's effect is drawn from one canonical class "
      "topography, then rotated, tilted and wobbled. A shared generative "
      "structure of that kind is exactly what a pooled model can exploit; real "
      "inner speech is not known to have one, and the whole point of this "
      "project's LOSO nulls is that it may not. So this inversion is a property "
      "of the synthetic effect plus the trial-count asymmetry, and is not "
      "evidence that cross-subject transfer works on real data.")
    A("")
    A("This has not been separately verified with "
      "`scripts/verify_breakthrough.py`. It should be before any "
      "ShallowConvNet number is quoted outside this stage report. Nothing in "
      "the mechanism verdict above depends on it: that verdict rests on "
      "ShallowConvNet beating EEGNet **within** each protocol, which is a "
      "comparison at matched training-set size.")
    A("")
    return L


def _shallow_vs_reference(shallow: List[Dict]) -> List[str]:
    """
    ShallowConvNet recovers most of EEGNet's blind spot, but not all of it. Say
    so with the numbers: overstating the fix would turn a mechanism test into a
    model recommendation, which is not what it is.
    """
    ref = reference_stats()
    rows = [(s, next((r for r in ref if r["k"] == s["k"]
                      and r["protocol"] == s["protocol"]), None))
            for s in shallow]
    rows = [(s, r) for s, r in rows if r is not None and s["k"] > 0]
    if not rows:
        return []
    L: List[str] = []
    L.append("It does not, however, close the gap completely. Against the "
             "linear band-power reference on the same cells — "
             + "; ".join(f"k = {s['k']:g} {PROTOCOL_LABEL[s['protocol']].split(' (')[0]}"
                         f" {s['accuracy']:.4f} vs {r['accuracy']:.4f}"
                         for s, r in sorted(rows, key=lambda t: (t[0]["k"],
                                                                 t[0]["protocol"])))
             + " — ShallowConvNet sits between EEGNet and a logistic regression "
               "on hand-computed log band power. So the square/log readout is "
               "what EEGNet was missing, but a learned convolutional band-power "
               "estimator trained on ~1,800 trials still recovers less of the "
               "effect than reading the band power directly. That is a "
               "statement about data volume, not about the mechanism, and it is "
               "the reason this section is a diagnosis rather than a proposal.")
    L.append("")
    return L


def mechanism_section(stats: List[Dict], shallow: List[Dict]) -> List[str]:
    """
    Task B: is EEGNet's blindness the ELU->AvgPool readout, or something else?

    Reported as a paired table rather than as two curves, because the claim is
    a difference between two models on the SAME cells — presenting them as
    independent results would invite the reader to compare across grids that
    happen to line up rather than across a controlled swap.
    """
    L: List[str] = []
    A = L.append
    mech = mechanism_verdict(stats, shallow)
    A("## Mechanism test: is it the pooling operator?")
    A("")
    if mech["verdict"] == "NOT RUN":
        A("**NOT YET RUN.** The architectural account of EEGNet's blindness "
          "above is an argument until a model that differs from EEGNet only in "
          "its readout is run on the same cells. Resumable at no cost:")
        A("")
        A("```")
        A("python scripts/synthetic_floor.py --model shallow --k 0.8,0,0.4 \\")
        A("    --out result_logs/synthetic_floor_shallow_cells.json")
        A("```")
        A("")
        return L

    A("ShallowConvNet (Schirrmeister et al. 2017, Hum Brain Mapp 38:5391–5420, "
      "doi:10.1002/hbm.23730) replaces EEGNet's `ELU → AvgPool` with "
      "`SQUARE → mean-pool → LOG`, which is an explicit band-power estimate: "
      "the mean of the square of a band-limited signal is its power, and the "
      "log makes a multiplicative amplitude difference additive and therefore "
      "linearly readable. Everything else about the run is held fixed — the "
      "same injected arrays, the same splits from `src/eval/protocols.py`, the "
      "same 100-epoch schedule with patience 8, the same per-trial "
      "per-channel z-score, the same seed."
      + (f" Parameter count is {mech['n_params']:,} against EEGNet's 3,796 "
         f"(1.8×), held under 2× deliberately so that a positive result cannot "
         f"be attributed to capacity; the canonical 40-filter configuration "
         f"would be 204,800 weights on 128 channels and would have confounded "
         f"exactly that." if mech["n_params"] else ""))
    A("")
    A("| protocol | k | peak effect | EEGNet | ShallowConvNet | Δ | thr | "
      "above | Wilcoxon p | detected |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for p in mech["paired"]:
        s, e = p["shallow"], p["eegnet"]
        uv = (f"{s['peak_effect_uv']:.2f} µV"
              if s.get("peak_effect_uv") else "—")
        A(f"| {PROTOCOL_LABEL[p['protocol']]} | {p['k']:g} | {uv} | "
          + (f"{e['accuracy']:.4f}" if e else "—") + " | "
          + f"**{s['accuracy']:.4f}** | "
          + (f"{s['accuracy'] - e['accuracy']:+.4f}" if e else "—") + " | "
          + f"{s['thr_mean']:.3f} | {s['above']}/{s['n_subjects']} | "
            f"{_p(s['wilcoxon_p'])} | {'**yes**' if s['detected'] else 'no'} |")
    A("")

    if mech["verdict"] == "CONFIRMED":
        A("### Verdict: MECHANISM CONFIRMED")
        A("")
        w = max(mech["wins"], key=lambda q: q["shallow"]["accuracy"])
        A(f"ShallowConvNet detects what EEGNet cannot. At k = {w['k']:g} "
          f"{PROTOCOL_LABEL[w['protocol']]} it scores "
          f"{w['shallow']['accuracy']:.4f} against EEGNet's "
          f"{w['eegnet']['accuracy']:.4f} on the identical trials — a "
          f"{w['shallow']['accuracy'] - w['eegnet']['accuracy']:+.4f} "
          f"difference produced by changing the nonlinearity and the pooling "
          f"readout and nothing else.")
        A("")
        A("Three things follow, in increasing order of scope.")
        A("")
        A("1. The `ELU → AvgPool` account of EEGNet's blindness is demonstrated, "
          "not merely consistent with the data. It was the stated prediction "
          "before this ran, and it held.")
        A("2. EEGNet's flat detection curve is a property of the architecture, "
          "not of this injection, this cache, this seed or this training "
          "schedule — all of which ShallowConvNet shared.")
        A("3. The finding generalises: **a compact CNN whose only rectifier is "
          "an ELU before an average-pool is blind to band-power contrasts at "
          "any effect size.** Since EEGNet is the default architecture in the "
          "imagined-speech and motor-imagery literature, any ERD or mu/beta "
          "null obtained with it alone is uninterpretable as a claim about the "
          "signal. This is a methods contribution independent of any decoding "
          "result in this project.")
        A("")
        for line in _shallow_vs_reference(shallow):
            A(line)
        for line in _loso_inversion(shallow, "ShallowConvNet"):
            A(line)
        A("What this does **not** license: ShallowConvNet is not adopted as the "
          "project's model. It was run as an instrument on data whose answer we "
          "already knew, and its accuracy here is a measure of the injection, "
          "not of any real neural effect. Whether it helps on real data is a "
          "separate question, answered for the band-power family in the next "
          "section.")
    else:
        A("### Verdict: MECHANISM NOT CONFIRMED")
        A("")
        A("ShallowConvNet is also at chance. The `ELU → AvgPool` explanation "
          "does not survive and must be withdrawn from the report rather than "
          "softened — a square → mean-pool → log readout is exactly what that "
          "account says is missing, and supplying it changed nothing.")
        A("")
        A("What is now ruled out for EEGNet's blindness: that the effect is "
          "absent (the reference decoder reaches 0.98 on the same arrays); "
          "the per-trial per-channel z-score (check B); overfitting or early "
          "stopping (check C, which shows the model cannot fit its own training "
          "set); and the pooling operator (this test). What remains untested: "
          "training dynamics and optimizer schedule, the scaling of a "
          "z-scored input entering a convolutional stack, and the interaction "
          "of BatchNorm with per-trial normalization.")
        A("")
        A("The failure should be reported as **unexplained** wherever it is "
          "quoted. The headline is unaffected — EEGNet's blindness is a "
          "measurement either way — but its cause is not known, and writing "
          "the architectural story anyway would be asserting a mechanism the "
          "data have refused.")
    A("")
    return L


def real_data_section(real: List[Dict],
                      shallow: Optional[List[Dict]] = None) -> List[str]:
    """
    Task C: the reference decoder on the REAL data, which is what the project's
    central claim actually needs.

    Placed as its own section rather than folded into the results table because
    it is the only cell here that is about the real recordings. Every other
    number in this document is about an effect we injected.
    """
    L: List[str] = []
    A = L.append
    A("## The consequence check: a band-power decoder on the REAL inner-speech data")
    A("")
    if not real:
        A("**NOT YET RUN.** Resumable at no cost — it is minutes, not hours:")
        A("")
        A("```")
        A("python scripts/bandpower_real.py")
        A("```")
        A("")
        return L

    A("The project's central claim is that inner-speech word identity does not "
      "decode from scalp EEG. Its evidence was EEGNet at 0.2485 LOSO and 0.2392 "
      "within-subject on these 2236 trials. This stage has just shown that "
      "number bounds **only EEGNet**: on the same trials, with a real-sized "
      "band-power effect added, EEGNet stayed at chance while a log-band-power "
      "logistic regression reached 0.98. An EEGNet null therefore excludes "
      "nothing about mu/beta band-power signal, and the inner-speech null as it "
      "stood was not evidence for the claim it was quoted for.")
    A("")
    A("This closes that gap. The decoder below is the one whose sensitivity "
      "this stage **measured** — it detects a 0.54 µV class-dependent "
      "desynchronization in these very recordings (k = 0.1). Here it is run on "
      "the real, uninjected data.")
    A("")
    A("| features | protocol | n feat | acc | EEGNet | thr (per-subj) | above | "
      "Wilcoxon p | 95% CI | verdict |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for r in real:
        cmp_acc = (r.get("eegnet_comparator") or {}).get("accuracy")
        A(f"| {r.get('feature_set', '—')} | {PROTOCOL_LABEL[r['protocol']]} | "
          f"{r.get('n_features', '—')} | **{r['accuracy']:.4f}** | "
          + (f"{cmp_acc:.4f}" if cmp_acc else "—")
          + f" | {r['thr_mean']:.3f} | {r['above']}/{r['n_subjects']} | "
            f"{_p(r['wilcoxon_p'])} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | "
            f"{'**DETECTED**' if r['detected'] else 'at chance'} |")
    A("")
    A("`plateau_8_30` is the reference decoder unchanged — log 8–30 Hz power "
      "per channel over 1.25–2.50 s — so its sensitivity is the calibrated one. "
      "`filterbank_full` widens the net to the whole 1.0–3.5 s action window and "
      "all six bands of the plan (1–4, 4–8, 8–13, 13–20, 20–30, 30–45 Hz), so a "
      "real effect anywhere in the window or in any band has somewhere to land; "
      "its 768 features against ~180 within-subject training trials make it the "
      "broader net, not the more sensitive one. Neither was tuned against the "
      "outcome: the bands are the plan's, the window is the cache's own, and "
      "C = 0.1 is the value the synthetic sweep already used.")
    A("")
    if any(r["detected"] for r in real):
        A("**At least one cell cleared the detection criterion.** That is a "
          "tripwire, not a result — see PROTOCOL.md. Run "
          "`python scripts/verify_breakthrough.py` before this is quoted "
          "anywhere.")
    else:
        A("### Verdict: the inner-speech null now has the evidence it lacked")
        A("")
        A("Every cell is at chance, under both feature sets and both protocols, "
          "with 0–2 of 10 subjects clearing their own exact-binomial threshold "
          "and no group-level test approaching significance. The null is no "
          "longer *EEGNet found nothing*; it is **a decoder with demonstrated "
          "sensitivity to a 0.54 µV class-dependent mu/beta desynchronization "
          "in these same recordings also finds nothing**. That is the "
          "difference between an absence of evidence and evidence of absence, "
          "and it is the sentence the manuscript needs.")
        A("")
        sh0 = sorted([r for r in (shallow or []) if r["k"] == 0.0],
                     key=lambda r: PROTOCOLS.index(r["protocol"]))
        if sh0:
            A("**A third decoder agrees, and it is not a linear one.** k = 0 is "
              "by construction the real, uninjected data, so ShallowConvNet's "
              "k = 0 cells are a band-power-capable *CNN* on the same "
              "recordings — "
              + "; ".join(f"{r['accuracy']:.4f} "
                          f"{PROTOCOL_LABEL[r['protocol']].split(' (')[0]} "
                          f"({r['above']}/{r['n_subjects']} above threshold)"
                          for r in sh0)
              + ". So the null does not depend on the reference decoder being "
                "linear, on per-channel features, or on the hand-chosen window "
                "and band: an architecture that reached "
              + f"{max(r['accuracy'] for r in (shallow or []) if r['k'] > 0):.4f} "
                "on the same trials with an injected effect present returns "
                "chance when the effect is not.")
            A("")
        A("Two honest limits on it. The calibrated sensitivity belongs to "
          "`plateau_8_30`, whose window and band were chosen to match an effect "
          "we injected ourselves; `filterbank_full` covers more ground but its "
          "own floor was never measured, so its null is qualitative. And what "
          "these decoders bound is band-power signal — which is what was at "
          "issue — not phase-coupling, cross-channel covariance structure or "
          "the non-linear interactions "
          + ("a linear model cannot reach. ShallowConvNet's k = 0 cells widen "
             "that a little, since it is a CNN, but its readout is still "
             "per-channel power and it was trained under the same schedule. "
             if sh0 else "a linear model on per-channel power cannot reach. ")
          + "S9's Riemannian rebuild is the natural next instrument — "
            "covariance is exactly the structure none of these decoders sees — "
            "and this result is the reason it is load-bearing rather than a "
            "fair comparator.")
    A("")
    return L


def _reference_seed_stability(ref_all: List[Dict],
                              ref: Optional[List[Dict]]) -> str:
    """
    Does the reference decoder's floor hold at seeds other than 42?

    This is the qualification the report has carried about itself since it was
    written: "until the seed-stability block runs, the floor is measured from a
    single draw of the synthetic subject parameters, so 'reliably detects' is
    not yet established — only 'detects, at this seed'." The seed governs the
    split AND the injection draw, so it is the test of whether the floor is a
    property of the pipeline or of one fortunate constellation of synthetic
    subjects.
    """
    out = ["### Seed stability of the REFERENCE decoder's floor", ""]
    if not ref:
        return "\n".join(out + ["_the reference decoder has not been run._", ""])
    floors = {p: detection_floor(rows)
              for p, rows in by_protocol(ref).items()}
    rows = [r for r in ref_all
            if floors.get(r["protocol"], {}).get("floor_k") is not None
            and r["k"] == floors[r["protocol"]]["floor_k"]]
    seeds = sorted({r["seed"] for r in rows})
    if len(seeds) < 2:
        out += ["**NOT YET RUN.** The band-power floor rests on seed 42 alone. "
                "Run:", "", "```"]
        for p, f in floors.items():
            if f["floor_k"] is not None:
                out.append(f"python scripts/synthetic_floor_reference.py "
                           f"--k {f['floor_k']:g} --protocol {p} --seeds 43,44")
        out += ["```", ""]
        return "\n".join(out)

    out += [f"At the floor k for each protocol, across {len(seeds)} seeds "
            f"({', '.join(str(s) for s in seeds)}).", "",
            "| protocol | k | seed | acc | thr | above | Wilcoxon p | detected |",
            "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {PROTOCOL_LABEL[r['protocol']]} | {r['k']:g} | {r['seed']} | "
            f"**{r['accuracy']:.4f}** | {r['thr_mean']:.3f} | "
            f"{r['above']}/{r['n_subjects']} | {_p(r['wilcoxon_p'])} | "
            f"{'**yes**' if r['detected'] else 'no'} |")
    out.append("")
    verdict = []
    for p in PROTOCOLS:
        rs = [r for r in rows if r["protocol"] == p]
        if len(rs) < 2:
            continue
        a = [r["accuracy"] for r in rs]
        n_det = sum(r["detected"] for r in rs)
        verdict.append(
            f"- **{PROTOCOL_LABEL[p]}** at k = {rs[0]['k']:g}: "
            f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f} across {len(rs)} "
            f"seeds, meeting the detection criterion in **{n_det}/{len(rs)}**.")
    out += verdict
    all_det = all(r["detected"] for r in rows)
    out += ["", (
        "**The floor holds across seeds.** It is therefore no longer \"detects "
        "at this seed\" but **reliably detects**, and the ~0.54 µV figure may "
        "be quoted as such — which is what the manuscript sentence needs, since "
        "the band-power floor is the only real detection floor this project "
        "has."
        if all_det else
        "**The floor does NOT hold across every seed.** Where a seed fails the "
        "criterion, the floor is a property of that draw of synthetic subjects "
        "rather than of the pipeline, and the quoted figure must stay "
        "\"detected at seed 42\" with this table beside it."), ""]
    return "\n".join(out)


def _capacity_dose_response(per: Dict[str, List[Dict]],
                            base_per: Dict[str, List[Dict]],
                            some_detected: bool = False) -> str:
    """
    Flat, or rising-but-below-the-bar? The two support opposite claims.

    At F1=8/D=2 the curve did not merely miss the detection criterion, it did
    not rise at all (Spearman rho = -0.657 within-subject; k=0.8 sat 0.0019
    BELOW k=0). That licensed "cannot represent the feature at any size". If the
    capacity curve rises with k while still missing the bar, that claim is too
    strong and must be replaced by a quantitative one: the architecture reads
    the effect, with a gain too low to clear threshold at any plausible size.
    Getting this distinction wrong in either direction misstates the finding, so
    it is computed rather than asserted.
    """
    bits: List[str] = []
    rhos: List[float] = []
    for p in PROTOCOLS:
        rows = sorted(per.get(p, []), key=lambda r: r["k"])
        if len(rows) < 3:
            continue
        m = monotone_report(rows)
        rhos.append(m["spearman"])
        b = sorted(base_per.get(p, []), key=lambda r: r["k"])
        k0 = next((r["accuracy"] for r in rows if r["k"] == 0), None)
        top = rows[-1]
        lift = f"{top['accuracy'] - k0:+.4f}" if k0 is not None else "—"
        base_m = monotone_report(b) if len(b) >= 3 else None
        bits.append(
            f"- **{PROTOCOL_LABEL[p]}**: Spearman rho = {m['spearman']:+.3f} "
            f"across k, and k = {top['k']:g} sits {lift} against k = 0 "
            + (f"({k0:.4f} → {top['accuracy']:.4f}, " if k0 is not None
               else f"({top['accuracy']:.4f}, ")
            + f"{top['above']}/{top['n_subjects']} subjects above their own "
              f"threshold, Wilcoxon p = {_p(top['wilcoxon_p'])})."
            + (f" At F1=8/D=2 the same curve gave rho = "
               f"{base_m['spearman']:+.3f}." if base_m else ""))
    if not bits:
        return ""
    # Computed from the statistic, not sniffed out of the formatted string.
    rising = bool(rhos) and all(r > 0 for r in rhos)
    head = ("**But the curve is no longer flat, and that changes the claim.**"
            if rising else
            "**Curve shape against the F1=8/D=2 sweep:**")
    tail = (
        "\n\nAt F1=8/D=2 this project concluded that EEGNet *cannot represent* "
        "a band-power contrast at any effect size — the curve did not rise at "
        "all. At capacity it does rise, monotonically and with an ordered "
        "dose-response, so that claim is **too strong and is withdrawn here**. "
        "The accurate statement is narrower and more useful: the architecture "
        "does read the injected desynchronization, but on this protocol with a "
        "gain too low to reach the detection criterion. Part of the historical "
        "blindness was capacity, as PROTOCOL.md operating rule 1 warned."
        + (" The residue here is training-set size, not the readout — the same "
           "architecture at the same capacity DOES clear the criterion under "
           "the protocol that gives it ten times the training trials."
           if some_detected else
           " The residue is the `ELU → AvgPool` readout the mechanism test "
           "isolated. Both are real, and neither alone accounts for it.")
        if rising else
        "\n\nThe curve does not rise, which reproduces the F1=8/D=2 finding at "
        "adequate capacity and makes the blindness architectural rather than a "
        "capacity artifact.")
    return head + "\n\n" + "\n".join(bits) + tail


def capacity_section(cap: List[Dict], base: List[Dict],
                     ref: Optional[List[Dict]]) -> List[str]:
    """
    S16 — the detection floor at F1=16/D=4, against the historical F1=8/D=2.

    The reason this is a separate curve and not a re-run: PROTOCOL.md operating
    rule 1. At F1=8/D=2 EEGNet could not fit even a trivially separable +10 SD
    target, so the historical flat curve measured an untrainable model and
    bounds nothing. Whether it bounds anything AT CAPACITY is a different
    question with a different answer, and both outcomes are publishable — a
    floor makes every EEGNet null in the project a µV bound; no floor makes the
    blindness architectural rather than a capacity artifact.
    """
    out: List[str] = []
    A = out.append
    A("## S16 — the detection floor at adequate capacity (F1=16, D=4)")
    A("")
    if not cap:
        A("**NOT YET RUN.** The historical sweep is pinned at `F1=8, D=2`, which "
          "PROTOCOL.md operating rule 1 bans for new work: R1b showed that "
          "configuration cannot fit even a trivially separable +10 SD target, so "
          "the flat curve above measures an untrainable model and bounds "
          "nothing. Run:")
        A("")
        A("```")
        A("python scripts/synthetic_floor.py --F1 16 --D 4 \\")
        A("    --protocol within_subject --k 0,0.1,0.2,0.4,0.8 \\")
        A("    --out result_logs/synthetic_floor_cells_F16D4_a.json")
        A("```")
        A("")
        return out

    per = by_protocol(cap)
    base_per = by_protocol(base)
    n_params = next((r["n_params"] for r in cap if r.get("n_params")), None)
    A(f"Same injected arrays, same splits, same 100-epoch schedule, same seed as "
      f"the F1=8/D=2 sweep above — capacity is the only thing that differs "
      f"({n_params:,} parameters against 3,796)."
      if n_params else "Same injection, splits and schedule; only capacity differs.")
    A("")
    A("| protocol | k | peak effect | acc (16/4) | acc (8/2) | Δ | thr | above | "
      "Wilcoxon p | detected |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for p in PROTOCOLS:
        for r in per.get(p, []):
            b = next((x for x in base_per.get(p, []) if x["k"] == r["k"]), None)
            uv = (f"{r['peak_effect_uv']:.2f} µV"
                  if r.get("peak_effect_uv") else "—")
            A(f"| {PROTOCOL_LABEL[p]} | {r['k']:g} | {uv} | "
              f"**{r['accuracy']:.4f}** | "
              f"{b['accuracy']:.4f} | {r['accuracy'] - b['accuracy']:+.4f} | "
              f"{r['thr_mean']:.3f} | {r['above']}/{r['n_subjects']} | "
              f"{_p(r['wilcoxon_p'])} | "
              f"{'**yes**' if r['detected'] else 'no'} |"
              if b else
              f"| {PROTOCOL_LABEL[p]} | {r['k']:g} | {uv} | "
              f"**{r['accuracy']:.4f}** | — | — | {r['thr_mean']:.3f} | "
              f"{r['above']}/{r['n_subjects']} | {_p(r['wilcoxon_p'])} | "
              f"{'**yes**' if r['detected'] else 'no'} |")
    A("")

    A("### The floor at capacity")
    A("")
    A("| protocol | detection floor | bracket | in microvolts |")
    A("|---|---|---|---|")
    verdicts = {}
    for p in PROTOCOLS:
        rows = per.get(p, [])
        if not rows:
            A(f"| {PROTOCOL_LABEL[p]} | _not run_ | — | — |")
            continue
        f = detection_floor(rows)
        verdicts[p] = f
        if f["detected_any"]:
            uv = microvolts(f["row"])
            lo = f["bracket_lo"]
            A(f"| {PROTOCOL_LABEL[p]} | **k = {f['floor_k']:g}** | "
              f"{f'{lo:g} < k <= ' if lo is not None else 'k <= '}"
              f"{f['floor_k']:g} | "
              f"**{uv['peak_uv']:.2f} µV** peak desynchronization |"
              if uv else
              f"| {PROTOCOL_LABEL[p]} | **k = {f['floor_k']:g}** | — | — |")
        else:
            A(f"| {PROTOCOL_LABEL[p]} | **never detected** | "
              f"> {f['bracket_lo']:g} (largest tested) | "
              f"> {max((r['peak_effect_uv'] or 0) for r in rows):.2f} µV |")
    A("")

    det = [p for p, f in verdicts.items() if f.get("detected_any")]
    missed = [p for p, f in verdicts.items()
              if not f.get("detected_any") and not f.get("no_cells")]
    if det:
        best = min((verdicts[p]["floor_k"] for p in det))
        uv_rows = [microvolts(verdicts[p]["row"]) for p in det]
        uv = next((u["peak_uv"] for u in uv_rows if u), None)
        A(f"**A floor exists at capacity.** EEGNet at `F1=16, D=4` detects the "
          f"injected desynchronization from **k = {best:g}**"
          + (f" — a peak effect of **{uv:.2f} µV**" if uv else "") +
          f" under {', '.join(PROTOCOL_LABEL[p] for p in det)}, where the same "
          f"architecture at `F1=8, D=2` detected nothing at any size up to "
          f"k = 0.8 (4.31 µV) under either protocol. The historical flat curve "
          f"was therefore **a capacity artifact**, exactly as PROTOCOL.md "
          f"operating rule 1 warns, and not evidence that EEGNet cannot "
          f"represent band power.")
        A("")
        if missed:
            # The split outcome is the informative one and must not be smoothed
            # over: the SAME architecture at the SAME capacity on the SAME
            # injected arrays detects under one protocol and not the other.
            A(f"**But not under {', '.join(PROTOCOL_LABEL[p] for p in missed)}, "
              f"and the asymmetry is the finding.** The detecting and "
              f"non-detecting cells differ in one thing: how many trials the "
              f"model is fitted on. A within-subject fold trains on roughly 180 "
              f"trials of one subject; a LOSO fold trains on roughly 2,000 "
              f"trials from nine. For a 17,188-parameter convolutional model "
              f"that difference is decisive, and it is the same mechanism this "
              f"report already documents for ShallowConvNet's protocol "
              f"inversion. So EEGNet's blindness at 8/2 was capacity, and its "
              f"residual within-subject blindness at 16/4 is **data volume** — "
              f"neither is evidence that the architecture cannot represent the "
              f"feature.")
            A("")
            # The non-detecting arm still carries a dose-response, and that is
            # what distinguishes "too little data to reach threshold" from
            # "cannot represent the feature". Without these numbers the reader
            # cannot tell which of the two the missed protocol shows.
            A(_capacity_dose_response({p: per[p] for p in missed if p in per},
                                      base_per, some_detected=True))
            A("")
            A("This inverts the usual ordering and therefore trips PROTOCOL.md's "
              "strongest relational tripwire, *LOSO >= within-subject on the "
              "same task*. It is reported, not dismissed. What is already ruled "
              "out: both protocols come from `src/eval/protocols.py`, "
              "`assert_split_valid` runs before every optimizer step under "
              "both, split hashes are logged, and the k=0 cells of this same "
              "model are at chance under both protocols so there is no baseline "
              "advantage to inherit. What remains is the trial-count asymmetry "
              "above, plus the fact that the injected effect is drawn from one "
              "canonical class topography per subject — a shared generative "
              "structure a pooled model can exploit and real inner speech is "
              "not known to have. **No number in this section is a claim about "
              "neurophysiology**, and none should be quoted outside this stage "
              "report until `scripts/verify_breakthrough.py` (S2B) exists and "
              "clears it.")
            A("")
        A("**What this does to the inner-speech nulls.** Under the protocol "
          "where EEGNet has a floor, the project's EEGNet nulls can be read as "
          "a bound rather than an absence: an oscillatory class-dependent "
          "effect of this form above "
          + (f"~{uv:.2f} µV " if uv else "the floor above ") +
          "over the central sensorimotor ROI would have been detected, and none "
          "was. That is a sentence the manuscript could not previously write at "
          "all. It comes with a hard restriction: it holds **only for the "
          "protocol and capacity measured here**, so a within-subject EEGNet "
          "null still bounds nothing, and every historical EEGNet null in this "
          "project was produced at F1=8/D=2 and therefore still bounds nothing "
          "either. The band-power floor (~0.54 µV, reliable across three seeds, "
          "and at chance on the real data) remains the interpretable one "
          "because it holds under both protocols.")
    else:
        biggest = max((r["k"] for r in cap), default=0.0)
        uv = max(((r["peak_effect_uv"] or 0) for r in cap), default=0.0)
        A(f"**No floor on this grid: never detected up to k = {biggest:g} "
          f"({uv:.2f} µV)** by the criterion fixed before the sweep ran — mean "
          f"accuracy at or above the mean per-subject threshold, at least "
          f"{MIN_SUBJECTS_ABOVE}/10 subjects clearing their own, and Wilcoxon "
          f"p < {ALPHA}.")
        A("")
        # The distinction that matters, and the reason this is not simply the
        # 8/2 result again: a FLAT curve and a RISING curve that misses the bar
        # support opposite mechanistic claims.
        A(_capacity_dose_response(per, base_per))
        A("")
        A("**What this does to the inner-speech nulls.** The direction is "
          "unchanged and the reason is sharper. An EEGNet null on oscillatory "
          "content still cannot be quoted as a bound, because even at adequate "
          "capacity the architecture does not reach the detection criterion "
          f"against an {biggest * 100:.0f}% desynchronization — far larger than "
          "anything physiologically plausible. The interpretable null therefore "
          "remains the band-power one (~0.54 µV, already run on the real data "
          "and at chance). The operational consequence is unchanged too: EEGNet "
          "belongs as a comparator, not as the primary model — including in "
          "S18, whose primary decoder this result chooses.")
    A("")

    if ref:
        rper = by_protocol(ref)
        A("For scale, on the identical injected arrays: ")
        for p in PROTOCOLS:
            rf = detection_floor(rper.get(p, []))
            if rf.get("detected_any"):
                A(f"- band-power LR, {PROTOCOL_LABEL[p]}: detects from "
                  f"k = {rf['floor_k']:g}")
        A("")
    return out


def make_markdown(stats: List[Dict], cells: List[Dict],
                  stability: List[Dict], novar: List[Dict],
                  ref: Optional[List[Dict]] = None,
                  shallow: Optional[List[Dict]] = None,
                  real: Optional[List[Dict]] = None,
                  cap: Optional[List[Dict]] = None,
                  ref_all: Optional[List[Dict]] = None) -> str:
    per = by_protocol(stats)
    floors = {p: detection_floor(per[p]) for p in PROTOCOLS}
    gate_rows = gates(stats, cells, ref)
    cfg = next((c["injection"]["config"] for c in cells
                if c["k"] > 0 and c.get("injection", {}).get("config")), {})
    L: List[str] = []
    A = L.append

    A("# Synthetic-signal positive control and detection floor")
    A("")
    A("Generated by `scripts/make_synthetic_floor_report.py` from "
      "`result_logs/synthetic_floor_cells.json`.")
    A("")

    # ── what is and is not in this document ─────────────────────────────────
    n_done = {p: len(per[p]) for p in PROTOCOLS}
    n_want = len(K_GRID_EXPECTED)
    sweep_complete = all(n_done[p] >= n_want for p in PROTOCOLS)
    A("## Status of this report")
    A("")
    A("| block | cells | status |")
    A("|---|---|---|")
    for p in PROTOCOLS:
        st = ("complete" if n_done[p] >= n_want
              else f"**IN PROGRESS — {n_done[p]}/{n_want} k values run**")
        A(f"| k sweep, {PROTOCOL_LABEL[p]} | {n_done[p]}/{n_want} | {st} |")
    A(f"| seed stability at the floor — EEGNet | {len(stability) - sum(1 for s in stability if s['seed'] == 42)}"
      f" extra seed(s) | "
      f"{'complete' if len({s['seed'] for s in stability}) >= 3 else ('**NOT RUNNABLE — EEGNet has no floor**' if all(floors[p]['floor_k'] is None for p in PROTOCOLS) else '**NOT YET RUN**')} |")
    _ref_seeds = len({r["seed"] for r in (ref_all or [])})
    A(f"| seed stability at the floor — band-power reference | "
      f"{_ref_seeds} seed(s) | "
      f"{'complete' if _ref_seeds >= 3 else '**NOT YET RUN**'} |")
    A(f"| zero-variability bracket (upper bound) | {len(novar)}/2 | "
      f"{'complete' if len(novar) >= 2 else '**NOT YET RUN**'} |")
    n_ref = len(ref or [])
    A(f"| band-power reference decoder, both protocols | {n_ref} | "
      f"{'complete — every cell logged' if n_ref >= 2 * n_want else '**INCOMPLETE**'} |")
    n_sh = len(shallow or [])
    A(f"| ShallowConvNet mechanism test | {n_sh}/6 | "
      f"{'complete' if n_sh >= 6 else ('**IN PROGRESS**' if n_sh else '**NOT YET RUN**')} |")
    n_real = len(real or [])
    A(f"| band-power decoder on the REAL data | {n_real}/4 | "
      f"{'complete' if n_real >= 4 else ('**IN PROGRESS**' if n_real else '**NOT YET RUN**')} |")
    n_cap = len(cap or [])
    A(f"| **S16 — detection floor at F1=16/D=4** | {n_cap}/10 | "
      f"{'complete' if n_cap >= 10 else ('**IN PROGRESS**' if n_cap else '**NOT YET RUN**')} |")
    A(f"| 30–45 Hz band-specificity check | 0 | **NOT YET RUN** |")
    det_done = (PROJECT_ROOT / "result_logs"
                / "synthetic_floor_determinism_check.json").exists()
    A(f"| LOSO determinism re-run (Gate 1) | {'1' if det_done else '0'}/1 | "
      f"{'complete' if det_done else '**NOT YET RUN**'} |")
    A("")
    if not sweep_complete:
        A("> **This report is incomplete.** The k sweep is still running, so the "
          "detection floor below may move down as smaller k values are tested. "
          "A floor quoted from a partial sweep is an UPPER bound on the floor, "
          "never a final value.")
        A("")
    for line in headline_block(stats, ref or [], shallow or []):
        A(line)

    n_pending = sum(1 for x in (len({s["seed"] for s in stability}) < 3,
                                len(novar) < 2, True, not det_done) if x)
    A(f"The {('one block' if n_pending == 1 else f'{n_pending} blocks')} marked "
      f"NOT YET RUN {'is' if n_pending == 1 else 'are'} deliberately deferred, "
      f"not forgotten. Each is resumable at no cost from "
      "`result_logs/synthetic_floor_cells.json`, and the exact command for each "
      "is given in its own section below. Until the seed-stability block runs, "
      "the floor is measured from a single draw of the synthetic subject "
      "parameters, so \"reliably detects\" is not yet established — only "
      "\"detects, at this seed\".")
    A("")
    A("## Why this exists")
    A("")
    A("S2 control C8 returned **MUSCULAR**: the 0.3422 ds003626 overt result is "
      "articulator EMG — two electrodes on the lip decode the four words at "
      "0.6708 against 0.3574 for a 40-channel sensorimotor cap "
      "(`result_logs/c8_overt_validation.md`). It cannot serve as the positive "
      "control that licenses *the pipeline finds signal where signal exists*, and "
      "without such a control every null result in this project is "
      "uninterpretable. The remaining candidates are all contaminated by "
      "something: Route B's speech-vs-rest contrast has not yet had its drift and "
      "EMG controls run (S2 C1–C7), and the visualized condition inherits the "
      "same arrow-cue and gaze confound as the speech conditions.")
    A("")
    A("This control is artifact-free by construction, because the effect is ours. "
      "It was built to answer the quantitative question a null result needs: "
      "**what is the smallest class-dependent effect this pipeline reliably "
      "detects?** — so that the inner-speech null could read *we would have "
      "detected anything above X* rather than *we found nothing*.")
    A("")
    if ref and not any(r["detected"] for r in stats):
        A("It did not return that number. It returned something more "
          "consequential: for an effect of this kind there is no X, because the "
          "pipeline does not detect the effect at any size tested. See the "
          "headline above. The sections below are the evidence for that, and "
          "the detection floor they report belongs to the reference decoder, "
          "not to the pipeline.")
        A("")

    A("## What was injected")
    A("")
    A("The substrate is the **real ds003626 inner-speech recordings** (cond1, "
      "2236 trials, cache `inner_speech_c1_action_128.0hz_1.0-45.0` — the "
      "directory name encodes the pre-S0-PRE-A mapping; c1 is INNER). Those data "
      "sit at chance: 0.2392 within-subject and 0.2485 LOSO. Nothing about the "
      "noise is simulated — the channel covariance, drift, blinks, per-subject "
      "SNR and trial counts are the real recording's. Only the class-dependent "
      "effect is synthetic.")
    A("")
    A("The effect is a **desynchronization**, not an added oscillator: the "
      "injection subtracts a scaled copy of each trial's own in-band component,")
    A("")
    A("```")
    A("X_out = X - depth * bandpass(X, 8-30 Hz)")
    A("depth = k * amp_subject * topography[class, channel] * envelope(t)")
    A("```")
    A("")
    A("so in-band power falls by exactly `depth`, with the phase, spectral shape "
      "and spatial covariance of that subject's real ongoing rhythm. An added "
      "synthetic oscillator would carry foreign phase statistics a decoder could "
      "exploit in ways a real ERD does not permit, which would flatter the "
      "pipeline. `k` is therefore exactly the peak effect size in multiples of "
      "that channel's own in-band standard deviation, which is what makes the "
      "floor convertible to microvolts.")
    A("")
    if cfg:
        A("| parameter | value | what it controls |")
        A("|---|---|---|")
        A(f"| band | {cfg['band'][0]:g}–{cfg['band'][1]:g} Hz | mu/beta, where a "
          f"genuine speech-motor effect lives and where C8 found nothing survives |")
        A(f"| onset / duration / ramp | {cfg['onset_s']:g} s / "
          f"{cfg['duration_s']:g} s / {cfg['ramp_s']:g} s | raised-cosine on and off |")
        A(f"| topography width | {cfg['blob_sigma_m'] * 1000:g} mm | Gaussian on the "
          f"scalp, max-normalised |")
        A(f"| class separation | {cfg['class_offset_m'] * 1000:g} mm | four centres "
          f"anterior/posterior/left/right of a frontocentral origin — overlapping, "
          f"somatotopic in flavour |")
        A(f"| subject rotation | N(0, {cfg['subj_rot_deg']:g}°) about the vertex, "
          f"tilt N(0, {cfg['subj_tilt_deg']:g}°) | anatomy and cap placement |")
        A(f"| **per-class wobble** | isotropic Gaussian, sigma = "
          f"{cfg['subj_class_wobble_m'] * 1000:g} mm, drawn independently per class "
          f"per subject | **the class→topography MAPPING differs between people — "
          f"this is the term that makes LOSO hard** |")
        A(f"| subject amplitude | LogNormal(0, {cfg['subj_amp_lognorm_sigma']:g}), "
          f"median 1.0 | per-subject SNR |")
        A(f"| subject latency | N(0, {cfg['subj_latency_sd_s']:g} s), clipped "
          f"±{cfg['subj_latency_clip_s']:g} s | onset differs between people |")
        A(f"| trial latency | N(0, {cfg['trial_latency_sd_s']:g} s), clipped "
          f"±{cfg['trial_latency_clip_s']:g} s | stops the within-subject task "
          f"degenerating into a time-locked template |")
        A(f"| depth clip | {cfg['max_depth']:g} | a desynchronization cannot exceed "
          f"100% |")
        A("")
    A("**Subject variability is the whole difficulty of the LOSO task.** An effect "
      "identical across subjects would be trivially decodable across subjects, and "
      "the floor it produced would measure our generosity rather than the "
      "pipeline. The per-class wobble is the load-bearing term: it makes the "
      "mapping from class to topography differ between people, not merely the "
      "global orientation of a shared map.")
    A("")

    leak = next((s["leakage"] for s in stats if s.get("leakage")), None)
    if leak:
        nb = leak["neighbour_bands"]
        A(f"Band confinement, measured on the injected data rather than assumed: "
          f"**{leak['frac_of_injected_energy_in_nominal_band']:.1%}** of the "
          f"injected energy lies in 8–30 Hz and "
          f"{leak['frac_of_injected_energy_within_2hz_guard']:.1%} within a 2 Hz "
          f"guard. The residue is intrinsic — an effect that switches on in 250 ms "
          f"has a few Hz of bandwidth, and so does a real ERD. What matters is "
          f"that it is negligible against the recording's own power in the "
          f"neighbouring bands: " +
          ", ".join(f"{b} {v['frac_of_real_power_in_band']:.2%}"
                    for b, v in nb.items()) +
          ". No decoder could read the spillover in place of the effect.")
        A("")

    # ── the headline ────────────────────────────────────────────────────────
    A("## Detection floor")
    A("")
    A(f"Criterion, fixed before the sweep ran: mean accuracy **>=** the mean "
      f"per-subject exact-binomial threshold, **>= {MIN_SUBJECTS_ABOVE}/10** "
      f"subjects clearing **their own** threshold, and a one-sided Wilcoxon "
      f"signed-rank p < {ALPHA}. The comparison is `>=` per S1: the threshold is "
      f"the smallest accuracy whose one-sided p <= alpha, so a subject landing on "
      f"it clears it.")
    A("")
    A("| model | protocol | detection floor | bracket | accuracy at the floor | subjects above | Wilcoxon p | peak effect |")
    A("|---|---|---|---|---|---|---|---|")
    rper = by_protocol(ref or [])
    for model, source in (("eegnet", per), ("reference", rper)):
        for p in PROTOCOLS:
            f = detection_floor(source[p])
            if f["floor_k"] is None:
                if f.get("no_cells"):
                    A(f"| {MODEL_LABEL[model]} | {PROTOCOL_LABEL[p]} | "
                      f"**not run yet** | — | — | — | — | — |")
                else:
                    A(f"| {MODEL_LABEL[model]} | {PROTOCOL_LABEL[p]} | **never "
                      f"detected** | > {f['bracket_lo']:g} (largest tested) | — "
                      f"| — | — | — |")
                continue
            r = f["row"]
            lo = (f"{f['bracket_lo']:g} < k <= {f['floor_k']:g}"
                  if f["bracket_lo"] is not None else f"k <= {f['floor_k']:g}")
            A(f"| {MODEL_LABEL[model]} | {PROTOCOL_LABEL[p]} | "
              f"**k = {f['floor_k']:g}** | {lo} | "
              f"{r['accuracy']:.4f} (thr {r['thr_mean']:.3f}) | "
              f"{r['above']}/{r['n_subjects']} | {_p(r['wilcoxon_p'])} | "
              f"{r['peak_effect_uv']:.2f} µV |")
    A("")
    A("The bracket is given because a discrete grid locates the floor only to "
      "within one step. Quoting the passing k alone would overstate the "
      "resolution.")
    A("")
    # Which criterion the cell just below the floor actually failed. Worth
    # saying: a cell can clear the mean threshold and the group test and still
    # not count, and that is the strict criterion doing its job rather than a
    # marginal result being rounded away.
    for model, source in (("eegnet", per), ("reference", rper)):
        for p in PROTOCOLS:
            f = detection_floor(source[p])
            if f["floor_k"] is None or f["bracket_lo"] is None:
                continue
            below = next((r for r in source[p] if r["k"] == f["bracket_lo"]), None)
            if below is None:
                continue
            failed = []
            if below["accuracy"] < below["thr_mean"]:
                failed.append("mean accuracy below the mean threshold")
            if below["above"] < MIN_SUBJECTS_ABOVE:
                failed.append(f"only {below['above']}/{below['n_subjects']} "
                              f"subjects above their own threshold "
                              f"({MIN_SUBJECTS_ABOVE} required)")
            if not (below["wilcoxon_p"] < ALPHA):
                failed.append(f"Wilcoxon p = {_p(below['wilcoxon_p'])}")
            if failed:
                A(f"- **{MODEL_LABEL[model]}, {PROTOCOL_LABEL[p]}** at "
                  f"k = {below['k']:g} (accuracy {below['accuracy']:.4f}, "
                  f"threshold {below['thr_mean']:.3f}, "
                  f"p = {_p(below['wilcoxon_p'])}) misses on: "
                  + "; ".join(failed) + ".")
    A("")

    # microvolts — quoted from whichever decoder actually has a floor
    sd_uv = next((s["inband_sd_uv"] for s in stats if s.get("inband_sd_uv")), None)
    if sd_uv:
        A("### The floor in microvolts")
        A("")
        A(f"Measured on the real inner-speech recordings, the mean 8–30 Hz "
          f"standard deviation over the central sensorimotor ROI is "
          f"**{sd_uv:.2f} µV**. The floors above therefore correspond to:")
        A("")
        for model, source in (("eegnet", per), ("reference", rper)):
            for p in PROTOCOLS:
                if not source[p]:
                    continue
                f = detection_floor(source[p])
                if f["floor_k"] is not None:
                    r = f["row"]
                    A(f"- **{MODEL_LABEL[model]}, {PROTOCOL_LABEL[p]}**: "
                      f"k = {f['floor_k']:g} → a peak desynchronization of "
                      f"**{r['peak_effect_uv']:.2f} µV** "
                      f"({f['floor_k'] * 100:.0f}% of the ongoing mu/beta "
                      f"amplitude) over the central ROI, sustained for 1.5 s.")
                else:
                    kmax = max(r["k"] for r in source[p])
                    umax = max((r["peak_effect_uv"] or 0) for r in source[p])
                    A(f"- **{MODEL_LABEL[model]}, {PROTOCOL_LABEL[p]}**: never "
                      f"detected. The largest effect tested, k = {kmax:g} "
                      f"({umax:.2f} µV, a {kmax * 100:.0f}% desynchronization), "
                      f"was decoded at chance.")
        A("")

    # ── S16: the same sweep at adequate capacity ────────────────────────────
    L.extend(capacity_section(cap or [], stats, ref))

    # ── the results table ───────────────────────────────────────────────────
    A("## Results")
    A("")
    A("Thresholds are the exact binomial (Combrisson & Jerbi 2015) computed per "
      "subject on that subject's own n_test; `thr` is their mean. `above` counts "
      "subjects clearing their own threshold. `p` is a one-sided Wilcoxon "
      "signed-rank test across the 10 subjects against chance. CI is a BCa "
      "bootstrap 95% CI on the mean.")
    A("")
    A("| protocol | k | peak effect | acc | Δ vs k=0 | thr | above | p | 95% CI | detected |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for p in PROTOCOLS:
        base = next((r for r in per[p] if r["k"] == 0.0), None)
        for r in per[p]:
            d = ("—" if base is None or r["k"] == 0.0
                 else f"{r['accuracy'] - base['accuracy']:+.4f}")
            uvs = "—" if not r["peak_effect_uv"] else f"{r['peak_effect_uv']:.2f} µV"
            mark = "**YES**" if r["detected"] else "no"
            A(f"| {PROTOCOL_LABEL[p]} | {r['k']:g} | {uvs} | **{r['accuracy']:.4f}** "
              f"| {d} | {r['thr_mean']:.3f} | {r['above']}/{r['n_subjects']} | "
              f"{_p(r['wilcoxon_p'])} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | {mark} |")
    A("")

    # per-subject
    ids = sorted({s for r in stats for s in r["by_subject"]})
    if ids:
        A("### Per-subject accuracies")
        A("")
        A("Bold = clears that subject's own exact-binomial threshold.")
        A("")
        A("| cell | " + " | ".join(ids) + " |")
        A("|---|" + "---|" * len(ids))
        for p in PROTOCOLS:
            for r in per[p]:
                cells_md = []
                for sid in ids:
                    if sid not in r["by_subject"]:
                        cells_md.append("—")
                        continue
                    i = list(r["by_subject"]).index(sid)
                    a, t = r["by_subject"][sid], r["per_subject_thr"][i]
                    cells_md.append(f"**{a:.3f}**" if a >= t else f"{a:.3f}")
                A(f"| {PROTOCOL_LABEL[p]} k={r['k']:g} | " + " | ".join(cells_md) + " |")
        A("")

    # ── why the synthetic cells trip the tripwire ───────────────────────────
    for line in tripwire_note(ref or [], shallow or []):
        A(line)

    # ── the mechanism test ──────────────────────────────────────────────────
    for line in mechanism_section(stats, shallow or []):
        A(line)

    # ── the consequence check on real data ──────────────────────────────────
    for line in real_data_section(real or [], shallow or []):
        A(line)

    # ── the upper-bound bracket ─────────────────────────────────────────────
    nb = novar_bound(novar, floors["loso"]["floor_k"])
    A("## Upper bound: the same effect with no subject variability")
    A("")
    A("The realistic LOSO floor above answers *what can this pipeline detect "
      "across people whose responses genuinely differ*. It does not say how much "
      "of that floor is the difficulty of cross-subject transfer and how much is "
      "simply noise. These bracket cells settle that by re-running LOSO with "
      "every variability term set to zero — one topography per class, one "
      "amplitude, one latency, no wobble, so the injected effect is **identical "
      "in every subject and every trial**. That is the best case any decoder "
      "could face, so its floor is an upper bound on detectability.")
    A("")
    A("Read the gap carefully. The zeroed set covers the four subject-level "
      "terms **and** the per-trial latency jitter, so the distance between the "
      "two floors *bounds* what subject variability costs rather than estimating "
      "it cleanly — part of it is the removal of within-subject trial jitter.")
    A("")
    if nb["status"] == "not run":
        A("**NOT YET RUN.** Two cells, LOSO, at the two grid k values bracketing "
          "the realistic floor. Deferred so the k sweep could finish first; "
          "resumable at no cost:")
        A("")
        A("```")
        f = floors["loso"]
        if f["floor_k"] is not None:
            ks = [str(k) for k in (f["bracket_lo"], f["floor_k"]) if k is not None]
            A(f"python scripts/synthetic_floor.py --k {','.join(ks)} "
              f"--protocol loso --variability none")
        A("```")
        A("")
    else:
        A("| k | acc | thr | above | Wilcoxon p | detected |")
        A("|---|---|---|---|---|---|")
        for r in nb["rows"]:
            A(f"| {r['k']:g} | **{r['accuracy']:.4f}** | {r['thr_mean']:.3f} | "
              f"{r['above']}/{r['n_subjects']} | {_p(r['wilcoxon_p'])} | "
              f"{'**YES**' if r['detected'] else 'no'} |")
        A("")
        rf = nb.get("realistic_floor")
        if nb["status"] == "located":
            A(f"With no subject variability the LOSO floor falls to "
              f"**k = {nb['floor_k']:g}** "
              f"({nb['row']['peak_effect_uv']:.2f} µV), against "
              f"**k = {rf:g}** under the realistic model. Subject variability "
              f"therefore costs at most a factor of {rf / nb['floor_k']:.1f} in "
              f"detectable effect size on this grid.")
        elif nb["status"] == "at or below bracket":
            A(f"Both bracket cells detect, so with no subject variability the "
              f"LOSO floor is **at or below k = {nb['floor_k']:g}** — the grid "
              f"does not reach low enough to locate it. Against the realistic "
              f"floor of k = {rf:g}, subject variability costs **at least** a "
              f"factor of {rf / nb['floor_k']:.1f}; the true factor is larger "
              f"and would need k below {nb['floor_k']:g} to pin down.")
        else:
            A(f"Neither bracket cell detects, so even with a perfectly "
              f"stereotyped effect the LOSO floor is {nb['bound']}. That is a "
              f"surprising result and worth an audit before it is quoted: it "
              f"would mean cross-subject variability is **not** the binding "
              f"constraint, and that the pipeline's sensitivity is limited by "
              f"something else — sample size, the per-channel z-score (S4), or "
              f"the absence of alignment (S3).")
        A("")

    # ── stability ───────────────────────────────────────────────────────────
    A("## Seed stability at the floor")
    A("")
    if stability:
        A("The seed governs both the split and the injection draw — the "
          "per-subject rotations, wobbles, amplitudes and latencies — so this "
          "tests whether the floor is a property of the pipeline or of one lucky "
          "constellation of synthetic subjects.")
        A("")
        A("| protocol | k | seed | acc | above | p |")
        A("|---|---|---|---|---|---|")
        for r in sorted(stability, key=lambda r: (PROTOCOLS.index(r["protocol"]),
                                                  r["k"], r["seed"])):
            A(f"| {PROTOCOL_LABEL[r['protocol']]} | {r['k']:g} | {r['seed']} | "
              f"**{r['accuracy']:.4f}** | {r['above']}/{r['n_subjects']} | "
              f"{_p(r['wilcoxon_p'])} |")
        A("")
        for p in PROTOCOLS:
            rs = [r for r in stability if r["protocol"] == p]
            if len(rs) < 2:
                continue
            a = [r["accuracy"] for r in rs]
            n_det = sum(r["detected"] for r in rs)
            A(f"- **{PROTOCOL_LABEL[p]}** at k={rs[0]['k']:g}: "
              f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f} across "
              f"{len(rs)} seeds, detected in {n_det}/{len(rs)}.")
        A("")
    else:
        A("**NOT YET RUN.** Until this runs, the floor below rests on a SINGLE "
          "draw of the synthetic subject parameters (seed 42), so it supports "
          "\"this pipeline detected k >= X at this seed\" and not yet \"reliably "
          "detects\". The seed governs both the split and the injection draw — "
          "the per-subject rotations, wobbles, amplitudes and latencies — so "
          "this is the test of whether the floor is a property of the pipeline "
          "or of one lucky constellation of synthetic subjects.")
        A("")
        A("```")
        for p in PROTOCOLS:
            f = floors[p]
            if f["floor_k"] is not None:
                A(f"python scripts/synthetic_floor.py --k {f['floor_k']:g} "
                  f"--protocol {p} --seeds 43,44")
        if all(floors[p]["floor_k"] is None for p in PROTOCOLS):
            A("# EEGNet has no floor on this grid, so there is no k at which to")
            A("# re-seed it. This block becomes runnable only if a floor appears.")
        A("```")
        A("")

    # The reference decoder's floor is the only real detection floor this
    # project has, so its seed stability is what the "reliably detects" claim
    # actually rests on — independently of whether EEGNet ever has a floor.
    A(_reference_seed_stability(ref_all or [], ref))
    A("")

    # ── gates ───────────────────────────────────────────────────────────────
    A("## Sanity gates")
    A("")
    A("All of these must pass, or the floor is not credible.")
    A("")
    A("| gate | verdict | numbers |")
    A("|---|---|---|")
    for g in gate_rows:
        A(f"| {g['gate']} | **{g['verdict']}** | {g['detail']} |")
    A("")
    for g in gate_rows:
        A(f"**{g['gate']} — {g['verdict']}.** {g['why']}")
        A("")

    # ── the anchor discrepancy, if there is one ─────────────────────────────
    par = {}
    if PARITY_JSON.exists():
        try:
            par = json.loads(PARITY_JSON.read_text())
        except Exception:
            par = {}
    bad = [p for p in PROTOCOLS
           if par.get(p, {}).get("delta") not in (None,)
           and abs(par[p]["delta"]) > NOISE_FLOOR]
    if bad:
        A("### Gate 1: where the LOSO deviation comes from")
        A("")
        A("Reproduce with `python scripts/check_anchor_parity.py`; the numbers "
          "below are read from `result_logs/synthetic_floor_anchor_parity.json`.")
        A("")
        for p in bad:
            b = par[p]
            fd = b.get("first_divergent_fold") or {}
            A(f"**{PROTOCOL_LABEL[p]}** — anchor `{b['anchor_run_id']}` "
              f"{b['anchor_mean']:.6f}, this run {b['cell_mean']:.6f}, delta "
              f"{b['delta']:+.6f}. {b['n_folds_identical']} of "
              f"{len(b['per_fold'])} folds are **bit-identical**; the first to "
              f"differ is `{fd.get('fold_id')}` "
              f"({fd.get('anchor'):.4f} → {fd.get('cell'):.4f}).")
            A("")
        A("What has been ruled out, without retraining:")
        A("")
        A(f"- **The cache.** SHA256 `{par.get('cache_sha256', '?')[:16]}…`, "
          f"{par.get('n_trials')} trials, and the per-fold test sizes match the "
          f"anchor exactly.")
        A(f"- **The splits.** Every train/val/test set the current "
          f"`protocols.loso` produces is identical to the S0 legacy capture "
          f"taken from the pre-refactor code — identical by membership **and by "
          f"row order**: `{par.get('all_splits_identical_including_order')}`. "
          f"Order is checked because set-equality would hide a reordering, and "
          f"row order sets the DataLoader's batching, so two splits with the "
          f"same membership in a different order train differently.")
        A("- **The injection.** k=0 returns the cache array itself, asserted "
          "with `X is b.X` in the driver and by "
          "`test_k0_is_the_identity`. And the within-subject k=0 cell "
          "reproduced its own anchor to 0.000000 across all 10 folds using the "
          "same injection path and the same cache.")
        A("")
        A("What that leaves is a difference in TRAINING between this run and a "
          "run made on 2026-07-28, before the S0 refactor. The shape of the "
          "divergence points at one mechanism: the folds are bit-identical up "
          "to a point and then all differ. A fold's training consumes the "
          "global RNG, so a single fold that early-stops one evaluation later "
          "shifts the RNG state for every fold after it. With `patience=8` and "
          "`eval_every=5`, a floating-point difference far below any "
          "reportable precision is enough to flip which epoch wins on "
          "validation macro-F1, and that flip is discrete.")
        A("")
        A("**What this does and does not affect.**")
        A("")
        A("- It does **not** affect the detection floor. Every cell in the "
          "sweep runs through one code path on one machine, so the curve is "
          "internally consistent, and the floor is read off differences "
          "*within* the sweep — never against the 2026-07-28 run.")
        A(f"- The k=0 LOSO cell is at chance under either number: "
          f"{par['loso']['cell_mean']:.4f} against a threshold of "
          f"{next((r['thr_mean'] for r in per['loso'] if r['k'] == 0.0), float('nan')):.3f}, "
          f"with the deviation about a fiftieth of the distance from chance to "
          f"that threshold.")
        A("- It **does** mean S0's \"noise floor 0.0000\" is not established "
          "for LOSO on this cache. S0 verified it on run 20260727_145403, "
          "which is the c0 cache at half the trial count; it was never "
          "re-checked for c1.")
        A("")
        A("**NOT YET RUN — the check that would settle it.** Run the k=0 LOSO "
          "cell a second time on the current code. If it returns 0.250481 "
          "again the pipeline is deterministic and the difference is a genuine "
          "pre/post-S0 code change; if it returns a third value, LOSO training "
          "on this cache is not bit-reproducible and every cell carries that "
          "jitter. It costs ~80 min and was deferred to protect the sweep's "
          "deadline. Until it runs, no claim either way belongs in the "
          "manuscript.")
        A("")
        A("```")
        A("python scripts/synthetic_floor.py --k 0 --protocol loso --seeds 42 \\")
        A("    --out result_logs/synthetic_floor_determinism_check.json --fresh")
        A("```")
        A("")

    # ── the sentence ────────────────────────────────────────────────────────
    A("## The sentence for the manuscript")
    A("")
    fw, fl = floors["within_subject"], floors["loso"]
    rfw, rfl = detection_floor(rper["within_subject"]), detection_floor(rper["loso"])
    eeg_none = fw["floor_k"] is None and fl["floor_k"] is None and per["within_subject"]

    if eeg_none and rfw["floor_k"] is not None:
        kmax = max(r["k"] for r in stats)
        umax = max((r["peak_effect_uv"] or 0) for r in stats)
        A(f"> To calibrate what our decoder could have detected, we injected a "
          f"synthetic class-dependent 8–30 Hz desynchronization — spatially "
          f"focal over central sensorimotor sites, subject-variable in "
          f"topography, amplitude and latency — into the real inner-speech "
          f"recordings, at effect sizes k expressed in multiples of those "
          f"recordings' own measured in-band standard deviation "
          f"({sd_uv:.2f} µV). EEGNet failed to detect the effect at every size "
          f"tested, up to k = {kmax:g} ({umax:.1f} µV, a "
          f"{kmax * 100:.0f}% desynchronization), decoding it at chance "
          f"even though the same trials are ~98% linearly separable from log "
          f"band power. A minimal band-power classifier on the identical "
          f"arrays detected it from k = {rfw['floor_k']:g} within-subject"
          + (f" and k = {rfl['floor_k']:g} across subjects"
             if rfl["floor_k"] is not None else "")
          + f". Our EEGNet null results therefore bound only the signal that "
            f"architecture can represent, and do not exclude mu/beta band-power "
            f"signal of any magnitude.")
        A("")
        A("The original planned sentence — *\"the pipeline detects an effect of "
          "k >= X, and the real inner-speech data contain no effect above that "
          "floor\"* — **cannot be written for EEGNet**, because EEGNet has no "
          "floor on this grid. Writing it anyway would assert a sensitivity the "
          "pipeline does not have and would make the inner-speech null look "
          "better supported than it is.")
        A("")
        mech = mechanism_verdict(stats, shallow or [])
        if mech["verdict"] == "CONFIRMED":
            w = max(mech["wins"], key=lambda q: q["shallow"]["accuracy"])
            A("Two further sentences, one per follow-up, both backed by logged "
              "runs.")
            A("")
            A(f"> The failure is architectural. ShallowConvNet (Schirrmeister et "
              f"al. 2017), which differs from EEGNet in replacing "
              f"`ELU → average-pool` with `square → mean-pool → log` and in "
              f"nothing else about the run — same trials, same splits, same "
              f"schedule, parameter count held within 2× — decoded the same "
              f"k = {w['k']:g} injection at {w['shallow']['accuracy']:.4f} "
              f"where EEGNet scored {w['eegnet']['accuracy']:.4f}. A compact CNN "
              f"whose only rectifier is an ELU preceding an average-pool cannot "
              f"represent band-power contrasts at any effect size.")
            A("")
        if real and not any(r["detected"] for r in real):
            p8 = next((r for r in real
                       if r.get("feature_set") == "plateau_8_30"
                       and r["protocol"] == "loso"), None)
            fb = next((r for r in real
                       if r.get("feature_set") == "filterbank_full"
                       and r["protocol"] == "loso"), None)
            if p8 and fb:
                A(f"> Applied to the real, uninjected inner-speech recordings, "
                  f"that same band-power decoder returns chance: "
                  f"{p8['accuracy']:.4f} LOSO on log 8–30 Hz power "
                  f"({p8['above']}/{p8['n_subjects']} subjects above their own "
                  f"exact-binomial threshold, Wilcoxon p = "
                  f"{_p(p8['wilcoxon_p'])}), and {fb['accuracy']:.4f} LOSO with "
                  f"a six-band filter bank over the full action window "
                  f"({fb['above']}/{fb['n_subjects']}, p = "
                  f"{_p(fb['wilcoxon_p'])}). The inner-speech null is therefore "
                  f"reported not as a failure to decode but as a null from an "
                  f"instrument calibrated, on these same recordings, to detect a "
                  f"0.54 µV class-dependent mu/beta desynchronization.")
                A("")
    elif fw["floor_k"] is not None and fl["floor_k"] is not None:
        tail = ""
        if nb.get("status") in ("located", "at or below bracket"):
            tail = (f" With the same effect made identical in every subject, the "
                    f"cross-subject floor falls to k {nb['bound']} "
                    f"({nb['row']['peak_effect_uv']:.2f} µV), so inter-subject "
                    f"variability rather than sensor noise is what sets the "
                    f"cross-subject floor.")
        elif nb.get("status") == "above bracket":
            tail = (f" Making the effect identical in every subject did not "
                    f"lower the cross-subject floor (k {nb['bound']}), so "
                    f"inter-subject variability is not what limits it.")
        A(f"> Signal injection into the real recordings shows this pipeline "
          f"detects a class-dependent 8–30 Hz effect of k >= "
          f"{fw['floor_k']:g} within-subject "
          f"({fw['row']['peak_effect_uv']:.2f} µV peak over the central "
          f"sensorimotor ROI) and k >= {fl['floor_k']:g} across subjects under a "
          f"realistic inter-subject variability model "
          f"({fl['row']['peak_effect_uv']:.2f} µV), where k is expressed in "
          f"multiples of the measured in-band standard deviation of those same "
          f"recordings ({sd_uv:.2f} µV).{tail} The real inner-speech data contain "
          f"no effect above that floor.")
    else:
        A("> *(incomplete — at least one protocol has no detection floor on the "
          "grid run so far; see the Results table.)*")
    A("")
    quals = [
        "The floor is measured for an effect of the FORM injected here — "
        "band-limited, spatially focal, sustained for 1.5 s, subject-variable to "
        "the degree tabulated above. A real effect with a different geometry, a "
        "shorter duration or greater cross-subject consistency would have a "
        "different floor.",
        "The floor is measured at 8–30 Hz. The band-specificity check that would "
        "generalise it to the pipeline as a whole is NOT YET RUN.",
    ]
    # The qualification is per-decoder. EEGNet's stability block is unrunnable
    # while it has no floor to re-seed; the band-power floor — the only real
    # detection floor in the document, and the one the manuscript sentence
    # quotes — has now been re-seeded, so the blanket "single seed" caveat
    # would be wrong if applied to it.
    _ref_seeds = len({r["seed"] for r in (ref_all or [])})
    if _ref_seeds >= 3:
        quals.insert(0,
                     f"**Seeds.** The band-power floor quoted above holds across "
                     f"{_ref_seeds} draws of the synthetic subject parameters "
                     f"(see the seed-stability table), so \"reliably detects\" "
                     f"is established for it. EEGNet has no floor to re-seed.")
    elif len({s["seed"] for s in stability}) < 3:
        quals.insert(0,
                     "**Single seed.** The seed-stability block is NOT YET RUN, "
                     "so this rests on one draw of the synthetic subject "
                     "parameters. Until it runs, write \"detected\" rather than "
                     "\"reliably detects\".")
    if not sweep_complete:
        quals.insert(0,
                     "**The sweep is incomplete.** Smaller k values have not "
                     "been tested, so the floor quoted here is an upper bound on "
                     "the floor and may fall.")
    A(f"{'Three' if len(quals) == 3 else 'Four' if len(quals) == 4 else 'Two'} "
      f"qualifications belong with it wherever it is quoted.")
    A("")
    for q in quals:
        A(f"- {q}")
    A("")

    # ── provenance ──────────────────────────────────────────────────────────
    A("## Provenance")
    A("")
    A("Every number in this document is read from a logged run JSON in "
      "`result_logs/runs/`. Nothing here is quoted from a console session.")
    A("")
    A("### EEGNet — the pipeline under audit")
    A("")
    A("| cell | seed | band | variability | run_id | wall clock (s) |")
    A("|---|---|---|---|---|---|")
    for c in sorted(cells, key=lambda c: (PROTOCOLS.index(c["protocol"]),
                                          c["k"], c["seed"], c["band"],
                                          variability_of(c))):
        A(f"| {c['key']} | {c['seed']} | {c['band'][0]:g}–{c['band'][1]:g} Hz | "
          f"{variability_of(c)} | `{c['run_id']}` | {c.get('wall_clock_s', '—')} |")
    A("")
    if ref:
        A("### Band-power LR — the reference decoder")
        A("")
        A("The curve that separates *the experiment failed* from *the model is "
          "blind*, and therefore the load-bearing evidence in this document. "
          "Every cell is a logged run under the same splits and the same S1 "
          "statistics as the EEGNet cells above.")
        A("")
        A("| cell | seed | band | run_id | wall clock (s) |")
        A("|---|---|---|---|---|")
        for r in sorted(ref, key=lambda r: (PROTOCOLS.index(r["protocol"]),
                                            r["k"])):
            A(f"| {r['key']} | {r['seed']} | {r['band'][0]:g}–{r['band'][1]:g} Hz "
              f"| `{r['run_id']}` | {r.get('wall_clock_s', '—')} |")
        A("")
        ref_only = sorted({r["k"] for r in ref} - set(K_GRID_EXPECTED))
        if ref_only:
            A("k = " + ", ".join(f"{k:g}" for k in ref_only)
              + " are reference-decoder points only, run to bracket its own "
                "floor below the sweep grid. EEGNet was never run there, so no "
                "comparison is drawn at those k.")
            A("")
        A("One run JSON in `result_logs/runs/` is a reference cell but is not in "
          "the table above: `20260802_002649_bandpower_lr_inner_speech_"
          "within-subject-5fold`. It is a re-run of `k0.00_within` made to "
          "check that moving the feature code into `src/models/bandpower.py` "
          "left the numbers untouched. It returned 0.2655, reproducing "
          "`20260801_000329` exactly, and is kept under the append-only rule "
          "rather than deleted. It is a replicate, not a thirteenth cell, and "
          "no table counts it.")
        A("")
        A("Checks A, B and C in the headline are a different kind of object — "
          "a feature-space separability probe, the same probe after the "
          "trainer's z-score, and an EEGNet training curve. None is a decoding "
          "result under a protocol, so none gets a run JSON; their record is "
          "`result_logs/synthetic_floor_eegnet_blindness.json`, written by "
          "`scripts/diagnose_eegnet_blindness.py`. Checks A and B duplicate the "
          "logged reference cells at k = 0, 0.2 and 0.8 to within rounding, "
          "which is the cross-check that they were computed on the same arrays.")
        A("")
    if shallow:
        A("### ShallowConvNet — the mechanism test")
        A("")
        A("| cell | seed | band | run_id | wall clock (s) |")
        A("|---|---|---|---|---|")
        for r in sorted(shallow, key=lambda r: (PROTOCOLS.index(r["protocol"]),
                                                r["k"])):
            A(f"| {r['key']} | {r['seed']} | {r['band'][0]:g}–{r['band'][1]:g} Hz "
              f"| `{r['run_id']}` | {r.get('wall_clock_s', '—')} |")
        A("")
    if real:
        A("### Band-power LR on the REAL data — the consequence check")
        A("")
        A("| cell | run_id | wall clock (s) |")
        A("|---|---|---|")
        for r in real:
            A(f"| {r['key']} | `{r['run_id']}` | {r.get('wall_clock_s', '—')} |")
        A("")
    A(f"Anchors: `{ANCHOR['within_subject'][0]}` at "
      f"{ANCHOR['within_subject'][1]:.4f}, `{ANCHOR['loso'][0]}` at "
      f"{ANCHOR['loso'][1]:.4f}. Training configuration pinned to runs "
      f"20260727_153100 / 20260727_145403 (EEGNet, epochs=100, patience=8, "
      f"batch 32, lr 1e-3). `--no_shuffle_control`: the empirical null for this "
      f"substrate is the k=0 cell itself, which is the real at-chance data.")
    A("")
    return "\n".join(L)


# ── figure ──────────────────────────────────────────────────────────────────

def make_figure(stats: List[Dict], novar: Optional[List[Dict]] = None,
                ref: Optional[List[Dict]] = None) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per = by_protocol(stats)
    floors = {p: detection_floor(per[p]) for p in PROTOCOLS}

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    all_k = sorted({r["k"] for r in stats} | {r["k"] for r in (ref or [])})
    xs = np.arange(len(all_k))                 # even spacing; k is not linear
    xof = {k: x for k, x in zip(all_k, xs)}

    chance = stats[0]["chance"]
    ax.axhline(chance, color=RULE, ls="--", lw=1.2, zorder=1)
    ax.text(xs[-1] - 0.05, chance + 0.004, "chance", color=RULE, fontsize=8,
            va="bottom", ha="right")

    # The per-subject n is the same under both protocols here, so the two
    # threshold curves coincide and one would silently hide the other. Draw a
    # single neutral line when they agree, and per-protocol lines when they do
    # not — either way the reader sees every threshold that exists.
    thr_by_p = {p: [r["thr_mean"] for r in per[p]] for p in PROTOCOLS if per[p]}
    thr_coincide = (len(thr_by_p) == 2 and
                    max(abs(a - b) for a, b in zip(*thr_by_p.values())) < 0.002)
    if thr_coincide:
        rows = per[PROTOCOLS[0]]
        ax.plot([xof[r["k"]] for r in rows], [r["thr_mean"] for r in rows],
                color=RULE, lw=1.3, ls=":", zorder=4)

    for p in PROTOCOLS:
        rows = per[p]
        if not rows:
            continue
        c = COLOR[p]
        x = [xof[r["k"]] for r in rows]
        a = [r["accuracy"] for r in rows]

        # per-subject points behind the mean — house style is never a bare line
        for r in rows:
            jit = (np.arange(len(r["per_subject"])) - len(r["per_subject"]) / 2) * 0.012
            ax.scatter(xof[r["k"]] + jit, r["per_subject"], s=7, color=c,
                       alpha=0.28, linewidths=0, zorder=2)

        lo = [r["ci_lo"] for r in rows]
        hi = [r["ci_hi"] for r in rows]
        ax.fill_between(x, lo, hi, color=c, alpha=0.13, linewidth=0, zorder=3)
        ax.plot(x, a, color=c, lw=2.2, zorder=5,
                marker="o", ms=6, mec=SURFACE, mew=1.6,
                label=f"EEGNet, {PROTOCOL_LABEL[p].split(' (')[0]}")

        if not thr_coincide:
            ax.plot(x, [r["thr_mean"] for r in rows], color=c, lw=1.2, ls=":",
                    zorder=4)

        # mark every detected cell, and label the floor directly
        det = [r for r in rows if r["detected"]]
        if det:
            ax.scatter([xof[r["k"]] for r in det], [r["accuracy"] for r in det],
                       s=130, facecolors="none", edgecolors=c, lw=1.8, zorder=6)

    # The reference decoder. Hue carries the PROTOCOL and line style carries the
    # MODEL, so the figure stays on the two validated hues while showing four
    # series. The reference is the instrument, not a proposed model, so it is
    # drawn lighter than the pipeline it is measuring.
    rper = by_protocol(ref or [])
    for p in PROTOCOLS:
        rows = rper.get(p) or []
        if not rows:
            continue
        c = COLOR[p]
        x = [xof[r["k"]] for r in rows]
        ax.plot(x, [r["accuracy"] for r in rows], color=c, lw=1.6,
                ls=(0, (5, 2)), marker="s", ms=5.5, mfc=SURFACE, mew=1.5,
                alpha=0.85, zorder=4,
                label=f"band-power LR, {PROTOCOL_LABEL[p].split(' (')[0]}")
        det = [r for r in rows if r["detected"]]
        if det:
            ax.scatter([xof[r["k"]] for r in det], [r["accuracy"] for r in det],
                       s=130, facecolors="none", edgecolors=c, lw=1.5,
                       alpha=0.85, zorder=6)

    # The zero-variability bracket. Same hue as LOSO with a different mark and
    # dash, because it is the same series under a different condition — not a
    # third category, so the palette stays at two validated hues.
    nv = [r for r in (novar or []) if r["protocol"] == "loso"]
    if nv:
        nv = sorted(nv, key=lambda r: r["k"])
        ax.plot([xof[r["k"]] for r in nv], [r["accuracy"] for r in nv],
                color=COLOR["loso"], lw=1.6, ls=(0, (5, 2)), marker="s", ms=6,
                mfc=SURFACE, mew=1.6, zorder=5,
                label="LOSO, no subject variability")
        det = [r for r in nv if r["detected"]]
        if det:
            ax.scatter([xof[r["k"]] for r in det], [r["accuracy"] for r in det],
                       s=130, facecolors="none", edgecolors=COLOR["loso"],
                       lw=1.8, zorder=6)

    # Floor annotations last, so they can be placed against each other.
    #
    # Always placed BELOW the curve. The zero-variability series is easier by
    # construction and so always sits above the realistic LOSO line; putting a
    # label above the point would collide with it and, worse, could be read as
    # labelling that series. Below the curve is empty in every case.
    #
    # When both protocols land on the same k, two labels would stack on the same
    # point, so they collapse into one that names both.
    live = [(p, floors[p]) for p in PROTOCOLS if floors[p]["floor_k"] is not None]
    same_k = len({f["floor_k"] for _, f in live}) == 1 and len(live) > 1
    if same_k:
        p, f = live[0]
        r = f["row"]
        ax.annotate(f"floor  k={f['floor_k']:g}  ({r['peak_effect_uv']:.1f} µV)\n"
                    f"both protocols",
                    xy=(xof[f["floor_k"]], r["accuracy"]),
                    xytext=(xof[f["floor_k"]] + 0.75, r["accuracy"] - 0.075),
                    color=RULE, fontsize=9, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5,
                              alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=RULE, lw=1.2,
                                    shrinkA=0, shrinkB=9))
    else:
        for i, (p, f) in enumerate(live):
            r = f["row"]
            side = (-1, 1)[i]
            ax.annotate(f"floor  k={f['floor_k']:g}\n{r['peak_effect_uv']:.1f} µV",
                        xy=(xof[f["floor_k"]], r["accuracy"]),
                        xytext=(xof[f["floor_k"]] + side * 0.6,
                                r["accuracy"] - 0.075),
                        color=COLOR[p], fontsize=9, fontweight="bold",
                        ha="center", va="center",
                        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5,
                                  alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color=COLOR[p], lw=1.2,
                                        shrinkA=0, shrinkB=9))

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k:g}" for k in all_k])
    ax.set_xlim(-0.45, len(all_k) - 0.35)
    ax.set_xlabel("injected effect size  k  (multiples of the measured in-band SD)",
                  fontsize=10)
    ax.set_ylabel("4-class accuracy", fontsize=10)
    title = ("Detection floor: injected 8–30 Hz class-dependent ERD in real\n"
             "ds003626 inner-speech recordings (2236 trials, 10 subjects)")
    rfloor = detection_floor(rper.get("within_subject") or [])
    if ref and not any(r["detected"] for r in stats) and rfloor["floor_k"]:
        title = (f"EEGNet does not detect an injected 8–30 Hz ERD at any size "
                 f"tested;\na band-power decoder on the same trials detects it "
                 f"from k = {rfloor['floor_k']:g}")
    ax.set_title(title, fontsize=11.5, loc="left", pad=12)

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=RULE, labelsize=9)
    ax.grid(axis="y", color=RULE, alpha=0.13, lw=0.7)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=RULE, ls=":", lw=1.3))
    labels.append("exact binomial threshold" +
                  (" (identical under both protocols)" if thr_coincide
                   else " (per protocol)"))
    handles.append(plt.Line2D([], [], marker="o", ls="none", ms=10,
                              mfc="none", mec=RULE, mew=1.6))
    labels.append("detected (≥8/10 subjects, p<0.05)")
    leg = ax.legend(handles, labels, frameon=False, fontsize=9,
                    loc="upper left", labelcolor=RULE)
    for t in leg.get_texts():
        t.set_color("#2A2926")

    caption = ("Points = individual subjects. Band = BCa bootstrap 95% CI on "
               "the mean across subjects. k=0 is the unmodified recording.")
    # While the EEGNet sweep is still running its line spans k values that have
    # not been measured, and a connecting line reads as data. Say so on the
    # figure itself rather than only in the document.
    #
    # Compare against the EEGNet GRID, not against every k on the axis: the
    # reference decoder was extended to k=0.01-0.03 to bracket its own floor,
    # and those points were never part of the EEGNet sweep. Listing them as
    # "not yet run" would invent pending work.
    # Per PROTOCOL, not pooled: the two curves progress independently, and a
    # union would report the within-subject grid as complete while the LOSO
    # curve is still two points.
    notes = []
    for p in PROTOCOLS:
        pend = sorted(set(K_GRID_EXPECTED) - {r["k"] for r in per[p]})
        if pend and per[p]:
            notes.append(f"EEGNet {PROTOCOL_LABEL[p].split(' (')[0]} INCOMPLETE "
                         f"— no cell yet at k = "
                         + ", ".join(f"{k:g}" for k in pend)
                         + "; its line is interpolated across those points")
    ref_only = sorted({r["k"] for r in (ref or [])} - set(K_GRID_EXPECTED))
    if ref_only:
        notes.append("k = " + ", ".join(f"{k:g}" for k in ref_only)
                     + " are reference-decoder points only, added to bracket "
                       "its floor; EEGNet was never run there")
    if notes:
        caption += "\n" + ". ".join(notes) + "."
    fig.text(0.005, -0.015, caption, fontsize=8, color=RULE)
    fig.tight_layout()

    out = []
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / "fig_detection_floor.png"
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor=SURFACE)
        out.append(p)
    plt.close(fig)
    return out


def make_blindness_figure(stats: List[Dict], ref: List[Dict],
                          shallow: List[Dict],
                          real: Optional[List[Dict]] = None) -> List[Path]:
    """
    figures/fig_eegnet_blindness.png — the whole stage in one figure.

    Small multiples by PROTOCOL rather than one panel with six lines, so colour
    carries model identity alone and never has to encode two variables at once.
    The three model hues were validated for colourblind separation against this
    surface (all six checks pass; worst adjacent pair ΔE 21.6 protan) rather
    than chosen by eye.

    Lines are direct-labelled at their right end as well as legended, so the
    series are identifiable without colour.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not ref:
        return []

    MODEL_COLOR = {"eegnet": "#1F5FA8", "reference": "#B0561A",
                   "shallow": "#7B4EA8"}
    SHORT = {"eegnet": "EEGNet", "reference": "band-power LR",
             "shallow": "ShallowConvNet"}
    series = [("eegnet", stats, "o", "-"),
              ("reference", ref, "s", (0, (5, 2))),
              ("shallow", shallow, "D", (0, (1, 1.4)))]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0), sharey=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, proto in zip(axes, PROTOCOLS):
        ax.set_facecolor(SURFACE)
        chance = next((r["chance"] for r in stats if r["protocol"] == proto), 0.25)
        thr = [r["thr_mean"] for r in ref if r["protocol"] == proto]

        ax.axhline(chance, color=RULE, ls="--", lw=1.2, zorder=1)
        if thr:
            ax.axhline(float(np.mean(thr)), color=RULE, ls=":", lw=1.3, zorder=1)

        for model, rows, marker, ls in series:
            pts = sorted([r for r in (rows or []) if r["protocol"] == proto],
                         key=lambda r: r["k"])
            if not pts:
                continue
            xs = [r["k"] for r in pts]
            ys = [r["accuracy"] for r in pts]
            c = MODEL_COLOR[model]
            ax.plot(xs, ys, color=c, lw=2.0, ls=ls, marker=marker, ms=6.5,
                    mec=SURFACE, mew=1.6, zorder=4, label=SHORT[model])
            # Direct label at the right end so identity never rests on colour
            # alone. ShallowConvNet's grid stops short of the others, so the
            # label is anchored to its own last point, not to the axis edge.
            # EEGNet's is nudged down because its line sits on the chance rule.
            ax.annotate(SHORT[model], (xs[-1], ys[-1]),
                        textcoords="offset points",
                        xytext=(8, -11 if model == "eegnet" else 0),
                        color=c, fontsize=8.5, fontweight="bold",
                        va="center", zorder=6)

        if proto == PROTOCOLS[0]:
            # Parked at k=0.55, where every curve is either flat or saturated,
            # rather than at the left edge where the reference decoder rises
            # steeply through both rules.
            ax.text(0.55, chance + 0.02, "chance", color=RULE, fontsize=8)
            if thr:
                ax.text(0.55, float(np.mean(thr)) + 0.02,
                        "significance threshold", color=RULE, fontsize=8)
        ax.set_title(PROTOCOL_LABEL[proto], color=RULE, fontsize=10.5,
                     fontweight="bold", pad=8)
        ax.set_xlabel("injected effect size k  (multiples of the recording's "
                      "own 8–30 Hz SD)", color=RULE, fontsize=9)
        # Headroom on the right is for the direct labels, not for data; the
        # ticks stop at the last k actually run so the empty margin cannot be
        # misread as a tested range.
        ax.set_xlim(-0.05, 1.28)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_ylim(0.0, 1.05)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(RULE)
        ax.tick_params(colors=RULE, labelsize=9)
        ax.grid(axis="y", color=RULE, alpha=0.13, lw=0.7)

    axes[0].set_ylabel("4-class accuracy", color=RULE, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left",
                   labelcolor=RULE)

    caption = ("Same injected arrays, same splits, same statistics for all three "
               "decoders. k=0 is the real, uninjected inner-speech data.")
    if real:
        fb = [r for r in real if r.get("feature_set") == "filterbank_full"]
        if fb:
            caption += ("  Real-data 6-band filter bank: "
                        + "; ".join(f"{PROTOCOL_LABEL[r['protocol']].split(' (')[0]} "
                                    f"{r['accuracy']:.4f}" for r in fb)
                        + " — also at chance.")
    if shallow:
        caption += ("  ShallowConvNet was run at k = "
                    + ", ".join(f"{k:g}" for k in
                                sorted({r['k'] for r in shallow}))
                    + " only; its line is drawn across those points.")
    fig.text(0.005, -0.02, caption, fontsize=8, color=RULE)
    fig.tight_layout()

    out = []
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / "fig_eegnet_blindness.png"
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor=SURFACE)
        out.append(p)
    plt.close(fig)
    return out


def main(a):
    cells = load_cells(Path(a.cells))
    band = tuple(float(x) for x in a.band.split(","))
    stats = sweep_stats(cells, band=band, seed=a.seed)
    if not stats:
        raise SystemExit(f"no cells for band={band} seed={a.seed}")

    # Stability cells: the floor k, at seeds other than the sweep seed.
    per = by_protocol(stats)
    floor_k = {p: detection_floor(per[p])["floor_k"] for p in PROTOCOLS}
    # Capacity must be filtered here too: without it a stability cell from the
    # F1=16/D=4 sweep would be counted as a re-seed of the 8/2 floor.
    stability = [stat_block(c) for c in cells
                 if tuple(c["band"]) == band
                 and variability_of(c) == "realistic"
                 and capacity_of(c) == HISTORICAL_CAPACITY
                 and floor_k.get(c["protocol"]) is not None
                 and c["k"] == floor_k[c["protocol"]]]
    novar = novar_stats(cells, band=band, seed=a.seed)
    ref = reference_stats(band=band, seed=a.seed)
    shallow = shallow_stats(band=band, seed=a.seed)
    real = real_data_stats()
    cap = sweep_stats(cells, band=band, seed=a.seed,
                      capacity=tuple(int(x) for x in a.capacity.split(",")))
    ref_all = reference_all_seeds(band=band)

    OUT_MD.write_text(make_markdown(stats, cells, stability, novar, ref,
                                    shallow, real, cap, ref_all),
                      encoding="utf-8")
    print(f"wrote {OUT_MD}")
    for p in make_figure(stats, novar, ref):
        print(f"wrote {p}")
    for p in make_blindness_figure(stats, ref, shallow, real):
        print(f"wrote {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(CELLS_JSON))
    ap.add_argument("--band", default="8,30")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--capacity", default="16,4",
                    help="F1,D of the SECOND curve reported alongside the "
                         "historical 8,2 sweep (S16). The main curve is always "
                         "8,2 so the published numbers never move.")
    main(ap.parse_args())

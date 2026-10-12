#!/usr/bin/env python3
"""
Collect the Route B channel-audit decode cells and emit their S1 statistics.

WHAT THIS EXISTS TO DECIDE
--------------------------
result_logs/route_b_channel_audit.md established, read-only, that the KaraOne
Route B cache carries six non-cortical channels, one of which (`EMG`) separates
speech from rest at Cohen's d = 10.5 on log power against 0.379 for the best
scalp channel — and that the cache's common average reference was computed over
all 68 channels, so that channel's class-locked baseline step was subtracted
into every stored scalp value at -1/68 amplitude.

The consequence that shapes these cells: DROPPING the six columns does not
remove their influence, because it is already inside the kept ones. A
scalp-only decode without a re-reference therefore answers the wrong question
and would read as exonerating while still containing the whole contamination.
Hence four cells, of which two are the verdict:

    2b  scalp + re-reference   the real scalp-only test          VERDICT
    3   nonscalp alone         do the extras carry the result?   VERDICT
    2a  scalp, as stored       what naive selection gives        attribution
    3b  EMG alone              one channel or six?               attribution

This script does no science of its own. It reads the logged runs, applies
src/eval/stats.py, and lays the cells beside the baseline so the verdict is
read off numbers rather than asserted.

Usage
-----
    python scripts/make_route_b_verdict.py            # table to stdout + JSON
    python scripts/make_route_b_verdict.py --md       # also write the report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import (  # noqa: E402
    binom_sig_threshold, subject_clears_threshold, summarize_run,
)

RUNS = PROJECT_ROOT / "result_logs" / "runs"
OUT_JSON = PROJECT_ROOT / "result_logs" / "route_b_decode_cells.json"

BASELINE_RUN_ID = "20260728_115049_eegnet_karaone_LOSO"

# Cells are identified by the marker in their notes, which the launch commands
# set. Matching on notes rather than on config is deliberate: --channels scalp
# with and without --rereference_subset differ by one boolean, and a silent
# mix-up of 2a and 2b would invert the verdict.
#
# The trailing colon is load-bearing. "cell 3" is a PREFIX of "cell 3b", so a
# bare substring match resolves cell 3 to the 3b run whenever 3b is newer --
# which silently reported the one-channel EMG result as the six-channel one.
# Every marker therefore terminates at the punctuation the launch notes use.
CELLS = [
    ("2b", "cell 2b:", "scalp (62) + re-reference to scalp mean",
     "THE REAL SCALP-ONLY TEST"),
    ("3", "cell 3:", "the 6 non-scalp channels alone",
     "do the extras alone carry the result?"),
    ("2a", "cell 2a:", "scalp (62), as stored — still contaminated",
     "what naive channel selection gives"),
    ("3b", "cell 3b:", "EMG alone (1 channel)",
     "one channel, or spread over six?"),
]

# The same subsets through the band-power decoder. This panel exists for two
# reasons. First, S2-SYN showed EEGNet blind to band-power effects, so an
# EEGNet null on the scalp cannot be reported alone. Second, the EEGNet cells
# are not comparable TO EACH OTHER: EEGNet early-stops after ~15 epochs where
# the EMG channel makes the task trivial and runs all 100 epochs where it does
# not, so its cells differ in training length as well as in channels. One
# instrument across all five subsets removes that confound.
BP_CELLS = [
    ("base-bp", "cell base-bp:", "all 68 channels", "matched-instrument baseline"),
    ("2b-bp", "cell 2b-bp:", "scalp (62) + re-reference",
     "THE REAL SCALP-ONLY TEST, band-power"),
    ("2a-bp", "cell 2a-bp:", "scalp (62), as stored",
     "naive selection, band-power"),
    ("3-bp", "cell 3-bp:", "the 6 non-scalp alone", "extras alone, band-power"),
    ("3b-bp", "cell 3b-bp:", "EMG alone (1 channel)", "one channel, band-power"),
]


def load(run_id: str) -> Optional[Dict[str, Any]]:
    p = RUNS / f"{run_id}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def find_cell(marker: str) -> Optional[Dict[str, Any]]:
    """Newest run whose notes carry `marker`. Newest wins so a re-run supersedes."""
    hits = []
    for p in sorted(RUNS.glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        if marker in str(r.get("notes", "")):
            hits.append((r.get("timestamp", ""), r))
    if not hits:
        return None
    return sorted(hits, key=lambda t: t[0])[-1][1]


def row(s: Dict[str, Any]) -> Dict[str, Any]:
    clears = subject_clears_threshold(s)
    return {
        "run_id": s["run_id"],
        "accuracy": s["accuracy"],
        "acc_std": s["acc_std"],
        "macro_f1": s["macro_f1"],
        "n_test": s["n_test"],
        "n_subjects": s["n_subjects"],
        "chance": s["chance"],
        "sig_thr_pooled": s["sig_thr_pooled"],
        "sig_thr_per_subject": s["sig_thr_per_subject"],
        "n_above_thr": s["n_above_thr"],
        "wilcoxon_p": s["wilcoxon_p"],
        "ci95_lo": s["ci95_lo"],
        "ci95_hi": s["ci95_hi"],
        "per_subject_accuracy": s["per_subject_accuracy"],
        "per_subject_n": s["per_subject_n"],
        "per_subject_clears": clears,
        "n_channels": (s.get("_cfg") or {}).get("n_channels"),
        "channel_names": (s.get("_cfg") or {}).get("channel_names"),
        "verdict": s["verdict"],
    }


def collect() -> Dict[str, Any]:
    out: Dict[str, Any] = {"baseline": None, "cells": {}}

    b = load(BASELINE_RUN_ID)
    if b is None:
        raise SystemExit(f"baseline run {BASELINE_RUN_ID} not found")
    sb = summarize_run(b)
    sb["_cfg"] = b.get("config", {})
    out["baseline"] = row(sb)
    out["baseline"]["label"] = "baseline — all 68 channels, as logged"

    for key, marker, channels, purpose in CELLS + BP_CELLS:
        r = find_cell(marker)
        if r is None:
            out["cells"][key] = {"status": "NOT RUN", "channels": channels,
                                 "purpose": purpose}
            continue
        s = summarize_run(r)
        s["_cfg"] = r.get("config", {})
        rec = row(s)
        rec.update({"status": "OK", "channels": channels, "purpose": purpose,
                    "model": r.get("model"), "notes": r.get("notes")})
        out["cells"][key] = rec
    return out


def fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def table(data: Dict[str, Any], cells=None) -> str:
    cells = CELLS if cells is None else cells
    hdr = ("| cell | channels | acc | SD | n_test | thr (pooled) | subj ≥ thr | "
           "Wilcoxon p | 95% CI |")
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]

    b = data["baseline"]
    lines.append(
        f"| baseline | all 68, as logged | **{fmt(b['accuracy'])}** | "
        f"{fmt(b['acc_std'], 3)} | {b['n_test']} | {fmt(b['sig_thr_pooled'], 3)} | "
        f"{b['n_above_thr']}/{b['n_subjects']} | {fmt(b['wilcoxon_p'], 5)} | "
        f"[{fmt(b['ci95_lo'], 3)}, {fmt(b['ci95_hi'], 3)}] |")

    for key, _marker, channels, _purpose in cells:
        c = data["cells"].get(key, {})
        if c.get("status") != "OK":
            lines.append(f"| {key} | {channels} | *not run* | | | | | | |")
            continue
        lines.append(
            f"| **{key}** | {channels} | **{fmt(c['accuracy'])}** | "
            f"{fmt(c['acc_std'], 3)} | {c['n_test']} | "
            f"{fmt(c['sig_thr_pooled'], 3)} | {c['n_above_thr']}/{c['n_subjects']} | "
            f"{fmt(c['wilcoxon_p'], 5)} | "
            f"[{fmt(c['ci95_lo'], 3)}, {fmt(c['ci95_hi'], 3)}] |")
    return "\n".join(lines)


def per_subject_table(data: Dict[str, Any]) -> str:
    """Per-subject accuracies, baseline beside each cell. Bold = clears its own n."""
    cols = [("baseline", data["baseline"])]
    for key, _m, _c, _p in CELLS + BP_CELLS:
        c = data["cells"].get(key, {})
        if c.get("status") == "OK":
            cols.append((key, c))
    n = max(len(c["per_subject_accuracy"]) for _, c in cols)
    lines = ["| subject | " + " | ".join(k for k, _ in cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for i in range(n):
        cells = []
        for _, c in cols:
            acc = c["per_subject_accuracy"]
            clr = c["per_subject_clears"]
            if i >= len(acc):
                cells.append("—")
            else:
                v = f"{acc[i]:.3f}"
                cells.append(f"**{v}**" if clr[i] else v)
        lines.append(f"| {i + 1} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def attribution(data: Dict[str, Any]) -> str:
    """How much of the baseline is attributable to the non-scalp channels."""
    b = data["baseline"]["accuracy"]
    chance = data["baseline"]["chance"]
    out = []
    for key in ("2b", "3", "2a", "3b",
                "base-bp", "2b-bp", "2a-bp", "3-bp", "3b-bp"):
        c = data["cells"].get(key, {})
        if c.get("status") != "OK":
            continue
        a = c["accuracy"]
        # above-chance accuracy retained, as a fraction of the baseline's
        frac = (a - chance) / (b - chance) if b > chance else float("nan")
        out.append(f"- **{key}** ({c['channels']}): {a:.4f} — "
                   f"{frac * 100:.1f}% of the baseline's above-chance accuracy "
                   f"({a - chance:+.4f} vs {b - chance:+.4f} over chance), "
                   f"delta vs baseline {a - b:+.4f}")
    return "\n".join(out)


def classify(data: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the verdict rule to the cells that have run.

    The rule is the one stated in the audit, encoded here so the document
    cannot drift from the numbers:

        SURVIVES  2b holds near the baseline AND cell 3 is at or near chance
        VOID      cell 3 reaches ~the baseline AND 2b collapses
        PARTIAL   both carry signal

    "Near chance" is judged against the pooled binomial threshold, not against
    0.5, because that threshold is what the run mean has to clear to be a
    result at all. PENDING is returned rather than a guess whenever a verdict
    cell has not landed -- a missing 2b cannot be scored as a collapse.
    """
    b = data["baseline"]
    thr = b["sig_thr_pooled"]
    chance = b["chance"]
    c2b = data["cells"].get("2b", {})
    c3 = data["cells"].get("3", {})

    have_2b = c2b.get("status") == "OK"
    have_3 = c3.get("status") == "OK"

    out = {"verdict": "PENDING", "reason": "", "thr": thr}
    if not have_3:
        out["reason"] = "cell 3 has not run"
        return out

    three_carries = c3["accuracy"] >= thr
    # "Reaches ~the baseline": retains most of the above-chance accuracy.
    three_near_baseline = (
        (c3["accuracy"] - chance) / (b["accuracy"] - chance) >= 0.75)

    if not have_2b:
        out["reason"] = (
            "cell 2b has not run; the headline's attribution is already "
            "decided by cell 3, but the salvage number is not")
        out["three_carries"] = three_carries
        out["three_near_baseline"] = three_near_baseline
        return out

    two_b_holds = c2b["accuracy"] >= thr
    two_b_near_baseline = (
        (c2b["accuracy"] - chance) / (b["accuracy"] - chance) >= 0.75)

    if two_b_near_baseline and not three_carries:
        out["verdict"] = "SURVIVES"
    elif three_near_baseline and not two_b_holds:
        out["verdict"] = "VOID"
    else:
        out["verdict"] = "PARTIAL"
    out.update({"three_carries": three_carries,
                "two_b_holds": two_b_holds,
                "three_near_baseline": three_near_baseline,
                "two_b_near_baseline": two_b_near_baseline})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true",
                    help="also print the assembled report sections")
    a = ap.parse_args()

    data = collect()
    data["classification"] = classify(data)
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print("EEGNet cells\n")
    print(table(data, CELLS))
    print("\nBand-power cells (one instrument across all subsets)\n")
    print(table(data, BP_CELLS))
    print()
    print(attribution(data))
    print(f"\nrule verdict: {data['classification']['verdict']}"
          f"  {data['classification'].get('reason', '')}")
    if a.md:
        print("\n\n### Per-subject\n")
        print(per_subject_table(data))
    print(f"\n[wrote {OUT_JSON.relative_to(PROJECT_ROOT)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

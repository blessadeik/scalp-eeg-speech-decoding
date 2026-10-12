#!/usr/bin/env python3
"""Re-derive the statistics of every logged run (stage S1).

Walks result_logs/runs/*.json, applies src.eval.stats.summarize_run to each,
and emits:

    result_logs/summary_v2.md         the reporting table (acceptance artifact)
    result_logs/summary_v2_stats.csv  the same rows, machine-readable

The original run JSONs are never modified — PROTOCOL.md makes result_logs/
append-only, and nothing here writes into runs/.

WHY THE CSV IS NOT summary_v2.csv
---------------------------------
The S1 prompt asks for `summary_v2.csv`, but S0 already created that file as
the PROVENANCE index (git sha, cache sha256, split hash, hyperparameters), and
scripts/rebuild_summary_v2.py owns it. Overwriting it would destroy the
provenance columns PROTOCOL.md invariant 7 requires. The statistics table is
therefore a second, differently-shaped artifact and gets its own filename.
The two are joinable on run_id. Pass --stats-csv to override.

    python scripts/restat_existing.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import (  # noqa: E402
    LOG_ROOT, MD_COLUMNS, binom_sig_threshold, is_shuffle_control,
    subject_clears_threshold, summarize_run, summarize_run_markdown,
)

CSV_FIELDS = [
    "run_id", "timestamp", "status", "dataset", "condition", "task", "protocol",
    "model", "n_classes", "chance", "n_subjects", "n_test", "accuracy",
    "acc_std", "macro_f1", "median_subject_acc", "sig_thr_pooled",
    "sig_thr_per_subject", "n_above_thr", "wilcoxon_p", "ttest_p", "ci95_lo",
    "ci95_hi", "ci_method", "tripwire", "verdict", "alignment_mode",
    "normalization_mode", "split_hash", "cache_sha256", "git_sha", "notes",
]


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10,
        ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _f(v: Any, nd: int = 4) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def build_markdown(summaries: List[Dict[str, Any]], failures: List, sha: str) -> str:
    L: List[str] = []
    A = L.append

    A("# Results summary v2 — exact binomial thresholds and group-level tests")
    A("")
    A(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by "
      f"`scripts/restat_existing.py` at git `{sha}` from "
      f"{len(summaries)} run JSONs in `result_logs/runs/`.")
    A("Regenerate with `python scripts/restat_existing.py`. "
      "The run JSONs are the source of truth and are never modified.")
    A("")

    A("## How to read this table")
    A("")
    A("- **All thresholds are EXACT binomial** (Combrisson & Jerbi 2015, "
      "doi:10.1016/j.jneumeth.2015.01.010). Their published lookup table uses "
      "a normal approximation that is anticonservative at small n — e.g. at "
      "n=20, 4 classes it gives 0.40 where the exact value is 0.45. We report "
      "exact everywhere.")
    A("- **`sig_thr(pooled)`** is computed at the summed n across folds. It is "
      "the bar the RUN MEAN must clear.")
    A("- **`sig_thr(per-subj)`** is computed at the median per-subject n and is "
      "the (higher) bar an INDIVIDUAL subject must clear. **`#>thr`** counts "
      "subjects against their own fold's n, not against the pooled bar.")
    A("- These two differ a lot at small per-subject n. For the KaraOne binary "
      "contrasts planned in S6 the per-subject thresholds (~0.60–0.72) sit "
      "*above* the target range in RESCUE_PLAN_v2 §7, so significance there "
      "can only come from the **group-level test across subjects**, never from "
      "counting individually-significant subjects. A reader who does not know "
      "that will mistake the contrast battery for another null result.")
    A("- **`Wilcoxon p`** is one-sided (greater than chance) across subjects. "
      "**`95% CI`** is a BCa bootstrap interval on the mean (10,000 resamples).")
    A("- **`condition`** for ds003626 is resolved from the condition CODE in the "
      "cache name via `result_logs/label_corrections.json`, **not** from the "
      "run's stored task string. S0-PRE-A established that cond0 and cond1 were "
      "transposed for the entire project: **cond0 = pronounced (overt), "
      "cond1 = inner**. Runs logged before 2026-07-30 name the wrong condition "
      "in their own `task` field.")
    A("")

    # ---------------- headline reading -----------------------------------
    A("## The one-paragraph reading")
    A("")
    inner_ws = [s for s in summaries
                if s["condition"] == "inner" and "within" in (s["protocol"] or "")]
    inner_loso = [s for s in summaries
                  if s["condition"] == "inner" and "LOSO" in (s["protocol"] or "")
                  and not is_shuffle_control(s)]
    overt_ws = [s for s in summaries
                if s["condition"] == "pronounced" and "within" in (s["protocol"] or "")
                and "cue" not in (s.get("notes") or "").lower()]
    A("Inner-speech 4-class word decoding is **at chance even within subject** "
      "— the easiest setting available, with the most trials. The pipeline is "
      "not broken: overt (pronounced) speech decodes above threshold on the "
      "same subjects, window and model, which is the positive control. Coarse "
      "speech-vs-rest state generalizes across unseen subjects at 0.88–0.96. "
      "That state-vs-content dissociation is the finding.")
    A("")
    for label, group in (("inner, within-subject", inner_ws),
                         ("inner, LOSO", inner_loso),
                         ("pronounced/overt, within-subject", overt_ws)):
        if group:
            b = max(group, key=lambda s: s["accuracy"] or 0)
            A(f"- best **{label}**: {b['accuracy']:.3f} vs threshold "
              f"{b['sig_thr_pooled']:.3f} — {b['verdict']} (`{b['run_id']}`)")
    A("")

    # ---------------- main table -----------------------------------------
    A("## All runs")
    A("")
    A("| " + " | ".join(MD_COLUMNS) + " |")
    A("|" + "---|" * len(MD_COLUMNS))
    for s in sorted(summaries, key=lambda s: s["timestamp"] or ""):
        A(summarize_run_markdown(s))
    A("")

    # ---------------- shuffle controls -----------------------------------
    shuffles = [s for s in summaries if is_shuffle_control(s)]
    if shuffles:
        A("## Shuffle-label controls")
        A("")
        A("A shuffle control is judged by whether the NULL IT BELONGS TO is "
          "centred on chance, not by whether one draw cleared a threshold: "
          "under a clean pipeline about 5% of shuffle runs exceed the α=0.05 "
          "threshold by construction. A single draw above the line is expected, "
          "not evidence of leakage. S0 step 5 replaces these single draws with "
          "a 200-run empirical null.")
        A("")
        A("| run_id | acc | chance | sig_thr(pooled) | reading |")
        A("|---|---|---|---|---|")
        for s in shuffles:
            over = (s["accuracy"] or 0) > (s["sig_thr_pooled"] or 1)
            reading = (
                "one draw above the α=0.05 line — expected ~5% of the time; "
                "needs the S0 200-run null to interpret"
                if over else "at chance, as required"
            )
            A(f"| {s['run_id']} | {s['accuracy']:.4f} | {s['chance']:.2f} | "
              f"{s['sig_thr_pooled']:.4f} | {reading} |")
        A("")

    # ---------------- tripwires ------------------------------------------
    trips = [s for s in summaries if s["tripwire"]]
    A("## Leakage tripwires")
    A("")
    if trips:
        A("These are AUDIT TRIGGERS, not disproofs. Run "
          "`python scripts/verify_breakthrough.py --run_id <id>` (S2B) before "
          "quoting any of these numbers.")
        A("")
        A("| run_id | acc | tripwire |")
        A("|---|---|---|")
        for s in trips:
            A(f"| {s['run_id']} | {s['accuracy']:.4f} | {s['tripwire']} |")
    else:
        A("No run trips an absolute tripwire from PROTOCOL.md.")
        A("")
        A("Note that the KaraOne speech-vs-rest results (0.881 EEGNet / 0.958 "
          "Riemannian LOSO) are **not** flagged by the binary >0.85 tripwire, "
          "which applies to CONTENT (word/phoneme) tasks. Speech-vs-rest is a "
          "STATE task, and the dataset authors themselves report ~95% on it. "
          "It is still the most attackable result in the project — rest and "
          "speech come from the same continuous recording with rest "
          "systematically preceding speech — and S2 exists to control it.")
    A("")

    # ---------------- best per task --------------------------------------
    A("## Best run per (dataset, condition, task, protocol)")
    A("")
    best: Dict[tuple, Dict[str, Any]] = {}
    for s in summaries:
        if is_shuffle_control(s) or s["status"] == "INVALID" or s["accuracy"] is None:
            continue
        key = (s["dataset"], s["condition"], s["task"], s["protocol"])
        if key not in best or s["accuracy"] > best[key]["accuracy"]:
            best[key] = s
    A("| dataset | condition | task | protocol | model | acc | sig_thr(pooled) "
      "| Wilcoxon p | verdict |")
    A("|---|---|---|---|---|---|---|---|---|")
    for key in sorted(best, key=lambda k: tuple(str(x) for x in k)):
        s = best[key]
        p = s["wilcoxon_p"]
        p_str = "n/a" if p is None or math.isnan(p) else f"{p:.4g}"
        A(f"| {s['dataset']} | {s['condition'] or '—'} | {s['task']} | "
          f"{s['protocol']} | {s['model']} | {s['accuracy']:.4f} | "
          f"{s['sig_thr_pooled']:.4f} | {p_str} | {s['verdict']} |")
    A("")

    # ---------------- per-subject accuracies -----------------------------
    A("## Per-subject accuracies")
    A("")
    A("Subjects clearing **their own** exact binomial threshold are **bold**. "
      "Each subject is judged at its own fold's n, not at the median n, so the "
      "bold count equals the `#>thr` column exactly. The quoted threshold is "
      "the median-n one; where fold sizes differ a subject can be bold while "
      "sitting just under it.")
    A("")
    for s in sorted(summaries, key=lambda s: s["timestamp"] or ""):
        accs = s.get("per_subject_accuracy") or []
        if not accs:
            continue
        thr = s.get("sig_thr_per_subject")
        flags = subject_clears_threshold(s)
        cells = [
            f"**{a:.3f}**" if ok else f"{a:.3f}"
            for a, ok in zip(accs, flags)
        ]
        thr_str = f"{thr:.3f}" if thr is not None else "n/a"
        A(f"- `{s['run_id']}` (median-n thr {thr_str}, "
          f"{sum(flags)}/{len(accs)} clear): " + ", ".join(cells))
    A("")

    # ---------------- reference thresholds -------------------------------
    A("## Reference thresholds (exact binomial, α=0.05, one-sided)")
    A("")
    A("| n | classes | exact | context |")
    A("|---|---|---|---|")
    for n, c, ctx in [
        (113, 4, "one held-out ds003626 subject"),
        (50, 4, "one held-out KaraOne subject"),
        (28, 4, "one session of one subject"),
        (25, 2, "gnaw-vs-knew, one held-out subject (S6)"),
        (273, 2, "one KaraOne subject, speech-vs-rest"),
        (1128, 4, "ds003626 pooled, one condition"),
        (696, 4, "KaraOne 4-class pooled"),
    ]:
        A(f"| {n} | {c} | {binom_sig_threshold(n, c):.3f} | {ctx} |")
    A("")

    if failures:
        A("## Parse failures")
        A("")
        for name, err in failures:
            A(f"- `{name}`: {err}")
        A("")

    A("---")
    A("")
    A("*Statistics: `src/eval/stats.py`. Thresholds exact binomial "
      "(Combrisson & Jerbi 2015). Group test: one-sided Wilcoxon signed-rank "
      "across subjects. CI: BCa bootstrap on the mean, 10,000 resamples "
      "(Efron 1987).*")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=LOG_ROOT / "runs")
    ap.add_argument("--md", type=Path, default=LOG_ROOT / "summary_v2.md")
    ap.add_argument("--stats-csv", type=Path,
                    default=LOG_ROOT / "summary_v2_stats.csv")
    args = ap.parse_args()

    paths = sorted(args.runs_dir.glob("*.json"))
    if not paths:
        print(f"No run JSONs under {args.runs_dir}", file=sys.stderr)
        return 1

    summaries, failures = [], []
    for p in paths:
        try:
            summaries.append(summarize_run(
                json.loads(p.read_text(encoding="utf-8"))))
        except Exception as exc:  # noqa: BLE001 — one bad file must not abort
            failures.append((p.name, f"{type(exc).__name__}: {str(exc)[:120]}"))

    sha = _git_sha()

    # encoding="utf-8" is REQUIRED, not cosmetic. Path.write_text and open()
    # default to the locale codepage, which on Windows is cp1252 and cannot
    # encode the report's Greek alpha (α, in the "alpha = 0.05" threshold
    # captions) — restat died with UnicodeEncodeError and left a .md.tmp
    # behind. macOS defaults to UTF-8, so this never surfaced there.
    tmp = args.md.with_suffix(".md.tmp")
    try:
        tmp.write_text(build_markdown(summaries, failures, sha),
                       encoding="utf-8")
        tmp.replace(args.md)
    finally:
        tmp.unlink(missing_ok=True)   # never leave a partial .tmp on failure

    tmp = args.stats_csv.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        fh.write(
            "# summary_v2_stats.csv — statistics over result_logs/runs/*.json, "
            "generated by scripts/restat_existing.py. Exact binomial thresholds "
            "(Combrisson & Jerbi 2015). Joins to summary_v2.csv (the S0 "
            "provenance index) on run_id. Do not hand-edit.\n"
        )
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for s in summaries:
            w.writerow({k: _f(s.get(k)) for k in CSV_FIELDS})
    tmp.replace(args.stats_csv)

    n_sig = sum(
        1 for s in summaries
        if s.get("wilcoxon_p") is not None
        and not math.isnan(s["wilcoxon_p"])
        and s["wilcoxon_p"] < 0.05
    )
    n_trip = sum(1 for s in summaries if s["tripwire"])
    print(f"{len(summaries)} runs -> {args.md}")
    print(f"{len(summaries)} runs -> {args.stats_csv}")
    print(f"  {n_sig} significant at the group level (one-sided Wilcoxon, p<0.05)")
    print(f"  {n_trip} trip an absolute tripwire")
    for name, err in failures:
        print(f"  PARSE FAILURE {name}: {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

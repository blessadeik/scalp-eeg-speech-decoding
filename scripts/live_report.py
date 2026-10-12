#!/usr/bin/env python3
"""
live_report.py — continuously compiled results document for the v2 EEG speech-decoding pipeline.

Source of truth is result_logs/runs/*.json. This script never mutates them.

Design decisions that matter (read before changing anything):

1. PDF IS A RENDERED ARTIFACT, NOT A LIVE-WRITTEN FILE.
   We build Markdown -> HTML -> PDF. The Markdown and HTML are cheap and always written; the
   PDF is regenerated from them. Appending to a PDF in place is not a thing, and half-written
   PDFs are unreadable, which is the worst possible failure mode for a document you are about
   to show a committee.

2. EVERY WRITE IS ATOMIC.
   We write to `<target>.tmp-<pid>` IN THE SAME DIRECTORY as the target, then os.replace().
   os.replace is atomic within a filesystem, so a reader either sees the old complete file or
   the new complete file — never a partial one. The temp file must live in the target directory
   because the repo and the iCloud Documents folder may be different filesystems.

3. THE REPO IS CANONICAL; THE DOCUMENTS PATH IS A MIRROR.
   We always build into the repo's results/ directory first, then mirror to MIRROR_TARGETS.
   If the iCloud copy is evicted, syncing, or locked, the build still succeeds and says so.
   This project has already lost data to iCloud once — do not make the synced copy the primary.

4. NOTHING IS SILENTLY DROPPED.
   A run JSON that fails to parse is listed in a PARSE FAILURES section, not skipped quietly.

Usage
-----
    python scripts/live_report.py --once                 # build now, exit
    python scripts/live_report.py --watch                # rebuild on every new/changed run JSON
    python scripts/live_report.py --once --no-mirror     # repo only, skip Documents
    python scripts/live_report.py --once --archive       # also write a timestamped snapshot
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# ----------------------------------------------------------------------------------
# CONFIGURATION — adjust FIELD_MAP to match your actual result_logger.py schema.
# Each entry is a list of candidate key paths, tried in order. Dots descend into dicts.
# ----------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "result_logs" / "runs"
VERIF_DIR = REPO_ROOT / "result_logs" / "verification"
FIG_DIR = REPO_ROOT / "figures"
BUILD_DIR = REPO_ROOT / "results"
DOC_STEM = "updated_v2_project_details_tilldate"

# DISABLED 2026-08-18 on the second machine. The path below is a macOS absolute
# path that cannot resolve on Windows, so every build logged a mirror failure.
#
# Mirroring is also pointless here: on this machine the repo ALREADY lives under
# ~/Documents, and that tree is NOT OneDrive-redirected (verified — `Personal`
# resolves to C:\Users\<user>\Documents, and OneDrive syncs a separate folder).
# The original design — repo canonical on local disk, only the finished PDF
# crossing into a synced folder — has nothing left to do.
#
# To re-enable, put a real directory in the list; results/ stays canonical either
# way and a mirror failure is non-fatal by design.
MIRROR_TARGETS: list[Path] = []

# macOS marks a file whose contents have been evicted to iCloud with SF_DATALESS.
# stat() reports the flag without materializing; reading the file blocks in
# uninterruptible sleep and cannot be killed. Every check below uses stat only.
SF_DATALESS = 0x40000000
MIRROR_SLOW_SECONDS = 5.0
ICLOUD_HINTS = ("Library/Mobile Documents", "com~apple~CloudDocs")


def is_dataless(p: Path) -> bool:
    """True if p's contents live only in iCloud. Never materializes; never blocks."""
    try:
        return bool(p.lstat().st_flags & SF_DATALESS)
    except OSError:
        return False


def icloud_preflight(target: Path) -> list[str]:
    """Warnings about an iCloud-managed mirror target. stat-only, so it cannot hang."""
    warnings: list[str] = []
    s = str(target)
    if any(h in s for h in ICLOUD_HINTS):
        warnings.append(f"mirror target is inside a known iCloud container: {target}")
    elif s.startswith(str(Path.home() / "Documents")):
        warnings.append(
            f"mirror target is under ~/Documents, which is iCloud-synced when "
            f"Desktop & Documents sync is on: {target}"
        )
    probe = target if target.is_dir() else target.parent
    try:
        neighbours = list(probe.iterdir())[:200]
    except OSError:
        neighbours = []
    evicted = [n.name for n in neighbours if n.is_file() and is_dataless(n)]
    if evicted:
        warnings.append(
            f"{len(evicted)} evicted (dataless) file(s) beside the mirror target — "
            f"iCloud is reclaiming this directory: {', '.join(evicted[:5])}"
        )
    return warnings

FIELD_MAP: dict[str, list[str]] = {
    "run_id":          ["run_id", "id", "timestamp"],
    "timestamp":       ["timestamp", "created_at", "datetime", "run_id"],
    "task":            ["task", "dataset_task", "data", "task_data"],
    "dataset":         ["dataset", "corpus"],
    "model":           ["model", "model_name", "arch"],
    "protocol":        ["protocol", "eval", "eval_protocol"],
    "accuracy":        ["accuracy", "acc", "metrics.accuracy", "mean_accuracy"],
    "acc_std":         ["acc_std", "accuracy_std", "metrics.accuracy_std", "std"],
    "macro_f1":        ["macro_f1", "f1", "metrics.macro_f1", "macroF1"],
    "chance":          ["chance", "chance_level", "ch"],
    "n_classes":       ["n_classes", "num_classes", "nclass"],
    "n_test":          ["n_test", "n_test_trials", "test_n"],
    "per_subject":     ["per_subject_accuracy", "per_fold_accuracy", "fold_accuracies",
                        "per_subject", "per_fold"],
    "alignment":       ["alignment_mode", "align", "alignment"],
    "normalization":   ["normalization_mode", "normalization", "norm"],
    "leakage_free":    ["leakage_free", "is_leakage_free"],
    "uses_target_unlabelled": ["uses_target_unlabelled", "transductive"],
    "shuffle_control": ["shuffle_control_accuracy", "shuffle_acc", "parent_shuffle_acc"],
    "status":          ["status", "run_status"],
    "git_sha":         ["git_sha", "commit", "git_commit"],
    "seed":            ["seed", "random_seed"],
    "split_hash":      ["split_hash", "split_sha"],
    "wall_clock_s":    ["wall_clock_s", "duration_s", "elapsed_s"],
    "device":          ["device"],
    "notes":           ["notes", "comment"],
}

# Stage checklist mirrored from docs/ANALYSIS_PLAN.md. Update as stages land.
STAGES = [
    ("S0",  "Split integrity, provenance, automatic controls"),
    ("S1",  "Statistics module"),
    ("S2",  "Route B artifact controls"),
    ("S2B", "verify_breakthrough.py (7-gate audit)"),
    ("S3",  "Euclidean / Riemannian alignment"),
    ("S4",  "Normalization ablation"),
    ("S5",  "Within-subject ceiling (leave-one-session-out)"),
    ("S6",  "Binary contrast battery"),
    ("S7",  "Shared-structure tests (transfer matrix, RSA, TF cluster)"),
    ("S8",  "Calibration curve (SC-LOSO)"),
    ("S9",  "Riemannian rebuild"),
    ("S10", "Time-resolved decoding + temporal generalization"),
    ("S11", "Augmentation + auxiliary pretraining"),
    ("S12", "DANN + subject-ID diagnostic"),
]

# Tripwires from PROTOCOL.md
TRIPWIRE_4CLASS_LOSO = 0.40
TRIPWIRE_BINARY_CONTENT_LOSO = 0.85
TRIPWIRE_WITHIN_4CLASS = 0.55
CONTENT_KEYWORDS = ("word", "phoneme", "imagined-words", "4cls", "4-class", "nasal",
                    "bilabial", "axis", "iy", "uw")


# ----------------------------------------------------------------------------------
# statistics — kept self-contained so this script runs even if src/ is mid-refactor
# ----------------------------------------------------------------------------------

def binom_sig_threshold(n: int, n_classes: int, alpha: float = 0.05) -> float | None:
    """Smallest accuracy significantly above 1/n_classes (Combrisson & Jerbi 2015,
    J Neurosci Methods 250:126-136, doi:10.1016/j.jneumeth.2015.01.010)."""
    if not n or not n_classes or n <= 0 or n_classes < 2:
        return None
    try:
        from scipy import stats as _st
    except ImportError:
        return None
    p = 1.0 / n_classes
    k = int(_st.binom.ppf(1 - alpha, n, p))
    while k <= n and _st.binom.sf(k - 1, n, p) > alpha:
        k += 1
    return min(k / n, 1.0)


def group_test(per_subject: list[float], chance: float) -> dict:
    """One-sided Wilcoxon signed-rank and t-test of per-subject accuracies vs chance."""
    out = {"wilcoxon_p": None, "ttest_p": None, "mean": None, "n_subjects": 0}
    if not per_subject:
        return out
    try:
        import numpy as np
        from scipy import stats as _st
    except ImportError:
        return out
    a = np.asarray([x for x in per_subject if x is not None], dtype=float)
    if a.size == 0:
        return out
    out["mean"] = float(a.mean())
    out["n_subjects"] = int(a.size)
    if a.size >= 5 and not np.allclose(a, chance):
        try:
            out["wilcoxon_p"] = float(
                _st.wilcoxon(a - chance, alternative="greater", zero_method="wilcox").pvalue)
        except ValueError:
            pass
        out["ttest_p"] = float(_st.ttest_1samp(a, chance, alternative="greater").pvalue)
    return out


# ----------------------------------------------------------------------------------
# run loading
# ----------------------------------------------------------------------------------

@dataclass
class Run:
    path: Path
    raw: dict
    v: dict = field(default_factory=dict)

    def get(self, key, default=None):
        val = self.v.get(key)
        return default if val is None else val


def _dig(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def extract(raw: dict) -> dict:
    out = {}
    for canon, candidates in FIELD_MAP.items():
        for cand in candidates:
            val = _dig(raw, cand)
            if val is not None:
                out[canon] = val
                break
    # derive n_classes from chance if absent, and vice versa
    if out.get("n_classes") is None and out.get("chance"):
        try:
            out["n_classes"] = int(round(1.0 / float(out["chance"])))
        except (ValueError, ZeroDivisionError):
            pass
    if out.get("chance") is None and out.get("n_classes"):
        out["chance"] = 1.0 / float(out["n_classes"])
    # n_test from per-subject list length x nothing — leave None rather than guess
    return out


# ---- S0-PRE-A condition relabel --------------------------------------------------
# The ds003626 condition codes 0 and 1 were transposed for the whole project, so every
# ds003626 run JSON logged before 2026-07-30 carries a `task` string built from the
# WRONG condition name. The run JSONs are append-only and are never edited; this
# sidecar record is the authority instead. Resolve the condition from the condition
# CODE in config.cache, never from the stored task string.
LABEL_CORRECTIONS_PATH = REPO_ROOT / "result_logs" / "label_corrections.json"
_LABEL_CORRECTIONS: dict | None = None


def load_label_corrections() -> dict:
    global _LABEL_CORRECTIONS
    if _LABEL_CORRECTIONS is None:
        try:
            _LABEL_CORRECTIONS = json.loads(LABEL_CORRECTIONS_PATH.read_text())
        except Exception as e:                                   # noqa: BLE001
            print(f"[live_report] WARNING: could not read {LABEL_CORRECTIONS_PATH.name} "
                  f"({type(e).__name__}: {e}); ds003626 condition names in this document "
                  f"may be the pre-S0-PRE-A (INVERTED) ones.", file=sys.stderr)
            _LABEL_CORRECTIONS = {}
    return _LABEL_CORRECTIONS


def apply_label_correction(r: Run) -> None:
    """Attach the corrected condition/task for one run, if it is affected."""
    rec = (load_label_corrections().get("runs") or {}).get(r.path.stem)
    if not rec:
        return
    r.v["condition_corrected"] = rec.get("corrected_condition") or []
    corrected = rec.get("corrected_task")
    if corrected and corrected != rec.get("task_as_logged"):
        r.v["task_corrected"] = corrected
    r.v["direction_reversed"] = bool(rec.get("direction_reversed"))


def disp_task(r: Run) -> str:
    """Task string for display, with the S0-PRE-A correction applied."""
    task = str(r.v.get("task_corrected") or r.get("task", "?"))
    cond = r.v.get("condition_corrected") or []
    if cond:
        task += f" [{'+'.join(cond)}]"
    if r.v.get("task_corrected"):
        task += " ⚠ relabelled"
    return task


def load_runs() -> tuple[list[Run], list[tuple[Path, str]]]:
    runs, failures = [], []
    if not RUNS_DIR.exists():
        return runs, [(RUNS_DIR, "directory does not exist")]
    for p in sorted(RUNS_DIR.glob("*.json")):
        try:
            raw = json.loads(p.read_text())
            if not isinstance(raw, dict):
                raise ValueError(f"top level is {type(raw).__name__}, expected object")
            r = Run(path=p, raw=raw)
            r.v = extract(raw)
            apply_label_correction(r)
            runs.append(r)
        except Exception as e:                                   # noqa: BLE001
            failures.append((p, f"{type(e).__name__}: {e}"))
    runs.sort(key=lambda r: str(r.get("timestamp", r.path.name)))
    return runs, failures


def load_verifications() -> list[dict]:
    out = []
    if not VERIF_DIR.exists():
        return out
    for p in sorted(VERIF_DIR.glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:                                        # noqa: BLE001
            continue
    return out


# ----------------------------------------------------------------------------------
# analysis helpers
# ----------------------------------------------------------------------------------

def is_content_task(task: str) -> bool:
    t = (task or "").lower()
    return any(k in t for k in CONTENT_KEYWORDS)


def tripwire_flags(r: Run) -> list[str]:
    flags = []
    acc = r.get("accuracy")
    if acc is None:
        return flags
    acc = float(acc)
    nc = r.get("n_classes")
    proto = str(r.get("protocol", "")).lower()
    task = str(r.get("task", ""))
    if nc == 4 and "loso" in proto and acc > TRIPWIRE_4CLASS_LOSO:
        flags.append(f"4-class LOSO {acc:.3f} > {TRIPWIRE_4CLASS_LOSO}")
    if nc == 2 and "loso" in proto and is_content_task(task) and acc > TRIPWIRE_BINARY_CONTENT_LOSO:
        flags.append(f"binary CONTENT LOSO {acc:.3f} > {TRIPWIRE_BINARY_CONTENT_LOSO}")
    if nc == 4 and "within" in proto and acc > TRIPWIRE_WITHIN_4CLASS:
        flags.append(f"within-subject 4-class {acc:.3f} > {TRIPWIRE_WITHIN_4CLASS}")
    sh = r.get("shuffle_control")
    if sh is not None and r.get("chance") is not None:
        thr = binom_sig_threshold(r.get("n_test") or 0, r.get("n_classes") or 0)
        if thr and float(sh) > thr:
            flags.append(f"shuffle control {float(sh):.3f} above its threshold {thr:.3f}")
    return flags


def enrich(r: Run) -> dict:
    """Compute the statistics columns for one run."""
    chance = float(r.get("chance") or 0.0)
    n_test = r.get("n_test")
    nc = r.get("n_classes")
    per_subj = r.get("per_subject") or []
    if isinstance(per_subj, dict):
        per_subj = list(per_subj.values())
    per_subj = [float(x) for x in per_subj if isinstance(x, (int, float))]
    thr = binom_sig_threshold(int(n_test), int(nc)) if (n_test and nc) else None
    gt = group_test(per_subj, chance) if per_subj else group_test([], chance)
    n_above = sum(1 for x in per_subj if thr is not None and x >= thr) if thr else None
    return {
        "sig_thr": thr,
        "n_above": n_above,
        "n_subjects": len(per_subj),
        "wilcoxon_p": gt["wilcoxon_p"],
        "per_subject": per_subj,
        "tripwires": tripwire_flags(r),
        "significant": (thr is not None and r.get("accuracy") is not None
                        and float(r.get("accuracy")) >= thr),
    }


def fmt(x, spec="{:.3f}", dash="—"):
    if x is None:
        return dash
    try:
        return spec.format(float(x))
    except (TypeError, ValueError):
        return str(x)


# ----------------------------------------------------------------------------------
# document construction
# ----------------------------------------------------------------------------------

def git_info() -> dict:
    def _run(args):
        try:
            return subprocess.run(args, cwd=REPO_ROOT, capture_output=True,
                                  text=True, timeout=5).stdout.strip()
        except Exception:                                        # noqa: BLE001
            return ""
    sha = _run(["git", "rev-parse", "--short", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain"]))
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    return {"sha": sha or "unknown", "dirty": dirty, "branch": branch or "unknown"}


def build_markdown(runs: list[Run], failures, verifications) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    g = git_info()
    rows = [(r, enrich(r)) for r in runs]

    tripped = [(r, e) for r, e in rows if e["tripwires"]]
    invalid = [(r, e) for r, e in rows if str(r.get("status", "")).upper() == "INVALID"]
    significant = [(r, e) for r, e in rows
                   if e["significant"] and str(r.get("status", "")).upper() != "INVALID"]

    L: list[str] = []
    A = L.append

    A(f"# Project results — updated v2\n")
    A("**Improving Generalizable EEG-Based Speech Decoding for Neurocommunication**  ")
    A("*A Cross-Paradigm Transfer Learning Study*  ")
    A("Blessing Isoyiza Adeika, Onyema Osuagwu — Morgan State University\n")
    A(f"> Compiled **{now}** · git `{g['sha']}`"
      f"{' **(uncommitted changes present)**' if g['dirty'] else ''}"
      f" · branch `{g['branch']}` · **{len(runs)} runs** parsed"
      f"{f' · **{len(failures)} parse failures**' if failures else ''}\n")
    A("This document is regenerated automatically from `result_logs/runs/*.json` on every "
      "logged run. Do not edit it by hand — edits are overwritten on the next build.\n")

    # ---- banner
    A("## Build status\n")
    A(f"- Runs parsed: **{len(runs)}**")
    A(f"- Results clearing their significance threshold (excluding INVALID): "
      f"**{len(significant)}**")
    A(f"- Runs flagged INVALID: **{len(invalid)}**")
    A(f"- Runs tripping a leakage tripwire: **{len(tripped)}**"
      + ("  ← run `/verify <run_id>` before quoting any of these" if tripped else ""))
    A(f"- Verification records on file: **{len(verifications)}**\n")

    # ---- tripwires first, loudly
    if tripped:
        A("## ⚠ Tripwire alerts — verify before quoting\n")
        A("| run | task | protocol | acc | trigger |")
        A("|---|---|---|---|---|")
        for r, e in tripped:
            A(f"| `{r.get('run_id', r.path.stem)}` | {r.get('task','?')} | "
              f"{r.get('protocol','?')} | {fmt(r.get('accuracy'))} | "
              f"{'; '.join(e['tripwires'])} |")
        A("")

    if invalid:
        A("## Runs marked INVALID\n")
        for r, _ in invalid:
            A(f"- `{r.get('run_id', r.path.stem)}` — {r.get('task','?')} / "
              f"{r.get('protocol','?')} — {r.get('notes','no note recorded')}")
        A("")

    # ---- stage progress
    A("## Stage progress\n")
    A("| stage | description | evidence in result_logs |")
    A("|---|---|---|")
    for code, desc in STAGES:
        marker = "—"
        artefacts = {
            "S1":  REPO_ROOT / "result_logs" / "summary_v2.md",
            "S2":  REPO_ROOT / "result_logs" / "route_b_controls.md",
            "S2B": VERIF_DIR,
            "S3":  REPO_ROOT / "result_logs" / "alignment_ablation.md",
            "S4":  REPO_ROOT / "result_logs" / "normalization_ablation.md",
            "S5":  REPO_ROOT / "result_logs" / "session_leakage.md",
            "S6":  REPO_ROOT / "result_logs" / "contrast_battery.md",
            "S7":  REPO_ROOT / "result_logs" / "shared_structure.md",
            "S8":  REPO_ROOT / "result_logs" / "calibration_curve.md",
            "S12": REPO_ROOT / "result_logs" / "dann_ablation.md",
        }.get(code)
        if artefacts is not None and artefacts.exists():
            marker = f"present (`{artefacts.relative_to(REPO_ROOT)}`)"
        A(f"| **{code}** | {desc} | {marker} |")
    A("")

    # ---- main results table
    A("## All results\n")
    A("Significance threshold is the minimum accuracy that is significantly above chance for "
      "that test-set size and class count (Combrisson & Jerbi 2015). A result at or below its "
      "threshold is **at chance**, whatever the mean looks like.\n")
    A("| run | task | model | protocol | align | norm | n | acc ± sd | macro-F1 | chance | "
      "**sig thr** | **#subj > thr** | Wilcoxon p | verdict |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r, e in rows:
        acc = fmt(r.get("accuracy"))
        sd = r.get("acc_std")
        acc_cell = f"{acc} ± {fmt(sd, '{:.2f}')}" if sd is not None else acc
        above = (f"{e['n_above']}/{e['n_subjects']}"
                 if e["n_above"] is not None and e["n_subjects"] else "—")
        verdict = "**significant**" if e["significant"] else "at chance"
        if str(r.get("status", "")).upper() == "INVALID":
            verdict = "**INVALID**"
        elif e["tripwires"]:
            verdict = "**verify**"
        A(f"| `{r.get('run_id', r.path.stem)}` | {disp_task(r)} | {r.get('model','?')} | "
          f"{r.get('protocol','?')} | {r.get('alignment','none')} | "
          f"{r.get('normalization','?')} | {r.get('n_test','—')} | {acc_cell} | "
          f"{fmt(r.get('macro_f1'))} | {fmt(r.get('chance'), '{:.2f}')} | "
          f"{fmt(e['sig_thr'])} | {above} | {fmt(e['wilcoxon_p'], '{:.4f}')} | {verdict} |")
    A("")

    # ---- best per task
    A("## Best result per task (by accuracy, among non-INVALID runs)\n")
    by_task: dict[str, tuple[Run, dict]] = {}
    for r, e in rows:
        if str(r.get("status", "")).upper() == "INVALID":
            continue
        key = f"{disp_task(r)} / {r.get('protocol','?')}"
        cur = by_task.get(key)
        if cur is None or float(r.get("accuracy") or 0) > float(cur[0].get("accuracy") or 0):
            by_task[key] = (r, e)
    A("| task / protocol | best acc | sig thr | model | align | verdict |")
    A("|---|---|---|---|---|---|")
    for key in sorted(by_task):
        r, e = by_task[key]
        A(f"| {key} | {fmt(r.get('accuracy'))} | {fmt(e['sig_thr'])} | {r.get('model','?')} | "
          f"{r.get('alignment','none')} | "
          f"{'**significant**' if e['significant'] else 'at chance'} |")
    A("")

    # ---- per-subject detail
    A("## Per-subject accuracies\n")
    any_ps = False
    for r, e in rows:
        if not e["per_subject"]:
            continue
        any_ps = True
        thr = e["sig_thr"]
        marked = " ".join(
            (f"**{x:.2f}**" if (thr and x >= thr) else f"{x:.2f}") for x in e["per_subject"])
        A(f"**`{r.get('run_id', r.path.stem)}`** — {disp_task(r)} / "
          f"{r.get('protocol','?')} (chance {fmt(r.get('chance'), '{:.2f}')}, "
          f"threshold {fmt(thr)}); **bold** = individually above threshold  ")
        A(f"{marked}\n")
    if not any_ps:
        A("*No per-subject arrays found in the run JSONs. Ensure result_logger records "
          "`per_subject_accuracy`, or update FIELD_MAP in this script.*\n")

    # ---- verification records
    A("## Verification records (S2B gate battery)\n")
    if verifications:
        A("| run | verdict | gates passed | failing gates |")
        A("|---|---|---|---|")
        for v in verifications:
            gates = v.get("gates", {})
            passed = sum(1 for g in gates.values() if str(g.get("verdict")) == "PASS")
            failing = [k for k, g in gates.items() if str(g.get("verdict")) == "FAIL"]
            A(f"| `{v.get('run_id','?')}` | **{v.get('verdict','?')}** | {passed}/{len(gates)} | "
              f"{', '.join(failing) if failing else '—'} |")
        A("")
    else:
        A("*None yet. Run `/verify <run_id>` on any result that trips a tripwire.*\n")

    # ---- figures
    A("## Figures\n")
    figs = sorted(FIG_DIR.glob("*.png")) if FIG_DIR.exists() else []
    if figs:
        for f in figs:
            A(f"### {f.stem.replace('_', ' ')}\n")
            A(f"![{f.stem}]({f.as_posix()})\n")
    else:
        A("*No figures in `figures/` yet.*\n")

    # ---- provenance
    A("## Provenance\n")
    A("| run | git sha | seed | split hash | leakage_free | target unlabelled | device | wall s |")
    A("|---|---|---|---|---|---|---|---|")
    for r, _ in rows:
        A(f"| `{r.get('run_id', r.path.stem)}` | `{r.get('git_sha','?')}` | {r.get('seed','?')} | "
          f"`{str(r.get('split_hash','?'))[:12]}` | {r.get('leakage_free','?')} | "
          f"{r.get('uses_target_unlabelled', False)} | {r.get('device','?')} | "
          f"{fmt(r.get('wall_clock_s'), '{:.0f}')} |")
    A("")

    # ---- parse failures
    if failures:
        A("## Parse failures — these runs are NOT in the tables above\n")
        for p, err in failures:
            A(f"- `{p}` — {err}")
        A("")

    A("---\n")
    A(f"*Auto-generated by `scripts/live_report.py` at {now}. "
      f"Source of truth: `result_logs/runs/`. Do not edit this file.*")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------

CSS = """
@page { size: A4; margin: 16mm 14mm; @bottom-center { content: counter(page); font-size: 8pt;
        color: #888; } }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 8.6pt;
       line-height: 1.42; color: #1a1a1a; }
h1 { font-size: 17pt; margin: 0 0 2mm; border-bottom: 2px solid #1a1a1a; padding-bottom: 2mm; }
h2 { font-size: 11.5pt; margin: 7mm 0 2mm; border-bottom: 1px solid #ccc; padding-bottom: 1mm;
     page-break-after: avoid; }
h3 { font-size: 9.5pt; margin: 4mm 0 1.5mm; page-break-after: avoid; }
blockquote { margin: 3mm 0; padding: 2mm 3mm; background: #f5f5f5; border-left: 3px solid #666;
             font-size: 8pt; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 4mm; font-size: 7.1pt;
        page-break-inside: avoid; }
th { background: #1a1a1a; color: #fff; text-align: left; padding: 1.4mm 1.6mm;
     font-weight: 600; }
td { border-bottom: 1px solid #e0e0e0; padding: 1.2mm 1.6mm; vertical-align: top; }
tr:nth-child(even) td { background: #fafafa; }
code { font-family: "SF Mono", Menlo, monospace; font-size: 6.9pt; background: #f0f0f0;
       padding: 0.3mm 0.8mm; }
img { max-width: 100%; margin: 2mm 0; page-break-inside: avoid; }
strong { font-weight: 700; }
hr { border: none; border-top: 1px solid #ccc; margin: 5mm 0; }
"""


def md_to_html(md_text: str) -> str:
    import markdown
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "attr_list"])
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{DOC_STEM}</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")


def html_to_pdf(html_path: Path, pdf_path: Path) -> str:
    """Try each backend in turn. Returns the backend name used, raises if all fail."""
    errors = []

    # Headless Chromium, tried first because on Windows it is often the ONLY
    # one available: weasyprint installs from pip but cannot load
    # libgobject-2.0-0 without the GTK3 runtime, and neither wkhtmltopdf nor
    # pandoc ships on PATH. Before this branch existed the live report had
    # never produced a PDF on the Windows machine -- every backend below
    # failed and the failure was only visible in the mirror-status line.
    try:
        from scripts.make_manuscript_pdf import _chromium_pdf, chromium
        exe = chromium()
        if exe:
            _chromium_pdf(html_path, pdf_path, exe)
            return f"chromium ({Path(exe).name})"
        errors.append("chromium: no Edge/Chrome found")
    except Exception as e:                                       # noqa: BLE001
        errors.append(f"chromium: {e}")

    try:
        from weasyprint import HTML
        HTML(filename=str(html_path)).write_pdf(str(pdf_path))
        return "weasyprint"
    except Exception as e:                                       # noqa: BLE001
        errors.append(f"weasyprint: {e}")

    if shutil.which("wkhtmltopdf"):
        try:
            subprocess.run(
                ["wkhtmltopdf", "--enable-local-file-access", "--quiet",
                 "--page-size", "A4", "--margin-top", "14mm", "--margin-bottom", "14mm",
                 str(html_path), str(pdf_path)],
                check=True, capture_output=True, timeout=180)
            return "wkhtmltopdf"
        except Exception as e:                                   # noqa: BLE001
            errors.append(f"wkhtmltopdf: {e}")

    if shutil.which("pandoc"):
        try:
            subprocess.run(["pandoc", str(html_path), "-o", str(pdf_path)],
                           check=True, capture_output=True, timeout=180)
            return "pandoc"
        except Exception as e:                                   # noqa: BLE001
            errors.append(f"pandoc: {e}")

    raise RuntimeError("no PDF backend succeeded:\n  " + "\n  ".join(errors))


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomic within the target's own filesystem: temp file in the SAME directory, then replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp-{os.getpid()}"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------

def build(mirror: bool = True, archive: bool = False, quiet: bool = False) -> dict:
    t0 = time.time()
    runs, failures = load_runs()
    verifications = load_verifications()

    md = build_markdown(runs, failures, verifications)
    html = md_to_html(md)

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    md_path = BUILD_DIR / f"{DOC_STEM}.md"
    html_path = BUILD_DIR / f"{DOC_STEM}.html"
    pdf_path = BUILD_DIR / f"{DOC_STEM}.pdf"

    atomic_write_bytes(md_path, md.encode())
    atomic_write_bytes(html_path, html.encode())

    # render into a temp pdf inside BUILD_DIR, then atomically move into place
    tmp_pdf = BUILD_DIR / f".{DOC_STEM}.render-{os.getpid()}.pdf"
    backend = html_to_pdf(html_path, tmp_pdf)
    pdf_bytes = tmp_pdf.read_bytes()
    tmp_pdf.unlink(missing_ok=True)
    if len(pdf_bytes) < 1000:
        raise RuntimeError(f"PDF suspiciously small ({len(pdf_bytes)} bytes) — refusing to publish")
    atomic_write_bytes(pdf_path, pdf_bytes)

    mirrored, mirror_errors, mirror_warnings = [], [], []
    if mirror:
        for d in MIRROR_TARGETS:
            mirror_warnings.extend(icloud_preflight(d))
            t_mirror = time.time()
            try:
                d.mkdir(parents=True, exist_ok=True)
                for src, name in ((pdf_bytes, f"{DOC_STEM}.pdf"),
                                  (md.encode(), f"{DOC_STEM}.md")):
                    atomic_write_bytes(d / name, src)
                mirrored.append(str(d))
            except Exception as e:                               # noqa: BLE001
                mirror_errors.append(f"{d}: {type(e).__name__}: {e}")
            took = time.time() - t_mirror
            if took > MIRROR_SLOW_SECONDS:
                mirror_warnings.append(
                    f"mirror write to {d} took {took:.1f}s (> {MIRROR_SLOW_SECONDS:.0f}s) — "
                    f"likely iCloud sync contention"
                )

    if archive:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        arch = BUILD_DIR / "archive"
        atomic_write_bytes(arch / f"{DOC_STEM}_{stamp}.pdf", pdf_bytes)

    info = {
        "runs": len(runs), "parse_failures": len(failures), "backend": backend,
        "pdf": str(pdf_path), "pdf_bytes": len(pdf_bytes),
        "mirrored": mirrored, "mirror_errors": mirror_errors,
        "mirror_warnings": mirror_warnings,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if not quiet:
        print(f"[live_report] {info['runs']} runs · {backend} · {len(pdf_bytes)//1024} KB · "
              f"{info['elapsed_s']}s → {pdf_path}")
        for m in mirrored:
            print(f"[live_report]   mirrored → {m}")
        for w in mirror_warnings:
            print(f"[live_report]   iCloud warning → {w}", file=sys.stderr)
        for e in mirror_errors:
            print(f"[live_report]   MIRROR FAILED (repo copy is still good) → {e}",
                  file=sys.stderr)
        if failures:
            print(f"[live_report]   {len(failures)} run JSON(s) failed to parse — "
                  f"listed in the document", file=sys.stderr)
    return info


def watch(debounce_s: float = 2.0, mirror: bool = True) -> None:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    state = {"pending": False, "last": 0.0}

    class H(FileSystemEventHandler):
        def on_any_event(self, event):
            if event.is_directory or not str(event.src_path).endswith((".json", ".png", ".md")):
                return
            state["pending"] = True
            state["last"] = time.time()

    obs = Observer()
    for d in (RUNS_DIR, VERIF_DIR, FIG_DIR, REPO_ROOT / "result_logs"):
        d.mkdir(parents=True, exist_ok=True)
        obs.schedule(H(), str(d), recursive=False)
    obs.start()
    print(f"[live_report] watching {RUNS_DIR} (debounce {debounce_s}s) — Ctrl-C to stop")
    try:
        build(mirror=mirror)
        while True:
            time.sleep(0.4)
            if state["pending"] and (time.time() - state["last"]) >= debounce_s:
                state["pending"] = False
                try:
                    build(mirror=mirror)
                except Exception as e:                           # noqa: BLE001
                    print(f"[live_report] build failed: {type(e).__name__}: {e} "
                          f"(previous PDF left intact)", file=sys.stderr)
    except KeyboardInterrupt:
        print("\n[live_report] stopped")
    finally:
        obs.stop()
        obs.join()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="build once and exit")
    ap.add_argument("--watch", action="store_true", help="rebuild on every change to result_logs")
    ap.add_argument("--no-mirror", action="store_true", help="skip the Documents mirror")
    ap.add_argument("--archive", action="store_true", help="also write a timestamped snapshot")
    ap.add_argument("--debounce", type=float, default=2.0)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    if a.watch:
        watch(debounce_s=a.debounce, mirror=not a.no_mirror)
        return 0
    try:
        build(mirror=not a.no_mirror, archive=a.archive, quiet=a.quiet)
    except Exception as e:                                       # noqa: BLE001
        print(f"[live_report] BUILD FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
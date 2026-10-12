"""
Result logging for all experiments.

Every run writes two artefacts under result_logs/:

  result_logs/summary_v2.csv       one row per run — the master table
  result_logs/runs/<run_id>.json   full detail: per-fold, per-subject,
                                   per-class metrics, confusion matrix,
                                   complete config, provenance, and a
                                   validation audit

Design rules
------------
1. Nothing is logged without a `val_source` field recording where the
   model-selection signal came from. "test" is a leakage marker and is
   written to the log as such rather than silently accepted.
2. Metrics always include accuracy, macro-F1, macro-recall and macro-
   precision. Recall is reported because a speech BCI that misses attempts
   is clinically worse than one that mislabels them.
3. Chance level is stored alongside every score so a number is never
   readable out of context.
4. Per-fold scores are kept, not just the mean — the spread across
   subjects is the generalisation story.
5. Every number a downstream reader needs is at the TOP LEVEL of the JSON.
   The reconnaissance found 16 of 25 canonical fields unreachable, which is
   why every numeric column in the live report rendered as an em-dash: the
   data existed inside `aggregate` and `folds`, the plumbing did not. A
   significance threshold needs n_test and n_classes, and a group-level test
   needs the per-subject accuracies, so all three are promoted here rather
   than reconstructed by whoever reads the file.

On summary.csv
--------------
The pre-move `result_logs/summary.csv` was iCloud-evicted and unreadable, and
did not survive the S0-PRE-C relocation. It is not recreated. `summary_v2.csv`
supersedes it and carries a header comment saying so. The 19 run JSONs are the
source of truth; `scripts/rebuild_summary_v2.py` regenerates the CSV from them.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_ROOT = PROJECT_ROOT / "result_logs"
SUMMARY_NAME = "summary_v2.csv"
SUMMARY_BANNER = (
    "# summary_v2.csv — supersedes summary.csv, which was iCloud-evicted and "
    "unreadable (S0-PRE-B) and did not survive the S0-PRE-C relocation. "
    "Derived from result_logs/runs/*.json, which are the source of truth. "
    "Regenerate with scripts/rebuild_summary_v2.py."
)

# Run status. INVALID is set by the shuffle control, not by judgement.
OK, INVALID, ERROR = "OK", "INVALID", "ERROR"

# Columns in summary_v2.csv, in order.
SUMMARY_FIELDS = [
    "run_id", "timestamp", "status", "model", "dataset", "protocol", "task",
    "task_name", "n_classes", "chance", "n_subjects", "n_trials",
    "n_train", "n_val", "n_test",
    "accuracy", "acc_std", "macro_f1", "macro_f1_std",
    "macro_recall_mean", "macro_recall_std",
    "macro_precision_mean", "macro_precision_std",
    "val_source", "leakage_free", "uses_target_unlabelled",
    "alignment_mode", "normalization_mode",
    "git_sha", "dirty_worktree", "cache", "cache_sha256", "seed", "split_hash",
    "held_out_condition", "held_out_prompts", "parent_run_id",
    "device", "wall_clock_s",
    "tmin", "tmax", "sfreq", "l_freq", "h_freq", "notch", "reref",
    "conditions", "label_set", "epochs", "batch_size", "lr", "dropout",
    "notes",
]


def fold_metrics(y_true: Sequence, y_pred: Sequence) -> Dict[str, float]:
    """Accuracy, macro-F1, macro-recall, macro-precision for one fold."""
    return {
        "accuracy":        float(accuracy_score(y_true, y_pred)),
        "macro_f1":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def per_class_metrics(y_true: Sequence, y_pred: Sequence,
                      class_names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Per-class F1 / recall / precision, keyed by class name."""
    labels = list(range(len(class_names)))
    f1  = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    rec = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    pre = precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    return {
        name: {"f1": float(f1[i]), "recall": float(rec[i]), "precision": float(pre[i])}
        for i, name in enumerate(class_names)
    }


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


NO_GIT = "not-a-git-repo"


def _git_sha() -> str:
    return _git("rev-parse", "HEAD") or NO_GIT


def _dirty_worktree() -> Optional[bool]:
    status = _git("status", "--porcelain")
    return None if status is None else bool(status.strip())


class ResultLogger:
    """
    Accumulates per-fold results for one run, then writes summary + detail.

    Usage
    -----
        logger = ResultLogger(model="eegnet", dataset="karaone",
                              protocol="LOSO", task="4class_imagined",
                              class_names=[...], config=vars(args),
                              val_source="held-out training subjects",
                              seed=42, device="mps",
                              cache="karaone_...", cache_sha256=bundle.cache_sha256)
        for fold in folds:
            ...
            logger.add_fold(fold_id="sub-MM05", y_true=yt, y_pred=yp,
                            split_hash=h, n_train=..., n_val=..., n_test=...)
        logger.write()
    """

    def __init__(self, model: str, dataset: str, protocol: str, task: str,
                 class_names: Sequence[str], config: Dict[str, Any],
                 val_source: str, notes: str = "", *,
                 seed: Optional[int] = None,
                 device: Optional[str] = None,
                 cache: Optional[str] = None,
                 cache_sha256: Optional[str] = None,
                 task_name: Optional[str] = None,
                 alignment_mode: str = "none",
                 normalization_mode: str = "per_channel_z",
                 uses_target_unlabelled: bool = False,
                 held_out_condition: Optional[str] = None,
                 held_out_prompts: Optional[Sequence[str]] = None,
                 parent_run_id: Optional[str] = None,
                 status: str = OK,
                 require_git: bool = True):
        # Provenance is captured HERE, not in write(), for two reasons.
        #
        # 1. The gate. PROTOCOL.md invariant 7 requires a git SHA in every run
        #    JSON, and result_logs/ is append-only — so a run that writes
        #    "not-a-git-repo" has corrupted its own provenance permanently.
        #    Failing at construction costs nothing; failing at write() costs the
        #    whole run (one S17 cell took 16,330 s). On Windows this is a live
        #    hazard rather than a theoretical one: a freshly installed CLI is
        #    not on PATH in already-open shells.
        # 2. Correctness. The SHA should identify the code that RAN. Resolving
        #    it at write() records whatever is checked out hours later, so a
        #    commit landing mid-run would silently mislabel the run.
        self.git_sha = _git_sha()
        self.git_rev = _git("rev-parse", "--short", "HEAD") or NO_GIT
        self.dirty_worktree = _dirty_worktree()
        if require_git and self.git_sha == NO_GIT:
            raise RuntimeError(
                "cannot resolve a git SHA, so this run would record "
                f"git_sha={NO_GIT!r} and violate PROTOCOL.md invariant 7. "
                "result_logs/ is append-only, so that cannot be repaired after "
                "the fact — refusing to start.\n"
                "  Most likely cause: `git` is not on PATH in this shell "
                "(a freshly installed CLI is not picked up by already-open "
                "shells). Check with `git --version` and re-launch.\n"
                "  If you genuinely intend an unprovenanced run, pass "
                "require_git=False and the placeholder will be recorded "
                "honestly.")

        self.run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{model}_{dataset}_{protocol.replace(' ', '-')}"
        self.timestamp = datetime.now().isoformat(timespec="seconds")
        self.model = model
        self.dataset = dataset
        self.protocol = protocol
        self.task = task
        self.class_names = list(class_names)
        self.config = {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
                       for k, v in config.items()}
        self.val_source = val_source
        self.notes = notes
        self.folds: List[Dict[str, Any]] = []

        self.seed = seed
        self.device = str(device) if device is not None else None
        self.cache = cache or self.config.get("cache")
        self.cache_sha256 = cache_sha256
        self.task_name = task_name
        self.alignment_mode = alignment_mode
        self.normalization_mode = normalization_mode
        self.uses_target_unlabelled = bool(uses_target_unlabelled)
        self.held_out_condition = held_out_condition
        self.held_out_prompts = list(held_out_prompts) if held_out_prompts else None
        self.parent_run_id = parent_run_id
        self.status = status
        self.shuffle_control: Optional[Dict[str, Any]] = None
        self._t0 = time.time()

    # ── accumulation ────────────────────────────────────────────────────────

    def add_fold(self, fold_id: str, y_true: Sequence, y_pred: Sequence,
                 extra: Optional[Dict[str, Any]] = None, *,
                 split_hash: Optional[str] = None,
                 n_train: Optional[int] = None,
                 n_val: Optional[int] = None) -> Dict[str, float]:
        """Record one fold's predictions. Returns that fold's metrics."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        m = fold_metrics(y_true, y_pred)
        entry = {
            "fold_id":    fold_id,
            "n_test":     int(len(y_true)),
            "n_train":    None if n_train is None else int(n_train),
            "n_val":      None if n_val is None else int(n_val),
            "split_hash": split_hash,
            **m,
            "per_class":  per_class_metrics(y_true, y_pred, self.class_names),
            "confusion":  confusion_matrix(
                y_true, y_pred, labels=list(range(len(self.class_names)))
            ).tolist(),
        }
        if extra:
            entry.update(extra)
        self.folds.append(entry)
        return m

    def set_shuffle_control(self, summary: Dict[str, Any]) -> None:
        """
        Attach the empirical null from the automatic shuffle control and let it
        set `status`.

        The verdict is the null's MEAN against chance, not whether one draw
        cleared a threshold: under a clean pipeline roughly 5% of shuffle runs
        exceed the alpha=0.05 threshold by chance, and the single historical
        shuffle run at 0.280 against a 0.272 threshold is exactly such a draw.
        """
        self.shuffle_control = summary
        if summary.get("verdict") == INVALID:
            self.status = INVALID

    # ── aggregation ─────────────────────────────────────────────────────────

    def _aggregate(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for key in ("accuracy", "macro_f1", "macro_recall", "macro_precision"):
            vals = [f[key] for f in self.folds]
            out[f"{key}_mean"] = float(np.mean(vals)) if vals else 0.0
            out[f"{key}_std"]  = float(np.std(vals))  if vals else 0.0
        return out

    def _sum(self, key: str) -> Optional[int]:
        vals = [f[key] for f in self.folds if f.get(key) is not None]
        return int(sum(vals)) if vals else None

    # ── output ──────────────────────────────────────────────────────────────

    def _claim_run_id(self) -> Path:
        """
        Reserve a run-JSON path that does not already exist, adjusting
        `self.run_id` if it does.

        run_id is `timestamp_model_dataset_protocol` at ONE-SECOND resolution.
        That was unique for as long as every run was a neural-network fold
        sweep taking minutes. It stopped being unique the moment a sub-second
        model was added: the S6 band-power battery fits a logistic regression
        per fold and finishes a whole cell in under a second, so consecutive
        cells minted identical ids and each silently overwrote its
        predecessor's JSON — 22 cells left 12 records. That is a direct breach
        of the append-only rule in PROTOCOL.md, and it fails silently, which is
        worse than failing loudly.

        Disambiguating here rather than in __init__ keeps the common case
        byte-identical (an id that is free stays exactly as minted, so no
        existing run_id changes meaning) and avoids reserving a placeholder
        file that a crashed run would leave behind as an unparseable stub.
        """
        runs = LOG_ROOT / "runs"
        base = self.run_id
        path = runs / f"{base}.json"
        if not path.exists():
            return path
        for n in range(2, 1000):
            cand = runs / f"{base}__{n}.json"
            if not cand.exists():
                self.run_id = f"{base}__{n}"
                return cand
        raise RuntimeError(f"cannot find a free run_id for {base}")

    def write(self, verbose: bool = True) -> Path:
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        (LOG_ROOT / "runs").mkdir(parents=True, exist_ok=True)
        detail_path = self._claim_run_id()

        agg = self._aggregate()
        n_classes = len(self.class_names)
        chance = 1.0 / n_classes if n_classes else 0.0
        leakage_free = self.val_source.lower() not in ("test", "test set", "test-set")
        fold_hashes = [f.get("split_hash") for f in self.folds]

        detail = {
            "run_id":       self.run_id,
            "timestamp":    self.timestamp,
            "status":       self.status,
            # Captured at construction — see __init__. These identify the code
            # that ran, not whatever is checked out now.
            "git_rev":      self.git_rev,
            "git_sha":      self.git_sha,
            "dirty_worktree": self.dirty_worktree,
            "python":       platform.python_version(),
            "device":       self.device,
            "wall_clock_s": round(time.time() - self._t0, 1),
            "model":        self.model,
            "dataset":      self.dataset,
            "protocol":     self.protocol,
            "task":         self.task,
            "task_name":    self.task_name,
            "class_names":  self.class_names,
            "n_classes":    n_classes,
            "chance":       chance,
            "seed":         self.seed,
            "cache":        self.cache,
            "cache_sha256": self.cache_sha256,
            "split_hash":   _combine_hashes(fold_hashes),
            "fold_split_hashes": fold_hashes,
            "alignment_mode":     self.alignment_mode,
            "normalization_mode": self.normalization_mode,
            "uses_target_unlabelled": self.uses_target_unlabelled,
            "held_out_condition": self.held_out_condition,
            "held_out_prompts":   self.held_out_prompts,
            "parent_run_id":      self.parent_run_id,
            "leakage_free": leakage_free,

            # Promoted to the top level so a reader never has to reach into
            # `aggregate` or reduce over `folds` to get a reportable number.
            "accuracy":     agg["accuracy_mean"],
            "acc_std":      agg["accuracy_std"],
            "macro_f1":     agg["macro_f1_mean"],
            "n_train":      self._sum("n_train"),
            "n_val":        self._sum("n_val"),
            "n_test":       self._sum("n_test"),
            "n_subjects":   len({f["fold_id"] for f in self.folds}),
            "per_subject_accuracy": [f["accuracy"] for f in self.folds],
            "per_subject":  {f["fold_id"]: f["accuracy"] for f in self.folds},

            "validation": {
                "val_source":   self.val_source,
                "leakage_free": leakage_free,
                "note": ("Model selection used data disjoint from the test set."
                         if leakage_free else
                         "WARNING: model selection touched the test set. "
                         "These numbers are optimistically biased and must not "
                         "be reported."),
            },
            "shuffle_control": self.shuffle_control,
            "aggregate":    {**agg, "chance": chance},
            "folds":        self.folds,
            "config":       self.config,
            "notes":        self.notes,
        }

        detail_path.write_text(json.dumps(detail, indent=2), encoding="utf-8")
        append_summary_row(detail)

        if verbose:
            print(f"\n{'='*66}")
            print(f"  {self.model.upper()} — {self.dataset} — {self.protocol}"
                  f"{'' if self.status == OK else '   [' + self.status + ']'}")
            print(f"  task: {self.task}   ({n_classes} classes, chance={chance:.3f})")
            print(f"{'-'*66}")
            print(f"  Accuracy   : {agg['accuracy_mean']:.4f} ± {agg['accuracy_std']:.4f}")
            print(f"  Macro-F1   : {agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f}")
            print(f"  Macro-Recall  : {agg['macro_recall_mean']:.4f} ± {agg['macro_recall_std']:.4f}")
            print(f"  Macro-Precision: {agg['macro_precision_mean']:.4f} ± {agg['macro_precision_std']:.4f}")
            print(f"{'-'*66}")
            if not leakage_free:
                print("  *** LEAKAGE: selection used the test set — do not report. ***")
            else:
                print(f"  validation: {self.val_source}")
            if self.shuffle_control:
                sc = self.shuffle_control
                print(f"  shuffle null: mean={sc.get('null_mean'):.4f} "
                      f"p95={sc.get('null_p95'):.4f} "
                      f"p_emp={sc.get('p_empirical')} -> {sc.get('verdict')}")
            print(f"  split_hash: {detail['split_hash'][:16]}…  seed={self.seed}")
            print(f"  summary -> result_logs/{SUMMARY_NAME}")
            print(f"  detail  -> result_logs/runs/{self.run_id}.json")
            print(f"{'='*66}\n")

        return detail_path


# ── summary_v2.csv ──────────────────────────────────────────────────────────

def _combine_hashes(hashes: Sequence[Optional[str]]) -> str:
    """One run-level hash over the per-fold split hashes, in fold order."""
    import hashlib
    h = hashlib.sha256()
    for x in hashes:
        h.update((x or "").encode())
        h.update(b"\x00")
    return h.hexdigest()


def summary_row(detail: Dict[str, Any]) -> Dict[str, Any]:
    """Project one run JSON onto the summary_v2 schema."""
    cfg = detail.get("config", {}) or {}
    agg = detail.get("aggregate", {}) or {}
    folds = detail.get("folds", []) or []

    def get(key, *fallbacks, default=""):
        for k in (key, *fallbacks):
            if detail.get(k) is not None:
                return detail[k]
        return default

    row = {
        "run_id": detail.get("run_id", ""),
        "timestamp": detail.get("timestamp", ""),
        "status": detail.get("status", OK),
        "model": detail.get("model", ""),
        "dataset": detail.get("dataset", ""),
        "protocol": detail.get("protocol", ""),
        "task": detail.get("task", ""),
        "task_name": get("task_name"),
        "n_classes": detail.get("n_classes", ""),
        "chance": detail.get("chance", ""),
        "n_subjects": get("n_subjects", default=len({f["fold_id"] for f in folds})),
        "n_trials": sum(f.get("n_test", 0) for f in folds),
        "n_train": get("n_train"),
        "n_val": get("n_val"),
        "n_test": get("n_test", default=sum(f.get("n_test", 0) for f in folds)),
        "accuracy": get("accuracy", default=agg.get("accuracy_mean", "")),
        "acc_std": get("acc_std", default=agg.get("accuracy_std", "")),
        "macro_f1": get("macro_f1", default=agg.get("macro_f1_mean", "")),
        "macro_f1_std": agg.get("macro_f1_std", ""),
        "macro_recall_mean": agg.get("macro_recall_mean", ""),
        "macro_recall_std": agg.get("macro_recall_std", ""),
        "macro_precision_mean": agg.get("macro_precision_mean", ""),
        "macro_precision_std": agg.get("macro_precision_std", ""),
        "val_source": (detail.get("validation", {}) or {}).get("val_source", ""),
        "leakage_free": get("leakage_free",
                            default=(detail.get("validation", {}) or {}).get("leakage_free", "")),
        "uses_target_unlabelled": get("uses_target_unlabelled"),
        "alignment_mode": get("alignment_mode"),
        "normalization_mode": get("normalization_mode"),
        "git_sha": get("git_sha", "git_rev"),
        "dirty_worktree": get("dirty_worktree"),
        "cache": get("cache", default=cfg.get("cache", "")),
        "cache_sha256": get("cache_sha256"),
        "seed": get("seed"),
        "split_hash": get("split_hash"),
        "held_out_condition": get("held_out_condition"),
        "held_out_prompts": ";".join(detail.get("held_out_prompts") or []),
        "parent_run_id": get("parent_run_id"),
        "device": get("device"),
        "wall_clock_s": get("wall_clock_s"),
        "notes": detail.get("notes", ""),
    }
    for k in ("tmin", "tmax", "sfreq", "l_freq", "h_freq", "notch", "reref",
              "conditions", "label_set", "epochs", "batch_size", "lr", "dropout"):
        row[k] = cfg.get(k, "")
    for k in ("accuracy", "acc_std", "macro_f1", "chance"):
        if isinstance(row[k], float):
            row[k] = round(row[k], 4)
    return row


def append_summary_row(detail: Dict[str, Any]) -> None:
    """Append one run to summary_v2.csv, writing the banner + header if new."""
    path = LOG_ROOT / SUMMARY_NAME
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        if new:
            fh.write(SUMMARY_BANNER + "\n")
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(summary_row(detail))

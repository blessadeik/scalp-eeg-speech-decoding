#!/usr/bin/env python3
"""
S0 acceptance instrument, part 1 of 2: record the splits the PRE-REFACTOR
trainers produce, so the post-refactor splits can be proved identical.

Accuracy is NOT the acceptance test for S0. A refactored split that draws a
different validation subject can still land inside the MPS noise floor and look
like success while having changed the experiment. The split itself is the test.

This script does not re-implement the split logic — re-implementing it would
test the copy, not the original. It imports the real trainer modules and
exercises their real protocol functions with the expensive fold body stubbed
out, recording what the splitters actually yielded.

Output: result_logs/s0_legacy_splits.json
        {cache_key: {protocol: [{fold_id, train, val, test}, ...]}}
where train/val/test are sorted row indices into the concatenated cache, in the
order load_cache() returns it.

The companion check is tests/test_split_parity.py, which recomputes the same
splits through src/eval/protocols.py and asserts equality.

    python scripts/s0_capture_legacy_splits.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT = PROJECT_ROOT / "result_logs" / "s0_legacy_splits.json"

# The configs actually used by the logged runs we must reproduce. n_folds and
# val_frac are the only split-relevant knobs; every other recorded field is a
# training hyperparameter and cannot move a split.
CASES = [
    ("inner_speech_c0_action_128.0hz_1.0-45.0", "loso", 5, 0.2),
    ("inner_speech_c0_action_128.0hz_1.0-45.0", "within_subject", 5, 0.2),
    ("inner_speech_c1_action_128.0hz_1.0-45.0", "loso", 5, 0.2),
    ("inner_speech_c0_cue_128.0hz_1.0-45.0", "loso", 5, 0.2),
    ("karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0", "loso", 5, 0.2),
    ("karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0", "within_subject", 5, 0.2),
    ("karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0", "loso", 5, 0.2),
    ("karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0", "within_subject", 5, 0.2),
]


def _recording_splitter(real_cls, sink):
    """Wrap an sklearn splitter so every (a, b) index pair it yields is kept."""

    class Recorder(real_cls):
        def split(self, X, y=None, groups=None):
            for a, b in super().split(X, y, groups):
                sink.append((np.asarray(a).copy(), np.asarray(b).copy()))
                yield a, b

    return Recorder


class _StubLogger:
    """Stands in for ResultLogger; the protocol functions only call add_fold."""

    def __init__(self):
        self.fold_ids = []

    def add_fold(self, fold_id, y_true, y_pred, extra=None):
        self.fold_ids.append(fold_id)
        return {"accuracy": 0.0, "macro_f1": 0.0}


def capture_loso(train_mod, X, y, groups, subj_names, args):
    """Re-run train.run_loso with run_fold stubbed, recording the val draw."""
    gss_calls: list = []
    orig_gss, orig_run_fold = train_mod.GroupShuffleSplit, train_mod.run_fold
    train_mod.GroupShuffleSplit = _recording_splitter(orig_gss, gss_calls)
    train_mod.run_fold = lambda Xtr, ytr, Xv, yv, Xte, yte, nc, a, d: (yte, yte, 0.0)
    try:
        train_mod.run_loso(X, y, groups, subj_names, 1, args, "cpu", _StubLogger())
    finally:
        train_mod.GroupShuffleSplit, train_mod.run_fold = orig_gss, orig_run_fold

    folds = []
    for i, test_sub in enumerate(np.unique(groups)):
        te_rows = np.flatnonzero(groups == test_sub)
        tr_rows = np.flatnonzero(groups != test_sub)
        tr_idx, val_idx = gss_calls[i]
        folds.append({
            "fold_id": subj_names[test_sub],
            "train": sorted(tr_rows[tr_idx].tolist()),
            "val": sorted(tr_rows[val_idx].tolist()),
            "test": sorted(te_rows.tolist()),
        })
    return folds


def capture_within(train_mod, X, y, groups, subj_names, args):
    """Re-run train.run_within with run_fold stubbed, recording both splitters.

    Unlike LOSO this yields one entry per (subject, inner fold): the trainer
    aggregates the k folds into a single logged fold, but the k splits are what
    the refactor must preserve.
    """
    skf_calls: list = []
    sss_calls: list = []
    orig_skf, orig_sss = train_mod.StratifiedKFold, train_mod.StratifiedShuffleSplit
    orig_run_fold = train_mod.run_fold
    train_mod.StratifiedKFold = _recording_splitter(orig_skf, skf_calls)
    train_mod.StratifiedShuffleSplit = _recording_splitter(orig_sss, sss_calls)
    train_mod.run_fold = lambda Xtr, ytr, Xv, yv, Xte, yte, nc, a, d: (yte, yte, 0.0)
    try:
        train_mod.run_within(X, y, groups, subj_names, 1, args, "cpu", _StubLogger())
    finally:
        train_mod.StratifiedKFold, train_mod.StratifiedShuffleSplit = orig_skf, orig_sss
        train_mod.run_fold = orig_run_fold

    folds, c = [], 0
    for test_sub in np.unique(groups):
        rows = np.flatnonzero(groups == test_sub)
        for k in range(args.n_folds):
            tr_idx, te_idx = skf_calls[c]
            sub_tr, sub_val = sss_calls[c]
            c += 1
            folds.append({
                "fold_id": f"{subj_names[test_sub]}/fold{k}",
                "train": sorted(rows[tr_idx[sub_tr]].tolist()),
                "val": sorted(rows[tr_idx[sub_val]].tolist()),
                "test": sorted(rows[te_idx].tolist()),
            })
    return folds


def main():
    from scripts.build_cache import load_cache
    import scripts.train as train_mod

    # This script is FROZEN EVIDENCE and can only run against pre-S0 code.
    # It was executed once, on 2026-07-31, before src/eval/protocols.py
    # existed; its output is result_logs/s0_legacy_splits.json. The refactor
    # removed run_loso/run_within and changed load_cache's signature, so it
    # cannot run now — and must not be made to, because regenerating the
    # reference from post-refactor code would make tests/test_split_parity.py
    # compare protocols.py against itself. Recover the pre-S0 trainer from git
    # history if it ever needs re-deriving.
    if not hasattr(train_mod, "run_loso"):
        raise SystemExit(
            "scripts/train.py no longer has run_loso/run_within: this capture "
            "already happened. The reference is result_logs/s0_legacy_splits.json "
            "and tests/test_split_parity.py checks against it. Do not "
            "regenerate it from post-refactor code."
        )

    out: dict = {}
    for cache_key, protocol, n_folds, val_frac in CASES:
        try:
            X, y_raw, groups, manifest = load_cache(cache_key)
        except FileNotFoundError as exc:
            print(f"  SKIP {cache_key} ({protocol}): {exc}")
            continue

        from sklearn.preprocessing import LabelEncoder
        y = LabelEncoder().fit_transform(y_raw)
        subj_names = {i: s for i, s in enumerate(manifest["subject_order"])}
        args = SimpleNamespace(n_folds=n_folds, val_frac=val_frac)

        train_mod.set_seed()
        if protocol == "loso":
            folds = capture_loso(train_mod, X, y, groups, subj_names, args)
        else:
            folds = capture_within(train_mod, X, y, groups, subj_names, args)

        out.setdefault(cache_key, {})[protocol] = folds
        n_tr = sum(len(f["train"]) for f in folds)
        print(f"  {cache_key}  {protocol}: {len(folds)} folds, {n_tr} train rows total")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

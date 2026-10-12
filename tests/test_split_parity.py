"""
S0 acceptance instrument, part 2 of 2: the refactor must not have changed a
single split.

Accuracy is deliberately NOT the test here. The pre-refactor trainer, re-run
twice on 2026-07-31, reproduced run 20260727_145403 fold for fold with a spread
of exactly 0.0000 — so the accuracy band is tight — but a split that draws a
different validation subject can still land inside any band you choose. The
split itself is the invariant, and this compares it exhaustively: every fold of
every protocol on every built cache, by row membership and by split_hash.

The reference is result_logs/s0_legacy_splits.json, recorded by
scripts/s0_capture_legacy_splits.py against the unmodified trainers before
src/eval/protocols.py existed. That file is frozen evidence; regenerating it
from post-refactor code would make this test circular.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_cache import DEFAULT_CACHE, load_cache
from src.eval import protocols as P
from src.eval.protocols import split_hash, subset

LEGACY = Path(__file__).resolve().parent.parent / "result_logs" / "s0_legacy_splits.json"

GENERATORS = {
    "loso": lambda trials: P.loso(trials, seed=42, val_frac=0.2),
    "within_subject": lambda trials: P.within_subject_kfold(
        trials, seed=42, k=5, val_frac=0.2),
}


def _cases():
    if not LEGACY.exists():
        return []
    data = json.loads(LEGACY.read_text())
    return [(key, proto) for key in sorted(data) for proto in sorted(data[key])]


@pytest.mark.parametrize("cache_key,protocol", _cases())
def test_refactored_splits_are_identical_to_the_legacy_splits(cache_key, protocol):
    if not (DEFAULT_CACHE / cache_key / "manifest.json").exists():
        pytest.skip(f"cache {cache_key} not built on this machine")

    legacy = {f["fold_id"]: f
              for f in json.loads(LEGACY.read_text())[cache_key][protocol]}

    # drop_emg_flagged is pinned OFF: the legacy runs trained on the flagged
    # trials, so comparing against a filtered load would compare two different
    # experiments and call the difference a refactor bug.
    bundle = load_cache(cache_key, load_X=False, drop_emg_flagged=False)
    trials = bundle.trials

    seen = set()
    for tr, va, te, meta in GENERATORS[protocol](trials):
        fold_id = meta["fold_id"]
        assert fold_id in legacy, f"{cache_key}/{protocol}: new fold {fold_id!r}"
        seen.add(fold_id)
        ref = legacy[fold_id]

        for name, idx in (("train", tr), ("val", va), ("test", te)):
            assert sorted(int(i) for i in idx) == ref[name], (
                f"{cache_key}/{protocol}/{fold_id}: {name} membership changed "
                f"({len(idx)} rows now vs {len(ref[name])} before)")

        # The same statement in the form S0 asks for: identical split_hash.
        assert split_hash(subset(trials, tr), subset(trials, va),
                          subset(trials, te)) == \
            split_hash(subset(trials, ref["train"]), subset(trials, ref["val"]),
                       subset(trials, ref["test"]))

    assert seen == set(legacy), (
        f"{cache_key}/{protocol}: folds missing after refactor: "
        f"{sorted(set(legacy) - seen)}")

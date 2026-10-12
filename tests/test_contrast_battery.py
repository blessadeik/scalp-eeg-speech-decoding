"""
Assertions the S6 KaraOne contrast battery must satisfy BEFORE it is run.

Three things can quietly invalidate this stage, and each gets a test here.

1. THE TASK VIEW. A contrast is a relabelling of an 11-prompt cache. If the
   relabelled trials keep the cache's original `label`, every downstream
   stratification and every `assert_split_valid` class check is done against
   the wrong classes — and nothing raises. `task_view` must replace the label.

2. THE CHANNEL SUBSET. J2 established that selecting 62 of 68 channels without
   re-referencing does NOT remove the dropped channels: the cache CAR was
   computed over all 68, so their signal is already inside every stored scalp
   value. The stage acceptance requires n_channels=62 in every run JSON, so the
   62 must be asserted here rather than trusted.

3. PER-SUBJECT BALANCE. Every threshold in the stage report is a per-subject
   binomial threshold at chance=1/2. That is only correct if each subject's own
   class counts are equal — globally balanced but per-subject skewed data would
   silently break every significance statement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.tasks import CACHE_KO_ALL, apply_task, get_task  # noqa: E402
from src.eval import protocols as P  # noqa: E402
from src.eval.protocols import assert_split_valid, subset  # noqa: E402
from src.preprocessing.channels import KARAONE_SCALP, select_channels  # noqa: E402

BATTERY = ["karaone_nasal", "karaone_bilabial", "karaone_iy",
           "karaone_uw", "karaone_cv"]


def _bundle():
    from scripts.build_cache import load_cache
    try:
        return load_cache(CACHE_KO_ALL, load_X=False)
    except Exception as exc:                                   # pragma: no cover
        pytest.skip(f"KaraOne 11-prompt cache unavailable: {exc}")


# ── 1. the task view ────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", BATTERY)
def test_task_view_relabels_trials(name):
    """The relabelled trials must carry the TASK class, not the cache code."""
    from scripts.contrast_battery import task_view

    bundle = _bundle()
    task = get_task(name)
    rows, trials, y = task_view(task, bundle.trials, seed=42)

    assert len(rows) == len(trials) == len(y)
    assert set(y) == {0, 1}, f"{name}: binary contrast produced classes {set(y)}"
    for i, t in zip(rows, trials):
        assert t.label == task.label_map[bundle.trials[i].prompt], (
            f"{name}: trial kept its cache label {t.label} instead of the "
            f"task class — every split stratification would use the wrong axis")
        assert t.uid == bundle.trials[i].uid, "task view must not alter uid"


@pytest.mark.parametrize("name", BATTERY)
def test_task_view_splits_are_valid(name):
    """LOSO and within-subject 5-fold over the task view must both pass."""
    from scripts.contrast_battery import task_view

    bundle = _bundle()
    rows, trials, _ = task_view(get_task(name), bundle.trials, seed=42)

    n_loso = 0
    for tr, va, te, _meta in P.loso(trials, seed=42, val_frac=0.2):
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.LOSO)
        n_loso += 1
    assert n_loso == 14, f"{name}: expected 14 LOSO folds, got {n_loso}"

    n_within = 0
    for tr, va, te, _meta in P.within_subject_kfold(trials, seed=42, k=5,
                                                    val_frac=0.2):
        assert_split_valid(subset(trials, tr), subset(trials, va),
                           subset(trials, te), P.WITHIN_SUBJECT_KFOLD)
        n_within += 1
    assert n_within == 70, f"{name}: expected 14x5 folds, got {n_within}"


def test_cv_is_phoneme_only():
    """C/V excludes the four word prompts — the authors name its members."""
    bundle = _bundle()
    rows, _ = apply_task(get_task("karaone_cv"), bundle.trials, seed=42)
    prompts = {bundle.trials[i].prompt for i in rows}
    assert prompts.isdisjoint({"gnaw", "knew", "pat", "pot"})


# ── 2. the channel subset ───────────────────────────────────────────────────

def test_scalp_subset_is_62_channels_and_rereferences():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 68, 32))
    Xs, names = select_channels(X, "scalp", rereference=True)
    assert Xs.shape[1] == 62 == len(KARAONE_SCALP), (
        "the stage acceptance is n_channels=62; the registry disagrees")
    assert names == list(KARAONE_SCALP)
    # Re-referencing to the subset mean is what actually removes the six
    # non-scalp channels' CAR contribution (src/preprocessing/channels.py).
    assert np.abs(Xs.mean(axis=1)).max() < 1e-10


# ── 3. per-subject class balance ────────────────────────────────────────────

@pytest.mark.parametrize("name", BATTERY)
def test_balance_is_per_subject(name):
    from scripts.contrast_battery import task_view

    bundle = _bundle()
    rows, trials, y = task_view(get_task(name), bundle.trials, seed=42)
    y = np.asarray(y)
    subs = np.array([t.subject for t in trials])
    for s in np.unique(subs):
        counts = np.bincount(y[subs == s], minlength=2)
        assert counts[0] == counts[1], (
            f"{name}: subject {s} has {counts.tolist()} — chance is not 1/2 "
            f"for this subject, so its binomial threshold would be wrong")

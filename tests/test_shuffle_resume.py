"""
A shuffle control killed partway must resume to the SAME null it would have had.

WHY THIS FILE EXISTS. On 2026-09-09 a 50-draw control on BCIC2020-3 ran for four
hours and was killed by a Windows Update planned restart after about 15 draws.
All of it was lost, because the null was held in memory until the last draw.

Checkpointing fixes the loss, but it introduces a subtler way to be wrong: a
resumed null that is merely *similar* to an uninterrupted one. Each draw trains
a model whose initialisation and dropout consume the global torch RNG, so a
naive resume -- reseed and carry on -- produces different draws from the ones
the interrupted run would have produced. The number would look fine and would
not be the null of the pipeline that was run.

So the central assertion here is EXACT equality of the null distribution, not
closeness. The fake draw below consumes torch, numpy-global and python `random`
state, and depends on the permutation, so every generator that could diverge is
exercised.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train import rng_state, set_rng_state, shuffle_fingerprint  # noqa: E402
from src.eval.shuffle_control import run_shuffle_control  # noqa: E402

LABELS = np.array([0, 1, 2, 3] * 10)
SUBJECTS = ["s1"] * 20 + ["s2"] * 20
FP = "f" * 64


class _Crash(Exception):
    """Stands in for a restart killing the process mid-draw."""


def _seed_all(s: int = 42) -> None:
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


def _parent_run() -> None:
    """The parent run consumes RNG before the control starts, as in train.py."""
    _ = torch.rand(10)


def _make_run_once(crash_at=None):
    def run_once(permuted, draw):
        if crash_at is not None and draw == crash_at:
            raise _Crash(f"killed at draw {draw}")
        t = float(torch.rand(3).sum())          # model init / dropout
        n = float(np.random.rand())             # anything on numpy's global RNG
        p = random.random()                     # anything on python's
        return 0.25 + 0.01 * (t + n + p) + 1e-3 * float(permuted[:7].sum())
    return run_once


def _control(ckpt, n_shuffle, crash_at=None, fingerprint=FP, observed=0.24,
             labels=LABELS):
    return run_shuffle_control(
        _make_run_once(crash_at), labels, SUBJECTS, n_shuffle=n_shuffle,
        seed=42, observed=observed, chance=0.25, progress=False,
        checkpoint=ckpt, fingerprint=fingerprint,
        get_rng_state=rng_state, set_rng_state=set_rng_state)


# ── 1. the property that matters ────────────────────────────────────────────

def test_crash_then_resume_gives_a_bit_identical_null(tmp_path):
    """Killed at draw 5 of 8, relaunched, resumed: the null must be EXACTLY the
    one an uninterrupted run produces, not merely close to it."""
    _seed_all(); _parent_run()
    uninterrupted = _control(None, 8)["null_distribution"]

    ckpt = tmp_path / "c.json"
    _seed_all(); _parent_run()
    with pytest.raises(_Crash):
        _control(ckpt, 8, crash_at=5)
    assert len(json.loads(ckpt.read_text(encoding="utf-8"))["null"]) == 5

    # A fresh process reseeds and re-runs the parent. Extra RNG consumption is
    # added deliberately: the restore must override it, not depend on it.
    _seed_all(); _parent_run()
    _ = np.random.rand(999), torch.rand(77), random.random()
    resumed = _control(ckpt, 8)

    assert resumed["null_distribution"] == uninterrupted
    assert resumed["resumed_from_draw"] == 5
    assert resumed["n_shuffle"] == 8


def test_checkpointing_does_not_change_an_uninterrupted_null(tmp_path):
    """Reading RNG state must not advance it. With checkpointing on and no
    interruption, the null is identical to the old, uncheckpointed code path."""
    _seed_all(); _parent_run()
    plain = run_shuffle_control(
        _make_run_once(), LABELS, SUBJECTS, n_shuffle=6, seed=42,
        observed=0.24, chance=0.25, progress=False)
    _seed_all(); _parent_run()
    checkpointed = _control(tmp_path / "c.json", 6)
    assert checkpointed["null_distribution"] == plain["null_distribution"]


def test_a_short_null_can_be_extended_without_recomputing_it(tmp_path):
    """Draws come from one seed in a fixed order, so the first k are the same
    whatever the total. Extending 4 -> 7 must reuse the 4 and equal a fresh 7."""
    _seed_all(); _parent_run()
    fresh7 = _control(None, 7)["null_distribution"]

    ckpt = tmp_path / "c.json"
    _seed_all(); _parent_run()
    first4 = _control(ckpt, 4)["null_distribution"]
    _seed_all(); _parent_run()
    extended = _control(ckpt, 7)

    assert extended["null_distribution"][:4] == first4
    assert extended["null_distribution"] == fresh7
    assert extended["resumed_from_draw"] == 4


# ── 2. refusing to resume the wrong thing ───────────────────────────────────

def test_a_different_configuration_refuses_to_resume(tmp_path):
    ckpt = tmp_path / "c.json"
    _seed_all()
    with pytest.raises(_Crash):
        _control(ckpt, 5, crash_at=2, fingerprint="a" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        _control(ckpt, 5, fingerprint="b" * 64)


def test_different_labels_refuse_to_resume(tmp_path):
    ckpt = tmp_path / "c.json"
    _seed_all()
    with pytest.raises(_Crash):
        _control(ckpt, 5, crash_at=2)
    with pytest.raises(ValueError, match="labels or subjects"):
        _control(ckpt, 5, labels=LABELS[::-1].copy())


def test_a_parent_run_that_does_not_reproduce_refuses_to_resume(tmp_path):
    """If the un-shuffled parent gives a different accuracy on relaunch, the
    pipeline is not the one the checkpoint belongs to, whatever the fingerprint
    says."""
    ckpt = tmp_path / "c.json"
    _seed_all()
    with pytest.raises(_Crash):
        _control(ckpt, 5, crash_at=2, observed=0.2438)
    with pytest.raises(ValueError, match="did not reproduce"):
        _control(ckpt, 5, observed=0.2439)


# ── 3. what reaches disk ────────────────────────────────────────────────────

def test_a_checkpoint_is_written_after_every_draw_and_atomically(tmp_path):
    ckpt = tmp_path / "c.json"
    _seed_all()
    with pytest.raises(_Crash):
        _control(ckpt, 10, crash_at=3)
    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    assert len(saved["null"]) == 3
    assert saved["rng_state"] is not None and saved["perm_rng_state"]
    assert not list(tmp_path.glob("*.tmp")), "an atomic write left a temp file"


def test_callers_that_do_not_checkpoint_get_the_old_dict_shape():
    """Eight scripts and the verification gates call this without a checkpoint.
    Their run JSONs must not gain keys."""
    _seed_all()
    out = run_shuffle_control(
        _make_run_once(), LABELS, SUBJECTS, n_shuffle=3, seed=42,
        observed=0.24, chance=0.25, progress=False)
    assert "resumed_from_draw" not in out and "checkpointed" not in out


# ── 4. the fingerprint ──────────────────────────────────────────────────────

def _args(**kw):
    base = dict(cache="c", model="shallowfbcsp", eval="leave_one_block_out",
                seed=42, epochs=100, patience=8, n_shuffle=50, notes="")
    base.update(kw)
    return argparse.Namespace(**base)


def test_fingerprint_ignores_n_shuffle_and_notes():
    a = shuffle_fingerprint(_args(n_shuffle=20, notes="x"), "sha", "cpu")
    b = shuffle_fingerprint(_args(n_shuffle=50, notes="y"), "sha", "cpu")
    assert a == b


def test_fingerprint_changes_with_anything_that_changes_a_draw(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    base = shuffle_fingerprint(_args(), "sha", "cpu")
    assert shuffle_fingerprint(_args(epochs=99), "sha", "cpu") != base
    assert shuffle_fingerprint(_args(seed=43), "sha", "cpu") != base
    assert shuffle_fingerprint(_args(), "other-cache", "cpu") != base
    # PROTOCOL.md operating rule 3: thread count changes float reduction order.
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    assert shuffle_fingerprint(_args(), "sha", "cpu") != base


def test_rng_state_round_trips_bit_exactly_through_json():
    _seed_all(7)
    _ = torch.rand(100), np.random.rand(100), random.random()
    saved = json.loads(json.dumps(rng_state()))
    a = (torch.rand(500), np.random.rand(500), [random.random() for _ in range(50)])
    set_rng_state(saved)
    b = (torch.rand(500), np.random.rand(500), [random.random() for _ in range(50)])
    assert torch.equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])
    assert a[2] == b[2]

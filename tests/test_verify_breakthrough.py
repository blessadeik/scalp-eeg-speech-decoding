"""
S2B — the gate battery must be able to CONDEMN and to CLEAR.

Two fixtures, and the second matters as much as the first:

  (a) INJECTED LEAK -- test trials duplicated into train. The battery must
      return ARTIFACT, and the gates that exist to catch a leak must be the
      ones that fire.

  (b) SYNTHETIC SIGNAL -- a real, class-dependent, learnable effect with no
      leak. The battery must NOT condemn it. A gate battery that can only ever
      fail is useless: it would let the project reject a genuine finding with
      the same confidence it rejects an artifact, and nobody would notice.

The fixtures are built at the FEATURE level rather than by running the real
pipeline over a real cache, so the tests are fast, deterministic, and do not
depend on any cache being present on the machine. `Recon` is constructed
directly for the same reason -- `reconstruct()` is exercised against real runs
by `scripts/verify_breakthrough.py`, and its own contract (that it reproduces
the logged accuracy) is asserted there at runtime.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.eval.protocols import TrialIndex
from src.eval.verification import (ARTIFACT, FAIL, INCONCLUSIVE, PASS,
                                   UNRESOLVED, VERIFIED, Recon)
from src.eval import verification_gates as G


# ── fixture construction ────────────────────────────────────────────────────

def _trials(n_subjects, per_class, n_classes):
    out, row = [], 0
    for s in range(n_subjects):
        for c in range(n_classes):
            for k in range(per_class):
                out.append(TrialIndex(
                    dataset="fix", subject=f"sub-{s:02d}", session="0",
                    trial_index=row, condition="imagined", prompt=f"p{c}",
                    label=c, window="action", row=row))
                row += 1
    return out


def _recon(F, y, trials, n_classes, seed=42, protocol="within_subject"):
    n_ch, n_t = 8, 64
    X = np.zeros((len(y), n_ch, n_t), dtype=np.float32)
    r = Recon(run={"run_id": "fixture", "n_classes": n_classes,
                   "accuracy": 0.0, "folds": []},
              bundle=type("B", (), {"manifest": {"cache_sha256": "x"}})(),
              X=X, F=F, y=np.asarray(y), trials=trials,
              subj=np.array([t.subject for t in trials]),
              rows=np.arange(len(y)), protocol_key=protocol, seed=seed,
              n_classes=n_classes, corpus="fixture", bands=[(8.0, 30.0)],
              window=(0.0, 1.0), tmin=0.0, sfreq=128.0, logged_accuracy=0.0)
    r.reproduced_accuracy = float(np.mean(r.score()))
    r.logged_accuracy = r.reproduced_accuracy
    return r


@pytest.fixture(scope="module")
def leaked():
    """
    A leak expressed at feature level: the label is recoverable from EVERY
    feature, not just one.

    That last detail is the whole fixture. Duplicating test trials into train
    lets the model identify the trial from whatever it is given -- so a leaked
    result survives channel ablation AND trial ablation, which is precisely the
    flat-under-everything signature gate 6 hunts.

    An earlier version of this fixture put the giveaway in a single feature.
    It did not reproduce a leak: dropping that one channel took accuracy to
    chance, so the degradation curve fell like real signal and the gate
    correctly declined to condemn it. The fixture was wrong, not the gate.
    """
    rng = np.random.default_rng(0)
    trials = _trials(6, 20, 2)
    y = np.array([t.label for t in trials])
    # every feature carries it, so no channel subset can remove it
    F = (y[:, None] * 10.0
         + rng.normal(scale=0.05, size=(len(y), 8)))
    return _recon(F, y, trials, 2)


@pytest.fixture(scope="module")
def genuine():
    """
    A real effect: a class-dependent mean shift, large enough to learn but
    small enough that ablation degrades it. No leak of any kind.
    """
    rng = np.random.default_rng(1)
    trials = _trials(6, 30, 2)
    y = np.array([t.label for t in trials])
    F = rng.normal(size=(len(y), 8))
    # Spread the effect over several features so removing channels hurts.
    for j in range(4):
        F[:, j] += (y * 2.0 - 1.0) * 1.1
    return _recon(F, y, trials, 2)


# ── the leak must be condemned ──────────────────────────────────────────────

def test_leaked_fixture_is_learnable_to_ceiling(leaked):
    assert leaked.reproduced_accuracy > 0.95, \
        "the leak fixture must actually leak, or it tests nothing"


def test_leak_fails_degradation(leaked):
    """A leak does not need the data: accuracy stays flat under ablation."""
    g = G.gate_degradation(leaked, draws=2)
    assert g["verdict"] == FAIL, g["detail"]


def test_leak_overall_is_artifact(leaked):
    gates = [G.gate_degradation(leaked, draws=2),
             G.gate_shuffle(leaked, n_perm=30),
             G.gate_rebuild(leaked)]
    # pad the rest so overall() sees seven
    for n in (3, 4, 5, 7):
        gates.append({"gate": n, "name": "x", "verdict": PASS, "numbers": {},
                      "detail": ""})
    assert G.overall(gates) == ARTIFACT


# ── the genuine effect must NOT be condemned ────────────────────────────────

def test_genuine_fixture_is_above_chance(genuine):
    assert 0.6 < genuine.reproduced_accuracy < 1.0, \
        f"got {genuine.reproduced_accuracy}"


def test_genuine_passes_shuffle(genuine):
    g = G.gate_shuffle(genuine, n_perm=40)
    assert g["verdict"] == PASS, g["detail"]


def test_genuine_passes_degradation(genuine):
    g = G.gate_degradation(genuine, draws=2)
    assert g["verdict"] == PASS, g["detail"]


def test_genuine_passes_rebuild(genuine):
    g = G.gate_rebuild(genuine)
    assert g["verdict"] == PASS, g["detail"]


def test_genuine_can_reach_verified(genuine):
    """
    THE TEST THAT MAKES THE BATTERY WORTH RUNNING.

    If VERIFIED were unreachable, the battery would reject real findings with
    the same confidence it rejects artifacts and nobody would be able to tell
    the two apart.
    """
    gates = [G.gate_shuffle(genuine, n_perm=40),
             G.gate_rebuild(genuine),
             G.gate_degradation(genuine, draws=2)]
    for n in (3, 4, 5, 7):
        gates.append({"gate": n, "name": "x", "verdict": PASS, "numbers": {},
                      "detail": ""})
    assert G.overall(gates) == VERIFIED


# ── the rules that keep the verdict honest ──────────────────────────────────

def test_an_exception_is_a_fail_never_a_pass():
    @G.gate(9, "explodes")
    def boom(_):
        raise RuntimeError("kaboom")

    g = boom(None)
    assert g["verdict"] == FAIL and g["raised"] is True
    assert "kaboom" in g["detail"]


def test_a_skipped_gate_is_inconclusive_not_pass(genuine):
    gates = G.run_all(genuine, logs=None, n_perm=10, only=[6])
    skipped = [g for g in gates if g["gate"] != 6]
    assert all(g["verdict"] == INCONCLUSIVE for g in skipped)
    assert all("skipped" in g["detail"] for g in skipped)


def test_verified_requires_the_load_bearing_gates_to_be_decided():
    """All seven PASS is not enough if gate 1, 2, 5 or 7 was skipped."""
    gates = [{"gate": n, "name": "x", "verdict": PASS, "numbers": {},
              "detail": ""} for n in range(1, 8)]
    assert G.overall(gates) == VERIFIED
    for n in (1, 2, 5, 7):
        maimed = [dict(g, verdict=INCONCLUSIVE) if g["gate"] == n else g
                  for g in gates]
        assert G.overall(maimed) == UNRESOLVED, f"gate {n} must be load-bearing"


def test_any_fail_outranks_every_pass():
    gates = [{"gate": n, "name": "x", "verdict": PASS, "numbers": {},
              "detail": ""} for n in range(1, 8)]
    gates[3]["verdict"] = FAIL
    assert G.overall(gates) == ARTIFACT


def test_ordering_gate_is_inconclusive_on_a_loso_run(genuine):
    lo = _recon(genuine.F, genuine.y, genuine.trials, 2, protocol="loso")
    g = G.gate_ordering(lo, logs=None)
    assert g["verdict"] == INCONCLUSIVE
    assert "cross-subject arm" in g["detail"]

"""
S16 — a detection curve must never mix two model capacities.

The hazard this guards is specific and was live. `scripts/synthetic_floor.py`
makes cell KEYS capacity-aware (`_F16D4` suffix) so a new sweep cannot overwrite
the 12 historical F1=8/D=2 cells or be skipped by the resume logic. But
`make_synthetic_floor_report.sweep_stats` filtered only on band, seed and
variability — so two cells with the same (k, protocol) and different capacity
would both land in the same curve, giving two accuracies per grid point and
silently corrupting the headline table, the floor, and the monotonicity gate.

PROTOCOL.md operating rule 1 is the reason this matters more here than elsewhere:
F1=8/D=2 "measured an untrainable model", so a curve that averages the two
capacities together is not a weaker measurement, it is a meaningless one.
"""
from __future__ import annotations

import pytest

from scripts.make_synthetic_floor_report import capacity_of, sweep_stats

HIST = {"key": "k0.80_within", "k": 0.8, "protocol": "within_subject",
        "seed": 42, "band": [8.0, 30.0], "model": "eegnet",
        "accuracy": 0.2373, "per_subject": [0.2373] * 10,
        "subjects": [f"sub-{i:02d}" for i in range(1, 11)],
        "n_test": [100] * 10, "n_classes": 4, "run_id": "hist"}
# per_subject must move with accuracy: stat_block recomputes the mean from the
# per-subject list rather than trusting the stored scalar.
NEW = {**HIST, "key": "k0.80_within_F16D4", "F1": 16, "D": 4,
       "accuracy": 0.9, "per_subject": [0.9] * 10, "run_id": "new"}


def test_capacity_of_reads_explicit_fields():
    assert capacity_of(NEW) == (16, 4)


def test_capacity_of_falls_back_to_the_key_suffix():
    """Cells logged before F1/D were recorded carry it only in the key."""
    no_fields = {k: v for k, v in NEW.items() if k not in ("F1", "D")}
    assert capacity_of(no_fields) == (16, 4)


def test_capacity_of_defaults_to_the_historical_8_2():
    """The 12 historical cells predate the flag and carry neither marker."""
    assert capacity_of(HIST) == (8, 2)


def test_sweep_stats_does_not_mix_capacities():
    """The bug: both cells are k=0.8/within/seed42/8-30Hz/realistic."""
    got = sweep_stats([HIST, NEW])
    assert len(got) == 1, "two capacities collapsed into one curve point"
    assert got[0]["accuracy"] == pytest.approx(0.2373)


def test_sweep_stats_can_select_the_new_capacity():
    got = sweep_stats([HIST, NEW], capacity=(16, 4))
    assert len(got) == 1
    assert got[0]["accuracy"] == pytest.approx(0.9)


def test_sweep_stats_default_is_the_historical_capacity():
    """Default must stay (8,2) so the existing report is unchanged."""
    assert sweep_stats([HIST])[0]["run_id"] == "hist"
    assert sweep_stats([NEW]) == []

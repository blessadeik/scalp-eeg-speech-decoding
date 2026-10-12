"""
The C8 overt-control re-run at F1=16, D=4 must never touch the historical cells.

WHY THIS FILE EXISTS. Paper A1 rests on the ds003626 overt-control cells, which
were run in July 2026 with EEGNet at F1=8, D=2 -- the configuration later shown
unable to detect an injected amplitude effect (PROTOCOL.md operating rule 1). They
are being re-run at F1=16, D=4 with shuffle controls. Three things can go wrong:

  * the driver silently keeps F1=8, D=2 (it was hard-coded);
  * a re-run with --fresh overwrites result_logs/c8_cells.json, which is
    append-only;
  * a multi-hour shuffle control dies at a Windows restart and loses every draw,
    or resumes from a checkpoint made under a different configuration.

Each is asserted below.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.c8_overt_validation as c8  # noqa: E402
from scripts.train import SHUFFLE_CKPT_DIR  # noqa: E402


def test_default_capacity_reproduces_the_historical_cells():
    a = c8.baseline_args()
    assert (a.F1, a.D) == (8, 2)


def test_capacity_is_configurable():
    a = c8.baseline_args(F1=16, D=4)
    assert (a.F1, a.D) == (16, 4)


def test_default_output_follows_capacity():
    assert c8.default_out(8, 2) == c8.HISTORICAL_OUT
    out = c8.default_out(16, 4)
    assert out != c8.HISTORICAL_OUT
    assert out.name == "c8_cells_F16D4.json"


def test_historical_file_refuses_a_different_capacity():
    with pytest.raises(SystemExit):
        c8.check_out(c8.HISTORICAL_OUT, F1=16, D=4, fresh=False)


def test_historical_file_refuses_fresh():
    with pytest.raises(SystemExit):
        c8.check_out(c8.HISTORICAL_OUT, F1=8, D=2, fresh=True)


def test_new_capacity_file_is_allowed(tmp_path):
    c8.check_out(tmp_path / "c8_cells_F16D4.json", F1=16, D=4, fresh=True)


def test_checkpoint_is_per_cell_and_per_capacity():
    small = c8.baseline_args(F1=8, D=2)
    large = c8.baseline_args(F1=16, D=4)
    p1, f1 = c8.shuffle_checkpoint("c8e_exg_oris", small, "sha", "cpu")
    p2, f2 = c8.shuffle_checkpoint("c8e_exg_oris", large, "sha", "cpu")
    p3, f3 = c8.shuffle_checkpoint("c8b_exg", large, "sha", "cpu")
    assert p1.parent == SHUFFLE_CKPT_DIR
    assert len({f1, f2, f3}) == 3
    assert len({p1, p2, p3}) == 3
    assert "c8e_exg_oris" in p2.name

"""
A ResultLogger must never overwrite an existing run JSON.

run_id is timestamped to the second. That was unique while every run was a
minutes-long fold sweep; it stopped being unique when the S6 band-power battery
started finishing a cell in under a second, and 22 cells left 12 records on
disk. PROTOCOL.md's append-only rule was breached silently. This is the
regression test for the fix.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.utils.result_logger as RL  # noqa: E402


def _logger(**kw):
    return RL.ResultLogger(
        model="testmodel", dataset="testds", protocol="LOSO", task="t",
        class_names=["a", "b"], config={}, val_source="none", **kw)


def test_same_second_runs_do_not_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(RL, "LOG_ROOT", tmp_path)
    monkeypatch.setattr(RL, "append_summary_row", lambda detail: None)

    paths, ids = [], []
    for acc_pattern in ([0, 0], [1, 1], [0, 1]):
        lg = _logger()
        # Force the collision the real battery hit: identical run_id, minted
        # inside the same second.
        lg.run_id = "20260802_043751_testmodel_testds_LOSO"
        lg.add_fold("sub-01", np.array([0, 1]), np.array(acc_pattern))
        paths.append(lg.write(verbose=False))
        ids.append(lg.run_id)

    assert len({p.name for p in paths}) == 3, (
        f"three runs wrote to {len({p.name for p in paths})} distinct files — "
        f"an earlier run was overwritten")
    assert len(set(ids)) == 3, "run_id must change when the file name does"
    assert ids[0] == "20260802_043751_testmodel_testds_LOSO", (
        "a free run_id must be left exactly as minted, so existing ids keep "
        "their meaning")

    for p, rid in zip(paths, ids):
        assert p.exists()
        assert json.loads(p.read_text())["run_id"] == rid, (
            "the run_id recorded inside the JSON must match its filename")

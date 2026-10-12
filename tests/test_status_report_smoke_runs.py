"""
Smoke and parity runs must never become a cell in PROJECT_STATUS Table 1.

WHY THIS FILE EXISTS. On 2026-09-10 two 1-epoch EEGNet runs were logged to prove
the shuffle checkpoint resumes bit-identically. They were the only EEGNet
leave-one-session-out runs on ds003626 inner speech, so the status generator,
which keeps the best run per (dataset, protocol, model), printed them as a real
content cell at 0.2479. A 2-epoch smoke run from 2026-07-31 has sat in the same
table's candidate pool since then, hidden only because a real run scored higher.

Filtering on status INVALID would be wrong: 122 of the 124 INVALID runs are
genuine at-chance cells. What marks a smoke run is how little it trained.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import make_project_status_report as S  # noqa: E402

CELL = ("inner_c1", "LOSSO", "eegnet")


def _run(acc, epochs):
    return {"cache": "inner_speech_c1_action_128.0hz_1.0-45.0",
            "task": "4class_action", "protocol": "LOSSO", "model": "eegnet",
            "accuracy": acc, "config": {"epochs": epochs}}


def test_a_one_epoch_parity_run_is_not_a_content_cell():
    assert CELL not in S.content_rows([_run(0.2479, 1)])


def test_a_smoke_run_cannot_win_a_cell_by_scoring_higher():
    best = S.content_rows([_run(0.24, 100), _run(0.30, 2)])
    assert best[CELL]["accuracy"] == 0.24


def test_a_full_length_run_is_kept():
    assert S.content_rows([_run(0.25, 100)])[CELL]["accuracy"] == 0.25


def test_a_run_that_records_no_epochs_is_kept():
    """Band power and Riemannian runs have no epochs; they are not smoke runs."""
    r = _run(0.25, 100)
    r["config"] = {}
    assert CELL in S.content_rows([r])

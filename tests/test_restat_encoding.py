"""
restat must write UTF-8 explicitly, on every platform.

`Path.write_text` and `open()` default to the LOCALE codepage, not UTF-8. On
Windows that is cp1252, which cannot encode the Greek alpha the report uses in
its "alpha = 0.05" threshold captions — so `scripts/restat_existing.py` died
with UnicodeEncodeError partway through writing summary_v2.md and left a
`.md.tmp` behind. macOS defaults to UTF-8, so the bug was invisible there and
survived 240 logged runs. §4.5 of the parity gate could not complete.

These tests would have caught it on the first Windows run. Written after the
fix rather than before it, because the failure was blocking the gate — noted
here rather than quietly, since it inverts the usual working agreement.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "restat_existing.py"

# Every non-ASCII character the report is known to emit, plus the Spanish
# stimulus words, which are the other realistic source of non-cp1252 content.
NON_ASCII = "α ± × ≥ – — arriba abajo derecha izquierda"


def _minimal_run(run_id: str) -> dict:
    return {
        "run_id": run_id,
        "timestamp": "2026-08-18T00:00:00",
        "status": "OK",
        "model": "eegnet",
        "dataset": "inner_speech",
        "protocol": "LOSO",
        "task": "4class_action",
        "n_classes": 4,
        "chance": 0.25,
        "accuracy": 0.25,
        "acc_std": 0.01,
        "n_test": 1128,
        "n_subjects": 10,
        "per_subject_accuracy": [0.25] * 10,
        "seed": 42,
        "notes": f"non-ascii probe: {NON_ASCII}",
    }


@pytest.fixture
def restat_output(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for i in range(2):
        rid = f"2026081800000{i}_eegnet_inner_speech_LOSO"
        (runs / f"{rid}.json").write_text(
            json.dumps(_minimal_run(rid)), encoding="utf-8")

    md = tmp_path / "summary_v2.md"
    csv_ = tmp_path / "summary_v2_stats.csv"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-dir", str(runs),
         "--md", str(md), "--stats-csv", str(csv_)],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    return proc, md, csv_, tmp_path


def test_restat_exits_cleanly_with_non_ascii_content(restat_output):
    proc, _, _, _ = restat_output
    assert proc.returncode == 0, (
        f"restat failed on non-ASCII content.\nstdout: {proc.stdout[-500:]}\n"
        f"stderr: {proc.stderr[-1500:]}")


def test_outputs_are_valid_utf8_not_the_locale_codepage(restat_output):
    _, md, csv_, _ = restat_output
    for p in (md, csv_):
        assert p.exists(), f"{p.name} was not written"
        p.read_text(encoding="utf-8")          # raises if not UTF-8
        with pytest.raises(UnicodeDecodeError):
            p.read_bytes().decode("ascii")     # proves non-ASCII really landed


def test_the_greek_alpha_survives_the_round_trip(restat_output):
    """The exact character that broke the Windows run."""
    _, md, _, _ = restat_output
    assert "α" in md.read_text(encoding="utf-8")


def test_no_tmp_files_are_left_behind(restat_output):
    _, _, _, tmp_path = restat_output
    leftovers = sorted(p.name for p in tmp_path.glob("*.tmp"))
    assert not leftovers, f"restat left temp files behind: {leftovers}"

"""
A run's recorded cache NAME must agree with its recorded cache SHA.

WHY THIS TEST EXISTS
--------------------
Found 2026-08-20 in `scripts/bcic2020_bandpower.py`: `main()` selected the cache
into local variables while `run_cell()` read module-level constants, so the two
`wide_*` cells trained on the 256 Hz / 1-100 Hz cache while recording the name
of the 128 Hz / 1-45 Hz one. A 62-100 Hz band result stamped with a cache whose
passband stops at 45 Hz.

Nothing raised. The only reason it was detectable at all is that `cache_sha256`
came from the bundle that really loaded, so the name and the hash disagreed.
This test makes that disagreement an assertion instead of something a future
session has to notice by eye — the same reason `tests/test_class_codes.py`
exists for the ds003626 class-code shift.

THE CHECK IS NARROWER THAN THE OBVIOUS ONE, ON PURPOSE
------------------------------------------------------
The obvious test — "a run's recorded sha must equal the manifest sha of the
cache it names" — fails on 60+ historical runs here and is WRONG. The caches
were rebuilt when the project moved to this machine, so a run legitimately
records the sha its cache had at the time and the local manifest now reports a
different one. Disagreement is therefore not evidence of anything.

What IS evidence: the run's recorded sha matches some OTHER cache present on
this machine, exactly. A rebuild cannot produce that — it would have to collide
with an unrelated cache's content hash. That only happens when the run really
did load the other cache and record the wrong name, which is precisely the
defect found in `bcic2020_bandpower.py`.

Skip-tolerant by design: a cache no longer on this machine cannot be checked,
and that is not a failure.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS = PROJECT_ROOT / "result_logs" / "runs"
CORRECTIONS = PROJECT_ROOT / "result_logs" / "cache_corrections.json"
CACHE_DIR = Path.home() / "eeg_cache"


def _known_corrections() -> dict:
    if not CORRECTIONS.exists():
        return {}
    d = json.loads(CORRECTIONS.read_text(encoding="utf-8"))
    return {c["run_id"]: c for c in d.get("corrections", [])}


def _manifest_shas() -> dict:
    out = {}
    if not CACHE_DIR.is_dir():
        return out
    for man in CACHE_DIR.glob("*/manifest.json"):
        try:
            out[man.parent.name] = json.loads(man.read_text())["cache_sha256"]
        except Exception:
            continue
    return out


def test_no_run_records_the_sha_of_a_different_cache():
    shas = _manifest_shas()
    if not shas:
        pytest.skip("no local cache directory to verify against")
    by_sha = {}
    for name, sha in shas.items():
        by_sha.setdefault(sha, []).append(name)
    known = _known_corrections()

    mismatches = []
    for p in sorted(RUNS.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        name, sha = d.get("cache"), d.get("cache_sha256")
        if not name or not sha or sha not in by_sha:
            continue
        owners = by_sha[sha]
        if name in owners:
            continue                       # names the cache its sha belongs to
        run_id = d.get("run_id", p.stem)
        if run_id in known:
            # Already recorded. Assert the record is RIGHT rather than merely
            # present — a stale correction is worse than none, because it reads
            # as authoritative.
            actual = known[run_id]["actual"]["cache"]
            assert actual in owners, (
                f"{run_id}: cache_corrections.json says the real cache was "
                f"{actual!r}, but the run's sha belongs to {owners}")
            continue
        mismatches.append(
            f"{run_id}: names {name!r} but its cache_sha256 is the manifest "
            f"sha of {owners}")

    assert not mismatches, (
        "run(s) recorded the content hash of a cache OTHER than the one they "
        "name — they did not train on the cache they claim:\n  "
        + "\n  ".join(mismatches)
        + "\nresult_logs/ is append-only: add an entry to "
          "result_logs/cache_corrections.json rather than editing the run JSON.")


def test_corrections_file_is_wellformed():
    if not CORRECTIONS.exists():
        pytest.skip("no corrections recorded yet")
    d = json.loads(CORRECTIONS.read_text(encoding="utf-8"))
    for c in d["corrections"]:
        assert (RUNS / f"{c['run_id']}.json").exists(), \
            f"correction names a run that does not exist: {c['run_id']}"
        assert c["recorded"]["cache"] != c["actual"]["cache"], \
            f"correction for {c['run_id']} corrects nothing"
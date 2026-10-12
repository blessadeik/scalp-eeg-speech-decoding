#!/usr/bin/env python3
"""
Regenerate result_logs/summary_v2.csv from result_logs/runs/*.json.

The run JSONs are the source of truth; the CSV is a derived index over them.
That is why regenerating it does not violate the append-only rule in PROTOCOL.md
— no record is destroyed, an index is recomputed from records that are never
touched. The old `summary.csv` is a different matter: it was iCloud-evicted and
unreadable, did not survive the S0-PRE-C relocation, and is not recreated.

Runs written before S0 lack the provenance fields. They are emitted with those
columns blank rather than back-filled with guesses, so a blank cell means
"this run predates the field", not "the value is zero".

    python scripts/rebuild_summary_v2.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.result_logger import (  # noqa: E402
    LOG_ROOT, SUMMARY_BANNER, SUMMARY_FIELDS, SUMMARY_NAME, summary_row,
)


def main() -> int:
    runs = sorted((LOG_ROOT / "runs").glob("*.json"))
    if not runs:
        print(f"No run JSONs under {LOG_ROOT / 'runs'}")
        return 1

    rows, failures = [], []
    for p in runs:
        try:
            rows.append(summary_row(json.loads(p.read_text())))
        except Exception as exc:                      # noqa: BLE001
            failures.append((p.name, str(exc)[:100]))

    out = LOG_ROOT / SUMMARY_NAME
    tmp = out.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        fh.write(SUMMARY_BANNER + "\n")
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(out)

    n_prov = sum(1 for r in rows if r.get("split_hash"))
    print(f"{len(rows)} runs -> {out}")
    print(f"  {n_prov} carry S0 provenance (split_hash present); "
          f"{len(rows) - n_prov} predate it and have those columns blank")
    for name, err in failures:
        print(f"  PARSE FAILURE {name}: {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

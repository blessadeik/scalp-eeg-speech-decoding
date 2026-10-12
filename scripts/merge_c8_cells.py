#!/usr/bin/env python3
"""
Merge the three C8 re-run outputs at F1=16, D=4 into one record.

The re-run was split across three concurrent jobs, each writing its own file
(result_logs/c8_cells_F16D4_{a,b,c}.json). This joins them, refuses a key that
appears twice, and attaches to every cell that has one the summary of its
completed shuffle-label checkpoint (results/checkpoints/shuffle/
c8_<key>_<fp>.complete-<run_id>.json), matched by run_id so a stale
checkpoint cannot be attached to the wrong run. Writes a NEW file; the
historical F1=8/D=2 record result_logs/c8_cells.json is not touched.

    .venv_eeg/Scripts/python.exe scripts/merge_c8_cells.py           # 20-draw record
    .venv_eeg/Scripts/python.exe scripts/merge_c8_cells.py --n50     # 50-draw record

--n50 (2026-10-02 extension): the six shuffle cells were relaunched with
--n_shuffle 50, resuming from their 20 completed draws, into
c8_cells_F16D4_n50_{a,b,c}.json. Each relaunch retrains the observed model, so
its accuracy must reproduce the 20-draw run EXACTLY (asserted); the cell then
takes its 50-draw shuffle summary from the relaunch's checkpoint. The output is
a separate file, because result_logs/ is append-only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARTS = [ROOT / "result_logs" / f"c8_cells_F16D4_{s}.json" for s in "abc"]
N50_PARTS = [ROOT / "result_logs" / f"c8_cells_F16D4_n50_{s}.json" for s in "abc"]
OUT = ROOT / "result_logs" / "c8_cells_F16D4.json"
OUT_N50 = ROOT / "result_logs" / "c8_cells_F16D4_n50.json"
CKPT = ROOT / "results" / "checkpoints" / "shuffle"


def shuffle_summary(key: str, run_id: str) -> dict | None:
    hits = [p for p in CKPT.glob(f"c8_{key}_*.complete-*.json")
            if p.name.split(".complete-", 1)[1][:-len(".json")] == run_id]
    if not hits:
        return None
    if len(hits) > 1:
        raise SystemExit(f"{key}: {len(hits)} completed checkpoints for {run_id}")
    d = json.loads(hits[0].read_text(encoding="utf-8"))
    null, obs = [float(v) for v in d["null"]], float(d["observed"])
    b = sum(v >= obs for v in null)
    return {"n_shuffle": len(null), "observed": obs, "chance": float(d["chance"]),
            "null_mean": sum(null) / len(null), "null_max": max(null),
            "p_empirical": (b + 1) / (len(null) + 1),  # Phipson & Smyth (2010)
            "checkpoint": hits[0].name}


def main(n50: bool = False) -> int:
    cells, seen = [], set()
    for part in PARTS:
        for c in json.loads(part.read_text(encoding="utf-8")):
            if c["key"] in seen:
                raise SystemExit(f"duplicate cell {c['key']} in {part.name}")
            seen.add(c["key"])
            s = shuffle_summary(c["key"], c["run_id"])
            if s is not None:
                assert abs(s["observed"] - c["accuracy"]) < 1e-9, c["key"]
                c["shuffle"] = s
            c["capacity"] = {"F1": 16, "D": 4}
            cells.append(c)
    out = OUT
    if n50:
        out = OUT_N50
        by_key = {c["key"]: c for c in cells}
        for part in N50_PARTS:
            for r in json.loads(part.read_text(encoding="utf-8")):
                c = by_key[r["key"]]
                if r["accuracy"] != c["accuracy"]:
                    raise SystemExit(f"{r['key']}: relaunch gave {r['accuracy']!r}, "
                                     f"20-draw run gave {c['accuracy']!r}")
                s = shuffle_summary(r["key"], r["run_id"])
                if s is None or s["n_shuffle"] != 50:
                    raise SystemExit(f"{r['key']}: no completed 50-draw checkpoint")
                c["shuffle_20"] = c.pop("shuffle")
                c["shuffle"], c["shuffle_run_id"] = s, r["run_id"]
        extended = [c["key"] for c in cells if "shuffle_20" in c]
        if len(extended) != 6:
            raise SystemExit(f"expected 6 extended cells, got {extended}")
    out.write_text(json.dumps(cells, indent=1), encoding="utf-8")
    for c in cells:
        s = c.get("shuffle")
        tail = (f"  null {s['null_mean']:.4f} max {s['null_max']:.4f} "
                f"p {s['p_empirical']:.3f} ({s['n_shuffle']})") if s else ""
        print(f"{c['key']:20s} {c['accuracy']:.4f}{tail}")
    print(f"wrote {out.relative_to(ROOT)} ({len(cells)} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main(n50="--n50" in sys.argv[1:]))

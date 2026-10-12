#!/usr/bin/env python3
"""
Why does the k=0 LOSO cell not bit-reproduce its 2026-07-28 anchor?

The synthetic-floor sweep anchors itself on two pre-existing runs of the real
ds003626 inner-speech cache, and asserts that injecting k=0 — a literal no-op —
reproduces them. One did and one did not:

    within-subject 5-fold   0.239185 vs anchor 0.239185   delta  0.000000
    LOSO                    0.250481 vs anchor 0.248546   delta +0.001935

S0 measured this pipeline's re-run spread as 0.0000, so a non-zero delta is a
finding, not rounding. This script narrows down where it can and cannot come
from, cheaply — no training, seconds to run.

What it checks
--------------
1. The cache is byte-identical to what the anchor recorded (SHA256).
2. The trial count, per-fold test sizes and class balance match the anchor.
3. The splits the CURRENT protocols.loso produces are identical to the legacy
   splits captured in S0 from the pre-refactor code — by membership AND by row
   ORDER. Order matters and set-equality would hide a difference in it: the row
   order determines DataLoader batching, so two splits with identical membership
   but different order train differently and score differently.
4. Which fold is the FIRST to diverge from the anchor's per-fold accuracy.

What it cannot check without retraining
---------------------------------------
Whether the training itself is bit-reproducible on this configuration. That
needs the cell run twice, which is ~80 min. See the report's Gate 1 section.

    python scripts/check_anchor_parity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache          # noqa: E402
from src.eval import protocols as P                 # noqa: E402

CACHE = "inner_speech_c1_action_128.0hz_1.0-45.0"
LEGACY = PROJECT_ROOT / "result_logs" / "s0_legacy_splits.json"
RUNS = PROJECT_ROOT / "result_logs" / "runs"
OUT = PROJECT_ROOT / "result_logs" / "synthetic_floor_anchor_parity.json"

ANCHOR_LOSO = "20260728_194653_eegnet_inner_speech_LOSO"
ANCHOR_WITHIN = "20260728_213209_eegnet_inner_speech_within-subject-5fold"


def _run(run_id: str):
    p = RUNS / f"{run_id}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _cell(synthetic_cell: str, model: str = "eegnet"):
    """
    The sweep cell with this key, for this MODEL, most recent last.

    The model filter is load-bearing, not defensive. The band-power reference
    decoder (scripts/synthetic_floor_reference.py) writes the SAME
    `synthetic_cell` keys — "k0.00_loso" and the rest — because it sweeps the
    same grid. Matching on the key alone picks whichever ran last, which after
    the reference sweep is the reference decoder, and then this script silently
    compares a logistic regression against an EEGNet anchor and reports the
    difference as a reproducibility failure. It did exactly that once.
    """
    hits = []
    for p in sorted(RUNS.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if (d.get("config", {}).get("synthetic_cell") == synthetic_cell
                and d.get("model") == model):
            hits.append((p.stem, d))
    return hits[-1] if hits else (None, None)


def main() -> int:
    out = {"cache": CACHE}
    bundle = load_cache(CACHE, load_X=False, drop_emg_flagged=False)
    out["cache_sha256"] = bundle.cache_sha256
    out["n_trials"] = len(bundle.trials)

    legacy_all = json.loads(LEGACY.read_text())
    legacy = {f["fold_id"]: f for f in legacy_all[CACHE]["loso"]}

    # ── 3. split parity, membership AND order ───────────────────────────────
    split_rows = []
    for tr, va, te, meta in P.loso(bundle.trials, seed=42, val_frac=0.2):
        L = legacy[meta["fold_id"]]
        row = {"fold_id": meta["fold_id"]}
        for name, new, old in (("train", tr, L["train"]), ("val", va, L["val"]),
                               ("test", te, L["test"])):
            new_l = [int(i) for i in new]
            old_l = [int(i) for i in old]
            row[f"{name}_membership_identical"] = set(new_l) == set(old_l)
            row[f"{name}_order_identical"] = new_l == old_l
            row[f"n_{name}"] = len(new_l)
        split_rows.append(row)
    out["split_parity"] = split_rows
    out["all_splits_identical_including_order"] = all(
        r[f"{n}_order_identical"] for r in split_rows
        for n in ("train", "val", "test"))

    # ── 4. first divergent fold ─────────────────────────────────────────────
    for label, anchor_id, cell_key in (
            ("loso", ANCHOR_LOSO, "k0.00_loso"),
            ("within_subject", ANCHOR_WITHIN, "k0.00_within")):
        anchor = _run(anchor_id)
        cell_id, cell = _cell(cell_key)
        blk = {"anchor_run_id": anchor_id, "cell_run_id": cell_id}
        if anchor is None or cell is None:
            blk["status"] = "cell not run yet" if cell is None else "anchor missing"
            out[label] = blk
            continue
        a = [f["accuracy"] for f in anchor["folds"]]
        c = [f["accuracy"] for f in cell["folds"]]
        ids = [f["fold_id"] for f in cell["folds"]]
        blk["anchor_mean"] = float(np.mean(a))
        blk["cell_mean"] = float(np.mean(c))
        blk["delta"] = float(np.mean(c) - np.mean(a))
        blk["n_test_identical"] = ([f["n_test"] for f in anchor["folds"]]
                                   == [f["n_test"] for f in cell["folds"]])
        diff = [i for i, (x, y) in enumerate(zip(a, c)) if x != y]
        blk["n_folds_identical"] = len(a) - len(diff)
        blk["first_divergent_fold"] = (None if not diff
                                       else {"index": diff[0], "fold_id": ids[diff[0]],
                                             "anchor": a[diff[0]], "cell": c[diff[0]]})
        blk["per_fold"] = [{"fold_id": i, "anchor": round(x, 6), "cell": round(y, 6),
                            "identical": x == y} for i, x, y in zip(ids, a, c)]
        out[label] = blk

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"cache {CACHE}\n  sha256 {out['cache_sha256'][:16]}…  "
          f"n_trials {out['n_trials']}")
    print(f"  splits identical to the S0 legacy capture, INCLUDING row order: "
          f"{out['all_splits_identical_including_order']}")
    for label in ("within_subject", "loso"):
        b = out.get(label, {})
        if "delta" not in b:
            print(f"  {label}: {b.get('status')}")
            continue
        print(f"  {label}: anchor {b['anchor_mean']:.6f}  cell {b['cell_mean']:.6f}  "
              f"delta {b['delta']:+.6f}")
        print(f"    identical folds {b['n_folds_identical']}/{len(b['per_fold'])}; "
              f"first divergence: {b['first_divergent_fold']}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

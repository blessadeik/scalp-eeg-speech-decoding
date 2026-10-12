#!/usr/bin/env python3
"""
S2 controls C1 (band-limited) and C3 (drift) on the Route B scalp-only result.

WHAT IS BEING TESTED
--------------------
`result_logs/route_b_decode_verdict.md` established that the 0.881 headline is
carried by one non-cortical electrode, and that the re-referenced 62-channel
scalp retains 0.6515 (threshold 0.514, 12/14 subjects, Wilcoxon p = 0.00074).
That 0.6515 is not yet established as cortical. Two confounds survive it, and
these two controls attack the same one from opposite sides:

  C1  Which band carries the scalp signal? The audit measured the `EMG`
      channel's speech-vs-rest separation as a LOW-FREQUENCY phenomenon --
      12.3x below 4 Hz against 1.11-1.20x across 13-50 Hz. If the scalp result
      is the same artifact reaching genuine electrodes, it should live below
      4 Hz. If it is sensorimotor ERD it should live in 8-30 Hz.

  C3  Remove the low frequencies at the preprocessing level -- per-trial linear
      detrend plus a 4 Hz high-pass -- and re-decode. C1 excludes the band from
      the FEATURES; C3 removes it from the SIGNAL. They should agree, and if
      they do not, the disagreement is itself informative, because a linear
      trend is not periodic in the window and leaks into every band (see
      tests/test_route_b_c1_c4.py, where a ramp puts 3.23 log units into 8-13 Hz
      against a co-present sine's own -0.69).

C1-hp is C1 re-run on the detrended, high-passed signal: a per-band attribution
that cannot be contaminated by that leakage. It is the cell to read if C1 and
C3 disagree.

EVERY CELL IS BAND-POWER ONLY. No EEGNet cell is run here -- S2-SYN showed
EEGNet blind to band-power effects on these pipelines, so it is the wrong
instrument for a band-attribution question, and it is the expensive one.

BASELINE FOR EVERY COMPARISON
    band-power, --channels scalp --rereference_subset, LOSO, all six bands,
    0.6515, run 20260802_030314. Cell C0 below re-runs it inside this process
    and must reproduce it exactly; if it does not, nothing else here is
    comparable to the verdict document and the run should be discarded.

LEAKAGE
-------
Splits come from src/eval/protocols.py and assert_split_valid runs before every
fit. The scaler and classifier are fitted on training rows only. The model
performs no model selection, so it has no validation set to leak through, and
test rows are scored exactly once per cell.

Usage
-----
    python scripts/route_b_c1_c3.py                # every cell
    python scripts/route_b_c1_c3.py --cells C0,C1  # a subset
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                          # noqa: E402
from src.eval import protocols as P                                 # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa: E402
from src.models.bandpower import (                                  # noqa: E402
    FILTER_BANK, bandpower_features, make_classifier,
)
from src.preprocessing.channels import select_channels              # noqa: E402
from src.preprocessing.drift import detrend_highpass                # noqa: E402
from src.utils.result_logger import ResultLogger                    # noqa: E402
from sklearn.preprocessing import LabelEncoder                      # noqa: E402

CACHE = "karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0"
SFREQ = 128.0
TMIN_S = 0.0
WINDOW_S = (0.0, 4.0)
HP_HZ = 4.0

# The cell this whole file is measured against.
# Value read from the run JSON, not from the verdict document's 4-decimal
# rendering. An earlier pass of this file carried a hand-typed 0.6515183920
# here, which made the exactness check report MISMATCH on a reproduction that
# was in fact bit-identical. The constant is compared against, never computed
# with, so the 14 runs logged under it are unaffected.
BASELINE = ("20260802_030314_bandpower_lr_karaone_route_b_LOSO", 0.6514916063580186)


def band_slice(F: np.ndarray, i: int, n_ch: int) -> np.ndarray:
    """Columns of band `i`. `bandpower_features` concatenates band-major."""
    if F.shape[1] != n_ch * len(FILTER_BANK):
        raise ValueError(f"feature matrix has {F.shape[1]} columns, expected "
                         f"{n_ch} channels x {len(FILTER_BANK)} bands")
    return F[:, i * n_ch:(i + 1) * n_ch]


def run_cell(*, cell: str, note: str, F: np.ndarray, y: np.ndarray,
             trials, manifest: dict, cache_sha256: str,
             n_ch: int, bands: Sequence[Tuple[float, float]],
             preproc: str, seed: int) -> Tuple[str, float, List[float]]:
    """One LOSO band-power decode, logged. Returns (run_id, acc, per-subject)."""
    t0 = time.time()
    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone_route_b", protocol="LOSO",
        task="speech-vs-rest",
        class_names=list(manifest.get("class_names", {}).keys()),
        config={"model": "logreg on log band power", "C": 0.1,
                "feature_window_s": list(WINDOW_S),
                "feature_bands_hz": [list(b) for b in bands],
                "n_features": int(F.shape[1]),
                "n_channels": int(n_ch),
                "channels": "scalp", "rereference_subset": True,
                "control_cell": cell, "signal_preprocessing": preproc,
                "seed": seed, "cache": CACHE,
                "tmin": TMIN_S, "tmax": WINDOW_S[1], "sfreq": SFREQ,
                "l_freq": 1.0, "h_freq": 45.0,
                "baseline_run_id": BASELINE[0],
                "baseline_accuracy": BASELINE[1]},
        seed=seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=CACHE, cache_sha256=cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=f"Route B control cell {cell}: {note}")

    by_subject: "OrderedDict[str, dict]" = OrderedDict()
    for tr_idx, va_idx, te_idx, meta in P.loso(trials, seed=seed,
                                               val_frac=0.2):
        # No model selection, so val is legitimately folded back into train
        # rather than carved out and never read. Matches the baseline cell.
        tr_idx = np.concatenate([tr_idx, va_idx])
        assert_split_valid(subset(trials, tr_idx), [],
                           subset(trials, te_idx), P.LOSO,
                           require_val=False)
        h = split_hash(subset(trials, tr_idx), [],
                       subset(trials, te_idx))
        clf = make_classifier(seed)
        clf.fit(F[tr_idx], y[tr_idx])          # TRAIN ROWS ONLY, scaler included
        pred = clf.predict(F[te_idx])
        rec = by_subject.setdefault(meta["test_subject"],
                                    {"t": [], "p": [], "h": [], "n_train": 0})
        rec["t"].append(y[te_idx]); rec["p"].append(pred)
        rec["h"].append(h); rec["n_train"] += len(tr_idx)

    per_subject = []
    for sub, rec in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(rec["t"]),
                            np.concatenate(rec["p"]),
                            split_hash=rec["h"][0], n_train=rec["n_train"],
                            n_val=0)
        per_subject.append(m["accuracy"])
    logger.write(verbose=False)

    acc = float(np.mean(per_subject))
    print(f"  {cell:<12s} acc={acc:.4f}  (base {BASELINE[1]:.4f}, "
          f"delta {acc - BASELINE[1]:+.4f})  {F.shape[1]:>3d} feat  "
          f"{time.time() - t0:.0f}s  run_id={logger.run_id}", flush=True)
    return logger.run_id, acc, per_subject


def main(a) -> int:
    t0 = time.time()
    want = None if a.cells == "all" else set(a.cells.split(","))

    def wanted(group: str) -> bool:
        return want is None or group in want

    bundle = load_cache(CACHE, load_X=True, drop_emg_flagged=False)
    X, ch_names = select_channels(bundle.X, "scalp", rereference=True)
    n_ch = X.shape[1]
    if n_ch != 62:
        raise SystemExit(f"expected 62 scalp channels, got {n_ch}")
    print(f"cache {CACHE}\n  scalp + re-reference -> {n_ch} channels, "
          f"{X.shape[0]} trials", flush=True)
    # CacheBundle is frozen, so the 533 MB X it holds cannot be nulled in
    # place. Copy out what the cells need and drop the bundle entirely --
    # this machine has 8 GB and the detrended copy below is another 486 MB.
    ctx = {"trials": bundle.trials, "manifest": dict(bundle.manifest),
           "cache_sha256": bundle.cache_sha256}
    y = LabelEncoder().fit_transform(bundle.y)
    del bundle
    gc.collect()

    results: Dict[str, Tuple[str, float, List[float]]] = {}

    # ── C0 / C1 : the cached signal, untouched ──────────────────────────────
    if wanted("C0") or wanted("C1"):
        print("\nfeatures on the cached signal ...", flush=True)
        F = bandpower_features(X, SFREQ, TMIN_S, WINDOW_S, list(FILTER_BANK))
        print(f"  {F.shape[1]} features", flush=True)

        if wanted("C0"):
            results["C0"] = run_cell(
                cell="C0", note=(
                    "baseline reproduction — all six bands, cached signal "
                    "untouched. Must reproduce 20260802_030314 (0.6515) "
                    "exactly; every other cell here is read as a delta "
                    "against it."),
                F=F, y=y, **ctx, n_ch=n_ch, bands=FILTER_BANK,
                preproc="none (cache as built: 1-45 Hz, 60 Hz notch, CAR-68)",
                seed=a.seed)

        if wanted("C1"):
            for i, band in enumerate(FILTER_BANK):
                lo, hi = band
                results[f"C1 {lo:g}-{hi:g}"] = run_cell(
                    cell=f"C1 {lo:g}-{hi:g} Hz", note=(
                        f"band-limited decode, {lo:g}-{hi:g} Hz alone, on the "
                        f"cached signal. Signal concentrated below 4 Hz "
                        f"indicates drift or a baseline step; signal in "
                        f"8-30 Hz is consistent with sensorimotor ERD."),
                    F=band_slice(F, i, n_ch), y=y, **ctx, n_ch=n_ch,
                    bands=[band],
                    preproc="none (cache as built: 1-45 Hz, 60 Hz notch, CAR-68)",
                    seed=a.seed)
        del F
        gc.collect()

    # ── C3 / C1-hp : after per-trial detrend + 4 Hz high-pass ───────────────
    if wanted("C3") or wanted("C1hp"):
        print(f"\nper-trial linear detrend + {HP_HZ:g} Hz high-pass ...",
              flush=True)
        Xh = detrend_highpass(X, SFREQ, hp_hz=HP_HZ).astype(np.float32)
        del X
        gc.collect()
        Fh = bandpower_features(Xh, SFREQ, TMIN_S, WINDOW_S, list(FILTER_BANK))
        del Xh
        gc.collect()
        pp = f"per-trial linear detrend + {HP_HZ:g} Hz high-pass"

        if wanted("C3"):
            # Same six-band feature set as the baseline, so the ONLY change is
            # the preprocessing. The 1-4 Hz block survives as columns but is
            # emptied by construction, which is the point; C3b drops it.
            results["C3"] = run_cell(
                cell="C3", note=(
                    "drift control — per-trial linear detrend + 4 Hz "
                    "high-pass, then the same six-band feature set as the "
                    "baseline. Only the preprocessing differs from C0."),
                F=Fh, y=y, **ctx, n_ch=n_ch, bands=FILTER_BANK,
                preproc=pp, seed=a.seed)

            results["C3b"] = run_cell(
                cell="C3b", note=(
                    "drift control, 4-45 Hz features only — as C3 but with "
                    "the 1-4 Hz feature block dropped rather than left in as "
                    "62 columns the high-pass has emptied."),
                F=Fh[:, n_ch:], y=y, **ctx, n_ch=n_ch,
                bands=FILTER_BANK[1:], preproc=pp, seed=a.seed)

        if wanted("C1hp"):
            for i, band in enumerate(FILTER_BANK):
                if band[1] <= HP_HZ:
                    continue           # emptied by the high-pass; not a cell
                lo, hi = band
                results[f"C1hp {lo:g}-{hi:g}"] = run_cell(
                    cell=f"C1-hp {lo:g}-{hi:g} Hz", note=(
                        f"band-limited decode, {lo:g}-{hi:g} Hz alone, AFTER "
                        f"detrend + high-pass. A linear trend is not periodic "
                        f"in the window and leaks into every band, so this is "
                        f"the per-band attribution C1 cannot make on its own."),
                    F=band_slice(Fh, i, n_ch), y=y, **ctx, n_ch=n_ch,
                    bands=[band], preproc=pp, seed=a.seed)
        del Fh
        gc.collect()

    print(f"\n{'='*66}")
    if "C0" in results:
        got = results["C0"][1]
        ok = abs(got - BASELINE[1]) < 1e-9
        print(f"  baseline reproduction: {got:.6f} vs {BASELINE[1]:.6f}  "
              f"-> {'EXACT' if ok else 'MISMATCH — cells not comparable'}")
    print(f"  {len(results)} cells, {time.time() - t0:.0f}s total")
    print(f"{'='*66}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="all",
                    help="comma-separated from C0,C1,C3,C1hp")
    ap.add_argument("--seed", type=int, default=42)
    raise SystemExit(main(ap.parse_args()))

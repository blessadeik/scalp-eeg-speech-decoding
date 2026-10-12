#!/usr/bin/env python3
"""
R1 — does a spectral INPUT representation cure EEGNet's band-power blindness?

Why
---
The S2-SYN injection stage established that EEGNet decodes an 80% mu/beta
desynchronization at chance where a log-band-power classifier reaches 0.98 on
the identical trials, and that replacing its readout with square -> mean-pool
-> log (ShallowConvNet) recovers the effect. The stated mechanism: average
pooling is linear, the mean of a zero-mean oscillation is ~0 regardless of its
amplitude, so amplitude must survive on the ELU's weak compressive curvature.

That account makes a falsifiable prediction, tested here: if the input is
already POSITIVE-VALUED log power rather than zero-mean voltage, averaging
preserves amplitude and the blindness should disappear WITHOUT touching the
architecture. EEGNet stays completely unmodified — same layers, same pinned
hyperparameters (epochs=100, patience=8, seed=42), same (N, 1, C, T) shape,
same splits, same injected arrays (regenerated deterministically from
InjectionConfig(seed=42), exactly as every synthetic_floor cell was).

The one changed variable:

    voltage cells:  X[n, 0, c, t] = voltage                 (the S2-SYN sweep)
    R1 cells:       X[n, 0, c, t] = log short-time 8-30 Hz power
                                     (src/preprocessing/spectral_input.py)

The trainer's per-trial per-channel z-score is applied downstream by
scripts/train.py::run_fold identically for both, so normalization is not a
confound.

k = 0 is a literal no-op in the injector, so the k=0 cells are EEGNet-on-power
over the REAL, uninjected inner-speech data. They are simultaneously the null
check (the real data contain no effect, so they must be at chance) and the
real-data consequence cell the whole experiment exists to reach.

Verdict space, fixed before running:
  MECHANISM COMPLETE    EEGNet-on-power detects what EEGNet-on-voltage cannot.
  MECHANISM INCOMPLETE  EEGNet-on-power is also at chance; average pooling is
                        not the whole story. Name what is ruled out.

Usage
-----
    python scripts/r1_spectral_input.py                     # primary: 8 cells
    python scripts/r1_spectral_input.py --rep multiband \
        --k 0.4,0.8                                         # secondary cells
    python scripts/r1_spectral_input.py --cells k0.00_within_logpow
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.synthetic_floor import (                            # noqa: E402
    ANCHOR, CACHE, DROP_EMG_FLAGGED, SFREQ, TMIN_S, baseline_args, bundle,
)
from scripts.train import build_model, get_device, run_protocol, set_seed  # noqa: E402
from src.preprocessing.channel_rois import BIOSEMI128_ORDER      # noqa: E402
from src.preprocessing.spectral_input import (                   # noqa: E402
    FILTER_BANK_6, SMOOTH_S, log_power_representation, multiband_representation,
)
from src.synthetic.injection import InjectionConfig, inject      # noqa: E402
from src.utils.result_logger import ResultLogger                 # noqa: E402

K_GRID = [0.0, 0.10, 0.40, 0.80]
PRIMARY_BAND = (8.0, 30.0)

REPRESENTATIONS = {
    "logpow": {
        "describe": "log short-time 8-30 Hz power, same (N, C, T) shape",
        "transform": lambda X: log_power_representation(X, SFREQ, PRIMARY_BAND),
    },
    "multiband": {
        "describe": ("six-band log power stacked band-major along the channel "
                     "axis -> (N, 6C, T); the depthwise spatial conv now mixes "
                     "channel-by-band"),
        "transform": lambda X: multiband_representation(X, SFREQ, FILTER_BANK_6),
    },
}


def cell_key(k: float, protocol: str, rep: str) -> str:
    return (f"k{k:.2f}_{'within' if protocol == 'within_subject' else 'loso'}"
            f"_{rep}")


def sweep_order(ks: List[float], protocols: List[str],
                rep: str) -> List[Tuple[float, str, str]]:
    """k=0 first (null check + real-data cell), then descending k, per protocol.

    Within-subject runs before LOSO because it is ~2x faster, so the
    informative bracket (null at the bottom, k=0.8 at the top) exists after two
    cells rather than after four hours.
    """
    ordered = sorted(ks, reverse=True)
    if 0.0 in ordered:
        ordered.remove(0.0)
        ordered.insert(0, 0.0)
    return [(k, p, rep) for p in protocols for k in ordered]


def run_cell(k: float, protocol: str, rep: str, seed: int, device) -> Dict:
    from sklearn.preprocessing import LabelEncoder

    key = cell_key(k, protocol, rep)
    print(f"\n{'=' * 72}\nR1  {key}  seed={seed}\n{'=' * 72}", flush=True)
    t0 = time.time()

    b = bundle()
    le = LabelEncoder().fit(b.y)
    y = le.transform(b.y)
    n_classes = len(le.classes_)
    subjects = [t.subject for t in b.trials]

    cfg = InjectionConfig(k=k, band=PRIMARY_BAND, seed=seed)
    X_volt, inj = inject(b.X, y, subjects, cfg, sfreq=SFREQ, tmin_s=TMIN_S,
                         ch_names=BIOSEMI128_ORDER)
    if k == 0.0:
        # The real-data claim rests on this: k=0 must be the cache array
        # itself, so the transform below sees the REAL uninjected recordings.
        assert X_volt is b.X, "k=0 did not return the cache array unchanged"
    else:
        assert not np.shares_memory(X_volt, b.X), "injection wrote into the cache"

    t_rep = time.time()
    X = REPRESENTATIONS[rep]["transform"](X_volt)
    assert np.isfinite(X).all(), "representation produced non-finite values"
    assert X.shape[0] == X_volt.shape[0] and X.shape[2] == X_volt.shape[2], \
        "representation changed N or T"
    if rep == "logpow":
        assert X.shape == X_volt.shape, "logpow changed the input shape"
    print(f"  representation={rep}: {X_volt.shape} -> {X.shape} "
          f"({time.time() - t_rep:.0f} s)", flush=True)

    args = baseline_args(seed, protocol, "eegnet")
    protocol_name = {"within_subject": "within-subject-5fold",
                     "loso": "LOSO"}[protocol]

    n_params = sum(p.numel() for p in
                   build_model("eegnet", n_classes, X.shape[1], X.shape[2],
                               args).parameters())

    log_cfg = dict(vars(args))
    log_cfg.update({
        "cache": CACHE,
        "tmin": TMIN_S, "tmax": 3.5, "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
        "drop_emg_flagged": DROP_EMG_FLAGGED,
        "synthetic_k": k,
        "synthetic_band_hz": list(PRIMARY_BAND),
        "synthetic_cell": key,
        "synthetic_injection": inj["config"],
        "input_representation": rep,
        "input_representation_detail": REPRESENTATIONS[rep]["describe"],
        "representation_band_hz": (list(PRIMARY_BAND) if rep == "logpow"
                                   else [list(b_) for b_ in FILTER_BANK_6]),
        "representation_smooth_s": SMOOTH_S,
        "n_input_channels": int(X.shape[1]),
        "n_params": int(n_params),
    })
    if rep == "logpow":
        # The voltage anchor these cells are compared against, cell for cell.
        log_cfg["anchor_run_id"] = ANCHOR[protocol][0]
        log_cfg["anchor_accuracy"] = ANCHOR[protocol][1]

    real_data = (k == 0.0)
    logger = ResultLogger(
        model="eegnet", dataset="inner_speech", protocol=protocol_name,
        task=f"4class_action_SYNTH_k{k:.2f}_r1_{rep}",
        class_names=list(b.manifest.get("class_names", {}).keys()),
        config=log_cfg, seed=seed, device=str(device),
        val_source=("held-out training subjects (GroupShuffleSplit)"
                    if protocol == "loso"
                    else "held-out fraction of training folds (StratifiedShuffleSplit)"),
        cache=CACHE, cache_sha256=b.cache_sha256,
        alignment_mode="none", normalization_mode="per_channel_z",
        uses_target_unlabelled=False,
        parent_run_id=ANCHOR[protocol][0] if rep == "logpow" else None,
        notes=(f"R1 spectral-input mechanism test. UNMODIFIED EEGNet fed "
               f"{REPRESENTATIONS[rep]['describe']} instead of voltage; "
               f"injection, splits, seed and training schedule identical to the "
               f"S2-SYN sweep. Tests the prediction that the ELU->AvgPool "
               f"blindness disappears when the input is positive-valued power. "
               + ("REAL DATA: k=0 is the identity, so this cell is "
                  "EEGNet-on-power over the real, uninjected inner-speech "
                  "recordings — simultaneously the null check and the "
                  "real-data consequence cell." if real_data else
                  f"Synthetic cell at k={k:.2f}; an above-tripwire number here "
                  f"is expected, not a claim about neurophysiology.")))

    set_seed(seed)
    per_subject = run_protocol(X, y, b.trials, args, device, logger)
    logger.write()

    acc = float(np.mean(per_subject))
    dt = time.time() - t0
    print(f"\n  -> {key}: acc={acc:.4f}  ({dt / 60:.1f} min)", flush=True)

    return {
        "key": key, "k": k, "protocol": protocol, "rep": rep, "seed": seed,
        "model": "eegnet", "n_params": int(n_params),
        "n_input_channels": int(X.shape[1]),
        "band": list(PRIMARY_BAND), "run_id": logger.run_id, "accuracy": acc,
        "per_subject": [float(a) for a in per_subject],
        "subjects": [f["fold_id"] for f in logger.folds],
        "n_test": [int(f["n_test"]) for f in logger.folds],
        "n_classes": n_classes,
        "wall_clock_s": round(dt, 1),
        "injection": {kk: vv for kk, vv in inj.items() if kk != "per_subject"},
    }


def main(a):
    device = get_device()
    seed = a.seed
    ks = [float(x) for x in a.k.split(",")] if a.k else list(K_GRID)
    protocols = (["within_subject", "loso"] if a.protocol == "both"
                 else [a.protocol])
    plan = sweep_order(ks, protocols, a.rep)

    if a.cells:
        want = {c.strip() for c in a.cells.split(",")}
        plan = [x for x in plan if cell_key(*x) in want]
        if not plan:
            raise SystemExit(f"no cell matched {sorted(want)}")

    out_p = Path(a.out)
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text())
        done = {(r["key"], r["seed"]) for r in results}
        plan = [x for x in plan if (cell_key(*x), seed) not in done]
        print(f"resuming: {len(done)} cell(s) already in {out_p}")

    print(f"device={device}  rep={a.rep}  cells={len(plan)}  seed={seed}")
    print(f"cache={CACHE} (c1 = INNER speech)")
    print("config pinned to the S2-SYN sweep (epochs=100, patience=8); "
          "EEGNet unmodified")

    t_all = time.time()
    for i, (k, protocol, rep) in enumerate(plan, 1):
        r = run_cell(k, protocol, rep, seed, device)
        results.append(r)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")

        if k == 0.0:
            # Not an anchor-reproduction check (the representation differs, so
            # the number legitimately differs from the voltage anchor); the
            # requirement is CHANCE, judged properly in the report. This is the
            # early warning only.
            print(f"\n  NULL/REAL-DATA CELL: k=0 {protocol} on {rep} gave "
                  f"{r['accuracy']:.4f} (chance 0.25; per-subject exact "
                  f"binomial threshold ~0.303; voltage anchor "
                  f"{ANCHOR[protocol][1]:.4f})", flush=True)
            if r["accuracy"] > 0.40:
                print("  *** TRIPWIRE: real-data 4-class cell above 0.40 — "
                      "STOP and run scripts/verify_breakthrough.py on "
                      f"{r['run_id']} before believing anything ***", flush=True)

        el = time.time() - t_all
        print(f"\n[{i}/{len(plan)}] elapsed {el / 60:.1f} min; "
              f"projected total {el / i * len(plan) / 60:.1f} min", flush=True)

    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default="logpow", choices=sorted(REPRESENTATIONS),
                    help="input representation; 'logpow' is the primary cell, "
                         "'multiband' the secondary")
    ap.add_argument("--k", default=None,
                    help="comma-separated; default is the R1 grid 0,0.1,0.4,0.8")
    ap.add_argument("--protocol", default="both",
                    choices=["both", "within_subject", "loso"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cells", default="",
                    help="restrict to named cells, e.g. k0.00_within_logpow")
    ap.add_argument("--out", default="result_logs/r1_spectral_input_cells.json")
    ap.add_argument("--fresh", action="store_true")
    main(ap.parse_args())

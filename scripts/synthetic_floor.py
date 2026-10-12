#!/usr/bin/env python3
"""
The detection-floor sweep — an artifact-free positive control, and the number
that makes the inner-speech null quantitative.

Why
---
S2 C8 returned MUSCULAR: the 0.3422 ds003626 overt result is articulator EMG
(two electrodes on the lip beat 128 on the scalp), so it cannot serve as the
positive control that licenses "the pipeline finds signal where signal exists"
(result_logs/c8_overt_validation.md). Every remaining candidate is contaminated
by something — Route B's speech-vs-rest contrast has not had its drift and EMG
controls run, and the visualized condition inherits the same arrow/gaze
confound as the speech conditions.

This control is artifact-free by construction, because we put the effect there
ourselves. It does not answer "does the pipeline work" with a yes or a no. It
answers the quantitative question that actually matters for a null result:
**what is the smallest class-dependent effect this pipeline reliably detects?**
The inner-speech null then reads "we would have detected anything above X"
instead of "we found nothing."

Substrate
---------
The REAL ds003626 inner-speech cache (cond1, 2236 trials, cache
`inner_speech_c1_action_128.0hz_1.0-45.0`), which sits at chance: 0.2392
within-subject 5-fold (run 20260728_213209) and 0.2485 LOSO (run
20260728_194653). Only the class-dependent effect is synthetic; the noise,
covariance, drift, artifacts, per-subject SNR and trial counts are the real
recording's. See src/synthetic/injection.py for what is injected and why.

NOTE on the cache name: the directory names encode the OLD, WRONG condition
mapping. `c1` is INNER speech (S0-PRE-A). Resolve conditions through the
manifest, never the directory name.

The sweep
---------
k in {0, 0.05, 0.10, 0.20, 0.40, 0.80} x {within-subject 5-fold, LOSO},
EEGNet, pinned to the recorded configuration of runs 20260727_153100 /
20260727_145403 (epochs=100, patience=8, seed=42), --no_shuffle_control.

Cells run in the order k=0, k=0.80, then descending, so the bracket that
matters — null at the bottom, detection at the top — exists early rather than
after eight hours.

k=0 is a literal no-op in the injector, so those two cells must reproduce
0.2392 / 0.2485 exactly. S0 measured this pipeline's re-run noise floor as
0.0000 (bit-identical fold for fold on torch 2.8), so "exactly" means exactly.

Usage
-----
    python scripts/synthetic_floor.py                    # the 12-cell sweep
    python scripts/synthetic_floor.py --cells k0.00_loso
    python scripts/synthetic_floor.py --k 0.10 --seeds 43,44   # stability re-run
    python scripts/synthetic_floor.py --band 30,45      # the deferred follow-up

    # The mechanism test. ShallowConvNet's square -> mean-pool -> log is the
    # band-power readout EEGNet's ELU -> AvgPool is not; run on the SAME
    # injected arrays and splits it decides whether EEGNet's flat curve is that
    # readout or something else. Write to a SEPARATE --out: the report reads
    # synthetic_floor_cells.json as the EEGNet sweep and would otherwise mix
    # two architectures into one curve.
    python scripts/synthetic_floor.py --model shallow --k 0.8,0,0.4 \
        --out result_logs/synthetic_floor_shallow_cells.json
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

from scripts.build_cache import load_cache                      # noqa: E402
from scripts.train import (                                     # noqa: E402
    build_model, get_device, run_protocol, set_seed,
)
from src.preprocessing.channel_rois import BIOSEMI128_ORDER     # noqa: E402
from src.synthetic.injection import InjectionConfig, inject     # noqa: E402
from src.utils.result_logger import ResultLogger                # noqa: E402

CACHE = "inner_speech_c1_action_128.0hz_1.0-45.0"    # c1 = INNER (S0-PRE-A)
SFREQ = 128.0
TMIN_S = 1.0                                          # action window 1.0-3.5 s

K_GRID = [0.0, 0.05, 0.10, 0.20, 0.40, 0.80]

# The real at-chance results this sweep is anchored to. The k=0 cells must
# reproduce these exactly; S0 measured the re-run noise floor as 0.0000.
#
# These are the unrounded means of the per-fold accuracies in the anchor run
# JSONs, recomputed rather than transcribed — the rounded 0.2392 / 0.2485 that
# appear in docs/RESCUE_PLAN_v2.md differ in the 5th decimal, which is 5 orders
# of magnitude above the 0.0000 noise floor Gate 1 tests against.
ANCHOR = {
    "within_subject": ("20260728_213209_eegnet_inner_speech_within-subject-5fold",
                       0.23918518518518522),
    "loso": ("20260728_194653_eegnet_inner_speech_LOSO", 0.24854629629629632),
}

# drop_emg_flagged=False reproduces the 2026-07-28 anchor runs, which predate
# the flag (S0, 2026-07-31). cond1 carries 72 author flags; keeping them is what
# makes the k=0 cell bit-comparable to its anchor. The flag's effect is a
# separate ablation, not this stage's question.
DROP_EMG_FLAGGED = False


# Setting every variability term to zero makes the injected effect IDENTICAL in
# every subject and every trial: one topography per class, one amplitude, one
# latency, no wobble. That is the best case a decoder could ever face, so the
# floor it produces is an upper bound on detectability — the point where the
# only thing left standing between the pipeline and the effect is noise.
#
# Read the contrast carefully. It zeroes the four SUBJECT-level terms and ALSO
# the per-trial latency jitter, so the gap between the two floors bounds what
# subject variability costs rather than estimating it cleanly; part of the gap
# is the removal of within-subject trial jitter. Stated that way in the report.
NO_VARIABILITY = dict(
    subj_rot_deg=0.0, subj_tilt_deg=0.0, subj_class_wobble_m=0.0,
    subj_amp_lognorm_sigma=0.0, subj_latency_sd_s=0.0, subj_latency_clip_s=0.0,
    trial_latency_sd_s=0.0, trial_latency_clip_s=0.0,
)


def baseline_args(seed: int, protocol: str, model: str = "eegnet",
                  F1: int = 8, D: int = 2) -> argparse.Namespace:
    """
    Runs 20260727_153100 / 20260727_145403's recorded config. Do not tune.

    `model` exists so ShallowConvNet can be run on the IDENTICAL injected
    arrays, splits and training schedule as the EEGNet cells — the mechanism
    test in result_logs/synthetic_floor.md is only a controlled comparison if
    the architecture is the one thing that changes. Every training
    hyperparameter below is therefore shared, including dropout, which
    Schirrmeister et al. set to 0.5 and which is held at the pinned 0.3 here.
    """
    return argparse.Namespace(
        model=model, eval=protocol, n_folds=5, val_frac=0.2, seed=seed,
        epochs=100, batch_size=32, lr=1e-3, wd=1e-4, dropout=0.3,
        patience=8, eval_every=5, F1=F1, D=D, kern_length=64,
        n_filters_time=7, spatial_groups=1, kern_time=25,
        pool_size=75, pool_stride=15,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, kern=16,
    )


_BUNDLE = {}


def bundle():
    if "b" not in _BUNDLE:
        _BUNDLE["b"] = load_cache(CACHE, load_X=True,
                                  drop_emg_flagged=DROP_EMG_FLAGGED)
    return _BUNDLE["b"]


def cell_key(k: float, protocol: str, variability: str = "realistic",
             model: str = "eegnet", F1: int = 8, D: int = 2) -> str:
    base = f"k{k:.2f}_{'within' if protocol == 'within_subject' else 'loso'}"
    if variability != "realistic":
        base = f"{base}_novar"
    # EEGNet cells keep their historical keys unsuffixed so the 12 already-run
    # cells in result_logs/synthetic_floor_cells.json stay resumable.
    if model != "eegnet":
        base = f"{base}_{model}"
    # Capacity MUST be in the key. R1b established that the pinned F1=8/D=2
    # configuration cannot fit even a trivially separable target, so a sweep at
    # another capacity is a different experiment — sharing a key with the
    # historical cells would make the resume logic silently skip it, or worse,
    # overwrite a logged result with one from a different model size.
    if (F1, D) != (8, 2):
        base = f"{base}_F{F1}D{D}"
    return base


def sweep_order() -> List[Tuple[float, str]]:
    """k=0 first (the null check), then k=0.80 (proof of detection), then down."""
    protocols = ["within_subject", "loso"]
    ordered = [0.0, 0.80, 0.40, 0.20, 0.10, 0.05]
    return [(k, p) for k in ordered for p in protocols if k in K_GRID]


# ── one cell ────────────────────────────────────────────────────────────────

def run_cell(k: float, protocol: str, seed: int, band: Tuple[float, float],
             device, variability: str = "realistic",
             model: str = "eegnet", F1: int = 8, D: int = 2) -> Dict:
    from sklearn.preprocessing import LabelEncoder

    key = cell_key(k, protocol, variability, model, F1, D)
    band_tag = "" if band == (8.0, 30.0) else f"  band={band[0]:g}-{band[1]:g}Hz"
    var_tag = "" if variability == "realistic" else "  [NO subject variability]"
    print(f"\n{'=' * 72}\n{key}  seed={seed}{band_tag}{var_tag}\n{'=' * 72}",
          flush=True)
    t0 = time.time()

    b = bundle()
    le = LabelEncoder().fit(b.y)
    y = le.transform(b.y)
    n_classes = len(le.classes_)
    subjects = [t.subject for t in b.trials]

    cfg = InjectionConfig(k=k, band=band, seed=seed,
                          **(NO_VARIABILITY if variability == "none" else {}))
    X, inj = inject(b.X, y, subjects, cfg, sfreq=SFREQ, tmin_s=TMIN_S,
                    ch_names=BIOSEMI128_ORDER)

    if k == 0.0:
        # The anchor rests on this being the identity, so check it rather than
        # trusting the branch in inject().
        assert X is b.X, "k=0 did not return the cache array unchanged"
    else:
        assert not np.shares_memory(X, b.X), "injection wrote into the cache"
        print(f"  injected: peak effect {inj['peak_effect_uv_central_roi']:.3f} uV "
              f"over the central ROI; in-band SD "
              f"{inj['inband_sd_uv']['central_roi_mean']:.3f} uV; "
              f"clip rate {inj['depth_clip_rate']:.4f}", flush=True)
        print(f"  band confinement: "
              f"{inj['spectral_leakage']['frac_of_injected_energy_in_nominal_band']:.4f} "
              f"of injected energy in {band[0]:g}-{band[1]:g} Hz", flush=True)

    args = baseline_args(seed, protocol, model, F1, D)
    protocol_name = {"within_subject": "within-subject-5fold",
                     "loso": "LOSO"}[protocol]

    log_cfg = dict(vars(args))
    log_cfg.update({
        "cache": CACHE,
        "tmin": TMIN_S, "tmax": 3.5, "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
        "drop_emg_flagged": DROP_EMG_FLAGGED,
        "synthetic_k": k,
        "synthetic_band_hz": list(band),
        "synthetic_cell": key,
        "synthetic_variability": variability,
        "synthetic_injection": inj["config"],
    })
    # The anchor is EEGNet's own pre-injection result on this cache. It is not a
    # reference point for any other architecture, so it is recorded only where
    # it means something rather than copied onto every cell.
    if model == "eegnet":
        log_cfg["anchor_run_id"] = ANCHOR[protocol][0]
        log_cfg["anchor_accuracy"] = ANCHOR[protocol][1]

    logger = ResultLogger(
        model=model, dataset="inner_speech", protocol=protocol_name,
        task=(f"4class_action_SYNTH_k{k:.2f}"
              + ("" if variability == "realistic" else "_novar")
              + ("" if model == "eegnet" else f"_{model}")),
        class_names=list(bundle().manifest.get("class_names", {}).keys()),
        config=log_cfg, seed=seed, device=str(device),
        val_source=("held-out training subjects (GroupShuffleSplit)"
                    if protocol == "loso"
                    else "held-out fraction of training folds (StratifiedShuffleSplit)"),
        cache=CACHE, cache_sha256=b.cache_sha256,
        alignment_mode="none", normalization_mode="per_channel_z",
        uses_target_unlabelled=False,
        parent_run_id=ANCHOR[protocol][0] if model == "eegnet" else None,
        notes=(f"S2-SYN detection floor. Synthetic class-dependent ERD injected "
               f"into the REAL ds003626 inner-speech cache at k={k:.2f} x in-band "
               f"SD, {band[0]:g}-{band[1]:g} Hz, central/frontocentral, "
               f"{'subject-variable' if variability == 'realistic' else 'IDENTICAL in every subject and trial (upper bound on detectability)'}. "
               f"Artifact-free positive control replacing the "
               f"overt control that S2 C8 found MUSCULAR. "
               + (f"Anchor: {ANCHOR[protocol][0]} at {ANCHOR[protocol][1]:.4f}."
                  if model == "eegnet" else
                  f"MECHANISM TEST: {model} on the SAME injected arrays, splits "
                  f"and training schedule as the EEGNet cells. Its "
                  f"square->mean-pool->log readout is the explicit band-power "
                  f"estimate EEGNet's ELU->AvgPool is not; if it detects what "
                  f"EEGNet cannot, the architectural account of EEGNet's "
                  f"blindness is demonstrated rather than argued.")))

    set_seed(seed)
    per_subject = run_protocol(X, y, b.trials, args, device, logger)
    logger.write()

    acc = float(np.mean(per_subject))
    dt = time.time() - t0
    print(f"\n  -> {key}: acc={acc:.4f}  ({dt / 60:.1f} min)", flush=True)

    return {
        "key": key, "k": k, "protocol": protocol, "seed": seed,
        "variability": variability, "model": model,
        # Recorded explicitly as well as in the key. The report has to separate
        # curves by capacity — averaging an F1=8/D=2 cell with an F1=16/D=4 one
        # at the same k is meaningless, not merely noisy (PROTOCOL.md rule 1) —
        # and parsing it back out of the key is a fallback, not a design.
        "F1": int(F1), "D": int(D),
        "n_params": sum(p.numel() for p in
                        build_model(model, n_classes, X.shape[1], X.shape[2],
                                    args).parameters()),
        "band": list(band), "run_id": logger.run_id, "accuracy": acc,
        "per_subject": [float(a) for a in per_subject],
        "subjects": [f["fold_id"] for f in logger.folds],
        "n_test": [int(f["n_test"]) for f in logger.folds],
        "n_classes": n_classes,
        "wall_clock_s": round(dt, 1),
        "injection": {kk: vv for kk, vv in inj.items() if kk != "per_subject"},
        "injection_per_subject": inj.get("per_subject", {}),
    }


# ── main ────────────────────────────────────────────────────────────────────

def main(a):
    device = get_device()
    band = tuple(float(x) for x in a.band.split(","))
    seeds = [int(s) for s in a.seeds.split(",")]

    var = a.variability
    if a.k is not None:
        ks = [float(x) for x in a.k.split(",")]
        plan = [(k, p, s, var) for k in ks
                for p in (["within_subject", "loso"] if a.protocol == "both"
                          else [a.protocol])
                for s in seeds]
    else:
        plan = [(k, p, s, var) for (k, p) in sweep_order() for s in seeds]

    if a.cells:
        want = {c.strip() for c in a.cells.split(",")}
        plan = [x for x in plan
                if cell_key(x[0], x[1], x[3], a.model, a.F1, a.D) in want]
        if not plan:
            raise SystemExit(f"no cell matched {sorted(want)}")

    out_p = Path(a.out)
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text())
        # Cells logged before --variability existed carry no such key and are
        # all "realistic"; defaulting here keeps an old cells file resumable.
        done = {(r["key"], r["seed"], tuple(r["band"])) for r in results}
        plan = [x for x in plan
                if (cell_key(x[0], x[1], x[3], a.model, a.F1, a.D),
                    x[2], band) not in done]
        print(f"resuming: {len(done)} cell(s) already in {out_p}")

    print(f"device={device}  model={a.model}  cells={len(plan)}  band={band}  "
          f"seeds={seeds}  variability={var}")
    print(f"cache={CACHE} (c1 = INNER speech)")
    print(f"config pinned to {ANCHOR['within_subject'][0]} / "
          f"{ANCHOR['loso'][0]} (epochs=100, patience=8)")

    t_all = time.time()
    for i, (k, protocol, seed, variability) in enumerate(plan, 1):
        r = run_cell(k, protocol, seed, band, device, variability, a.model,
                     a.F1, a.D)
        results.append(r)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")

        if k == 0.0 and seed == 42 and band == (8.0, 30.0) and a.model == "eegnet":
            anchor_id, anchor_acc = ANCHOR[protocol]
            delta = r["accuracy"] - anchor_acc
            verdict = "REPRODUCED" if abs(delta) < 1e-9 else "DEVIATES"
            print(f"\n  NULL CHECK [{verdict}]: k=0 {protocol} gave "
                  f"{r['accuracy']:.6f} vs anchor {anchor_acc:.6f} "
                  f"(delta {delta:+.6f}, noise floor 0.0000)", flush=True)

        el = time.time() - t_all
        print(f"\n[{i}/{len(plan)}] elapsed {el / 60:.1f} min; "
              f"projected total {el / i * len(plan) / 60:.1f} min", flush=True)

    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", default=None,
                    help="comma-separated k values; default is the full grid")
    ap.add_argument("--protocol", default="both",
                    choices=["both", "within_subject", "loso"])
    ap.add_argument("--model", default="eegnet",
                    choices=["eegnet", "shallow", "transformer"],
                    help="'shallow' is ShallowConvNet — the square->mean-pool->"
                         "log band-power readout EEGNet lacks. Run it into a "
                         "SEPARATE --out so the EEGNet sweep's cells file, "
                         "which the report reads, stays one model wide.")
    ap.add_argument("--F1", type=int, default=8,
                    help="EEGNet temporal filters. R1b established that the "
                         "pinned F1=8/D=2 cannot fit even a trivially "
                         "separable target, so a sweep at another capacity is "
                         "a DIFFERENT experiment and gets its own cell keys "
                         "(suffix _F<F1>D<D>) rather than colliding with the "
                         "historical cells.")
    ap.add_argument("--D", type=int, default=2,
                    help="EEGNet depth multiplier; see --F1.")
    ap.add_argument("--seeds", default="42",
                    help="comma-separated; the sweep uses one, the stability "
                         "re-run at the floor uses three")
    ap.add_argument("--band", default="8,30",
                    help="injection band in Hz. 30,45 is the deferred "
                         "band-specificity follow-up")
    ap.add_argument("--variability", default="realistic",
                    choices=["realistic", "none"],
                    help="'none' makes the injected effect identical in every "
                         "subject and trial — the upper bound on detectability, "
                         "run as bracket cells against the realistic floor")
    ap.add_argument("--cells", default="",
                    help="restrict to named cells, e.g. k0.00_loso")
    ap.add_argument("--out", default="result_logs/synthetic_floor_cells.json")
    ap.add_argument("--fresh", action="store_true")
    main(ap.parse_args())

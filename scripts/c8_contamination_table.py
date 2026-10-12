#!/usr/bin/env python3
"""
A physical measure of contamination per condition, independent of any decoder.

Every other C8 cell asks "does accuracy survive X?" — which entangles the
artifact question with model behaviour. This script asks a purely physical
question instead: how much more contaminated is the PRONOUNCED condition than
the two covert ones, measured directly on the signal?

Two measures, side by side for cond0 / cond1 / cond2:

1. **EEG trial peak-to-peak**, worst channel per trial, on the exact cached
   preprocessing (1-45 Hz, 128 Hz, cropped to the 1.0-3.5 s analysis window).
   This is gross movement/amplitude artifact as it reaches the decoder's input.

2. **EXG 1-20 Hz windowed energy**, the dataset authors' OWN statistic — the
   one their EMG control thresholds — from `src/eval/emg_control.py`, which is
   validated to reproduce their 115 shipped flags exactly. Reported both in
   absolute terms and as a multiple of each session's own baseline threshold,
   so it is directly comparable across subjects.

Note the band: the authors' criterion is **1-20 Hz**, not the >20 Hz band of
classic surface EMG. It targets the low-frequency MOVEMENT artifact of
articulation — jaw, lip, and head motion — which is what overt speech actually
produces at the scalp. Any decoding band overlapping 1-20 Hz overlaps the
contamination.

    python scripts/c8_contamination_table.py
    -> result_logs/c8_contamination.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DERIV = PROJECT_ROOT / "data" / "raw" / "inner_speech" / "derivatives"
OUT = PROJECT_ROOT / "result_logs" / "c8_contamination.json"

COND_NAMES = {0: "pronounced", 1: "inner", 2: "visualized"}

# Match the cache exactly: filter the full epoch, resample, then crop.
L_FREQ, H_FREQ, SFREQ = 1.0, 45.0, 128.0
WIN = (1.0, 3.5)


def eeg_ptp_by_condition(deriv: Path, verbose: bool = True) -> Dict[int, np.ndarray]:
    """Per-trial worst-channel peak-to-peak, grouped by condition code."""
    import mne
    import pickle
    mne.set_log_level("ERROR")

    out: Dict[int, List[np.ndarray]] = {0: [], 1: [], 2: []}
    subs = sorted(p.name for p in deriv.glob("sub-*") if p.is_dir())
    for sub in subs:
        for ses_dir in sorted(p for p in (deriv / sub).glob("ses-*") if p.is_dir()):
            ses = ses_dir.name
            fif = ses_dir / f"{sub}_{ses}_eeg-epo.fif"
            evp = ses_dir / f"{sub}_{ses}_events.dat"
            if not fif.exists() or not evp.exists():
                continue
            with open(evp, "rb") as fh:
                ev = np.asarray(pickle.load(fh))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ep = mne.read_epochs(fif, preload=True, verbose=False)
            if len(ep) != ev.shape[0]:
                raise RuntimeError(f"{sub} {ses}: epoch/event mismatch")

            ep.filter(L_FREQ, H_FREQ, verbose=False)
            if abs(ep.info["sfreq"] - SFREQ) > 1e-6:
                ep.resample(SFREQ, npad="auto", verbose=False)
            ep.crop(tmin=WIN[0], tmax=WIN[1], verbose=False)

            X = ep.get_data(copy=True)                       # (n, ch, t)
            ptp = (X.max(axis=2) - X.min(axis=2)).max(axis=1)  # worst channel
            cond = ev[:, 2].astype(int)
            for c in (0, 1, 2):
                sel = cond == c
                if sel.any():
                    out[c].append(ptp[sel])
            del ep, X
        if verbose:
            print(f"  {sub} done", flush=True)
    return {c: (np.concatenate(v) if v else np.array([])) for c, v in out.items()}


def exg_power_by_condition(verbose: bool = True):
    """
    The authors' own 1-20 Hz EXG statistic, per condition.

    Reuses src/eval/emg_control, which is validated against their shipped
    flags, so this is their measurement rather than a lookalike.
    """
    from src.eval.emg_control import run_emg_control

    res = run_emg_control(verbose=False)
    res.validate_against_report(strict=True)

    absol: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    ratio: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    for s in res.sessions:
        r = np.maximum(s.power_exg7 / s.threshold_7, s.power_exg8 / s.threshold_8)
        a = np.maximum(s.power_exg7, s.power_exg8)
        for c in (0, 1, 2):
            sel = s.condition == c
            absol[c].extend(a[sel].tolist())
            ratio[c].extend(r[sel].tolist())
    if verbose:
        print("  EXG statistic computed and validated", flush=True)
    return ({c: np.array(v) for c, v in absol.items()},
            {c: np.array(v) for c, v in ratio.items()},
            res.flag_rate_by_condition())


def summarize(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {}
    return {"n": int(x.size), "median": float(np.median(x)),
            "p25": float(np.percentile(x, 25)),
            "p75": float(np.percentile(x, 75)),
            "mean": float(x.mean())}


def main(a):
    print("EXG 1-20 Hz statistic (authors' own criterion)...")
    exg_abs, exg_ratio, flag_rates = exg_power_by_condition()
    print("EEG peak-to-peak, 30 sessions...")
    ptp = eeg_ptp_by_condition(DERIV, verbose=not a.quiet)

    rec = {"window_s": list(WIN), "eeg_filter_hz": [L_FREQ, H_FREQ],
           "eeg_sfreq_hz": SFREQ,
           "exg_band_hz": [1.0, 20.0],
           "exg_note": ("the authors' EMG criterion band — targets low-frequency "
                        "MOVEMENT artifact of articulation, not >20 Hz muscle "
                        "fibre EMG"),
           "conditions": {}}
    for c in (0, 1, 2):
        rec["conditions"][str(c)] = {
            "name": COND_NAMES[c],
            "eeg_ptp_v": summarize(ptp[c]),
            "exg_power_abs": summarize(exg_abs[c]),
            "exg_power_over_threshold": summarize(exg_ratio[c]),
            "flag_rate": flag_rates[c],
        }
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")

    print(f"\nwrote {OUT}\n")
    hdr = f"{'':14s} {'n':>6s} {'median ptp':>12s} {'median EXG':>12s} " \
          f"{'xthreshold':>11s} {'flagged':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for c in (0, 1, 2):
        d = rec["conditions"][str(c)]
        print(f"cond{c} {COND_NAMES[c]:8s} {d['eeg_ptp_v']['n']:6d} "
              f"{d['eeg_ptp_v']['median'] * 1e6:9.1f} uV "
              f"{d['exg_power_abs']['median']:12.3e} "
              f"{d['exg_power_over_threshold']['median']:10.2f}x "
              f"{d['flag_rate']['rate'] * 100:8.2f}%")
    p0 = rec["conditions"]["0"]
    for c in (1, 2):
        pc = rec["conditions"][str(c)]
        print(f"\ncond0 / cond{c}: ptp x"
              f"{p0['eeg_ptp_v']['median'] / pc['eeg_ptp_v']['median']:.2f}, "
              f"EXG power x"
              f"{p0['exg_power_abs']['median'] / pc['exg_power_abs']['median']:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    main(ap.parse_args())

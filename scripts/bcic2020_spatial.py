#!/usr/bin/env python3
"""
S18-SPATIAL — is the 62-100 Hz information peripheral (muscle) or central (cortex)?

THE QUESTION
------------
S18 found imagined-phrase decoding on BCIC2020-3 rising monotonically with
frequency and peaking at 62-100 Hz (0.248 -> 0.382 across 1-4 -> 62-100 Hz),
which is the myogenic spectral signature rather than the mu/beta one
(Muthukumaraswamy 2013, Front Hum Neurosci 7:138). That verdict rests on
FREQUENCY ALONE. This corpus has 64 scalp electrodes and no EOG/EMG/EKG, so the
artifact-channel decoder that settled S2 C8 cannot be run.

The discriminator frequency cannot supply is LOCATION:

    muscle       -> mass over the temporal chain (T7/T8, FT7-10, TP7-10, F7/F8),
                    which sits over temporalis, masseter and neck
    high-gamma   -> mass over the central strip (FC/C/CP), over speech-motor
    speech coding   cortex. Real in intracranial ECoG; much harder on scalp EEG,
                    but not absurd, and it is the live alternative.

THE DECISION RULE, FIXED BEFORE RUNNING
---------------------------------------
Paired across the 15 subjects, 62-100 Hz against 8-30 Hz:

  MUSCULAR CONFIRMED  62-100 Hz mass is significantly MORE peripheral (higher
                      weighted mean theta, higher temporal-chain fraction).
                      The verdict becomes measured rather than inferred.
  MUSCULAR REFUTED    62-100 Hz mass is central, at or below 8-30 Hz on theta.
                      Then high-gamma speech coding is live, S18's verdict must
                      be rewritten, and this is the project's first genuine
                      positive on imagined-speech content -- a tripwire event,
                      not to be quoted until scripts/verify_breakthrough.py
                      exists and clears it.
  AMBIGUOUS           no significant difference, or the consistency gate fails.
                      The frequency argument then stands alone and the framing
                      stays conservative.

THE CONSISTENCY GATE COMES FIRST
--------------------------------
A per-channel map that differs between people is noise, however clean its centre
of mass looks, and reading a location off an inconsistent set is how one
subject's artifact becomes a claim about anatomy. `map_consistency` (mean
pairwise correlation of the 15 per-subject maps) is computed and reported BEFORE
any centre of mass is interpreted.

WHAT A MAP FROM HERE IS AND IS NOT
----------------------------------
These are backward-model weights; Haufe et al. (2014) NeuroImage 87:96-110 warn
they are not directly source-interpretable. The framing here is COMPARATIVE --
same decoder, same subjects, same trials, only the band changes, and only the
DIFFERENCE between the two maps is read. See src/eval/spatial_weights.py.

Usage
-----
    python scripts/bcic2020_spatial.py
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                              # noqa: E402
from src.eval.spatial_weights import channel_importance, map_consistency  # noqa: E402
from src.models.bandpower import bandpower_features, make_classifier     # noqa: E402
from src.preprocessing.bcic2020_channels import (                        # noqa: E402
    BCIC_CHANNELS, CENTRAL_STRIP, TEMPORAL_CHAIN, channel_theta, roi_mass,
    weighted_mean_theta,
)

CACHE = "bcic2020_imagined5_256.0hz_1.0-100.0"
SFREQ = 256.0
WINDOW_S = (0.0, 3.10546875)

# The muscular cell and the neural-hypothesis cell. 30-45 is carried as the
# midpoint of the ladder so the trend can be seen rather than just its ends.
BANDS = {"8-30": (8.0, 30.0), "30-45": (30.0, 45.0), "62-100": (62.0, 100.0)}
CONSISTENCY_FLOOR = 0.30      # below this, do not interpret a location


def per_subject_maps(bundle, band, seed=42) -> Dict[str, np.ndarray]:
    """
    One per-channel importance map per subject.

    Fitted on ALL of that subject's trials. No accuracy is reported from these
    models, so there is nothing for a train/test split to protect: the object of
    interest is which channels the decoder weights, and using every trial makes
    that estimate as stable as the data allows.
    """
    F = bandpower_features(bundle.X, SFREQ, WINDOW_S[0], WINDOW_S, [band])
    subs = np.array([t.subject for t in bundle.trials])
    y = np.array([t.label for t in bundle.trials])
    out = {}
    for s in sorted(set(subs)):
        m = subs == s
        clf = make_classifier(seed).fit(F[m], y[m])
        out[s] = channel_importance(clf, n_channels=len(BCIC_CHANNELS), n_bands=1)
    return out


def roi_ablation(bundle, seed=42) -> Dict:
    """
    The project's established spatial method, run because the weight maps failed
    their own consistency gate.

    C8b and S17-V2 both answered "where is the information" by RE-RUNNING the
    decoder on a hand-picked channel subset and comparing accuracies. That is
    robust in a way backward-model weights are not: it needs no assumption that
    a coefficient is interpretable, only that a decoder denied a region either
    can or cannot still decode.

    Reported alongside the weight maps, not instead of them. The weight analysis
    returned AMBIGUOUS on its own pre-registered gate and that stands; this is a
    different instrument aimed at the same question, and both results belong in
    the record.

    THE CAPACITY CAVEAT, which C8b had to carry and which is handled here.
    The central strip has 20 channels and the temporal chain 12, and a decoder's
    accuracy rises with channel count independently of anatomy. So each contrast
    is run twice: once at full size (central ADVANTAGED, so temporal winning is
    a fortiori evidence) and once with the central strip subsampled to 12 by
    even spacing through the ROI, which removes the imbalance entirely.
    """
    from sklearn.model_selection import StratifiedKFold

    subs = np.array([t.subject for t in bundle.trials])
    y = np.array([t.label for t in bundle.trials])
    central_idx = [BCIC_CHANNELS.index(c) for c in CENTRAL_STRIP]
    temporal_idx = [BCIC_CHANNELS.index(c) for c in TEMPORAL_CHAIN]
    # Even spacing, not a random draw: reproducible without carrying a seed, and
    # it keeps the subsample spread across the strip rather than clumped.
    keep = np.linspace(0, len(central_idx) - 1, len(temporal_idx)).round().astype(int)
    central_matched = [central_idx[i] for i in np.unique(keep)]

    rois = {"central": central_idx, "temporal": temporal_idx,
            "central_matched": central_matched}
    out: Dict[str, Dict] = {}
    for band_name, band in BANDS.items():
        F_all = bandpower_features(bundle.X, SFREQ, WINDOW_S[0], WINDOW_S, [band])
        for roi_name, idx in rois.items():
            F = F_all[:, idx]
            accs = []
            for s in sorted(set(subs)):
                m = np.flatnonzero(subs == s)
                ys = y[m]
                fold_acc = []
                for tr, te in StratifiedKFold(
                        n_splits=5, shuffle=True, random_state=seed).split(F[m], ys):
                    clf = make_classifier(seed).fit(F[m][tr], ys[tr])
                    fold_acc.append(float((clf.predict(F[m][te]) == ys[te]).mean()))
                accs.append(float(np.mean(fold_acc)))
            out[f"{band_name}_{roi_name}"] = {
                "band_hz": list(band), "roi": roi_name, "n_channels": len(idx),
                "accuracy": float(np.mean(accs)), "per_subject": accs}
    return out


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    from scipy.stats import wilcoxon

    bundle = load_cache(CACHE, load_X=True)
    if bundle.X.shape[1] != len(BCIC_CHANNELS):
        raise SystemExit(f"cache has {bundle.X.shape[1]} channels, registry has "
                         f"{len(BCIC_CHANNELS)}")
    print(f"cache={CACHE}  X={bundle.X.shape}  subjects={len(bundle.subject_order)}")
    th = channel_theta()

    results: Dict[str, Dict] = {}
    for name, band in BANDS.items():
        maps = per_subject_maps(bundle, band, seed=a.seed)
        subs = sorted(maps)
        M = np.array([maps[s] for s in subs])
        cons = map_consistency(M)
        thetas = np.array([weighted_mean_theta(maps[s]) for s in subs])
        temporal = np.array([roi_mass(maps[s])["temporal"] for s in subs])
        central = np.array([roi_mass(maps[s])["central"] for s in subs])
        results[name] = {
            "band_hz": list(band), "subjects": subs,
            "consistency": cons,
            "mean_theta_per_subject": thetas.tolist(),
            "temporal_frac_per_subject": temporal.tolist(),
            "central_frac_per_subject": central.tolist(),
            "group_map": M.mean(0).tolist(),
        }
        print(f"\n{name} Hz")
        print(f"  map consistency across {len(subs)} subjects: {cons:+.3f}"
              f"   {'OK' if cons >= CONSISTENCY_FLOOR else 'BELOW FLOOR — do not interpret location'}")
        print(f"  weighted mean theta : {thetas.mean():6.2f} deg  (SD {thetas.std(ddof=1):.2f})")
        print(f"  temporal-chain mass : {100*temporal.mean():6.2f} %   "
              f"(that ROI is {100*len(TEMPORAL_CHAIN)/64:.1f} % of channels)")
        print(f"  central-strip mass  : {100*central.mean():6.2f} %   "
              f"(that ROI is {100*len(CENTRAL_STRIP)/64:.1f} % of channels)")
        top = np.argsort(M.mean(0))[::-1][:6]
        print(f"  strongest channels  : "
              + ", ".join(f"{BCIC_CHANNELS[i]}({th[BCIC_CHANNELS[i]]:.0f}deg)" for i in top))

    # ── the paired comparison, 62-100 against 8-30 ──────────────────────────
    print(f"\n{'=' * 70}\nPAIRED COMPARISON, 62-100 Hz vs 8-30 Hz, across subjects\n{'=' * 70}")
    hi, lo = results["62-100"], results["8-30"]
    gate = min(hi["consistency"], lo["consistency"]) >= CONSISTENCY_FLOOR
    print(f"  consistency gate: {'PASS' if gate else 'FAIL'} "
          f"(floor {CONSISTENCY_FLOOR})")

    comp = {}
    for key, label, higher_means in (
            ("mean_theta_per_subject", "weighted mean theta (deg)", "more peripheral"),
            ("temporal_frac_per_subject", "temporal-chain mass", "more peripheral"),
            ("central_frac_per_subject", "central-strip mass", "more central")):
        h, l = np.array(hi[key]), np.array(lo[key])
        d = h - l
        p = float(wilcoxon(h, l).pvalue) if np.any(d != 0) else float("nan")
        comp[key] = {"hi_mean": float(h.mean()), "lo_mean": float(l.mean()),
                     "delta_mean": float(d.mean()),
                     "n_subjects_higher": int((d > 0).sum()), "wilcoxon_p": p}
        print(f"\n  {label}")
        print(f"    8-30 Hz {l.mean():8.3f}   62-100 Hz {h.mean():8.3f}   "
              f"delta {d.mean():+.3f}")
        print(f"    higher at 62-100 in {int((d > 0).sum())}/{len(d)} subjects, "
              f"Wilcoxon p = {p:.5f}   (higher = {higher_means})")

    # ── verdict, by the rule fixed in the docstring ─────────────────────────
    th_c = comp["mean_theta_per_subject"]
    tm_c = comp["temporal_frac_per_subject"]
    sig = 0.05
    if not gate:
        verdict = "AMBIGUOUS (consistency gate failed)"
    elif th_c["delta_mean"] > 0 and th_c["wilcoxon_p"] < sig and tm_c["delta_mean"] > 0:
        verdict = "MUSCULAR CONFIRMED"
    elif th_c["delta_mean"] < 0 and th_c["wilcoxon_p"] < sig:
        verdict = "MUSCULAR REFUTED — high-band mass is CENTRAL (tripwire event)"
    else:
        verdict = "AMBIGUOUS (no significant spatial separation)"
    print(f"\n{'=' * 70}\nWEIGHT-MAP VERDICT: {verdict}\n{'=' * 70}")

    # ── the ablation, the project's established spatial instrument ──────────
    print(f"\n{'=' * 70}\nROI ABLATION — decode from one region only\n{'=' * 70}")
    abl = roi_ablation(bundle, seed=a.seed)
    print(f"  {'cell':<26}{'ch':>4}{'acc':>9}   (chance 0.200)")
    for k in sorted(abl):
        v = abl[k]
        print(f"  {k:<26}{v['n_channels']:>4}{v['accuracy']:>9.4f}")

    print("\n  central vs temporal, paired across subjects:")
    abl_cmp = {}
    for band_name in BANDS:
        for cen in ("central", "central_matched"):
            c = np.array(abl[f"{band_name}_{cen}"]["per_subject"])
            t = np.array(abl[f"{band_name}_temporal"]["per_subject"])
            d = t - c
            p = float(wilcoxon(t, c).pvalue) if np.any(d != 0) else float("nan")
            abl_cmp[f"{band_name}_temporal_minus_{cen}"] = {
                "delta_mean": float(d.mean()),
                "n_subjects_temporal_higher": int((d > 0).sum()),
                "wilcoxon_p": p}
            print(f"    {band_name:>7} Hz  temporal - {cen:<16} "
                  f"{d.mean():+.4f}  ({int((d > 0).sum())}/{len(d)} subj, p={p:.5f})")

    out = {"cache": CACHE, "cache_sha256": bundle.cache_sha256,
           "seed": a.seed, "omp_num_threads": a.omp,
           "consistency_floor": CONSISTENCY_FLOOR,
           "channels": list(BCIC_CHANNELS),
           "central_strip": list(CENTRAL_STRIP),
           "temporal_chain": list(TEMPORAL_CHAIN),
           "theta_deg": {c: th[c] for c in BCIC_CHANNELS},
           "bands": results, "comparison": comp,
           "weight_map_verdict": verdict,
           "roi_ablation": abl, "roi_ablation_comparison": abl_cmp}
    p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--out", default="result_logs/bcic2020_spatial.json")
    raise SystemExit(main(ap.parse_args()))
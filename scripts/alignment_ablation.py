#!/usr/bin/env python3
"""
S3 — does subject-level alignment rescue cross-subject decoding?

THE QUESTION THIS STAGE EXISTS TO SETTLE
----------------------------------------
The project's headline is a CROSS-SUBJECT NULL, replicated on three corpora and
corroborated by the field's own 2026 benchmarks. It has been claimed without
ever running the standard method for defeating it: Euclidean Alignment
(He & Wu 2020), which `docs/RESCUE_PLAN_v2.md` §3.1 calls "the largest single
omission" and expects to buy 5-10 points cross-subject where signal exists.

A null asserted without applying the technique designed to break it is not
defensible, and it is the first thing a reviewer asks. This settles it either
way.

EXPECTED OUTCOME, RECORDED BEFORE THE RUN
------------------------------------------
`RESCUE_PLAN_v2` §3.1 predicts 5-10 points where signal exists; §7 predicts 2-5
points on our 4-class tasks, staying below threshold. Writing that here, before
running, is what stops a null being reinterpreted afterwards as a bug and stops
a positive being accepted without the audit PROTOCOL.md requires.

THE DESIGN POINT THE ORIGINAL S3 PROMPT PREDATES
------------------------------------------------
`docs/ANALYSIS_PLAN.md` S3 was written before S2 C8, S17 and S18 found
three muscular verdicts. It says a 4-class LOSO cell above 0.40 trips the
tripwire and to stop and audit. Necessary, no longer sufficient:

    IF ANY ALIGNMENT CELL LIFTS CROSS-SUBJECT ACCURACY ABOVE THRESHOLD,
    BAND-SPLIT IT BEFORE BELIEVING IT.

A lift concentrated at 30-45 Hz or above means alignment has aligned MUSCLE
across subjects, not speech. That is a real possibility rather than a
formality: every subject's articulatory EMG shares a broad spectral profile even
though its spatial pattern differs, and whitening the spatial covariance is
exactly the operation that could make those profiles line up. `--band_split`
runs it automatically on any cell that clears its threshold.

PROTOCOL
--------
LOSO only. Within-subject alignment is meaningless — there is no second subject
to align to — and S16 showed EEGNet has no demonstrated within-subject
detection floor at these trial counts anyway.

Band-power is the primary decoder (S16: floor ~0.54 uV under both protocols,
reliable across three seeds); EEGNet at F1=16/D=4 is the comparator (floor
2.16 uV LOSO, none within-subject).

Usage
-----
    python scripts/alignment_ablation.py --decoder bandpower
    python scripts/alignment_ablation.py --decoder bandpower --band_split
    python scripts/alignment_ablation.py --decoder eegnet --datasets bcic2020
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                              # noqa: E402
from src.eval import protocols as P                                     # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset   # noqa: E402
from src.eval.stats import binom_sig_threshold, group_test              # noqa: E402
from src.models.bandpower import bandpower_features, make_classifier    # noqa: E402
from src.preprocessing.alignment import (                               # noqa: E402
    ALIGNMENT_MODES, align_by_subject, alignment_uses_target_unlabelled,
)
from src.utils.result_logger import ResultLogger                        # noqa: E402

# Per-dataset config. `tmin_s` is the absolute epoch time of sample 0 and is NOT
# always zero — ds003626's action cache starts at 1.0 s — so it is carried
# explicitly rather than assumed, which is how a band-power window silently
# lands on the wrong 2.5 seconds.
DATASETS: Dict[str, Dict] = {
    "bcic2020": {
        "cache": "bcic2020_imagined5_128.0hz_1.0-45.0",
        "task": "5class_imagined_phrase", "dataset": "bcic2020",
        "tmin_s": 0.0, "window_s": (0.0, 3.10546875), "channels": None,
        "note": "15 subjects, 5 imagined phrases, 80 trials/class/subject",
    },
    "inner_speech": {
        "cache": "inner_speech_c1_action_128.0hz_1.0-45.0",
        "task": "4class_action", "dataset": "inner_speech",
        "tmin_s": 1.0, "window_s": (1.0, 3.5), "channels": None,
        "note": "ds003626 INNER (c1 is inner, S0-PRE-A), 10 subjects",
    },
    "karaone": {
        "cache": "karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0",
        "task": "4class_imagined", "dataset": "karaone",
        "tmin_s": 0.0, "window_s": (0.0, 5.0), "channels": "scalp",
        "note": "KaraOne imagined words, 14 subjects. Channels MUST be scalp "
                "with re-referencing: J2 found the EMG channel carries 98.3% of "
                "the above-chance accuracy on Route B and the 68-channel CAR "
                "spread it into every stored scalp value",
    },
}

SFREQ = 128.0
PLATEAU = [(8.0, 30.0)]
# The band split fired on any cell that clears threshold, per the design point
# in the module docstring.
SPLIT_BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 20.0),
               (20.0, 30.0), (30.0, 45.0)]


def _load(name: str):
    d = DATASETS[name]
    b = load_cache(d["cache"], load_X=True)
    X = b.X
    if d["channels"] == "scalp":
        from src.preprocessing.channels import select_channels
        X, _ = select_channels(X, "scalp", rereference=True)
    return b, X, d


def run_cell(name: str, align: str, decoder: str, a, bands=None,
             tag: str = "") -> Dict:
    from sklearn.preprocessing import LabelEncoder

    b, X, d = _load(name)
    subs = [t.subject for t in b.trials]
    y = LabelEncoder().fit_transform(b.y)
    n_classes = len(np.unique(y))
    bands = bands or PLATEAU
    key = f"{name}_{decoder}_{align}{tag}"
    print(f"\n{'=' * 72}\n{key}\n{'=' * 72}", flush=True)
    t0 = time.time()

    Xa = align_by_subject(X, subs, align)
    uses_target = alignment_uses_target_unlabelled(align)

    notes = (f"S3 alignment ablation: {d['note']}. align={align}, LOSO. "
             f"Alignment is fitted PER SUBJECT from that subject's own trials "
             f"with no shared reference matrix, and is label-free; where it "
             f"reads the target subject's unlabelled trials that is recorded in "
             f"uses_target_unlabelled (PROTOCOL.md invariant 3). "
             f"Prediction recorded before the run: RESCUE_PLAN_v2 3.1 expects "
             f"5-10 points where signal exists, 7 expects 2-5 on 4-class tasks "
             f"and below threshold. IF THIS CELL CLEARS ITS THRESHOLD IT MUST BE "
             f"BAND-SPLIT before it is believed — a lift at 30-45 Hz or above "
             f"means alignment aligned muscle, not speech.")

    logger = ResultLogger(
        model="bandpower_lr" if decoder == "bandpower" else "eegnet",
        dataset=d["dataset"], protocol="LOSO", task=d["task"],
        task_name=f"S3_{key}",
        class_names=list(b.manifest.get("class_names", {}).keys()),
        config={"align": align, "decoder": decoder, "cache": d["cache"],
                "n_channels": int(Xa.shape[1]), "channels": d["channels"] or "all",
                "feature_bands_hz": [list(x) for x in bands],
                "tmin": d["window_s"][0], "tmax": d["window_s"][1],
                "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
                "seed": a.seed, "omp_num_threads": a.omp},
        seed=a.seed, device="cpu",
        val_source="none — band-power performs no model selection; fitted once "
                   "on the training rows and scored once on test",
        cache=d["cache"], cache_sha256=b.cache_sha256,
        alignment_mode=align, normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=uses_target, notes=notes)

    F = bandpower_features(Xa, SFREQ, d["tmin_s"], d["window_s"], bands)
    by: "OrderedDict[str, Dict]" = OrderedDict()
    for tr, va, te, meta in P.loso(b.trials, seed=a.seed, val_frac=0.2):
        tr = np.concatenate([tr, va])
        assert_split_valid(subset(b.trials, tr), [], subset(b.trials, te),
                           P.LOSO, require_val=False)
        h = split_hash(subset(b.trials, tr), [], subset(b.trials, te))
        clf = make_classifier(a.seed).fit(F[tr], y[tr])
        r = by.setdefault(meta["test_subject"],
                          {"t": [], "p": [], "h": [], "n": 0})
        r["t"].append(y[te]); r["p"].append(clf.predict(F[te]))
        r["h"].append(h); r["n"] += len(tr)

    accs = []
    for s, r in by.items():
        m = logger.add_fold(s, np.concatenate(r["t"]), np.concatenate(r["p"]),
                            split_hash=r["h"][0], n_train=r["n"], n_val=0)
        accs.append(m["accuracy"])
    logger.write()

    n_per = int(np.mean([f["n_test"] for f in logger.folds]))
    thr = binom_sig_threshold(n_per, n_classes)
    g = group_test(accs, 1.0 / n_classes)
    acc = float(np.mean(accs))
    above = sum(1 for x in accs if x >= thr)
    clears = acc >= thr and g["wilcoxon_p"] < 0.05
    print(f"  -> {key}: acc={acc:.4f}  thr={thr:.3f}  {above}/{len(accs)}  "
          f"p={g['wilcoxon_p']:.4f}  {'CLEARS THRESHOLD' if clears else ''}"
          f"  ({time.time() - t0:.0f} s)", flush=True)

    return {"key": key, "dataset": name, "align": align, "decoder": decoder,
            "is_band_split": bool(tag),
            "bands": [list(x) for x in bands], "run_id": logger.run_id,
            "accuracy": acc, "per_subject": [float(x) for x in accs],
            "n_classes": n_classes, "chance": 1.0 / n_classes,
            "threshold": float(thr), "n_above": above,
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95": [float(g["ci95_lo"]), float(g["ci95_hi"])],
            "clears_threshold": bool(clears),
            "uses_target_unlabelled": uses_target,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))

    names = list(DATASETS) if a.datasets == "all" else a.datasets.split(",")
    modes = list(ALIGNMENT_MODES) if a.align == "all" else a.align.split(",")
    out_p = Path(a.out)
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text(encoding="utf-8"))
    done = {r["key"] for r in results}

    for name in names:
        for align in modes:
            key = f"{name}_{a.decoder}_{align}"
            if key in done:
                print(f"skip {key} (already done)"); continue
            r = run_cell(name, align, a.decoder, a)
            results.append(r)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")

            # The design point: a cell that clears threshold gets band-split
            # immediately, before anyone can quote it.
            if r["clears_threshold"] and a.band_split:
                print(f"\n  !! {key} CLEARS ITS THRESHOLD — band-splitting it "
                      f"before it may be believed", flush=True)
                for lo, hi in SPLIT_BANDS:
                    bk = f"{key}_band{lo:g}-{hi:g}"
                    if bk in done:
                        continue
                    rb = run_cell(name, align, a.decoder, a, bands=[(lo, hi)],
                                  tag=f"_band{lo:g}-{hi:g}")
                    results.append(rb)
                    out_p.write_text(json.dumps(results, indent=1),
                                     encoding="utf-8")

    print(f"\nwrote {out_p}  ({len(results)} cells)")
    cleared = [r for r in results if r.get("clears_threshold")]
    if cleared:
        print(f"\n{len(cleared)} cell(s) cleared threshold: "
              f"{[r['key'] for r in cleared]}")
        print("Per PROTOCOL.md these are not quotable until band-split and, if "
              "still standing, verified by scripts/verify_breakthrough.py (S2B).")
    else:
        print("\nNo cell cleared its per-subject significance threshold.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", default="bandpower", choices=["bandpower"],
                    help="EEGNet comparator runs via scripts/train.py --align")
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--align", default="all")
    ap.add_argument("--band_split", action="store_true", default=True)
    ap.add_argument("--no_band_split", dest="band_split", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--out", default="result_logs/alignment_ablation_cells.json")
    ap.add_argument("--fresh", action="store_true")
    raise SystemExit(main(ap.parse_args()))
#!/usr/bin/env python3
"""
Two diagnostics on BCIC2020-3, run to answer questions rather than to report a
decoding number.

A. HOW BIG IS THE CONCATENATION LEAK?
   The dataset's "continuous" recordings are concatenated epochs with zero
   inter-trial signal, so filtering before cutting mixes each trial with its
   neighbour. `src/dataio/bcic2020_loader.py` therefore filters per trial. This
   measures what the other choice would have cost: the same decoding cell, the
   same splits, the same features, run on both.

   Two numbers come out. The accuracy inflation is the one that matters for a
   reported result; the fraction of a trial's variance explained by its
   neighbour is the mechanism.

B. WHICH PHRASES DOES IT ACTUALLY SEPARATE?
   "Which signal is responsible for one word rather than another" is not
   answered by inspecting a waveform -- the decoder sees 64 log-power numbers
   per trial and finds whatever differs. It IS answered by the confusion
   structure: if the 62-100 Hz cell is articulatory muscle, the phrases should
   separate by how much articulation they involve, and the confusions should
   fall along that axis rather than along a phonological one.

       Hello (2 syll) · Help me (2) · Stop (1) · Thank you (2) · Yes (1)

   A muscular account predicts the 1-syllable phrases (Stop, Yes) separate from
   the 2-syllable ones, and that per-class accuracy tracks articulatory extent.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                            # noqa: E402
from src.dataio.bcic2020_loader import N_SAMPLES_PER_TRIAL, load_bcic_run  # noqa: E402
from src.eval import protocols as P                                   # noqa: E402
from src.models.bandpower import bandpower_features, make_classifier   # noqa: E402

RAW = PROJECT_ROOT / "data" / "raw" / "bcic2020_3"
WINDOW_S = (0.0, 3.10546875)
SYLLABLES = {"Hello": 2, "Help me": 2, "Stop": 1, "Thank you": 2, "Yes": 1}


def _score(F, y, trials, seed=42):
    """Within-subject 5-fold, band-power LR. Returns (mean acc, y_true, y_pred)."""
    accs, T, Pd = [], [], []
    by = OrderedDict()
    for tr, va, te, meta in P.within_subject_kfold(trials, seed=seed, k=5,
                                                   val_frac=0.2):
        tr = np.concatenate([tr, va])
        clf = make_classifier(seed)
        clf.fit(F[tr], y[tr])
        p = clf.predict(F[te])
        r = by.setdefault(meta["test_subject"], {"t": [], "p": []})
        r["t"].append(y[te]); r["p"].append(p)
    for sub, r in by.items():
        t, p = np.concatenate(r["t"]), np.concatenate(r["p"])
        accs.append(float((t == p).mean())); T.append(t); Pd.append(p)
    return float(np.mean(accs)), np.concatenate(T), np.concatenate(Pd)


def part_a(a):
    print("=" * 74)
    print("A. THE CONCATENATION LEAK, MEASURED")
    print("=" * 74)

    subs = [f"{i:02d}" for i in range(1, a.n_subjects + 1)]
    Xp, Xc, ys, trs = [], [], [], []
    for s in subs:
        rp = load_bcic_run(RAW, s, "00", sfreq_target=None, filter_mode="per_trial")
        rc = load_bcic_run(RAW, s, "00", sfreq_target=None, filter_mode="continuous")
        Xp.append(rp.X); Xc.append(rc.X); ys.append(rp.y)
    Xp, Xc, y = np.concatenate(Xp), np.concatenate(Xc), np.concatenate(ys)

    # Mechanism: how much of a trial's content is its neighbour's, once the
    # filter has run across the boundary? Compare each trial to the PREVIOUS
    # trial's raw content, before and after continuous filtering.
    def neighbour_corr(X):
        # correlation between trial i's first 0.5 s and trial i-1's last 0.5 s
        k = int(0.5 * 256)
        head = X[1:, :, :k].reshape(len(X) - 1, -1)
        tail = X[:-1, :, -k:].reshape(len(X) - 1, -1)
        head = head - head.mean(1, keepdims=True)
        tail = tail - tail.mean(1, keepdims=True)
        num = (head * tail).sum(1)
        den = np.linalg.norm(head, axis=1) * np.linalg.norm(tail, axis=1) + 1e-30
        return float(np.mean(np.abs(num / den)))

    print(f"  |correlation| between a trial's first 0.5 s and its predecessor's "
          f"last 0.5 s:")
    print(f"     per-trial filtering : {neighbour_corr(Xp):.4f}")
    print(f"     continuous filtering: {neighbour_corr(Xc):.4f}   <- the bleed")

    # Consequence: the same decoding cell under both.
    trials = load_cache("bcic2020_imagined5_128.0hz_1.0-45.0",
                        load_X=False).trials
    trials = [t for t in trials
              if t.subject in {f"sub-{s}" for s in subs} and t.session == "0"]
    from sklearn.preprocessing import LabelEncoder
    yy = LabelEncoder().fit_transform(y)
    out = {}
    for name, X in (("per_trial", Xp), ("continuous", Xc)):
        F = bandpower_features(X, 256.0, WINDOW_S[0], WINDOW_S, [(8.0, 30.0)])
        acc, _, _ = _score(F, yy, trials)
        out[name] = acc
        print(f"  within-subject 5-fold, 8-30 Hz, {name:<11}: {acc:.4f}")
    print(f"  INFLATION from filtering across trial boundaries: "
          f"{out['continuous'] - out['per_trial']:+.4f}")
    print()


def part_b(a):
    print("=" * 74)
    print("B. WHICH PHRASES SEPARATE, AND ALONG WHAT AXIS")
    print("=" * 74)
    from sklearn.preprocessing import LabelEncoder

    b = load_cache("bcic2020_imagined5_256.0hz_1.0-100.0", load_X=True)
    le = LabelEncoder().fit(b.y)
    y = le.transform(b.y)
    names = [t.prompt for t in b.trials]
    code2name = {}
    for c, n in zip(y, names):
        code2name[c] = n
    classes = [code2name[i] for i in range(len(code2name))]

    for label, band in (("62-100 Hz (the muscular cell)", (62.0, 100.0)),
                        ("8-30 Hz (the mu/beta cell)", (8.0, 30.0))):
        F = bandpower_features(b.X, 256.0, WINDOW_S[0], WINDOW_S, [band])
        acc, t, p = _score(F, y, b.trials)
        print(f"\n  {label}   overall {acc:.4f}")
        cm = np.zeros((len(classes), len(classes)), dtype=int)
        for a_, b_ in zip(t, p):
            cm[a_, b_] += 1
        rec = cm.diagonal() / cm.sum(1)
        hdr = "true/pred"
        print(f"    {hdr:<12}" + "".join(f"{c[:9]:>10}" for c in classes)
              + f"{'recall':>9}{'syll':>6}")
        for i, c in enumerate(classes):
            print(f"    {c:<12}" + "".join(f"{v:>10}" for v in cm[i])
                  + f"{rec[i]:>9.3f}{SYLLABLES[c]:>6}")
        one = [i for i, c in enumerate(classes) if SYLLABLES[c] == 1]
        two = [i for i, c in enumerate(classes) if SYLLABLES[c] == 2]
        # Does the decoder confuse within syllable-count groups more than across?
        within = cm[np.ix_(one, one)].sum() + cm[np.ix_(two, two)].sum()
        print(f"    mass inside the same syllable-count group: "
              f"{100 * within / cm.sum():.1f}%   (chance for this partition: "
              f"{100 * (len(one) ** 2 + len(two) ** 2) / len(classes) ** 2:.1f}%)")
        print(f"    mean recall  1-syllable {rec[one].mean():.3f}   "
              f"2-syllable {rec[two].mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_subjects", type=int, default=5,
                    help="subjects for part A (it loads each run twice)")
    ap.add_argument("--part", default="both", choices=["both", "a", "b"])
    a = ap.parse_args()
    if a.part in ("both", "a"):
        part_a(a)
    if a.part in ("both", "b"):
        part_b(a)

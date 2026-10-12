#!/usr/bin/env python3
"""
KaraOne trial-segment diagnostic. Read-only: builds nothing, trains nothing.

Two questions, both raised while choosing the analysis window for the spoken
cache (2026-07-31):

  Q1  What is each segment in epoch_inds.mat, and how long is it?
      src/dataio/karaone_to_bids.py treats speaking_inds as alternating
      [pre-thinking, post-thinking] pairs and exports the PRE-thinking entry as
      the "spoken" event. The published protocol (Zhao & Rudzicz 2015) runs
      rest -> stimulus presentation -> imagined speech -> speaking, which would
      make the pre-thinking segment the STIMULUS, not overt production. Segment
      duration is the discriminator: a scripted stimulus is fixed-length, a
      self-paced utterance is not.

  Q2  Does any channel's DC level encode which segment you are in?
      A channel like that is a label leak for any segment-vs-segment contrast,
      and Route B (clearing vs thinking, 0.88-0.96 LOSO) is exactly such a
      contrast.

Usage
-----
    python scripts/karaone_segment_diagnostic.py
    python scripts/karaone_segment_diagnostic.py --subjects MM05 MM12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BIDS = PROJECT_ROOT / "data" / "bids" / "karaone"
RAW = PROJECT_ROOT / "data" / "raw" / "karaone"
SEG_ORDER = ("clearing", "pre", "thinking", "post")


def _bounds(cell) -> tuple[int, int]:
    a = np.asarray(cell).squeeze()
    return int(a.flat[0]), int(a.flat[-1])


def segments(mat_path: Path) -> dict[str, np.ndarray]:
    """The four segments of every trial, as (start, end) sample pairs."""
    m = loadmat(str(mat_path))
    ti, si, ci = m["thinking_inds"], m["speaking_inds"], m["clearing_inds"]
    n = ti.shape[1]
    return {
        "clearing": np.array([_bounds(ci[0, i]) for i in range(n)]),
        "pre": np.array([_bounds(si[0, 2 * i]) for i in range(n)]),
        "thinking": np.array([_bounds(ti[0, i]) for i in range(n)]),
        "post": np.array([_bounds(si[0, 2 * i + 1]) for i in range(n)]),
    }


def q1_durations(subs: list[tuple[str, Path]], sf: float = 1000.0) -> None:
    print("\nQ1 — SEGMENT DURATIONS (s). A fixed-length segment is scripted; a")
    print("     variable-length one is self-paced.\n")
    print(f"{'sub':6s} {'n':>4s}" + "".join(f"{s:>26s}" for s in SEG_ORDER))
    print(f"{'':6s} {'':>4s}" + "".join(f"{'med [min - max]':>26s}" for _ in SEG_ORDER))
    spread = {s: [] for s in SEG_ORDER}
    for sub, mp in subs:
        segs = segments(mp)
        cells = []
        for s in SEG_ORDER:
            d = (segs[s][:, 1] - segs[s][:, 0]) / sf
            spread[s].append(d.max() - d.min())
            cells.append(f"{np.median(d):7.3f} [{d.min():5.2f} -{d.max():7.2f}]")
        print(f"{sub:6s} {len(segs['pre']):4d}" + "".join(f"{c:>26s}" for c in cells))
    print("\n  median within-subject spread (max-min duration):")
    for s in SEG_ORDER:
        print(f"    {s:9s} {np.median(spread[s]):7.3f} s")


def q2_state_marker(subs: list[tuple[str, Path]]) -> None:
    import mne
    mne.set_log_level("ERROR")

    print("\n\nQ2 — DOES ANY CHANNEL'S DC LEVEL ENCODE THE SEGMENT?")
    print("     Separation = |mean(thinking) - mean(clearing)| in units of the")
    print("     across-trial SD of clearing. A physiological channel scores ~0.1.\n")
    for sub, mp in subs:
        vhdr = BIDS / f"sub-{sub}/eeg/sub-{sub}_task-speech_run-01_eeg.vhdr"
        if not vhdr.exists():
            print(f"  {sub}: no BIDS recording — skipped")
            continue
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
        X, names = raw.get_data(), raw.ch_names
        segs = segments(mp)
        per = {s: [] for s in SEG_ORDER}
        for i in range(min(len(segs["pre"]), 40)):
            for s in SEG_ORDER:
                a, b = int(segs[s][i, 0]), min(int(segs[s][i, 1]), X.shape[1])
                if b - a > 100:
                    per[s].append(X[:, a:b].mean(axis=1))
        med = {s: np.median(np.stack(v), axis=0) for s, v in per.items()}
        sd = np.std(np.stack(per["clearing"]), axis=0) + 1e-20
        sep = np.abs(med["thinking"] - med["clearing"]) / sd
        worst = int(np.argmax(sep))
        scalp = [sep[i] for i, n in enumerate(names)
                 if n not in ("EMG", "EKG", "VEO", "HEO", "Trigger")]
        print(f"  {sub}: worst channel {names[worst]:8s} sep={sep[worst]:8.1f} SD   "
              f"(median scalp channel {np.median(scalp):.2f} SD)")
        print(f"           DC level per segment: " + "  ".join(
            f"{s}={med[s][worst]:.4e}" for s in SEG_ORDER))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--skip_q2", action="store_true",
                    help="skip the channel scan (it loads full raw recordings)")
    args = ap.parse_args(argv)

    found = sorted(RAW.rglob("epoch_inds.mat"))
    subs = [(p.parent.name, p) for p in found]
    if args.subjects:
        subs = [s for s in subs if s[0] in set(args.subjects)]
    if not subs:
        raise SystemExit(
            f"No epoch_inds.mat under {RAW}. Only subjects with LOCAL raw data "
            f"can be diagnosed; the BIDS export carries the pre-thinking onset "
            f"but not the post-thinking one.")
    print(f"KaraOne segment diagnostic — {len(subs)} subject(s) with local raw: "
          f"{', '.join(s for s, _ in subs)}")

    q1_durations(subs)
    if not args.skip_q2:
        q2_state_marker(subs)


if __name__ == "__main__":
    main()

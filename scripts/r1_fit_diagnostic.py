#!/usr/bin/env python3
"""
Why is EEGNet-on-power ALSO at chance? The fit check that names the failure.

R1's primary sweep found unmodified EEGNet at chance on log 8-30 Hz power input
at every k, both protocols — on trials where the identical injected effect is
0.89 linearly separable AT THE MODEL'S INPUT (plateau-windowed mean of the
z-scored representation, measured by the smoke probe). So the ELU -> AvgPool
account of the blindness is incomplete: with a positive-valued power input the
pooled mean does carry amplitude, and EEGNet still does not use it.

This script separates the two remaining families of explanation, exactly as
S2-SYN's check C did for voltage input:

    CANNOT FIT   train accuracy stays at chance on its own training set
                 -> the failure is representational/optimizational: the
                 architecture + optimizer cannot express or reach a solution
                 that reads the feature, even with the answer in front of it.
    CANNOT GENERALIZE   train accuracy rises, test stays at chance
                 -> the failure is statistical: the feature is learnable but
                 the solution found does not transfer even within subject.

Two fits, k=0.8 power input, pinned config (epochs=100, lr 1e-3, batch 32):
  D1  one subject (~160 train trials)  — mirrors S2-SYN check C on voltage,
      which found train accuracy flat at 0.25-0.31 and loss pinned at ln(4).
  D2  pooled across all 10 subjects (~1790 train trials, stratified 80/20) —
      rules trial count in or out; LOSO's 2000-trial training sets returned
      chance TEST accuracy, but no one has looked at its TRAIN accuracy.

Not a decoding result under a protocol, so no run JSON; the record is
result_logs/r1_fit_diagnostic.json, quoted by scripts/make_r1_report.py.

    python scripts/r1_fit_diagnostic.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                       # noqa: E402
from scripts.synthetic_floor import CACHE, DROP_EMG_FLAGGED, SFREQ, TMIN_S  # noqa: E402
from scripts.train import _loader, get_device, set_seed, zscore  # noqa: E402
from src.preprocessing.channel_rois import BIOSEMI128_ORDER      # noqa: E402
from src.preprocessing.spectral_input import log_power_representation  # noqa: E402
from src.synthetic.injection import InjectionConfig, inject      # noqa: E402

OUT = PROJECT_ROOT / "result_logs" / "r1_fit_diagnostic.json"
K = 0.8


def fit_curve(X, y, tr, te, tag: str, epochs: int = 100):
    import torch
    import torch.nn as nn
    from src.models.eegnet import EEGNet

    set_seed(42)
    dev = get_device()
    tl = _loader(zscore(X[tr]), y[tr], 32, True)
    el = _loader(zscore(X[te]), y[te], 32, False)
    model = EEGNet(4, X.shape[1], X.shape[2], F1=8, D=2, kern_length=64,
                   dropout=0.3).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def acc(loader):
        model.eval()
        c = n = 0
        with torch.no_grad():
            for Xb, yb in loader:
                c += (model(Xb.to(dev)).argmax(1).cpu() == yb).sum().item()
                n += len(yb)
        return c / n

    curve = []
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for Xb, yb in tl:
            opt.zero_grad()
            loss = crit(model(Xb.to(dev)), yb.to(dev))
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        if ep % 10 == 0 or ep <= 3:
            row = {"epoch": ep, "mean_loss": float(np.mean(losses)),
                   "train_acc": acc(tl), "test_acc": acc(el)}
            curve.append(row)
            print(f"  [{tag}] epoch {ep:3d}  loss {row['mean_loss']:.3f}  "
                  f"train {row['train_acc']:.3f}  test {row['test_acc']:.3f}",
                  flush=True)
    return {"tag": tag, "n_train": int(len(tr)), "n_test": int(len(te)),
            "chance_loss": float(np.log(4)), "curve": curve,
            "final_train_acc": curve[-1]["train_acc"],
            "final_test_acc": curve[-1]["test_acc"]}


def main():
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder

    t0 = time.time()
    b = load_cache(CACHE, load_X=True, drop_emg_flagged=DROP_EMG_FLAGGED)
    y = LabelEncoder().fit_transform(b.y)
    subs = np.array([t.subject for t in b.trials])

    Xv, _ = inject(b.X, y, subs, InjectionConfig(k=K), sfreq=SFREQ,
                   tmin_s=TMIN_S, ch_names=BIOSEMI128_ORDER)
    P = log_power_representation(Xv, SFREQ)
    print(f"k={K} injected + transformed ({time.time() - t0:.0f} s)")

    out = {"cache": CACHE, "cache_sha256": b.cache_sha256, "k": K,
           "input": "log short-time 8-30 Hz power "
                    "(src/preprocessing/spectral_input.py), then the "
                    "trainer's per-trial per-channel z-score",
           "config": "pinned: epochs=100, batch 32, lr 1e-3, wd 1e-4, "
                     "dropout 0.3, seed 42"}

    # D1 — one subject, mirroring S2-SYN check C on voltage.
    m = subs == "sub-01"
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=42)
                  .split(P[m], y[m]))
    idx = np.flatnonzero(m)
    out["D1_one_subject"] = fit_curve(P, y, idx[tr], idx[te], "D1 sub-01")

    # D2 — pooled over all subjects: does trial count change whether it FITS?
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=42)
                  .split(P, y))
    out["D2_pooled"] = fit_curve(P, y, tr, te, "D2 pooled")

    for d in ("D1_one_subject", "D2_pooled"):
        r = out[d]
        r["verdict"] = ("CANNOT FIT" if r["final_train_acc"] < 0.45
                        else "FITS BUT DOES NOT GENERALIZE"
                        if r["final_test_acc"] < 0.35 else "FITS AND TRANSFERS")
        print(f"{d}: train {r['final_train_acc']:.3f}, "
              f"test {r['final_test_acc']:.3f} -> {r['verdict']}")

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}  ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

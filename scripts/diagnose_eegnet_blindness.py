#!/usr/bin/env python3
"""
Why did the EEGNet sweep return chance at k=0.80?

k=0.80 injects an 80% desynchronization of 8-30 Hz power over a class-specific
central topography — ~4.3 uV peak against a measured in-band SD of 5.2 uV. The
EEGNet sweep scored 0.2373 on it, i.e. chance. Either the effect is not really
there, or the model cannot use it. This script decides which, and writes the
numbers the report quotes.

Three tests, in increasing order of how much they narrow it down.

A. IS THE EFFECT THERE?
   log 8-30 Hz band power per channel -> logistic regression, within-subject
   5-fold, on the SAME injected arrays the trainer received. If this decodes,
   the effect is present and separable and the model is what failed.

B. DOES THE TRAINER'S NORMALIZATION DESTROY IT?
   The same features, computed AFTER `scripts.train.zscore` — the exact
   per-trial per-channel z-score EEGNet is fed. docs/RESCUE_PLAN_v2.md 3.2
   predicts this step destroys relative cross-channel amplitude, which is where
   the class information lives, so it is the first suspect.

C. CAN EEGNET FIT IT AT ALL?
   One subject, k=0.80, the pinned config, reporting TRAIN accuracy and loss per
   epoch. Test accuracy is beside the point here: a model that cannot drive its
   own training accuracy up is not overfitting and is not being stopped early —
   it cannot represent the feature.

    python scripts/diagnose_eegnet_blindness.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                      # noqa: E402
from scripts.synthetic_floor import CACHE, DROP_EMG_FLAGGED, SFREQ, TMIN_S  # noqa: E402
from scripts.train import get_device, set_seed, zscore, _loader  # noqa: E402
from src.preprocessing.channel_rois import BIOSEMI128_ORDER     # noqa: E402
from src.synthetic.injection import (                           # noqa: E402
    InjectionConfig, band_component, inject,
)

OUT = PROJECT_ROOT / "result_logs" / "synthetic_floor_eegnet_blindness.json"
K_TEST = [0.0, 0.2, 0.8]
PLATEAU = (1.25, 2.50)


def bandpow(X):
    t = TMIN_S + np.arange(X.shape[2]) / SFREQ
    win = (t >= PLATEAU[0]) & (t <= PLATEAU[1])
    Xb = band_component(X, SFREQ, (8.0, 30.0))
    return np.log(np.maximum((Xb[:, :, win] ** 2).mean(axis=2), 1e-30))


def lr_within(F, y, subs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    accs = []
    for s in sorted(set(subs.tolist())):
        m = subs == s
        accs.append(float(cross_val_score(
            make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=0.1)),
            F[m], y[m], cv=StratifiedKFold(5, shuffle=True, random_state=42),
        ).mean()))
    return float(np.mean(accs)), accs


def eegnet_fit_curve(X, y, subs, subject="sub-01", epochs=100):
    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedKFold
    from src.models.eegnet import EEGNet

    m = subs == subject
    Xs, ys = X[m], y[m]
    tr, te = next(StratifiedKFold(5, shuffle=True,
                                  random_state=42).split(Xs, ys))
    set_seed(42)
    dev = get_device()
    tl = _loader(zscore(Xs[tr]), ys[tr], 32, True)
    el = _loader(zscore(Xs[te]), ys[te], 32, False)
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
            curve.append({"epoch": ep, "mean_loss": float(np.mean(losses)),
                          "train_acc": acc(tl), "test_acc": acc(el)})
    return {"subject": subject, "n_params": sum(p.numel() for p in model.parameters()),
            "n_train": int(len(tr)), "chance_loss": float(np.log(4)),
            "curve": curve}


def main():
    from sklearn.preprocessing import LabelEncoder

    b = load_cache(CACHE, load_X=True, drop_emg_flagged=DROP_EMG_FLAGGED)
    y = LabelEncoder().fit_transform(b.y)
    subs = np.array([t.subject for t in b.trials])
    out = {"cache": CACHE, "cache_sha256": b.cache_sha256,
           "feature": "log mean 8-30 Hz power, 1.25-2.50 s, per channel",
           "A_effect_present": {}, "B_after_trainer_zscore": {}}

    sd_broad = float(b.X.std())
    sd_band = float(band_component(b.X, SFREQ, (8.0, 30.0)).std())
    out["signal_scale"] = {
        "broadband_sd_uv": sd_broad * 1e6,
        "inband_8_30_sd_uv": sd_band * 1e6,
        "inband_share_of_total_power": (sd_band / sd_broad) ** 2,
    }

    for k in K_TEST:
        X, _ = inject(b.X, y, subs, InjectionConfig(k=k), sfreq=SFREQ,
                      tmin_s=TMIN_S, ch_names=BIOSEMI128_ORDER)
        mean_raw, per_raw = lr_within(bandpow(X), y, subs)
        mean_z, _ = lr_within(bandpow(zscore(X)), y, subs)
        out["A_effect_present"][f"k={k}"] = {"mean": mean_raw,
                                             "per_subject": per_raw}
        out["B_after_trainer_zscore"][f"k={k}"] = {"mean": mean_z}
        print(f"k={k:<4} band-power LR: raw {mean_raw:.4f}  "
              f"after per-channel z {mean_z:.4f}", flush=True)
        if k == 0.8:
            print("  fitting EEGNet on one subject at k=0.8 …", flush=True)
            out["C_eegnet_fit"] = eegnet_fit_curve(X, y, subs)

    c = out["C_eegnet_fit"]
    print(f"\nEEGNet ({c['n_params']} params, {c['n_train']} train trials) at k=0.8:")
    for r in c["curve"]:
        print(f"  epoch {r['epoch']:3d}  loss {r['mean_loss']:.3f}  "
              f"train_acc {r['train_acc']:.3f}  test_acc {r['test_acc']:.3f}")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

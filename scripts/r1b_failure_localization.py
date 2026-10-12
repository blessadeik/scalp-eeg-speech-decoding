#!/usr/bin/env python3
"""
R1b — locate WHERE EEGNet fails on power input.

R1 established that unmodified EEGNet cannot fit its own training set on log
8-30 Hz power input at k=0.8 (train accuracy 0.26-0.28, loss pinned at ln 4)
while the class signal is 0.89 linearly separable at its input. That is an
optimization failure, and R1's report states the mechanism as open. This
stage closes it, or reports honestly how far it got.

All cells: within-subject pooled fit check — the D2 setup from
scripts/r1_fit_diagnostic.py, reproduced exactly (stratified 80/20 over all
2,236 trials -> 1,788 train, seed 42, epochs 100, batch 32, lr 1e-3 unless
the cell varies it), k=0.8 injected arrays. These are DIAGNOSTICS: the
readout is TRAIN accuracy (can it fit?), and none of them is a decoding
result under a protocol, so none writes a run JSON. The record is
result_logs/r1b_cells.json.

STEP 0  the missing control: can EEGNet fit VOLTAGE at k=0.8 pooled?
STEP 1  instrument a power-input run: per-layer activations + gradient norms,
        first 20 epochs -> figures/fig_r1b_gradients.png
STEP 2  smoothing ablation: {none, 50 ms, 100 ms} (250 ms = R1's D2, reused)
STEP 3  single-component ablations behind the R1b flags on src/models/eegnet.py
        (defaults preserved; tests/test_eegnet_variants.py pins invariance)
STEP 4  order-of-operations: ShallowConvNet fed POWER input

Stall guard (this machine thrashed R1's multi-band cells): if any epoch takes
longer than max(180 s, 10x the median of the first three epochs), the cell is
aborted and the measured reason recorded, rather than waiting.

    python scripts/r1b_failure_localization.py            # all steps
    python scripts/r1b_failure_localization.py --cells step0_voltage
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.synthetic_floor import (                            # noqa: E402
    CACHE, DROP_EMG_FLAGGED, SFREQ, TMIN_S, baseline_args, bundle,
)
from scripts.train import _loader, build_model, get_device, set_seed, zscore  # noqa: E402
from src.preprocessing.channel_rois import BIOSEMI128_ORDER      # noqa: E402
from src.preprocessing.spectral_input import log_power_representation  # noqa: E402
from src.synthetic.injection import InjectionConfig, inject      # noqa: E402

OUT_JSON = PROJECT_ROOT / "result_logs" / "r1b_cells.json"
K = 0.8
EPOCHS = 100
INSTRUMENT_EPOCHS = 20

# Layers with parameters, in forward order — the x axis of the gradient figure.
PARAM_LAYERS = ["conv1", "bn1", "conv2", "bn2", "conv3", "conv4", "bn3",
                "classifier"]
# All modules whose OUTPUT activations are logged.
ACT_LAYERS = PARAM_LAYERS[:2] + ["act1_in"] + PARAM_LAYERS[2:4] + \
             ["act1", "pool1", "conv3", "conv4", "bn3", "act2", "pool2"]


def fit_verdict(train_acc: float, test_acc: float, n_classes: int = 4) -> str:
    """Trainable = chance + 0.20 on TRAIN; generalizes = chance + 0.10 on test.

    For 4 classes these are the 0.45 / 0.35 bars R1's fit diagnostic used;
    for the binary Route B cell (addition A) they become 0.70 / 0.60.
    """
    chance = 1.0 / n_classes
    if train_acc < chance + 0.20:
        return "CANNOT FIT"
    return ("FITS BUT DOES NOT GENERALIZE" if test_acc < chance + 0.10
            else "FITS AND TRANSFERS")


def fit_check(X: np.ndarray, y: np.ndarray, tag: str,
              model_factory: Callable, lr: float = 1e-3,
              epochs: int = EPOCHS, n_classes: int = 4,
              instrument: bool = False) -> Dict:
    """The D2 fit check: stratified 80/20 pooled, TRAIN accuracy is the readout."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedKFold

    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    set_seed(42)
    dev = get_device()
    tl = _loader(zscore(X[tr]), y[tr], 32, True)
    el = _loader(zscore(X[te]), y[te], 32, False)
    model = model_factory().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    probes: Dict[str, List] = {"grad_norms": [], "act_stats": [],
                               "weight_norms": []}
    hooks = []
    act_acc: Dict[str, List] = {}
    if instrument:
        def mk_hook(name):
            def hook(_m, _inp, out):
                if not model.training:      # training-pass stats only
                    return
                o = out.detach()
                act_acc.setdefault(name, []).append(
                    (float(o.mean()), float(o.std()),
                     float((o.abs() < 1e-6).float().mean())))
            return hook
        for name in set(ACT_LAYERS) - {"act1_in"}:
            mod = getattr(model, name, None)
            if mod is not None:
                hooks.append(mod.register_forward_hook(mk_hook(name)))

    def acc(loader):
        model.eval()
        c = n = 0
        with torch.no_grad():
            for Xb, yb in loader:
                c += (model(Xb.to(dev)).argmax(1).cpu() == yb).sum().item()
                n += len(yb)
        return c / n

    curve, epoch_times = [], []
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        losses = []
        gnorm_sum = {n_: 0.0 for n_ in PARAM_LAYERS}
        n_batches = 0
        for Xb, yb in tl:
            opt.zero_grad()
            loss = crit(model(Xb.to(dev)), yb.to(dev))
            loss.backward()
            if instrument:
                for name in PARAM_LAYERS:
                    mod = getattr(model, name, None)
                    if mod is None or not any(True for _ in mod.parameters()):
                        continue
                    g = [p.grad.norm() ** 2 for p in mod.parameters()
                         if p.grad is not None]
                    if g:
                        gnorm_sum[name] += float(sum(g)) ** 0.5
                n_batches += 1
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        epoch_times.append(time.time() - t_ep)

        if instrument and ep <= INSTRUMENT_EPOCHS:
            probes["grad_norms"].append(
                {n_: (gnorm_sum[n_] / max(n_batches, 1)) for n_ in PARAM_LAYERS})
            probes["act_stats"].append(
                {n_: [float(np.mean([s[i] for s in v])) for i in range(3)]
                 for n_, v in act_acc.items()})
            probes["weight_norms"].append(
                {n_: float(sum(float(p.norm()) for p in
                               getattr(model, n_).parameters()))
                 for n_ in PARAM_LAYERS
                 if any(True for _ in getattr(model, n_, nn.Identity())
                        .parameters())})
            act_acc.clear()

        if ep % 10 == 0 or ep <= 3:
            row = {"epoch": ep, "mean_loss": float(np.mean(losses)),
                   "train_acc": acc(tl), "test_acc": acc(el)}
            curve.append(row)
            print(f"  [{tag}] epoch {ep:3d}  loss {row['mean_loss']:.3f}  "
                  f"train {row['train_acc']:.3f}  test {row['test_acc']:.3f}",
                  flush=True)

        # Stall guard — see module docstring.
        if len(epoch_times) >= 4:
            limit = max(180.0, 10.0 * float(np.median(epoch_times[:3])))
            if epoch_times[-1] > limit:
                for h in hooks:
                    h.remove()
                return {"tag": tag, "aborted": True,
                        "reason": f"epoch {ep} took {epoch_times[-1]:.0f}s "
                                  f"(guard {limit:.0f}s) — memory stall",
                        "curve": curve, "n_params": n_params}

    for h in hooks:
        h.remove()
    out = {"tag": tag, "aborted": False, "n_params": n_params,
           "n_train": int(len(tr)), "n_test": int(len(te)), "lr": lr,
           "epochs": epochs, "n_classes": n_classes,
           "chance_loss": float(np.log(n_classes)), "curve": curve,
           "final_train_acc": curve[-1]["train_acc"],
           "final_test_acc": curve[-1]["test_acc"],
           "verdict": fit_verdict(curve[-1]["train_acc"],
                                  curve[-1]["test_acc"], n_classes),
           "mean_epoch_s": float(np.mean(epoch_times))}
    if instrument:
        out["probes"] = probes
    print(f"  => {tag}: train {out['final_train_acc']:.3f}, "
          f"test {out['final_test_acc']:.3f} -> {out['verdict']}", flush=True)
    return out


def main(a):
    from sklearn.preprocessing import LabelEncoder

    b = bundle()
    y = LabelEncoder().fit_transform(b.y)
    subs = np.array([t.subject for t in b.trials])
    Xv, _ = inject(b.X, y, subs, InjectionConfig(k=K), sfreq=SFREQ,
                   tmin_s=TMIN_S, ch_names=BIOSEMI128_ORDER)
    print(f"k={K} voltage arrays ready {Xv.shape}", flush=True)

    args = baseline_args(42, "within_subject", "eegnet")

    def eegnet(**kw):
        def make():
            from src.models.eegnet import EEGNet
            params = dict(F1=args.F1, D=args.D, dropout=args.dropout,
                          kern_length=args.kern_length)
            params.update(kw)
            return EEGNet(4, Xv.shape[1], Xv.shape[2], **params)
        return make

    def shallow():
        return build_model("shallow", 4, Xv.shape[1], Xv.shape[2], args)

    P_cache: Dict[float, np.ndarray] = {}

    def power(smooth_s: float = 0.25) -> np.ndarray:
        if smooth_s not in P_cache:
            P_cache.clear()                      # hold ONE at a time (8 GB box)
            P_cache[smooth_s] = log_power_representation(
                Xv, SFREQ, (8.0, 30.0), smooth_s)
        return P_cache[smooth_s]

    def sanity_target(P: np.ndarray) -> np.ndarray:
        """STEP 3h: a target EEGNet MUST fit, or the harness is broken.

        Class c gets a +10 SD offset on channel 0 during quarter c of the
        epoch. A temporal STEP, not a DC: the trainer's per-trial per-channel
        z-score removes any constant offset, so a DC target would test
        nothing. The step survives z-scoring as a shape and is exactly the
        low-frequency profile EEGNet demonstrably decodes on real data
        (C8: 1-8 Hz 0.3494).
        """
        Q = P.copy()
        sd = float(P[:, 0].std())
        q = P.shape[2] // 4
        for c in range(4):
            rows = np.flatnonzero(y == c)
            Q[rows, 0, c * q:(c + 1) * q] += 10.0 * sd
        return Q

    # (tag, input_fn, model_factory_fn, lr, instrument)
    PLAN = [
        # STEP 0 — the missing control, first.
        ("step0_voltage", lambda: Xv, eegnet(), 1e-3, False),
        # STEP 3h — the harness sanity floor. Listed early so that on a
        # resumed invocation it runs BEFORE conclusions are drawn.
        ("step3h_sanity_floor", lambda: sanity_target(power()), eegnet(),
         1e-3, False),
        # STEP 3h2 — the same trivial target on VOLTAGE input. Discriminates
        # "pathology specific to power-input statistics" from "EEGNet cannot
        # fit trivial targets in this fit check at all" (which would
        # contradict its real protocol successes and implicate the config).
        ("step3h2_sanity_voltage", lambda: sanity_target(Xv), eegnet(),
         1e-3, False),
        # STEP 3g — depthwise vs dense spatial convolution.
        ("step3g_dense_spatial", lambda: power(),
         eegnet(dense_spatial=True), 1e-3, False),
        # ADDITION B2 — capacity control for 3g: ~17k params with the
        # depthwise constraint INTACT, power input. If this cannot fit while
        # 3g's 18k dense model fits, the mechanism is the constraint, not
        # parameter count.
        ("stepB2_capacity_power_depthwise", lambda: power(),
         eegnet(F1=16, D=4), 1e-3, False),
        # ADDITION B3 — the capacity result on VOLTAGE, which is the input the
        # real inner-speech protocol runs actually use. B2 showed F1=16/D=4
        # fits POWER; 3h2 showed F1=8/D=2 cannot fit even a trivially
        # separable target on VOLTAGE. This is the missing corner: does the
        # larger model clear the same trivial target on voltage?
        #
        # It exists to make a null interpretable. Every EEGNet inner-speech
        # number in result_logs/ was produced at F1=8/D=2, a configuration
        # proven unable to fit a trivial target — so those runs measured an
        # untrainable model, not inner speech. Before re-running them at
        # F1=16/D=4 we must show the larger model is trainable on THIS input
        # shape, or a null at capacity would be exactly as uninterpretable as
        # the ones it replaces (see the STEP 3h note: only a cell that flips
        # to FITS carries information).
        ("stepB3_capacity_voltage_sanity", lambda: sanity_target(Xv),
         eegnet(F1=16, D=4), 1e-3, False),
        # STEP 1 — instrumented power run (20 epochs of probes, full curve).
        ("step1_instrument_power", lambda: power(), eegnet(), 1e-3, True),
        # STEP 2 — smoothing ablation. 250 ms is R1's D2, reused not re-run.
        ("step2_smooth_none", lambda: power(0.0), eegnet(), 1e-3, False),
        ("step2_smooth_50ms", lambda: power(0.05), eegnet(), 1e-3, False),
        ("step2_smooth_100ms", lambda: power(0.10), eegnet(), 1e-3, False),
        # STEP 3 — single-component ablations, power 250 ms.
        ("step3a_no_temporal_conv", lambda: power(),
         eegnet(temporal_conv=False), 1e-3, False),
        ("step3b_no_bn1", lambda: power(), eegnet(use_bn1=False), 1e-3, False),
        ("step3c_relu", lambda: power(), eegnet(activation="relu"), 1e-3, False),
        ("step3c_identity_act", lambda: power(),
         eegnet(activation="identity"), 1e-3, False),
        ("step3d_maxpool", lambda: power(), eegnet(pool="max"), 1e-3, False),
        ("step3e_kern16", lambda: power(), eegnet(kern_length=16), 1e-3, False),
        ("step3f_lr1e-2", lambda: power(), eegnet(), 1e-2, False),
        ("step3f_lr1e-4", lambda: power(), eegnet(), 1e-4, False),
        # STEP 4 — order of operations: ShallowConvNet on POWER input.
        ("step4_shallow_on_power", lambda: power(), shallow, 1e-3, False),
    ]

    results: List[Dict] = []
    if OUT_JSON.exists() and not a.fresh:
        results = json.loads(OUT_JSON.read_text())
    done = {r["tag"] for r in results if not r.get("aborted")}

    want = {c.strip() for c in a.cells.split(",")} if a.cells else None
    for tag, input_fn, factory, lr, instrument in PLAN:
        if tag in done or (want and tag not in want):
            continue
        print(f"\n{'=' * 72}\nR1b {tag}\n{'=' * 72}", flush=True)
        t0 = time.time()
        r = fit_check(input_fn(), y, tag, factory, lr=lr,
                      instrument=instrument)
        r["wall_clock_s"] = round(time.time() - t0, 1)
        results = [x for x in results if x["tag"] != tag] + [r]
        OUT_JSON.write_text(json.dumps(results, indent=1), encoding="utf-8")
        if tag == "step0_voltage":
            print(f"\nSTEP 0 BRANCH: voltage pooled fit -> {r['verdict']} "
                  f"(train {r['final_train_acc']:.3f}). "
                  + ("Power fails DIFFERENTLY — two mechanisms."
                     if r["verdict"] != "CANNOT FIT" else
                     "EEGNet is untrainable on this task under BOTH "
                     "representations — the finding is about the model."),
                  flush=True)

    # ── Addition A: does the failure generalise beyond the injected task? ──
    # Route B speech-vs-rest, scalp channels re-referenced, ONE subject, REAL
    # data. Band-power LR reaches 0.6515 LOSO on this cache/subset; if EEGNet's
    # training loss pins at ln 2 here, the failure is a property of the model
    # on band-power structure generally, not an artifact of the injection.
    if "stepA_routeb_scalp_fit" not in done and \
            (not want or "stepA_routeb_scalp_fit" in want):
        print(f"\n{'=' * 72}\nR1b stepA_routeb_scalp_fit\n{'=' * 72}", flush=True)
        P_cache.clear()                                   # free power arrays
        from scripts.build_cache import load_cache
        from src.preprocessing.channels import select_channels
        rb = load_cache("karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0",
                        load_X=True, drop_emg_flagged=DROP_EMG_FLAGGED)
        Xrb, _names = select_channels(rb.X, "scalp", rereference=True)
        yrb = LabelEncoder().fit_transform(rb.y)
        subs_rb = np.array([t.subject for t in rb.trials])
        sub0 = sorted(set(subs_rb.tolist()))[0]
        m = subs_rb == sub0
        print(f"subject {sub0}: {int(m.sum())} trials, "
              f"{Xrb.shape[1]} scalp channels (re-referenced)", flush=True)

        def rb_eegnet():
            from src.models.eegnet import EEGNet
            return EEGNet(2, Xrb.shape[1], Xrb.shape[2], F1=args.F1,
                          D=args.D, kern_length=args.kern_length,
                          dropout=args.dropout)

        t0 = time.time()
        r = fit_check(Xrb[m], yrb[m], "stepA_routeb_scalp_fit", rb_eegnet,
                      n_classes=2)
        r["subject"] = sub0
        r["cache"] = "karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0"
        r["channels"] = "scalp, re-referenced to subset mean"
        r["wall_clock_s"] = round(time.time() - t0, 1)
        results = [x for x in results
                   if x["tag"] != "stepA_routeb_scalp_fit"] + [r]
        OUT_JSON.write_text(json.dumps(results, indent=1), encoding="utf-8")
        del rb, Xrb

    # ── Addition B: compactness or architecture? Conditional on STEP 4. ──
    # Only meaningful if ShallowConvNet ALSO failed on power input; if it
    # succeeded, the EEGNet-vs-Shallow contrast is already capacity-matched
    # within 2x and the capacity objection does not arise.
    s4 = next((r for r in results if r["tag"] == "step4_shallow_on_power"
               and not r.get("aborted")), None)
    if s4 and s4["final_train_acc"] < 0.45 and \
            "stepB_capacity_voltage" not in done and \
            (not want or "stepB_capacity_voltage" in want):
        print(f"\n{'=' * 72}\nR1b stepB_capacity_voltage "
              f"(F1=16, D=4 — doubled)\n{'=' * 72}", flush=True)
        def big_eegnet():
            from src.models.eegnet import EEGNet
            return EEGNet(4, Xv.shape[1], Xv.shape[2], F1=16, D=4,
                          kern_length=args.kern_length, dropout=args.dropout)

        t0 = time.time()
        r = fit_check(Xv, y, "stepB_capacity_voltage", big_eegnet)
        r["wall_clock_s"] = round(time.time() - t0, 1)
        results = [x for x in results
                   if x["tag"] != "stepB_capacity_voltage"] + [r]
        OUT_JSON.write_text(json.dumps(results, indent=1), encoding="utf-8")
    elif s4 and s4["final_train_acc"] >= 0.45:
        print("stepB skipped: ShallowConvNet fits power input, so the "
              "capacity objection does not arise.", flush=True)

    print(f"\nwrote {OUT_JSON} ({len(results)} cells)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--fresh", action="store_true")
    main(ap.parse_args())

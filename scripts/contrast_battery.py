#!/usr/bin/env python3
"""
S6 — the KaraOne binary phonological contrast battery.

WHAT THIS STAGE ASKS
--------------------
4-class word decoding is the hardest possible framing of the question at these
trial counts, and it is not what the KaraOne literature reports. The literature
reports BINARY PHONOLOGICAL contrasts — +/-nasal, +/-bilabial, +/-/iy/,
+/-/uw/, C/V — at 0.80-0.91 subject-dependent (Zhao & Rudzicz 2015) and 0.8342
mean over six binary tasks (Saha et al. 2019). This stage runs that battery
under a leakage-free protocol, cross-subject as well as within-subject.

TWO DECODERS, AND WHY BOTH ARE REQUIRED
---------------------------------------
S2-SYN established that EEGNet is BLIND to band-power effects on these
pipelines: on an injected 8-30 Hz class-dependent desynchronization it stayed
at chance at every effect size tested, up to an 80% desynchronization, while a
logistic regression on log band power reached 0.98 on the identical arrays. An
EEGNet null on a phonological contrast would therefore bound only what EEGNet
can represent, and would not be reportable as evidence that the contrast is
absent.

So every cell runs twice:

  bandpower  the calibrated instrument. On these recordings it detects a
             0.54 uV class-dependent desynchronization with a Spearman rho of
             +1.000 dose-response across the injected effect-size grid. A null
             from it is quantitative. CPU, minutes per cell.
  eegnet     comparability with the rest of the project. Not evidence on its
             own for an oscillatory contrast, for the reason above.

If the two disagree, that disagreement is itself the result.

ShallowConvNet is deliberately NOT run here. It was validated in J1, but its
k=0.4 LOSO cell fired a relational tripwire (LOSO 0.7370 > within-subject
0.4590) and no ShallowConvNet number may leave a stage report until
scripts/verify_breakthrough.py exists and clears it.

CHANNELS
--------
Default is `--channels scalp --rereference_subset`, and that is not a
precaution — it is measured. J2 found the single EMG channel carries 98.3% of
the above-chance accuracy of all 68 channels on the Route B cache, and that the
68-channel CAR had spread it into every stored scalp value, so dropping columns
without re-referencing does not remove it. Under one instrument, all-68 gave
0.9802 and scalp+reref gave 0.6515 on that contrast.

For a PROMPT contrast the EMG channel is not label-informative, so this is not
a leak risk here. It is still required: the channel carries a ~20 mV DC offset
that distorts per-channel normalization and any spatial filter. One comparison
cell (+/-nasal, LOSO, both decoders) is run with `--channels all` so the cost
of that contamination on a prompt contrast can be reported beside the 0.9802 ->
0.6515 drop measured on the state contrast.

THE TASK DEFINITIONS ARE NOT RE-DERIVED HERE
--------------------------------------------
They come from configs/tasks.py, written in S0 from the dataset authors' own
category descriptions. Carry the S0 deviation into the methods section: the
authors define these contrasts over the SEVEN PHONEMIC PROMPTS ONLY, and S0
extended +/-nasal, +/-bilabial and +/-/uw/ to the four word prompts by onset or
nucleus. That extension is OURS, not theirs. It roughly doubles the trial count
and is what makes +/-/uw/ tractable, which has a single positive prompt among
the phonemes alone. C/V is left phoneme-only because the authors name its
members as two vowel and five consonant syllables.

LEAKAGE
-------
Splits come from src/eval/protocols.py; assert_split_valid runs before every
fit, on the RELABELLED trials, so its class checks are against the task's
classes and not the cache's 11 prompt codes. The band-power model performs no
model selection, so it has no validation set to leak through and its val rows
are folded into train honestly rather than carved out and never read. EEGNet
selects its checkpoint on a validation set drawn from the TRAINING subjects.

Usage
-----
    # the calibrated instrument first — CPU, minutes per cell
    python scripts/contrast_battery.py --decoder bandpower
    # the slow half
    python scripts/contrast_battery.py --decoder eegnet
    # the contamination comparison cell
    python scripts/contrast_battery.py --decoder bandpower --tasks karaone_nasal \\
        --protocols loso --channels all
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.tasks import CACHE_KO_ALL, TaskDefinition, apply_task, get_task  # noqa: E402
from scripts.build_cache import load_cache                              # noqa: E402
from src.eval import protocols as P                                     # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset   # noqa: E402
from src.models.bandpower import (                                      # noqa: E402
    FILTER_BANK, bandpower_features, make_classifier,
)
from src.preprocessing.channels import select_channels                  # noqa: E402
from src.utils.result_logger import ResultLogger                        # noqa: E402

CACHE = CACHE_KO_ALL
SFREQ = 128.0
TMIN_S = 0.0
EPOCH_S = (0.0, 5.0)

# Order is the report's order: the three n~99 contrasts first, then the two
# n~50 ones whose per-subject thresholds are ~0.05 higher.
BATTERY = ["karaone_nasal", "karaone_bilabial", "karaone_iy",
           "karaone_uw", "karaone_cv"]

# Two feature configurations, exactly as scripts/bandpower_real.py runs them.
#
# `plateau_8_30` is the reference decoder whose sensitivity is MEASURED — the
# 0.54 uV figure comes from the k grid of result_logs/synthetic_floor.md — so a
# null from it is quantitative. Its band is fixed to the mu/beta range where a
# speech-motor desynchronization is expected.
#
# `filterbank_full` widens to the six bands of docs/RESCUE_PLAN_v2.md 3.3 so a
# real effect in ANY band has somewhere to land. Its sensitivity is not
# separately calibrated and it fits 6x the features, so it is the broader net,
# not the more sensitive one. Reported together; neither alone answers it.
#
# Both use the cache's own 0-5 s imagined window. Nothing here is tuned against
# the outcome: the bands are the plan's, the window is the cache's, C is the 0.1
# the synthetic sweep already used.
FEATURE_SETS: Dict[str, Tuple[Tuple[float, float], List[Tuple[float, float]], str]] = {
    "plateau_8_30": (
        EPOCH_S, [(8.0, 30.0)],
        "log 8-30 Hz power per channel over the full 0-5 s imagined window — "
        "the reference decoder of the S2-SYN sweep, whose sensitivity on these "
        "pipelines is measured at a 0.54 uV class-dependent desynchronization"),
    "filterbank_full": (
        EPOCH_S, list(FILTER_BANK),
        "log power per channel in each of 6 bands (1-4, 4-8, 8-13, 13-20, "
        "20-30, 30-45 Hz) over the full 0-5 s imagined window — the wider net, "
        "sensitivity not separately calibrated"),
}

PROTOCOL_LABEL = {"loso": "LOSO", "within_subject": "within-subject-5fold"}


# ── the diagnostic control, and why it is not a battery member ──────────────
#
# The five contrasts are not balanced for PROMPT TYPE. KaraOne's 11 prompts are
# 7 phonemes and 4 words, and the phonological categories cut across that
# division unevenly:
#
#   +/-/iy/     positive = /iy/ /piy/ /tiy/ /diy/  -> 4 phonemes, 0 words
#               negative = /m/ /n/ /uw/ + all 4 words -> 3 phonemes, 4 words
#
# So a decoder that separated a single imagined phoneme from an imagined word —
# on duration, syllable count, or cognitive load, with no phonological content
# whatsoever — would score above chance on +/-/iy/. That contrast is the one
# positive finding of this stage, and it cannot be interpreted without knowing
# how well word-vs-phoneme decodes on its own. +/-nasal (2 words positive, 2
# negative) and +/-bilabial (2/2) are far better balanced; C/V is phoneme-only
# and therefore immune.
#
# This is a CONTROL, not a contrast. It is excluded from the FDR family and
# reported in its own section, because including a task chosen after seeing the
# results in a corrected family would change the correction on the cells it was
# chosen to explain.
DIAGNOSTICS: Dict[str, TaskDefinition] = {
    "DIAGNOSTIC_word_vs_phoneme": TaskDefinition(
        name="DIAGNOSTIC_word_vs_phoneme", cache_key=CACHE,
        label_map={"gnaw": 1, "knew": 1, "pat": 1, "pot": 1,
                   "/diy/": 0, "/iy/": 0, "/m/": 0, "/n/": 0, "/piy/": 0,
                   "/tiy/": 0, "/uw/": 0},
        n_classes=2,
        citation="not a published contrast — a control defined in S6",
        notes="CONTROL, not a battery member: imagined WORD vs imagined "
              "PHONEME, no phonological feature involved. Prices the "
              "prompt-type confound in +/-/iy/, whose positive class is 100% "
              "phonemic while its negative class is 4/7 words. Excluded from "
              "the FDR family by construction."),
    # The controlled re-run of the one contrast the confound threatens. Same
    # phonological question, prompt type held constant: high-front-vowel
    # phonemes against the three remaining phonemes, no word prompts on either
    # side. If +/-/iy/ survives here it is phonological; if it collapses to
    # chance it was prompt type. Note the cost — 7 prompts instead of 11, so
    # roughly half the trials and a higher per-subject threshold.
    "DIAGNOSTIC_iy_phoneme_only": TaskDefinition(
        name="DIAGNOSTIC_iy_phoneme_only", cache_key=CACHE,
        label_map={"/iy/": 1, "/piy/": 1, "/tiy/": 1, "/diy/": 1,
                   "/m/": 0, "/n/": 0, "/uw/": 0},
        n_classes=2,
        citation="Zhao & Rudzicz (2015) ICASSP doi:10.1109/ICASSP.2015.7178118 "
                 "— the authors' own +/-/iy/ definition, over the seven "
                 "phonemic prompts they state it for",
        notes="CONTROL: +/-/iy/ restricted to the seven phonemic prompts, so "
              "prompt type (word vs phoneme) is constant across the class "
              "boundary. This is in fact the authors' ORIGINAL definition; the "
              "battery's karaone_iy inherits S0's word-inclusive universe, "
              "which leaves its negative class 4/7 words. Excluded from the "
              "FDR family."),
}


def _resolve_task(name: str) -> TaskDefinition:
    return DIAGNOSTICS[name] if name in DIAGNOSTICS else get_task(name)


# ── the task view ───────────────────────────────────────────────────────────

def task_view(task: TaskDefinition, trials: Sequence, seed: int = 42
              ) -> Tuple[np.ndarray, List, np.ndarray]:
    """
    Select, balance and RELABEL the rows a contrast uses.

    Returns (rows, trials_task, y) where `rows` indexes the cache arrays and
    `trials_task[i]` is `trials[rows[i]]` with `label` replaced by the task's
    class.

    Replacing the label is the load-bearing part. protocols.py stratifies its
    validation draws on `TrialIndex.label` and assert_split_valid checks class
    coverage with the same field. Left at the cache's 11 prompt codes, both
    would operate on the wrong axis — a validation set could legitimately
    contain no positive-class trial while every assertion still passed. The uid
    is untouched, so split hashes remain comparable across tasks.
    """
    rows, labels = apply_task(task, trials, seed=seed)
    rows = np.asarray(rows, dtype=int)
    trials_task = [dataclasses.replace(trials[r], label=int(lab))
                   for r, lab in zip(rows, labels)]
    return rows, trials_task, np.asarray(labels, dtype=int)


def _splits(trials, protocol: str, seed: int, k: int = 5):
    if protocol == "loso":
        return P.loso(trials, seed=seed, val_frac=0.2), P.LOSO
    return (P.within_subject_kfold(trials, seed=seed, k=k, val_frac=0.2),
            P.WITHIN_SUBJECT_KFOLD)


def _channel_note(channels: str, reref: bool) -> str:
    if channels == "scalp" and reref:
        return ("62 scalp channels, re-referenced to the scalp mean — the only "
                "subsetting that actually excludes the six non-scalp channels, "
                "whose signal the 68-channel cache CAR spread into every stored "
                "scalp value (J2)")
    if channels == "all":
        return ("all 68 cached channels, INCLUDING the EMG channel that J2 "
                "found carries 98.3% of the above-chance accuracy on the Route "
                "B state contrast — run here as the contamination comparison "
                "cell on a PROMPT contrast, where that channel is not "
                "label-informative")
    return f"channels={channels}, rereference={reref}"


def _cell_key(task: str, decoder: str, protocol: str, channels: str,
              reref: bool, feature_set: str | None) -> str:
    chan = f"{channels}{'+reref' if reref else ''}"
    fs = f"_{feature_set}" if feature_set else ""
    return f"{task}_{decoder}{fs}_{protocol}_{chan}"


# ── band-power cells ────────────────────────────────────────────────────────

def run_bandpower_cell(task: TaskDefinition, protocol: str, feature_set: str,
                       F_all: np.ndarray, rows: np.ndarray, trials_task,
                       y: np.ndarray, a, bundle, channel_names) -> Dict:
    window_s, bands, description = FEATURE_SETS[feature_set]
    key = _cell_key(task.name, "bandpower", protocol, a.channels,
                    a.rereference_subset, feature_set)
    print(f"\n{'=' * 72}\n{key}\n{'=' * 72}", flush=True)
    t0 = time.time()

    F = F_all[rows]
    gen, const = _splits(trials_task, protocol, a.seed)
    n_channels = len(channel_names)

    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone",
        protocol=PROTOCOL_LABEL[protocol], task=task.name,
        task_name=task.name, class_names=task.class_names,
        config={"model": "logreg on log band power", "C": 0.1,
                "feature_set": feature_set,
                "feature_window_s": list(window_s),
                "feature_bands_hz": [list(b) for b in bands],
                "n_features": int(F.shape[1]),
                "n_channels": int(n_channels),
                "channel_names": channel_names,
                "channels": a.channels,
                "rereference_subset": bool(a.rereference_subset),
                "balance": task.balance, "balance_seed": a.seed,
                "n_trials_after_balance": int(len(rows)),
                "label_map": {k: v for k, v in sorted(task.label_map.items())},
                "seed": a.seed, "cache": CACHE,
                "tmin": EPOCH_S[0], "tmax": EPOCH_S[1], "sfreq": SFREQ,
                "l_freq": 1.0, "h_freq": 45.0},
        seed=a.seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=CACHE, cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(f"S6 contrast battery: {task.name}, band-power reference "
               f"decoder. {description}. Channels: {_channel_note(a.channels, a.rereference_subset)}. "
               f"Run alongside EEGNet because S2-SYN showed EEGNet blind to "
               f"band-power effects of any size on these pipelines, so an "
               f"EEGNet null here would bound only that architecture. "
               f"{task.notes}"))

    by_subject: "OrderedDict[str, Dict]" = OrderedDict()
    for tr_idx, va_idx, te_idx, meta in gen:
        # No model selection, so val is folded into train rather than carved
        # out and never read. require_val=False states that honestly.
        tr_idx = np.concatenate([tr_idx, va_idx])
        assert_split_valid(subset(trials_task, tr_idx), [],
                           subset(trials_task, te_idx), const,
                           require_val=False)
        h = split_hash(subset(trials_task, tr_idx), [],
                       subset(trials_task, te_idx))
        clf = make_classifier(a.seed)
        clf.fit(F[tr_idx], y[tr_idx])          # TRAIN ROWS ONLY, scaler included
        pred = clf.predict(F[te_idx])
        rec = by_subject.setdefault(meta["test_subject"],
                                    {"t": [], "p": [], "h": [], "n_train": 0})
        rec["t"].append(y[te_idx]); rec["p"].append(pred)
        rec["h"].append(h); rec["n_train"] += len(tr_idx)

    return _finish(logger, by_subject, key, task, protocol, feature_set, a,
                   n_channels, int(F.shape[1]), len(rows), t0)


# ── EEGNet cells ────────────────────────────────────────────────────────────

def run_eegnet_cell(task: TaskDefinition, protocol: str, X: np.ndarray,
                    rows: np.ndarray, trials_task, y: np.ndarray, a, bundle,
                    channel_names) -> Dict:
    import torch

    from scripts.train import get_device, run_protocol, set_seed

    key = _cell_key(task.name, "eegnet", protocol, a.channels,
                    a.rereference_subset, None)
    print(f"\n{'=' * 72}\n{key}\n{'=' * 72}", flush=True)
    t0 = time.time()

    set_seed(a.seed)
    device = get_device()
    Xt = X[rows]
    n_channels = len(channel_names)

    # run_protocol reads its knobs off an argparse Namespace. Everything here is
    # the trainer's own default — this stage changes the task and the channels,
    # nothing about the model or its optimisation.
    targs = argparse.Namespace(
        eval=protocol, seed=a.seed, val_frac=0.2, n_folds=5, model="eegnet",
        epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, wd=a.wd,
        dropout=a.dropout, patience=a.patience, eval_every=a.eval_every,
        F1=a.F1, D=a.D, kern_length=a.kern_length)

    logger = ResultLogger(
        model="eegnet", dataset="karaone", protocol=PROTOCOL_LABEL[protocol],
        task=task.name, task_name=task.name, class_names=task.class_names,
        config={**vars(targs),
                "n_channels": int(n_channels), "channel_names": channel_names,
                "channels": a.channels,
                "rereference_subset": bool(a.rereference_subset),
                "balance": task.balance, "balance_seed": a.seed,
                "n_trials_after_balance": int(len(rows)),
                "label_map": {k: v for k, v in sorted(task.label_map.items())},
                "cache": CACHE, "with_shuffle_control": False,
                "tmin": EPOCH_S[0], "tmax": EPOCH_S[1], "sfreq": SFREQ,
                "l_freq": 1.0, "h_freq": 45.0},
        seed=a.seed, device=str(device),
        val_source=("held-out training subjects (GroupShuffleSplit)"
                    if protocol == "loso"
                    else "held-out fraction of training folds "
                         "(StratifiedShuffleSplit)"),
        cache=CACHE, cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="per_channel_z",
        uses_target_unlabelled=False,
        notes=(f"S6 contrast battery: {task.name}, EEGNet. Channels: "
               f"{_channel_note(a.channels, a.rereference_subset)}. Reported "
               f"for comparability with the rest of the project, NOT as "
               f"standalone evidence — S2-SYN showed EEGNet at chance on an "
               f"injected 8-30 Hz effect that a band-power decoder read at "
               f"0.98 on the identical arrays, so an EEGNet null on an "
               f"oscillatory contrast bounds only this architecture. Paired "
               f"band-power cell run separately. {task.notes}"))

    per_subject = run_protocol(Xt, y, trials_task, targs, device, logger)

    dt = time.time() - t0
    logger.write()
    acc = float(np.mean(per_subject))
    print(f"  -> {key}: acc={acc:.4f}  ({dt:.0f} s)", flush=True)
    print(f"  run_id={logger.run_id}", flush=True)
    if hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    return _record(logger, key, task, "eegnet", protocol, None, a, n_channels,
                   None, len(rows), per_subject, dt)


# ── shared finish / record ──────────────────────────────────────────────────

def _finish(logger, by_subject, key, task, protocol, feature_set, a,
            n_channels, n_features, n_rows, t0) -> Dict:
    per_subject = []
    for sub, rec in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(rec["t"]),
                            np.concatenate(rec["p"]),
                            split_hash=rec["h"][0], n_train=rec["n_train"],
                            n_val=0)
        per_subject.append(m["accuracy"])
        print(f"  {sub}: acc={m['accuracy']:.3f}", flush=True)
    logger.write()
    dt = time.time() - t0
    acc = float(np.mean(per_subject))
    print(f"  -> {key}: acc={acc:.4f}  ({dt:.0f} s)", flush=True)
    print(f"  run_id={logger.run_id}", flush=True)
    return _record(logger, key, task, "bandpower", protocol, feature_set, a,
                   n_channels, n_features, n_rows, per_subject, dt)


def _record(logger, key, task, decoder, protocol, feature_set, a, n_channels,
            n_features, n_rows, per_subject, dt) -> Dict:
    return {
        "key": key, "task": task.name, "decoder": decoder,
        "feature_set": feature_set, "protocol": protocol,
        "channels": a.channels, "rereference_subset": bool(a.rereference_subset),
        "n_channels": int(n_channels), "n_features": n_features,
        "n_trials_after_balance": int(n_rows),
        "n_classes": int(task.n_classes), "chance": task.chance,
        "seed": a.seed, "run_id": logger.run_id,
        "accuracy": float(np.mean(per_subject)),
        "acc_std": float(np.std(per_subject)),
        "per_subject": [float(x) for x in per_subject],
        "subjects": [f["fold_id"] for f in logger.folds],
        "n_test": [int(f["n_test"]) for f in logger.folds],
        "wall_clock_s": round(dt, 1),
    }


# ── main ────────────────────────────────────────────────────────────────────

def main(a) -> int:
    if a.tasks == "all":
        tasks = BATTERY
    elif a.tasks == "diagnostics":
        tasks = list(DIAGNOSTICS)
    else:
        tasks = a.tasks.split(",")
    protocols = (["loso", "within_subject"] if a.protocols == "both"
                 else [a.protocols])

    bundle = load_cache(CACHE, load_X=True, drop_emg_flagged=False)
    X = bundle.X
    print(f"cache={CACHE} sha256={bundle.cache_sha256[:16]}…  X={X.shape}")

    X, channel_names = select_channels(X, a.channels,
                                       rereference=a.rereference_subset)
    print(f"channels={a.channels} -> {X.shape[1]} kept"
          f"{'  [re-referenced to subset mean]' if a.rereference_subset else ''}",
          flush=True)
    if a.channels == "scalp" and X.shape[1] != 62:
        raise SystemExit(f"expected 62 scalp channels, got {X.shape[1]}")

    feature_sets = (list(FEATURE_SETS) if a.features == "both" else [a.features])

    # Band-power features are computed once over the whole cache and indexed per
    # task; the transform is per-trial, so a task view is a row selection.
    F_all: Dict[str, np.ndarray] = {}
    if a.decoder == "bandpower":
        for fs in feature_sets:
            window_s, bands, _ = FEATURE_SETS[fs]
            t0 = time.time()
            F_all[fs] = bandpower_features(X, SFREQ, TMIN_S, window_s, bands)
            print(f"features[{fs}]: {F_all[fs].shape[1]} "
                  f"({X.shape[1]} channels x {len(bands)} band(s))  "
                  f"({time.time() - t0:.0f} s)", flush=True)

    out_p = Path(a.out)
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text())
    done = {r["key"] for r in results}

    for name in tasks:
        task = _resolve_task(name)
        rows, trials_task, y = task_view(task, bundle.trials, seed=a.seed)
        print(f"\n{task.name}: {len(rows)} trials after per-subject balancing "
              f"({len(set(t.subject for t in trials_task))} subjects)")
        for protocol in protocols:
            if a.decoder == "bandpower":
                for fs in feature_sets:
                    key = _cell_key(task.name, "bandpower", protocol,
                                    a.channels, a.rereference_subset, fs)
                    if key in done:
                        print(f"  skip {key} (already done)"); continue
                    results.append(run_bandpower_cell(
                        task, protocol, fs, F_all[fs], rows, trials_task, y, a,
                        bundle, channel_names))
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
            else:
                key = _cell_key(task.name, "eegnet", protocol, a.channels,
                                a.rereference_subset, None)
                if key in done:
                    print(f"  skip {key} (already done)"); continue
                results.append(run_eegnet_cell(
                    task, protocol, X, rows, trials_task, y, a, bundle,
                    channel_names))
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")

    print(f"\nwrote {out_p}  ({len(results)} cells)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", default="bandpower",
                    choices=["bandpower", "eegnet"])
    ap.add_argument("--tasks", default="all",
                    help="'all' (the five contrasts), 'diagnostics' (the "
                         "word-vs-phoneme control), or a comma-separated list")
    ap.add_argument("--protocols", default="both",
                    choices=["both", "loso", "within_subject"])
    ap.add_argument("--features", default="both",
                    choices=["both"] + list(FEATURE_SETS))
    ap.add_argument("--channels", default="scalp",
                    choices=["all", "scalp", "nonscalp", "emg", "noemg"])
    ap.add_argument("--rereference_subset", action="store_true", default=True)
    ap.add_argument("--no_rereference_subset", dest="rereference_subset",
                    action="store_false",
                    help="answer the different question of what a naive channel "
                         "selection would have given")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="result_logs/contrast_battery_cells.json")
    ap.add_argument("--fresh", action="store_true")
    # EEGNet knobs. epochs=100 rather than scripts/train.py's current default of
    # 200, because every previously logged KaraOne EEGNet run — 20260727_155436,
    # 20260727_162658, 20260728_115049, 20260728_140137 — used 100, and
    # comparability with those runs is the entire reason the EEGNet half exists.
    # Everything else is the trainer's own default.
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--F1", type=int, default=8)
    ap.add_argument("--D", type=int, default=2)
    ap.add_argument("--kern_length", type=int, default=64)
    args = ap.parse_args()
    # --channels all is the contamination comparison cell; re-referencing all 68
    # to their own mean is a no-op on a cache already CAR'd over all 68.
    if args.channels == "all":
        args.rereference_subset = False
    raise SystemExit(main(args))

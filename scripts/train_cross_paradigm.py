#!/usr/bin/env python3
"""
Cross-paradigm experiments (the abstract's mixed-paradigm claim), leakage-free,
logged to result_logs/.

Both Inner-Speech conditions share the SAME 10 subjects, 4 direction classes
(up/down/right/left) and electrodes, so they can be combined at the direction
level regardless of speech modality.

Modes
-----
  mixed_loso : train on imagined+overt of N-1 subjects, TEST on the held-out
               subject (both modalities). Asks: does mixing paradigms improve
               subject-independent direction decoding vs single-paradigm LOSO?
  transfer   : train on --train modality (N-1 subjects), TEST on --test modality
               of the held-out subject. Asks: do representations transfer across
               modality for unseen participants?

Since S0 neither mode builds its own split. `mixed_loso` is protocols.loso over
the concatenated trials; `transfer` is protocols.loso_x_condition, which holds
out the test subject and the test condition together and is the same protocol
S6B uses. That replaced two hand-rolled constructions: a subject-index remap
between the two caches, and a paradigm mask applied to train and test
separately. TrialIndex carries the subject name and the condition, so both
disappear.

Direction is the label, so the two conditions share a class space: labels are
encoded cond*10 + class, giving 1..4 for pronounced and 11..14 for inner
(docs/DATASETS.md 1.9). `_direction` branches on the value, not on the
variable, so it was unaffected by the S0-PRE-A condition correction. It is
passed to assert_split_valid as `label_fn` — without it, transfer mode would
correctly look like "every class in test is absent from train", because the raw
codes differ by condition.

Usage
-----
    python scripts/train_cross_paradigm.py --mode mixed_loso
    python scripts/train_cross_paradigm.py --mode transfer --train imagined --test overt
    python scripts/train_cross_paradigm.py --mode transfer --train overt --test imagined
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.build_cache import load_cache
from scripts.train import run_fold, get_device, set_seed, SEED
from src.eval import protocols as P
from src.eval.protocols import assert_split_valid, split_hash, subset
from src.utils.result_logger import ResultLogger

# CORRECTED 2026-07-30 (S0-PRE-A): these two were transposed. Condition code 0 is
# PRONOUNCED (1128 trials, one run per session) and code 1 is INNER (2236 trials,
# two runs). The cache directory names encode the condition CODE, so the arrays were
# always right — only the constant each was bound to was wrong.
# Consequence for the log: the two transfer runs recorded before this date have their
# direction REVERSED. See result_logs/label_corrections.json.
IMAGINED = "inner_speech_c1_action_128.0hz_1.0-45.0"
OVERT    = "inner_speech_c0_action_128.0hz_1.0-45.0"
DIRS = ["up", "down", "right", "left"]

# The paradigm names this script exposes, mapped to the condition names
# TrialIndex carries. Going through TrialIndex.condition rather than a cache
# index is what makes the S0-PRE-A class of bug impossible here: the condition
# is read from the data, not asserted by a constant.
CONDITION_OF = {"imagined": "inner", "overt": "pronounced"}


def _direction(y_raw):
    y = np.asarray(y_raw)
    return np.where(y < 10, y - 1, y - 11)   # 1..4 -> 0..3 ; 11..14 -> 0..3


def load_both(drop_emg_flagged: bool = True):
    bi = load_cache(IMAGINED, load_X=True, drop_emg_flagged=drop_emg_flagged)
    bo = load_cache(OVERT, load_X=True, drop_emg_flagged=drop_emg_flagged)
    X = np.concatenate([bi.X, bo.X]).astype(np.float32)
    d = np.concatenate([_direction(bi.y), _direction(bo.y)])
    trials = tuple(bi.trials) + tuple(bo.trials)
    subjects = sorted({t.subject for t in trials})
    return X, d, trials, subjects, (bi.cache_sha256, bo.cache_sha256)


def default_args():
    return SimpleNamespace(
        model="eegnet", epochs=80, batch_size=32, lr=1e-3, wd=1e-4,
        dropout=0.3, patience=6, eval_every=5,
        F1=8, D=2, kern_length=64,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, kern=16)


def main(a):
    set_seed(a.seed); device = get_device()
    X, d, trials, subjects, shas = load_both(a.drop_emg_flagged)
    args = default_args()
    n_classes = 4
    direction_label = lambda t: int(t.label - 1 if t.label < 10 else t.label - 11)

    if a.mode == "mixed_loso":
        protocol_const = P.LOSO
        folds = P.loso(trials, seed=a.seed, val_frac=0.2)
        task = "mixed-paradigm-direction"
        held_out_condition = None
        notes = a.notes or "cross-paradigm: mixed imagined+overt, LOSO"
    else:
        # Test on --test's condition, train on the other. loso_x_condition
        # holds out the test SUBJECT and the test CONDITION together, which is
        # exactly what transfer means for an unseen participant.
        held_out_condition = CONDITION_OF[a.test]
        protocol_const = P.LOSO_X_LOCO
        folds = P.loso_x_condition(trials, held_out_condition, seed=a.seed,
                                   val_frac=0.2)
        task = f"transfer-{a.train}->{a.test}"
        notes = a.notes or f"cross-paradigm transfer {a.train}->{a.test}, unseen subjects"

    print(f"cross-paradigm | mode={a.mode} | X={X.shape} | "
          f"subjects={len(subjects)} | device={device}")
    logger = ResultLogger(model="eegnet", dataset="inner_speech_xparadigm",
                          protocol="LOSO", task=task, class_names=DIRS,
                          config={"cache": f"{IMAGINED}+{OVERT}", "mode": a.mode,
                                  "epochs": args.epochs, "tmin": 1.0, "tmax": 3.5,
                                  "train_paradigm": a.train, "test_paradigm": a.test},
                          val_source="held-out training subjects (GroupShuffleSplit)",
                          notes=notes, seed=a.seed, device=str(device),
                          cache=f"{IMAGINED}+{OVERT}",
                          cache_sha256="+".join(s[:32] for s in shas),
                          held_out_condition=held_out_condition,
                          alignment_mode="none",
                          normalization_mode="per_channel_z",
                          uses_target_unlabelled=False)

    for tr_idx, va_idx, te_idx, meta in folds:
        assert_split_valid(subset(trials, tr_idx), subset(trials, va_idx),
                           subset(trials, te_idx), protocol_const,
                           label_fn=direction_label)
        h = split_hash(subset(trials, tr_idx), subset(trials, va_idx),
                       subset(trials, te_idx))
        yt, yp, vbest = run_fold(X[tr_idx], d[tr_idx], X[va_idx], d[va_idx],
                                 X[te_idx], d[te_idx], n_classes, args, device)
        m = logger.add_fold(meta["test_subject"], yt, yp,
                            extra={"val_best_f1": round(float(vbest), 4)},
                            split_hash=h, n_train=len(tr_idx), n_val=len(va_idx))
        print(f"  {meta['test_subject']}: acc={m['accuracy']:.3f} "
              f"f1={m['macro_f1']:.3f} (val {vbest:.3f})", flush=True)

    logger.write()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="mixed_loso", choices=["mixed_loso", "transfer"])
    ap.add_argument("--train", default="imagined", choices=["imagined", "overt"])
    ap.add_argument("--test", default="overt", choices=["imagined", "overt"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--drop_emg_flagged", action="store_true", default=True)
    ap.add_argument("--no_drop_emg_flagged", dest="drop_emg_flagged",
                    action="store_false")
    ap.add_argument("--notes", default="")
    main(ap.parse_args())

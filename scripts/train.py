#!/usr/bin/env python3
"""
Leakage-free trainer. Reads a prebuilt cache, evaluates under a protocol from
src/eval/protocols.py, logs everything to result_logs/.

THE ONE RULE THIS SCRIPT EXISTS TO ENFORCE
------------------------------------------
Model selection (early stopping + checkpoint choice) uses a VALIDATION set that
is DISJOINT from the test set. The test set is scored EXACTLY ONCE, with the
checkpoint chosen on validation. No max-over-evaluations, no early stopping on
test. This is the bug that invalidated every earlier result.

Since S0 the rule is enforced rather than merely observed: this script does not
construct splits at all. It asks src/eval/protocols.py for them and calls
`assert_split_valid` immediately before the first optimizer step of every fold.
That call RAISES. It is not conditional on a flag and must not be made so.

  loso           : test = 1 held-out subject.
                   val  = a fraction of the *training subjects* (GroupShuffleSplit),
                          so val subjects != test subject != train subjects.
  losso          : test = 1 held-out session of one subject — the honest
                   within-subject ceiling (S5).
  within_subject : legacy k-fold over a subject's POOLED sessions. Session-leaky
                   for ds003626 by construction; kept because S5 reports it
                   beside losso and the difference is the measurement.
  within_session : k-fold inside a single session, no pooling.

Usage
-----
    python scripts/train.py --cache inner_speech_c1_action_128.0hz_1.0-45.0 \
        --model eegnet --eval loso

    # sanity check — labels shuffled, MUST land at chance
    python scripts/train.py --cache <key> --model eegnet --eval loso --shuffle_labels

    # the automatic empirical null (PROTOCOL.md invariant 5). This re-runs the
    # WHOLE pipeline --n_shuffle times, so it costs n_shuffle x the parent run.
    # Lower it with --n_shuffle, or turn it off for a quick iteration with
    # --no_shuffle_control (and then do not quote the result as controlled).
    python scripts/train.py --cache <key> --eval loso --n_shuffle 50
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache
from src.eval import protocols as P
from src.eval.protocols import assert_split_valid, split_hash, subset
from src.eval.shuffle_control import run_shuffle_control
from src.models.eegnet import EEGNet
from src.models.eeg_transformer import EEGTransformer
from src.models.shallow import ShallowConvNet
from src.preprocessing.alignment import (
    ALIGNMENT_MODES, alignment_uses_target_unlabelled,
)
from src.utils.result_logger import ResultLogger

SEED = 42

# Protocol name -> (generator factory, the constant assert_split_valid checks).
PROTOCOLS = {
    "loso": (lambda tr, a: P.loso(tr, seed=a.seed, val_frac=a.val_frac), P.LOSO),
    "losso": (lambda tr, a: P.losso(tr, seed=a.seed, val_frac=a.val_frac), P.LOSSO),
    # The honest within-subject protocol for BCIC2020-3 and KaraOne, whose
    # published within-subject figures (0.3147 and 0.2583) were produced with
    # it. Wired here so a new decoder can be compared against those numbers
    # WITHOUT mixing protocols; src/eval/protocols.py is unchanged and still
    # frozen -- this only exposes a generator that already existed.
    "leave_one_block_out": (
        lambda tr, a: P.leave_one_block_out(
            tr, seed=a.seed, n_blocks=a.n_blocks, val_frac=a.val_frac,
            ignore_session_boundaries=a.ignore_session_boundaries),
        P.LEAVE_ONE_BLOCK_OUT),
    "within_subject": (
        lambda tr, a: P.within_subject_kfold(tr, seed=a.seed, k=a.n_folds,
                                             val_frac=a.val_frac),
        P.WITHIN_SUBJECT_KFOLD),
    "within_session": (
        lambda tr, a: P.within_session(tr, seed=a.seed, k=a.n_folds,
                                       val_frac=a.val_frac),
        P.WITHIN_SESSION),
}


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    # MPS was previously unseeded. In practice torch.manual_seed already covers
    # it on torch 2.8 — the two noise-floor replicates run on 2026-07-31
    # reproduced run 20260727_145403 fold for fold, spread 0.0000 — but relying
    # on that implicitly is how a device upgrade silently becomes a result.
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            torch.mps.manual_seed(s)
        except Exception:
            pass


# ── shuffle-control checkpointing ────────────────────────────────────────────
# Checkpoints overwrite themselves after every draw, so they cannot live in
# result_logs/, which is append-only. results/checkpoints/ is already ignored by
# git. A completed control's checkpoint is renamed, never deleted, so a finished
# null is never silently resumed and never silently lost.
SHUFFLE_CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints" / "shuffle"

# Excluded from the fingerprint: none of these changes a single draw.
_FINGERPRINT_EXCLUDE = {"n_shuffle", "notes", "with_shuffle_control",
                        "no_shuffle_control"}


def rng_state() -> dict:
    """Every generator a training draw consumes, in JSON-safe form.

    torch drives weight initialisation and dropout; numpy and python `random`
    are seeded by set_seed and captured too, so nothing a model might draw on is
    left out. Verified to round-trip bit-exactly through JSON.
    """
    np_st = np.random.get_state()
    py_st = random.getstate()
    return {
        "torch": base64.b64encode(
            torch.get_rng_state().numpy().tobytes()).decode("ascii"),
        "numpy": [np_st[0], np_st[1].tolist(), int(np_st[2]), int(np_st[3]),
                  float(np_st[4])],
        "python": [py_st[0], list(py_st[1]), py_st[2]],
    }


def set_rng_state(state: dict) -> None:
    """Inverse of rng_state()."""
    torch.set_rng_state(torch.from_numpy(
        np.frombuffer(base64.b64decode(state["torch"]), dtype=np.uint8).copy()))
    n_st = state["numpy"]
    np.random.set_state((n_st[0], np.asarray(n_st[1], dtype=np.uint32),
                         n_st[2], n_st[3], n_st[4]))
    p_st = state["python"]
    random.setstate((p_st[0], tuple(p_st[1]), p_st[2]))


def shuffle_fingerprint(args, cache_sha256, device="") -> str:
    """Identity of everything that determines a shuffle draw.

    Includes OMP_NUM_THREADS, the torch version and the device, because thread
    count alone moves accuracy by about 0.0018 (PROTOCOL.md operating rule 3) and
    a null resumed on a different one would silently be two pipelines. Excludes
    n_shuffle: the first k draws are identical whatever the total, so a short
    null can later be extended without recomputing it.
    """
    cfg = {k: v for k, v in sorted(vars(args).items())
           if k not in _FINGERPRINT_EXCLUDE}
    blob = json.dumps({
        "cache_sha256": cache_sha256,
        "args": cfg,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch": torch.__version__,
        "device": str(device),
    }, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def get_device():
    if torch.cuda.is_available():        return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


# ── normalisation: fit on TRAIN ONLY, applied to val/test ────────────────────
# Per-trial z-score uses only within-trial statistics, so there is no leakage
# across trials. (Kept per-trial deliberately — a train-set mean/std would be
# another leakage surface to manage.)
def zscore(X):
    mu  = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True) + 1e-8
    return ((X - mu) / std).astype(np.float32)


def build_model(name, n_classes, n_channels, n_times, args):
    if name == "eegnet":
        return EEGNet(n_classes, n_channels, n_times,
                      F1=args.F1, D=args.D, kern_length=args.kern_length,
                      dropout=args.dropout)
    if name in ("shallowfbcsp", "conformer"):
        # Published architectures, wrapped for this trainer's (N, 1, C, T)
        # convention. See src/models/braindecode_wrap.py, including the
        # prediction recorded there before they were run.
        from src.models.braindecode_wrap import build_braindecode
        return build_braindecode(name, n_classes, n_channels, n_times,
                                 dropout=args.dropout)
    if name == "shallow":
        return ShallowConvNet(
            n_classes, n_channels, n_times,
            n_filters_time=args.n_filters_time,
            spatial_groups=args.spatial_groups,
            kern_time=args.kern_time, pool_size=args.pool_size,
            pool_stride=args.pool_stride, dropout=args.dropout)
    return EEGTransformer(n_classes, n_channels, n_times,
                          d_model=args.d_model, n_heads=args.n_heads,
                          n_layers=args.n_layers, d_ff=args.d_ff,
                          dropout=args.dropout, kern=args.kern)


def _loader(X, y, bs, shuffle):
    X = torch.tensor(X[:, None], dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(X, y), batch_size=bs, shuffle=shuffle,
                      generator=g if shuffle else None)


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    preds, trues = [], []
    for Xb, yb in loader:
        logits = model(Xb.to(device))
        preds.extend(logits.argmax(1).cpu().tolist())
        trues.extend(yb.tolist())
    return np.array(trues), np.array(preds)


@torch.no_grad()
def _val_f1(model, loader, device):
    from sklearn.metrics import f1_score
    t, p = _predict(model, loader, device)
    return f1_score(t, p, average="macro", zero_division=0)


def run_fold(X_tr, y_tr, X_val, y_val, X_te, y_te, n_classes, args, device):
    """
    Train on (X_tr,y_tr). Select the epoch/checkpoint by macro-F1 on
    (X_val,y_val). Return predictions on (X_te,y_te) from the SELECTED model,
    computed exactly once. X_val/X_te are never used for gradient or selection
    beyond val's role in early stopping.
    """
    n_ch, n_t = X_tr.shape[1], X_tr.shape[2]
    X_tr, X_val, X_te = zscore(X_tr), zscore(X_val), zscore(X_te)

    tr = _loader(X_tr, y_tr, args.batch_size, shuffle=True)
    va = _loader(X_val, y_val, args.batch_size, shuffle=False)
    te = _loader(X_te,  y_te,  args.batch_size, shuffle=False)

    model = build_model(args.model, n_classes, n_ch, n_t, args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    crit = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val, best_state, patience = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for Xb, yb in tr:
            opt.zero_grad()
            crit(model(Xb.to(device)), yb.to(device)).backward()
            opt.step()
        sched.step()

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            vf1 = _val_f1(model, va, device)          # selection on VAL only
            if vf1 > best_val:
                best_val = vf1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= args.patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    # TEST scored exactly once, on the val-selected model.
    y_true, y_pred = _predict(model, te, device)
    return y_true, y_pred, best_val


# ── the protocol driver ──────────────────────────────────────────────────────

def run_protocol(X, y, trials, args, device, logger=None, verbose=True):
    """
    Run every fold the chosen protocol yields, aggregating by test subject.

    Aggregating by subject is what the pre-S0 within-subject path did — the k
    inner folds of one subject were concatenated into one logged fold — and
    LOSO already yields exactly one fold per subject, so the rule is uniform
    and the logged shape is unchanged. It also keeps `per_subject_accuracy`
    meaning the same thing under every protocol, which the group-level tests in
    S1 depend on.

    Returns the per-subject accuracies (used by the shuffle control, which
    needs a scalar per draw without writing a run JSON).
    """
    gen_factory, protocol_const = PROTOCOLS[args.eval]
    n_classes = len(np.unique(y))
    by_subject: "OrderedDict[str, dict]" = OrderedDict()

    for tr_idx, va_idx, te_idx, meta in gen_factory(trials, args):
        # The gate. Unconditional, immediately before the first optimizer step.
        assert_split_valid(subset(trials, tr_idx), subset(trials, va_idx),
                           subset(trials, te_idx), protocol_const)
        h = split_hash(subset(trials, tr_idx), subset(trials, va_idx),
                       subset(trials, te_idx))

        y_true, y_pred, vbest = run_fold(
            X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[te_idx], y[te_idx],
            n_classes, args, device)

        acc = by_subject.setdefault(meta["test_subject"], {
            "y_true": [], "y_pred": [], "val": [], "hashes": [],
            "n_train": 0, "n_val": 0})
        acc["y_true"].append(y_true); acc["y_pred"].append(y_pred)
        acc["val"].append(float(vbest)); acc["hashes"].append(h)
        acc["n_train"] += len(tr_idx); acc["n_val"] += len(va_idx)

    per_subject = []
    for sub, a in by_subject.items():
        yt = np.concatenate(a["y_true"]); yp = np.concatenate(a["y_pred"])
        extra = {"val_best_f1": round(float(np.mean(a["val"])), 4)}
        if len(a["hashes"]) > 1:
            extra["n_inner_folds"] = len(a["hashes"])
            extra["inner_split_hashes"] = a["hashes"]
        if logger is not None:
            m = logger.add_fold(sub, yt, yp, extra=extra,
                                split_hash=a["hashes"][0] if len(a["hashes"]) == 1
                                else _combine(a["hashes"]),
                                n_train=a["n_train"], n_val=a["n_val"])
        else:
            from src.utils.result_logger import fold_metrics
            m = fold_metrics(yt, yp)
        per_subject.append(m["accuracy"])
        if verbose:
            print(f"  {args.eval} {sub}: acc={m['accuracy']:.3f} "
                  f"f1={m['macro_f1']:.3f} (val_f1={np.mean(a['val']):.3f})",
                  flush=True)
    return per_subject


def _combine(hashes):
    import hashlib
    h = hashlib.sha256()
    for x in hashes:
        h.update(x.encode()); h.update(b"\x00")
    return h.hexdigest()


# ── main ─────────────────────────────────────────────────────────────────────

def main(args):
    set_seed(args.seed)
    device = get_device()

    bundle = load_cache(args.cache, load_X=True,
                        drop_emg_flagged=args.drop_emg_flagged)
    X, trials, manifest = bundle.X, bundle.trials, bundle.manifest

    # Channel subsetting. Default "all" + no re-reference is a byte-exact no-op,
    # so every previously logged run keeps its meaning. KaraOne caches only --
    # the registry asserts the 68-channel shape rather than guessing.
    channel_names = None
    if args.channels != "all" or args.rereference_subset:
        from src.preprocessing.channels import select_channels
        X, channel_names = select_channels(
            X, args.channels, rereference=args.rereference_subset)
        print(f"channels={args.channels} -> {X.shape[1]} kept"
              f"{'  [re-referenced to subset mean]' if args.rereference_subset else ''}")
    le = LabelEncoder().fit(bundle.y)
    y = le.transform(bundle.y)
    n_classes = len(le.classes_)
    class_names = list(manifest.get("class_names", {}).keys()) or \
                  [str(c) for c in le.classes_]
    subjects = [t.subject for t in trials]

    # S3 alignment. Fitted PER SUBJECT from that subject's own trials, with no
    # shared reference matrix, and label-free — so it runs here, on the whole
    # array grouped by subject, rather than inside the fold loop. Applied AFTER
    # channel selection and BEFORE run_fold's per-trial z-score, because EA
    # already normalises scale and z-scoring first would undo it.
    # `--align none` returns the input array itself, so the unaligned path is
    # byte-identical to what it was before this existed.
    if args.align != "none":
        from src.preprocessing.alignment import align_by_subject
        X = align_by_subject(X, subjects, args.align)
        print(f"alignment={args.align}  (fitted per subject, label-free)")

    if args.shuffle_labels:
        # Permute labels WITHIN each subject -> destroys any real signal,
        # preserves class balance. A correct harness lands at chance here.
        from src.eval.shuffle_control import permute_within_subject
        y = permute_within_subject(y, subjects, np.random.default_rng(args.seed))

    # dataset/task labels from the cache/manifest, not a crude substring guess.
    # The substring ladder this replaced fell through to "karaone" for anything
    # unrecognised, so a new corpus would have been logged under the wrong
    # dataset name in every run JSON — unrepairable, since result_logs/ is
    # append-only. inventory.dataset_kind_for_cache is the registry.
    from src.dataio.inventory import dataset_kind_for_cache
    dataset = {"ds003626": "inner_speech", "karaone_prompts": "karaone",
               "karaone_route_b": "karaone_route_b",
               "bcic2020": "bcic2020"}[
        dataset_kind_for_cache(args.cache, manifest)]

    if args.shuffle_labels:
        task = f"{n_classes}class_shuffled_SANITY"
    elif "speech-vs-rest" in args.cache:
        task = "speech-vs-rest"
    elif dataset == "bcic2020":
        task = f"{n_classes}class_imagined_phrase"
    else:
        task = f"{n_classes}class_" + manifest.get("config", {}).get("window", "imagined")
    protocol = {"loso": "LOSO", "losso": "LOSSO",
                "leave_one_block_out": "leave-one-block-out",
                "within_subject": f"within-subject-{args.n_folds}fold",
                "within_session": f"within-session-{args.n_folds}fold"}[args.eval]

    n_dropped = manifest.get("n_trials", len(trials)) - len(trials)
    print(f"\ncache={args.cache}  sha256={bundle.cache_sha256[:16]}…")
    print(f"X={X.shape}  classes={n_classes} {class_names}  "
          f"subjects={len(bundle.subject_order)}  device={device}")
    if args.drop_emg_flagged and n_dropped > 0:
        print(f"dropped {n_dropped} EMG-flagged trials "
              f"(--no_drop_emg_flagged to keep them)")
    print(f"model={args.model}  protocol={protocol}"
          f"{'  [SHUFFLE-LABEL SANITY]' if args.shuffle_labels else ''}\n")

    val_source = ("held-out training subjects (GroupShuffleSplit)"
                  if args.eval == "loso"
                  else "held-out fraction of training folds (StratifiedShuffleSplit)")

    cfg = dict(vars(args))
    cfg.update({"n_channels": int(X.shape[1]),
                "channel_names": channel_names,
                "cache": args.cache,
                "tmin": manifest.get("window_sec", ["", ""])[0],
                "tmax": manifest.get("window_sec", ["", ""])[1],
                "sfreq": manifest.get("config", {}).get("sfreq", ""),
                "l_freq": manifest.get("config", {}).get("l_freq", ""),
                "h_freq": manifest.get("config", {}).get("h_freq", "")})

    logger = ResultLogger(
        model=args.model, dataset=dataset, protocol=protocol, task=task,
        class_names=class_names, config=cfg, val_source=val_source,
        notes=args.notes, seed=args.seed, device=str(device),
        cache=args.cache, cache_sha256=bundle.cache_sha256,
        alignment_mode=args.align, normalization_mode="per_channel_z",
        uses_target_unlabelled=alignment_uses_target_unlabelled(args.align))

    per_subject = run_protocol(X, y, trials, args, device, logger)

    ckpt = None
    if args.with_shuffle_control and not args.shuffle_labels:
        observed = float(np.mean(per_subject))
        fingerprint = shuffle_fingerprint(args, bundle.cache_sha256, device)
        ckpt = SHUFFLE_CKPT_DIR / f"{fingerprint[:16]}.json"
        print(f"\nshuffle control: {args.n_shuffle} draws of the FULL pipeline "
              f"(this costs ~{args.n_shuffle}x the run above)")
        print(f"checkpoint: {ckpt}  -- saved after every draw; if this process "
              f"is killed, re-run the SAME command to resume")

        def run_once(permuted, draw):
            return float(np.mean(run_protocol(
                X, permuted, trials, args, device, logger=None, verbose=False)))

        summary = run_shuffle_control(
            run_once, y, subjects, n_shuffle=args.n_shuffle, seed=args.seed,
            observed=observed, chance=1.0 / n_classes,
            checkpoint=ckpt, fingerprint=fingerprint,
            get_rng_state=rng_state, set_rng_state=set_rng_state,
            progress_every=1)
        summary["checkpoint_fingerprint"] = fingerprint
        logger.set_shuffle_control(summary)

    logger.write()

    # Renamed, not deleted: a finished null must never be silently resumed by a
    # later run of the same command, and must never be silently lost either.
    if ckpt is not None and ckpt.exists():
        done = ckpt.with_name(f"{ckpt.stem}.complete-{logger.run_id}.json")
        ckpt.replace(done)
        print(f"shuffle checkpoint retired to {done.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="cache key under ~/eeg_cache")
    ap.add_argument("--model", default="eegnet",
                    choices=["eegnet", "shallow", "transformer",
                             "shallowfbcsp", "conformer"],
                    help="shallowfbcsp and conformer are the published "
                         "braindecode architectures (Schirrmeister et al. 2017; "
                         "Song et al. 2023), at their default hyperparameters. "
                         "They carry 208k and 488k parameters against ~179 "
                         "training rows per within-subject fold, so see the "
                         "prediction recorded in src/models/braindecode_wrap.py "
                         "before reading their within-subject cells.")
    ap.add_argument("--eval",  default="loso", choices=sorted(PROTOCOLS),
                    help="'losso' is the honest within-subject protocol where "
                         "sessions exist as sessions (ds003626); "
                         "'leave_one_block_out' is the one BCIC2020-3's and "
                         "KaraOne's published within-subject figures used. "
                         "Comparing a new decoder against those numbers under "
                         "a different protocol is not a comparison.")
    ap.add_argument("--n_blocks", type=int, default=3,
                    help="blocks for --eval leave_one_block_out")
    ap.add_argument("--ignore_session_boundaries", action="store_true",
                    help="REQUIRED for BCIC2020-3 block-out and for nothing "
                         "else. Its three 'sessions' are the competition's "
                         "300/50/50 train/val/test partition, not three "
                         "recording days, so blocking within them is correct "
                         "there and would be session-leaky anywhere sessions "
                         "are real. protocols.py RAISES without this flag on a "
                         "multi-session corpus rather than guessing, and that "
                         "guard is deliberate -- do not pass this to silence "
                         "it on ds003626.")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.2,
                    help="fraction of TRAINING data held out for model selection")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--shuffle_labels", action="store_true",
                    help="sanity check: permute labels within subject, expect chance")
    ap.add_argument("--with_shuffle_control", action="store_true", default=True,
                    help="build the empirical null automatically (default on)")
    ap.add_argument("--no_shuffle_control", dest="with_shuffle_control",
                    action="store_false",
                    help="skip the null; the run is then NOT a controlled result")
    ap.add_argument("--n_shuffle", type=int, default=200,
                    help="draws in the empirical null; lower for a quick pass, "
                         "the number used is recorded")
    ap.add_argument("--drop_emg_flagged", action="store_true", default=True,
                    help="drop trials the ds003626 authors' EMG control "
                         "rejected but never removed from eeg-epo.fif")
    ap.add_argument("--no_drop_emg_flagged", dest="drop_emg_flagged",
                    action="store_false",
                    help="keep them, to ablate their effect")
    ap.add_argument("--notes", default="")
    ap.add_argument("--channels", default="all",
                    choices=["all", "scalp", "nonscalp", "emg", "noemg"],
                    help="KaraOne channel subset (default all = no-op). "
                         "scalp=62 cortical, nonscalp=M1/M2/VEO/HEO/EKG/EMG")
    ap.add_argument("--rereference_subset", action="store_true",
                    help="re-reference the subset to its own channel mean. "
                         "Required to actually EXCLUDE the dropped channels: "
                         "the cache CAR was computed over all 68, so their "
                         "signal is otherwise still present in the kept ones.")
    ap.add_argument("--align", default="none", choices=list(ALIGNMENT_MODES),
                    help="S3 subject-level distribution alignment, fitted per "
                         "subject and label-free. 'ea_transductive' uses all of "
                         "the target subject's trials; 'ea_inductiveK' only the "
                         "first K, which is the deployable variant. Any mode "
                         "other than 'none' reads the target subject's "
                         "UNLABELLED trials and sets uses_target_unlabelled in "
                         "the run JSON (PROTOCOL.md invariant 3).")
    # training
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=5)
    # EEGNet
    ap.add_argument("--F1", type=int, default=8)
    ap.add_argument("--D", type=int, default=2)
    ap.add_argument("--kern_length", type=int, default=64)
    # ShallowConvNet. n_filters_time=7 with a dense spatial conv holds the
    # parameter count at 1.8x EEGNet on 128 channels; spatial_groups=7 would
    # make the spatial convolution depthwise as EEGNet's is.
    ap.add_argument("--n_filters_time", type=int, default=7)
    ap.add_argument("--spatial_groups", type=int, default=1)
    ap.add_argument("--kern_time", type=int, default=25)
    ap.add_argument("--pool_size", type=int, default=75)
    ap.add_argument("--pool_stride", type=int, default=15)
    # Transformer
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--d_ff", type=int, default=128)
    ap.add_argument("--kern", type=int, default=16)
    main(ap.parse_args())

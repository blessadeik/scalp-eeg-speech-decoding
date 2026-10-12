#!/usr/bin/env python3
"""
S6B: does a phonological feature generalise to a prompt never seen in training?

WHY THIS RUNS BEFORE PAPER A IS SUBMITTED
------------------------------------------
Every cross-subject content result in this project holds out SUBJECTS. This
holds out PROMPTS, which asks a different and sharper question. A decoder
trained on plus/minus nasal over nine prompts and tested on two it has never
seen cannot be memorising prompt identity. If it clears threshold, it learned
NASALITY, and that is imagined-speech content generalising.

It is therefore the one unrun experiment that could CONTRADICT the paper's
central claim. Publishing "content does not decode" and then discovering in a
follow-up that it does under a held-out-prompt design would mean correcting the
headline in one's own second paper.

THE ORDER, AND WHY IT IS NOT OPTIONAL
--------------------------------------
Two forms, and (a) bounds (b):

  (a) LOPO         seen subject, unseen prompt          the ceiling
  (b) LOSO x LOPO  unseen subject AND unseen prompt     the real target

(b) is strictly harder: it removes the prompt AND the subject. If (a) is at
chance then (b) cannot be above it, and running (b) anyway would generate a
family of tests whose only possible yield is false positives. So (b) runs only
where (a) shows something, and every skip is named. `--force_b` overrides this
for inspection, and says so in the run record.

THE CONTROL THAT IS MANDATORY HERE
-----------------------------------
`word_vs_phoneme` decodes at 0.8371 across 14 of 14 subjects in this project's
own diagnostics. Any KaraOne contrast whose classes partly separate words from
phonemes can therefore score above chance on prompt TYPE and duration while
decoding no phonology at all, and that control has already reduced one spoken
effect by 61% and eliminated an imagined one outright. Every contrast is
therefore run twice: over all 11 prompts, and over the 7 phonemes alone.

`karaone_uw` has exactly one positive prompt among the phonemes (`/uw/`), so
holding it out leaves nothing positive to train on and the phoneme-only form
does not exist. That is reported as a skip, never silently dropped: a missing
row and a null row look identical in a table and mean opposite things.

Usage
-----
    python scripts/prompt_holdout.py
    python scripts/prompt_holdout.py --tasks karaone_nasal --form a
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, _os.environ["OMP_NUM_THREADS"])

import argparse                                                    # noqa: E402
import dataclasses                                                 # noqa: E402
import json                                                        # noqa: E402
import sys                                                         # noqa: E402
import time                                                        # noqa: E402
import warnings                                                    # noqa: E402
from pathlib import Path                                           # noqa: E402
from typing import Dict, List                                      # noqa: E402

import numpy as np                                                 # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.tasks import TASKS                                    # noqa: E402
from scripts.build_cache import load_cache                         # noqa: E402
from src.eval import protocols as P                                # noqa: E402
from src.eval.protocols import (assert_split_valid, split_hash,    # noqa: E402
                                subset, valid_prompt_holdouts)
from src.eval.stats import (binom_sig_threshold, fdr_bh,           # noqa: E402
                            group_test)
from src.models.bandpower import (FILTER_BANK, bandpower_features,  # noqa: E402
                                  make_classifier)
from src.preprocessing.channels import select_channels             # noqa: E402
from src.utils.result_logger import ResultLogger                   # noqa: E402

SFREQ = 128.0
WINDOW = (0.0, 5.0)
PHONEMES = {"/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/"}
TASK_NAMES = ["karaone_nasal", "karaone_bilabial", "karaone_iy",
              "karaone_uw", "karaone_cv"]


def label_maps(task) -> Dict[str, Dict[str, int]]:
    """
    The all-prompt map, and the phoneme-only control map where one exists.

    A variant is only included if it yields at least one SCORABLE hold-out.
    Testing that both classes are merely present is not enough, and
    `karaone_uw` is why: restricted to phonemes it has exactly one positive
    (`/uw/`), so both classes are present, yet holding the positive out leaves
    nothing positive to train on and every hold-out is invalid. Checking class
    presence would have created a variant that produces no folds and then
    reports as an empty result, which in a table is indistinguishable from a
    null.
    """
    out = {"all_prompts": dict(task.label_map)}
    ph = {p: c for p, c in task.label_map.items() if p in PHONEMES}
    if len(set(ph.values())) > 1 and valid_prompt_holdouts(ph):
        out["phonemes_only"] = ph
    return out


def prepare(cache, lmap):
    """
    Trials are RELABELLED to the binary task label before any split is drawn.

    `assert_split_valid` reads `trial.label`, and a cached trial's label is its
    PROMPT code. Left unchanged, the assertion sees prompt codes present in
    test and absent from train and raises, which is precisely what holding out
    a prompt does by design. The class it must actually police is the
    phonological one, so the trials carry that.
    """
    b = load_cache(cache, load_X=True)
    keep = [i for i, t in enumerate(b.trials) if t.prompt in lmap]
    X, _ = select_channels(b.X[keep], "scalp", rereference=True)
    y = np.array([lmap[b.trials[i].prompt] for i in keep])
    trials = [dataclasses.replace(b.trials[i], label=int(v))
              for i, v in zip(keep, y)]
    F = bandpower_features(X, SFREQ, WINDOW[0], WINDOW, list(FILTER_BANK))
    return b, trials, F, y


def score_fold(F, y, tr, te, seed):
    clf = make_classifier(seed).fit(F[tr], y[tr])
    return clf.predict(F[te])


def run_cell(task_name, variant, form, lmap, bundle, trials, F, y, a) -> Dict:
    t0 = time.time()
    holdouts = valid_prompt_holdouts(lmap)
    label_fn = (lambda t: lmap[t.prompt])
    subs = np.array([t.subject for t in trials])
    per_sub: Dict[str, List[float]] = {}
    n_te_per_sub: Dict[str, int] = {}
    n_folds = 0

    for held in holdouts:
        gen = (P.leave_one_prompt_out(trials, held, label_fn, seed=a.seed)
               if form == "a"
               else P.loso_x_prompt(trials, held, label_fn, seed=a.seed))
        const = P.LOPO if form == "a" else P.LOSO_X_LOPO
        for tr, va, te, meta in gen:
            tr = np.concatenate([tr, va])
            assert_split_valid(subset(trials, tr), [], subset(trials, te),
                               const, require_val=False)
            # The property this stage exists to test: no held-out prompt may
            # appear in training, or "generalises to an unseen prompt" is false
            # by construction.
            assert not ({trials[i].prompt for i in tr} & set(held)), \
                f"held-out prompt leaked into training for {held}"
            pred = score_fold(F, y, tr, te, a.seed)
            n_folds += 1
            for s in np.unique(subs[te]):
                m = subs[te] == s
                per_sub.setdefault(s, []).append(float((pred[m] ==
                                                        y[te][m]).mean()))
                n_te_per_sub[s] = n_te_per_sub.get(s, 0) + int(m.sum())

    if not per_sub:
        return {}
    accs = [float(np.mean(v)) for _, v in sorted(per_sub.items())]
    n_te = int(np.mean(list(n_te_per_sub.values())))
    thr = binom_sig_threshold(n_te, 2)
    g = group_test(accs, 0.5)

    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone",
        protocol=("leave-one-prompt-out" if form == "a"
                  else "LOSO + leave-one-prompt-out"),
        task=f"S6B_{task_name}_{variant}_form{form}",
        task_name=f"s6b_{task_name}_{variant}_{form}",
        class_names=["minus", "plus"],
        config={"task": task_name, "variant": variant, "form": form,
                "n_holdout_combinations": len(holdouts),
                "holdouts": ["+".join(h) for h in holdouts],
                "n_folds": n_folds, "n_prompts": len(lmap),
                "prompts": sorted(lmap),
                "n_features": int(F.shape[1]), "n_trials": int(len(y)),
                "cache": bundle.trials[0].dataset and TASKS[task_name].cache_key,
                "channels": "scalp_62_rereferenced",
                "sfreq": SFREQ, "window_s": list(WINDOW), "C": 0.1,
                "seed": a.seed, "forced": bool(a.force_b and form == "b"),
                "omp_num_threads": _os.environ.get("OMP_NUM_THREADS")},
        seed=a.seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=TASKS[task_name].cache_key,
        cache_sha256=bundle.cache_sha256,
        alignment_mode="none",
        normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(
            f"S6B, {task_name} ({variant}), form {form}. Holds out PROMPTS "
            f"rather than subjects: a decoder trained on the remaining prompts "
            f"and tested on prompts it has never seen cannot be memorising "
            f"prompt identity, so above chance here means the phonological "
            f"FEATURE generalised. Form (a) is seen-subject/unseen-prompt and "
            f"bounds form (b), which additionally holds out the subject. "
            f"Averaged over all {len(holdouts)} valid hold-out combinations, "
            f"each taking one prompt from EACH side so the test set is never "
            f"single-class. The phoneme-only variant is the mandatory control: "
            f"word_vs_phoneme decodes at 0.8371 across 14/14 subjects here, so "
            f"a contrast whose classes partly separate words from phonemes can "
            f"score on prompt type and duration while decoding no phonology. "
            f"An assertion checks per fold that no held-out prompt reached "
            f"training. Channels are the 62 scalp electrodes re-referenced to "
            f"their own mean."))
    for s, acc in zip(sorted(per_sub), accs):
        n = n_te_per_sub[s]
        c = int(round(acc * n))
        logger.add_fold(s, np.zeros(n, int),
                        np.concatenate([np.zeros(c, int),
                                        np.ones(n - c, int)]),
                        split_hash=split_hash(trials, [], []), n_val=0)
    logger.write(verbose=False)

    return {"task": task_name, "variant": variant, "form": form,
            "n_holdouts": len(holdouts), "n_folds": n_folds,
            "accuracy": float(np.mean(accs)), "per_subject": accs,
            "chance": 0.5, "threshold": float(thr),
            "n_above": int(sum(1 for x in accs if x >= thr)),
            "n_subjects": len(accs), "n_test_per_subject": n_te,
            "wilcoxon_p": float(g["wilcoxon_p"]),
            "ci95_lo": float(g["ci95_lo"]), "ci95_hi": float(g["ci95_hi"]),
            "run_id": logger.run_id,
            "wall_clock_s": round(time.time() - t0, 1)}


def main(a) -> int:
    t0 = time.time()
    cells: List[Dict] = []
    skipped: List[str] = []
    cache_data: Dict = {}

    print("FORM (a): seen subject, unseen prompt. This bounds form (b).\n",
          flush=True)
    print(f"{'task':<18}{'variant':<15}{'holdouts':>9}{'acc':>9}{'thr':>7}"
          f"{'subj':>8}{'p':>9}", flush=True)
    for name in a.tasks:
        task = TASKS[name]
        for variant, lmap in label_maps(task).items():
            # Key on the label MAP, not the prompt names. Every KaraOne
            # contrast spans the same 11 prompts, so keying on names alone
            # made nasal, bilabial and iy collide: the second task reused
            # the first's relabelled trials AND its y vector, and would
            # have reported one contrast's result under another's name.
            # assert_split_valid caught it, but only because the two
            # labellings happened to disagree on a held-out prompt.
            key = (task.cache_key, tuple(sorted(lmap.items())))
            if key not in cache_data:
                cache_data[key] = prepare(task.cache_key, lmap)
            b, trials, F, y = cache_data[key]
            c = run_cell(name, variant, "a", lmap, b, trials, F, y, a)
            if not c:
                skipped.append(f"{name}/{variant}/a: no scorable holdouts")
                continue
            cells.append(c)
            print(f"{name:<18}{variant:<15}{c['n_holdouts']:>9}"
                  f"{c['accuracy']:>9.4f}{c['threshold']:>7.3f}"
                  f"{c['n_above']:>5}/{c['n_subjects']:<2}"
                  f"{c['wilcoxon_p']:>9.4f}", flush=True)
        if "phonemes_only" not in label_maps(task):
            msg = (f"{name}/phonemes_only: only one positive prompt among the "
                   f"7 phonemes, so holding it out leaves nothing positive to "
                   f"train on. The phoneme-only form does not exist for this "
                   f"contrast.")
            skipped.append(msg)
            print(f"{name:<18}{'phonemes_only':<15}  SKIPPED (see notes)",
                  flush=True)

    # Form (b) only where (a) showed something. (b) is strictly harder, so
    # running it under a failed (a) can only manufacture false positives.
    promising = {(c["task"], c["variant"]) for c in cells
                 if c["form"] == "a" and c["wilcoxon_p"] < 0.05}
    print(f"\nFORM (b): unseen subject AND unseen prompt.", flush=True)
    if not promising and not a.force_b:
        print("  No form-(a) cell reached p < 0.05, and (b) is strictly "
              "harder.\n  Running it could only produce false positives, so "
              "it is SKIPPED.\n  Use --force_b to run it anyway for "
              "inspection.", flush=True)
        skipped.append("form b: skipped because no form-(a) cell reached "
                       "p<0.05 and (b) is strictly harder")
    else:
        print(f"{'task':<18}{'variant':<15}{'holdouts':>9}{'acc':>9}{'thr':>7}"
              f"{'subj':>8}{'p':>9}", flush=True)
        for name in a.tasks:
            task = TASKS[name]
            for variant, lmap in label_maps(task).items():
                if not a.force_b and (name, variant) not in promising:
                    continue
                b, trials, F, y = cache_data[(task.cache_key,
                                              tuple(sorted(lmap.items())))]
                c = run_cell(name, variant, "b", lmap, b, trials, F, y, a)
                if not c:
                    continue
                cells.append(c)
                print(f"{name:<18}{variant:<15}{c['n_holdouts']:>9}"
                      f"{c['accuracy']:>9.4f}{c['threshold']:>7.3f}"
                      f"{c['n_above']:>5}/{c['n_subjects']:<2}"
                      f"{c['wilcoxon_p']:>9.4f}", flush=True)

    if cells:
        rej, q = fdr_bh([c["wilcoxon_p"] for c in cells])
        for c, qq, ok in zip(cells, q, rej):
            c["q_value"] = float(qq)
            c["survives_fdr"] = bool(ok)
        print(f"\nBenjamini-Hochberg across the family of {len(cells)}: "
              f"{int(sum(rej))} survive", flush=True)
        for c in cells:
            if c["survives_fdr"]:
                print(f"  SURVIVES  {c['task']} {c['variant']} form "
                      f"{c['form']}  acc={c['accuracy']:.4f}  "
                      f"q={c['q_value']:.4f}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"seed": a.seed, "sfreq": SFREQ, "window_s": list(WINDOW),
         "omp_num_threads": _os.environ.get("OMP_NUM_THREADS"),
         "skipped": skipped, "cells": cells,
         "wall_clock_s": round(time.time() - t0, 1)}, indent=1),
        encoding="utf-8")
    print(f"\nwrote {out}  ({len(cells)} cells, {time.time() - t0:.0f} s)")
    for s in skipped:
        print(f"  SKIPPED {s}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--form", default="both", choices=["a", "b", "both"])
    ap.add_argument("--force_b", action="store_true",
                    help="run form (b) even where form (a) failed; recorded in "
                         "the run config, since it can only add false positives")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="result_logs/prompt_holdout_cells.json")
    args = ap.parse_args()
    args.tasks = (TASK_NAMES if args.tasks == "all"
                  else [t.strip() for t in args.tasks.split(",")])
    for t in args.tasks:
        if t not in TASKS:
            ap.error(f"unknown task {t}; known: {TASK_NAMES}")
    raise SystemExit(main(args))

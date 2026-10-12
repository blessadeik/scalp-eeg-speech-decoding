#!/usr/bin/env python3
"""
Phase 3 — how accurately does the model predict each individual WORD?

WHY THIS EXISTS
---------------
Every accuracy this project reports is an N-way forced choice averaged over
classes and over subjects. On BCIC2020-3 that number is 0.3273 against a chance
of 0.200, and read alone it looks like a decoder that barely works. The user's
question — "what is the point of this research if we cannot tell how accurately
the model predicts a certain word" — is the right one, and it has always been
answerable from data already on disk.

Two things the averaged number hides:

  1. PER-CLASS structure. Every logged run carries `folds[*].per_class`
     (recall/precision/F1 per class) and `folds[*].confusion`, written by
     `ResultLogger.add_fold` since S0. Only `scripts/make_c8_report.py` has ever
     surfaced them. No new runs are needed to answer "which words work and which
     words are they confused with". Part 1 below is pure re-reading.

  2. PAIRWISE separability. A 5-way accuracy of 0.33 is consistent with every
     PAIR of phrases separating at ~0.67 — which is a usable two-choice switch,
     and a yes/no BCI is a real assistive device. An N-way accuracy cannot
     distinguish "uniformly poor" from "good pairwise, diluted by a 5-way
     forced choice". Part 2 measures the latter, as new logged runs.

Pairwise balanced accuracy is also what the careful literature has converged on,
precisely so corpora with different class counts can be compared: the 2026
cross-dataset evaluation (researchsquare rs-9694892) reports a best model of
62.7% on this dataset under exactly this metric. See
`result_logs/benchmark_comparison.md`.

THE BAND SPLIT IS NOT OPTIONAL HERE
-----------------------------------
S18 found this dataset's within-subject decoding rises monotonically with
frequency and peaks at 62-100 Hz — the myogenic signature (Muthukumaraswamy
2013, Front Hum Neurosci 7:138). So a pairwise number computed over all bands
would be an encouraging figure that is substantially muscle, and quoting it
without the split would repeat the exact error C8 and S17 were built to catch.
Every pairwise cell therefore runs three times: 8-30 Hz (the neurally plausible
mu/beta plateau), 62-100 Hz (the suspected myogenic band), and both together.
**The difference between those three columns is the finding; the headline
number is not.**

All three bandsets read the SAME 256 Hz / 1-100 Hz cache, so the comparison
between them is internal and fair. It is not comparable to the 128 Hz cells in
`bcic2020_bandpower.py`, for the reason `docs/DATASETS.md` 2.3b records about
brick-wall masking.

Usage
-----
    python scripts/per_word_report.py                  # everything
    python scripts/per_word_report.py --skip_pairwise  # part 1 only, seconds
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                             # noqa: E402
from src.eval import protocols as P                                    # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset   # noqa: E402
from src.eval.stats import binom_sig_threshold, fdr_bh, group_test     # noqa: E402
from src.models.bandpower import bandpower_features, make_classifier    # noqa: E402
from src.utils.result_logger import ResultLogger                       # noqa: E402

CACHE = "bcic2020_imagined5_256.0hz_1.0-100.0"
SFREQ = 256.0
WINDOW_S = (0.0, 3.10546875)

# `mu_8_13` is the load-bearing one, and it was added after a first pass.
# Surface EMG is broadband from roughly 20 Hz upward (Muthukumaraswamy 2013,
# Front Hum Neurosci 7:138), so an 8-30 Hz result is NOT automatically clean —
# its upper third overlaps the myogenic floor, and S18's own 5-way ladder rises
# monotonically inside the plateau (8-13: 0.264, 13-20: 0.284, 20-30: 0.308),
# which is what you would expect if muscle were bleeding into the top of it.
# 8-13 Hz sits entirely below the EMG floor. Whatever survives there cannot be
# explained by the myogenic account, and that is the only band here for which
# that sentence is true.
BANDSETS: "OrderedDict[str, List]" = OrderedDict([
    ("mu_8_13", [(8.0, 13.0)]),
    ("neural_8_30", [(8.0, 30.0)]),
    ("high_62_100", [(62.0, 100.0)]),
    ("both", [(8.0, 30.0), (62.0, 100.0)]),
])

# Articulatory extent of each phrase, used ONLY to read the confusion geometry.
# A myogenic account predicts separation tracks gross articulatory duration; a
# linguistic-content account does not. This is a post-hoc descriptive statistic
# and is reported as such — it selects nothing and tunes nothing.
SYLLABLES = {"Hello": 2, "Help me": 2, "Stop": 1, "Thank you": 2, "Yes": 1}

# LOSO was added on 2026-08-20, after the first pairwise pass, and it is not an
# afterthought: this project's question is matching an EEG signal to an imagined
# word ACROSS PARTICIPANTS, and every pairwise cell before that date was
# within-subject — so the one effect the myogenic account could not absorb had
# never been tested on the axis the thesis is actually about.
PROTOCOL_LABEL = {"within_subject": "within-subject-5fold", "loso": "LOSO"}

# The headline multi-class CONTENT families. Diagnostic, synthetic-injection and
# artifact-battery tasks are excluded: their per-class structure describes an
# injected effect or an artifact probe, not a word.
#
# EVERY FAMILY IS KEYED ON THE CACHE, NOT ON class_names, AND THAT IS LOAD-BEARING.
# ds003626 runs predating the S0-PRE-A relabel carry class names from the WRONG
# condition mapping: two LOSO runs say `inner/*` while training on cache
# `..._c0_...`, which is PRONOUNCED, and three say `pronounced/*` on `..._c1_...`,
# which is INNER. Selecting the best run in a family by class-name string would
# therefore report an overt-speech run — the one S2 C8 found to be muscular — as
# the project's inner-speech per-word result. PROTOCOL.md is explicit that the
# condition must be resolved through the cache, never through a stored name.
#
# `display` gives the honest per-class labels in class-index order, so the table
# is right even when the run's own `class_names` are not.
HEADLINE_TASKS: Sequence[Dict] = (
    {"label": "BCIC2020-3 — 5 imagined phrases (covert)",
     "dataset": "bcic2020", "tasks": ("5class_imagined_phrase",),
     "cache_contains": "bcic2020_imagined5",
     "display": ("Hello", "Help me", "Stop", "Thank you", "Yes")},

    {"label": "ds003626 — 4 INNER-speech direction words",
     "dataset": "inner_speech", "tasks": ("4class_action",),
     "cache_contains": "inner_speech_c1_action",
     "display": ("arriba/up", "abajo/down", "derecha/right", "izquierda/left")},

    {"label": "ds003626 — 4 PRONOUNCED direction words (S2 C8: muscular)",
     "dataset": "inner_speech", "tasks": ("4class_action",),
     "cache_contains": "inner_speech_c0_action",
     "display": ("arriba/up", "abajo/down", "derecha/right", "izquierda/left")},

    {"label": "KaraOne — 4 imagined words",
     "dataset": "karaone", "tasks": ("4class_imagined", "4class_action"),
     "cache_contains": "karaone_imagined_words",
     "display": ("gnaw", "knew", "pat", "pot")},

    {"label": "KaraOne — 11 imagined prompts",
     "dataset": "karaone", "tasks": ("11class_action",),
     "cache_contains": "karaone_imagined_all",
     "display": None},

    {"label": "KaraOne — 11 spoken prompts (overt)",
     "dataset": "karaone", "tasks": ("11class_action",),
     "cache_contains": "karaone_spoken_all",
     "display": None},

    {"label": "KaraOne — 7 imagined phonemes",
     "dataset": "karaone", "tasks": ("7class_action",),
     "cache_contains": "karaone_imagined_phonemes",
     "display": None},

    {"label": "KaraOne — 7 spoken phonemes (overt)",
     "dataset": "karaone", "tasks": ("7class_action",),
     "cache_contains": "karaone_spoken_phonemes",
     "display": None},
)


# ===========================================================================
# Part 1 — per-word metrics from runs that already exist
# ===========================================================================

def _pooled_per_class(confusion: np.ndarray,
                      class_names: Sequence[str]) -> List[Dict]:
    """
    Recall / precision / F1 per class from the TRIAL-POOLED confusion matrix.

    Pooled rather than averaged over folds. Averaging per-fold recalls weights a
    fold with 4 trials of a class the same as one with 40, and under LOSO the
    per-subject trial counts genuinely differ. Pooling is also what makes the
    numbers reconcile with the confusion matrix printed beside them.
    """
    out = []
    for i, name in enumerate(class_names):
        tp = float(confusion[i, i])
        support = float(confusion[i].sum())
        predicted = float(confusion[:, i].sum())
        rec = tp / support if support else float("nan")
        prec = tp / predicted if predicted else float("nan")
        f1 = (2 * prec * rec / (prec + rec)
              if predicted and support and (prec + rec) > 0 else 0.0)
        out.append({"class": name, "support": int(support), "recall": rec,
                    "precision": prec, "f1": f1,
                    "n_predicted": int(predicted)})
    return out


def _load_runs() -> List[Dict]:
    runs = []
    for p in sorted((PROJECT_ROOT / "result_logs" / "runs").glob("*.json")):
        try:
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return runs


def _cache_corrections() -> Dict[str, str]:
    """
    run_id -> the cache the run ACTUALLY used, for runs whose JSON names the
    wrong one. result_logs/ is append-only, so `scripts/bcic2020_bandpower.py`'s
    2026-08-20 provenance defect is repaired by this record rather than by
    editing the runs. Resolving it here is what keeps the cache-keyed family
    selection above correct: without it the two `wide_*` cells would be filed
    under whichever family matched their misrecorded name.
    """
    p = PROJECT_ROOT / "result_logs" / "cache_corrections.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {c["run_id"]: c["actual"]["cache"] for c in d.get("corrections", [])}


_CACHE_FIX = _cache_corrections()


def _run_cache(d: Dict) -> str:
    fixed = _CACHE_FIX.get(d.get("run_id", ""))
    if fixed:
        return fixed
    return d.get("cache") or (d.get("config") or {}).get("cache") or ""


def _summarize(fam: Dict, best: Dict, protocol: str, n_pool: int,
               tag: str = "best") -> Dict:
    names = list(fam["display"] or best["class_names"])
    if len(names) != len(best["class_names"]):
        raise RuntimeError(
            f"{fam['label']}: display names give {len(names)} classes but run "
            f"{best['run_id']} logged {len(best['class_names'])} — the label "
            f"override would silently misname every row")
    conf = np.zeros((len(names), len(names)), dtype=float)
    for f in best["folds"]:
        conf += np.asarray(f["confusion"], dtype=float)
    per_subject = [f["accuracy"] for f in best["folds"]]
    n_per = int(np.mean([f["n_test"] for f in best["folds"]]))
    g = group_test(per_subject, 1.0 / len(names))
    return {
        "family": fam["label"], "dataset": fam["dataset"],
        "selection": tag, "protocol": protocol,
        "run_id": best["run_id"], "model": best["model"],
        "task": best.get("task"), "cache": _run_cache(best),
        "feature_set": (best.get("config") or {}).get("feature_set"),
        "accuracy": best.get("accuracy"),
        "chance": 1.0 / len(names),
        "threshold": float(binom_sig_threshold(n_per, len(names))),
        "n_test_per_subject": n_per, "n_subjects": len(best["folds"]),
        "wilcoxon_p": g["wilcoxon_p"],
        "ci95_lo": g["ci95_lo"], "ci95_hi": g["ci95_hi"],
        "n_candidates": n_pool,
        "logged_class_names": best["class_names"],
        "class_names": names,
        "per_class": _pooled_per_class(conf, names),
        "confusion": conf.tolist(),
    }


# Feature sets whose passband lies inside the mu/beta plateau, i.e. where a
# result is neurally plausible rather than plausibly myogenic. Used to report a
# NEURAL-BAND cell beside the best cell whenever the best one is high-frequency
# — otherwise "our best per-word accuracy" silently becomes a muscle number.
NEURAL_FEATURE_SETS = {"plateau_8_30", "band_8_13", "band_13_20", "band_20_30",
                       "v4_8-30", "S17_v4_8-30"}
HIGH_FEATURE_PREFIXES = ("wide_", "band_30_45", "v4_30-45", "v4_45-100")


def per_word_from_logs(runs: Sequence[Dict]) -> List[Dict]:
    """
    For each headline family x protocol, take the BEST-accuracy valid run and
    report its per-word metrics. No new computation — this reads folds that
    were logged when the run was made.

    "Best" rather than "most recent" because the question is what the pipeline
    can do per word at its best, and because these families mix decoders and
    feature sets. `run_id`, `model`, `cache` and `feature_set` are all carried
    through so the choice is auditable rather than asserted.

    When the winner is a high-frequency cell, the best NEURAL-BAND cell is
    reported alongside it. That is not decoration: on BCIC2020-3 the best
    within-subject cell is 62-100 Hz, and quoting it unqualified as "per-word
    accuracy" would present the myogenic band as the project's result.
    """
    out = []
    for fam in HEADLINE_TASKS:
        cands = [d for d in runs
                 if d.get("dataset") == fam["dataset"]
                 and d.get("task") in fam["tasks"]
                 and fam["cache_contains"] in _run_cache(d)
                 and d.get("status") != "INVALID"
                 # Pre-S0 runs left `accuracy` unresolved at the top level.
                 # They cannot be ranked, so they cannot be the "best" cell.
                 and d.get("accuracy") is not None
                 and d.get("folds") and d["folds"][0].get("per_class")]
        for protocol in ("within-subject-5fold", "LOSO"):
            pool = [d for d in cands if d.get("protocol") == protocol]
            if not pool:
                continue
            best = max(pool, key=lambda d: d.get("accuracy") or 0.0)
            out.append(_summarize(fam, best, protocol, len(pool)))

            fs = (best.get("config") or {}).get("feature_set") or ""
            if any(fs.startswith(h) for h in HIGH_FEATURE_PREFIXES):
                neural = [d for d in pool
                          if ((d.get("config") or {}).get("feature_set")
                              in NEURAL_FEATURE_SETS)]
                if neural:
                    nb = max(neural, key=lambda d: d.get("accuracy") or 0.0)
                    out.append(_summarize(fam, nb, protocol, len(neural),
                                          tag="best_neural_band"))
    return out


def confusion_geometry(cell: Dict) -> Optional[Dict]:
    """
    Does confusion mass concentrate inside syllable-count groups?

    BCIC2020-3 only, where the phrase lengths differ. A decoder reading
    articulatory duration confuses phrases of equal length; one reading
    linguistic identity has no reason to. The expected fraction under a decoder
    with no such preference is computed from the actual off-diagonal support,
    not assumed uniform.
    """
    names = cell["class_names"]
    if set(names) != set(SYLLABLES):
        return None
    C = np.asarray(cell["confusion"], dtype=float)
    off = C.copy()
    np.fill_diagonal(off, 0.0)
    same = np.array([[SYLLABLES[a] == SYLLABLES[b] for b in names]
                     for a in names], dtype=float)
    np.fill_diagonal(same, 0.0)
    total = off.sum()
    if total <= 0:
        return None
    # Expected: redistribute each row's off-diagonal mass uniformly over the
    # other classes, so the baseline reflects THIS row support, not uniformity.
    row_off = off.sum(1)
    k = len(names) - 1
    expected = float((row_off * (same.sum(1) / k)).sum() / total)
    return {"observed": float((off * same).sum() / total),
            "expected": expected, "n_offdiag_trials": int(total)}


# ===========================================================================
# Part 2 — pairwise separability, as new logged runs
# ===========================================================================

def pairwise_cells(bundle, y, names: Sequence[str], a,
                   done: Optional[Dict] = None) -> List[Dict]:
    """
    One logged run per (protocol, band set, word pair).

    `done` carries cells from a previous invocation, keyed by
    (protocol, bandset, pair), and they are reused rather than recomputed.
    A band set or protocol added later — as `mu_8_13` and then `loso` were —
    would otherwise mint a second logged run for every cell that already exists.
    That is not corruption (result_logs/ is append-only and `_claim_run_id`
    disambiguates), but a family of duplicate runs makes "how many cells were
    there" unanswerable by counting.
    """
    trials = bundle.trials
    done = dict(done or {})
    # A cell that is being asked for a null it does not have is NOT done. It has
    # to be recomputed so the control runs the identical pipeline and attaches
    # to a run JSON — a null computed beside a run it is not recorded in would
    # satisfy invariant 5 only on paper.
    if a.n_shuffle:
        for k, c in list(done.items()):
            if k[1] in a.shuffle_bands and not c.get("shuffle_control"):
                del done[k]

    out: List[Dict] = []
    pairs = list(itertools.combinations(range(len(names)), 2))
    for protocol in a.protocols:
        for bandset, bands in BANDSETS.items():
            keys = [(protocol, bandset, (names[i], names[j])) for i, j in pairs]
            if all(k in done for k in keys):
                print(f"\n--- pairwise, {protocol}/{bandset}: all cells already "
                      f"logged, reusing ---", flush=True)
                out += [done[k] for k in keys]
                continue

            print(f"\n--- pairwise, {protocol}/{bandset} ({bands}) ---",
                  flush=True)
            t0 = time.time()
            F = bandpower_features(bundle.X, SFREQ, WINDOW_S[0], WINDOW_S, bands)
            print(f"    features {F.shape} in {time.time() - t0:.0f} s",
                  flush=True)
            out += _pairwise_bandset(bundle, y, names, a, protocol, bandset,
                                     bands, F, pairs, done)

    # FDR across the whole family, per PROTOCOL.md invariant 6's family rule.
    # Recomputed over the WHOLE family every time, including reused cells:
    # adding a band set or a protocol enlarges the family, so a stored p_adj
    # from the smaller family would be stale and too permissive.
    rejected, p_adj = fdr_bh([c["wilcoxon_p"] for c in out])
    for c, r, q in zip(out, rejected, p_adj):
        c["fdr_reject"] = bool(r)
        c["p_adj"] = float(q)
    return out


def _pairwise_bandset(bundle, y, names, a, protocol, bandset, bands, F, pairs,
                      done) -> List[Dict]:
    trials = bundle.trials
    out: List[Dict] = []
    for ia, ib in pairs:
        na, nb = names[ia], names[ib]
        if (protocol, bandset, (na, nb)) in done:
            out.append(done[(protocol, bandset, (na, nb))])
            continue
        rows = np.flatnonzero((y == ia) | (y == ib))
        yb = (y[rows] == ib).astype(int)
        # Relabel so protocols.py stratifies and asserts on the BINARY axis
        # rather than on the cache's 5 phrase codes. Without this a fold could
        # be stratified on a class that no longer exists in the task while
        # every assertion still passed.
        sub_trials = [dataclasses.replace(t, label=int(v))
                      for t, v in zip(subset(trials, rows), yb)]
        Fp = F[rows]

        logger = ResultLogger(
            model="bandpower_lr", dataset="bcic2020",
            protocol=PROTOCOL_LABEL[protocol],
            task=f"pairwise_{na}_vs_{nb}".replace(" ", "-"),
            task_name=f"perword_pairwise_{bandset}",
            class_names=[na, nb],
            config={"pair": f"{na}|{nb}", "bandset": bandset,
                    "protocol_key": protocol,
                    "feature_bands_hz": str([list(b) for b in bands]),
                    "n_features": int(Fp.shape[1]),
                    "cache": CACHE, "sfreq": SFREQ, "C": 0.1,
                    "tmin": WINDOW_S[0], "tmax": WINDOW_S[1],
                    "seed": a.seed, "omp_num_threads": a.omp,
                    "syllables": f"{SYLLABLES[na]}|{SYLLABLES[nb]}"},
            seed=a.seed, device="cpu",
            val_source="none — this model performs no model selection; it is "
                       "fitted once on the training rows and scored once",
            cache=CACHE, cache_sha256=bundle.cache_sha256,
            alignment_mode="none",
            normalization_mode="log_bandpower_train_scaler",
            uses_target_unlabelled=False,
            notes=(
                f"Phase 3 per-word, pairwise: {na} vs {nb}, {bandset}, "
                f"{PROTOCOL_LABEL[protocol]}. A 5-way accuracy of 0.3273 "
                f"cannot distinguish 'uniformly poor' from 'good pairwise, "
                f"diluted by a 5-way forced choice'; this measures the latter, "
                f"which is also the metric the 2026 cross-dataset evaluation "
                f"uses (best model 62.7% on this dataset, researchsquare "
                f"rs-9694892). Band-split because S18 found this dataset's "
                f"within-subject decoding climbs monotonically with frequency "
                f"and peaks at 62-100 Hz, so a pairwise number pooled over "
                f"bands would be substantially muscle; 8-13 Hz is the only "
                f"band sitting entirely below the ~20 Hz floor of surface EMG "
                f"(Muthukumaraswamy 2013, Front Hum Neurosci 7:138). LOSO is "
                f"the protocol this project's actual question lives on — "
                f"matching signal to imagined word ACROSS participants — and "
                f"every pairwise cell before 2026-08-20 was within-subject."))

        def score(labels, log):
            """
            One full pass. The SAME function serves the parent run and every
            shuffle draw, which is what makes the null the null of this
            pipeline rather than of a re-implementation of it.
            """
            gen = (P.within_subject_kfold(sub_trials, seed=a.seed, k=5,
                                          val_frac=0.2)
                   if protocol == "within_subject"
                   else P.loso(sub_trials, seed=a.seed, val_frac=0.2))
            const = (P.WITHIN_SUBJECT_KFOLD if protocol == "within_subject"
                     else P.LOSO)
            by_sub: "OrderedDict[str, Dict]" = OrderedDict()
            for tr, va, te, meta in gen:
                tr = np.concatenate([tr, va])   # no model selection to leak
                if log is not None:             # asserted once, not 200x
                    assert_split_valid(subset(sub_trials, tr), [],
                                       subset(sub_trials, te), const,
                                       require_val=False)
                h = (split_hash(subset(sub_trials, tr), [],
                                subset(sub_trials, te)) if log is not None
                     else "")
                clf = make_classifier(a.seed).fit(Fp[tr], labels[tr])
                r = by_sub.setdefault(meta["test_subject"],
                                      {"t": [], "p": [], "h": [], "n": 0})
                r["t"].append(labels[te]); r["p"].append(clf.predict(Fp[te]))
                r["h"].append(h); r["n"] += len(tr)
            accs = []
            for sub, r in by_sub.items():
                yt = np.concatenate(r["t"]); yp = np.concatenate(r["p"])
                if log is not None:
                    m = log.add_fold(sub, yt, yp, split_hash=r["h"][0],
                                     n_train=r["n"], n_val=0)
                else:
                    from src.utils.result_logger import fold_metrics
                    m = fold_metrics(yt, yp)
                accs.append(m["accuracy"])
            return accs

        per_subject = score(yb, logger)

        if a.n_shuffle and bandset in a.shuffle_bands:
            from src.eval.shuffle_control import run_shuffle_control
            logger.set_shuffle_control(run_shuffle_control(
                lambda perm, i: float(np.mean(score(perm, None))),
                yb, [t.subject for t in sub_trials],
                n_shuffle=a.n_shuffle, seed=a.seed,
                observed=float(np.mean(per_subject)), chance=0.5,
                progress=False))

        logger.write(verbose=False)

        n_per = int(np.mean([f["n_test"] for f in logger.folds]))
        thr = float(binom_sig_threshold(n_per, 2))
        g = group_test(per_subject, 0.5)
        cell = {"pair": [na, nb], "bandset": bandset, "protocol": protocol,
                "protocol_label": PROTOCOL_LABEL[protocol],
                "accuracy": float(np.mean(per_subject)),
                "per_subject": [float(x) for x in per_subject],
                "best_subject": float(np.max(per_subject)),
                "threshold": thr, "n_test_per_subject": n_per,
                "n_above": int(sum(1 for x in per_subject if x >= thr)),
                "n_subjects": len(per_subject),
                "wilcoxon_p": float(g["wilcoxon_p"]),
                "ci95_lo": float(g["ci95_lo"]),
                "ci95_hi": float(g["ci95_hi"]),
                "run_id": logger.run_id,
                "shuffle_control": logger.shuffle_control,
                "status": logger.status,
                "same_syllable_count": SYLLABLES[na] == SYLLABLES[nb],
                "syllables": [SYLLABLES[na], SYLLABLES[nb]]}
        out.append(cell)
        sc = logger.shuffle_control
        extra = (f"  null={sc['null_mean']:.4f} p_emp={sc['p_empirical']:.4f}"
                 if sc else "")
        print(f"  {na:<11} vs {nb:<11} {cell['accuracy']:.4f}  "
              f"{cell['n_above']:>2}/{cell['n_subjects']}  "
              f"p={cell['wilcoxon_p']:.4f}  best={cell['best_subject']:.3f}"
              f"{extra}", flush=True)
    return out


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    t0 = time.time()

    runs = _load_runs()
    per_word = per_word_from_logs(runs)
    print(f"part 1: {len(per_word)} headline cells re-read from "
          f"{len(runs)} logged runs")
    for c in per_word:
        geo = confusion_geometry(c)
        if geo:
            c["confusion_geometry"] = geo

    cells: List[Dict] = []
    if not a.skip_pairwise:
        from sklearn.preprocessing import LabelEncoder
        bundle = load_cache(CACHE, load_X=True)
        y = LabelEncoder().fit_transform(bundle.y)
        names = list(bundle.manifest.get("class_names", {}).keys())
        if len(names) != len(np.unique(y)):
            raise RuntimeError(
                f"manifest lists {len(names)} classes but the cache holds "
                f"{len(np.unique(y))} — the name-to-code mapping cannot be "
                f"trusted, and every pairwise label would be mislabelled")
        print(f"\ncache={CACHE}  X={bundle.X.shape}  classes={names}")
        done = {}
        p_prev = Path(a.out)
        if p_prev.exists() and not a.fresh:
            for c in json.loads(p_prev.read_text(encoding="utf-8")
                                ).get("pairwise", []):
                # Cells written before the protocol axis existed carry no
                # `protocol` key and were all within-subject. Defaulting rather
                # than skipping is what stops the first LOSO run from silently
                # re-minting all 40 of them.
                c.setdefault("protocol", "within_subject")
                c.setdefault("protocol_label",
                             PROTOCOL_LABEL[c["protocol"]])
                done[(c["protocol"], c["bandset"], tuple(c["pair"]))] = c
            if done:
                print(f"reusing {len(done)} pairwise cells from {p_prev}")
        cells = pairwise_cells(bundle, y, names, a, done)

    out = {"cache": CACHE, "seed": a.seed, "omp_num_threads": a.omp,
           "window_s": list(WINDOW_S), "syllables": SYLLABLES,
           "per_word_from_logs": per_word, "pairwise": cells,
           "wall_clock_s": round(time.time() - t0, 1)}
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {p}  ({len(per_word)} headline cells, "
          f"{len(cells)} pairwise cells)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--skip_pairwise", action="store_true")
    ap.add_argument("--fresh", action="store_true",
                    help="recompute every pairwise cell instead of reusing "
                         "cells already in --out")
    ap.add_argument("--n_shuffle", type=int, default=0,
                    help="draws for the empirical null; 200 for a cell whose "
                         "number is going to be reported (PROTOCOL.md "
                         "invariant 5)")
    ap.add_argument("--shuffle_bands", default="all",
                    help="comma-separated band sets to run the control on, or "
                         "'all'. Every cell whose number is going to be quoted "
                         "anywhere needs one (invariant 5).")
    ap.add_argument("--protocol", default="both",
                    choices=["both", "within_subject", "loso"])
    ap.add_argument("--out", default="result_logs/per_word_cells.json")
    args = ap.parse_args()
    args.protocols = (["within_subject", "loso"] if args.protocol == "both"
                      else [args.protocol])
    args.shuffle_bands = (set(BANDSETS) if args.shuffle_bands == "all" else
                          {s.strip() for s in args.shuffle_bands.split(",")
                           if s.strip()})
    unknown = args.shuffle_bands - set(BANDSETS)
    if unknown:
        ap.error(f"--shuffle_bands names band set(s) that do not exist: "
                 f"{sorted(unknown)}; known: {sorted(BANDSETS)}")
    raise SystemExit(main(args))
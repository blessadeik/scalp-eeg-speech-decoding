#!/usr/bin/env python3
"""
Stage S15 on real data: can phase carry content that amplitude could not?

WHAT THIS ANSWERS
-----------------
Phase 2 measured the project's blind spot: injected phase and cross-frequency
effects were detected in 0 and 1 of 60 cells respectively, while amplitude
effects were found in 48 of 60. Phase 3.1 built feature families that CAN read
those structures, and validated two of them against injected ground truth --
connectivity recovers an injected inter-ROI phase lag at F = 1786 against 5
clean, and PAC recovers an injected coupling at F = 12 against 2.5, both while
band power sees nothing.

This script runs those validated families on the real recordings.

RUN THE IMPLEMENTATION CHECK FIRST. NOT OPTIONAL.
--------------------------------------------------
    python scripts/connectivity_decoding.py --corpus karaone_state

KaraOne speech-versus-rest is known to decode at 0.6515 from band power after
artifact and elapsed-time controls. The signal is there. A connectivity feature
set that cannot recover it is broken, and every content null this script later
produces would be uninterpretable -- which is precisely the failure mode that
cost this project stages S2 C8 and S17.

The injected-ground-truth tests in tests/test_connectivity_validation.py already
show the features work on synthetic effects. This checks they also work on real
data, where the noise is real and the ROIs are the ones a montage actually has.

Do not read that cell as a scientific result. `docs/DATASETS.md` section 2.5:
rest systematically precedes speech in the same continuous recording, so the
contrast is confounded with elapsed time. It is an instrument check.

THEN THE CONTENT TASKS, in ascending order of what they would cost to believe:

    python scripts/connectivity_decoding.py --corpus karaone      # 7 phonemes
    python scripts/connectivity_decoding.py --corpus ds003626     # 4 words
    python scripts/connectivity_decoding.py --corpus bcic2020     # 5 phrases

LEAKAGE DISCIPLINE IS THE PROJECT'S, UNCHANGED
----------------------------------------------
Splits come from src/eval/protocols.py, assert_split_valid is called before
every fit, and the scaler and classifier are fitted on training rows only. The
feature extraction itself uses no labels and no cross-trial statistics, so it
cannot leak across a split even in principle.

WHAT A POSITIVE RESULT WOULD AND WOULD NOT MEAN
-----------------------------------------------
These features are new to this project, so a positive result is a tripwire
before it is a finding: PROTOCOL.md sets 0.40 for 4-class LOSO and 0.85 for binary
content. Anything above those goes through scripts/verify_breakthrough.py before
it is quoted anywhere. A NEGATIVE result is the more likely outcome and is worth
having either way -- it would extend the project's null from amplitude to phase
and cross-frequency structure, bounded by validated instruments rather than by
the absence of an attempt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import protocols as P                              # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa: E402
from src.preprocessing import connectivity as C                  # noqa: E402
from src.preprocessing import language_rois as LR                # noqa: E402
from src.synthetic import corpora                                # noqa: E402
from src.synthetic.injection import central_roi_indices          # noqa: E402
from src.utils.result_logger import ResultLogger                 # noqa: E402

FAMILIES = ("conn", "pac", "phase", "all")


def prepare(bundle, c) -> Tuple[np.ndarray, List[str]]:
    """(X, ch_names) with KaraOne re-referenced to its own scalp mean.

    THIS IS NOT OPTIONAL AND IT IS NOT A DETAIL. The KaraOne caches are common
    average referenced over all 68 stored channels, six of which are not
    cortical -- including a DEDICATED EMG ELECTRODE. Every stored channel
    therefore carries -1/68 of that EMG signal, and selecting a scalp subset
    does not remove it; only re-referencing the subset to its own mean cancels
    the term (docs/DATASETS.md section 2.6).

    Measured on this very script before the fix was added, PAC over the
    speech-motor ROI on the speech-versus-rest contrast:

        as-run, 68-channel CAR      within 0.7045   LOSO 0.6486
        scalp + re-referenced       within 0.5027   LOSO 0.5145

    The entire above-chance result was the EMG channel arriving through the
    reference. That is the same failure J2 found, where the EMG channel alone
    carried 98.3% of the above-chance accuracy of all 68, and the same failure
    that made two S17 runs uninterpretable.

    ds003626 needs no equivalent step: its EXG electrodes live in a separate
    file and never enter the cache. BCIC2020-3 is all scalp.
    """
    if c.channels == "karaone68":
        from src.preprocessing.channels import select_channels
        X, ch = select_channels(bundle.X, "scalp", rereference=True)
        print(f"  re-referenced to the {len(ch)}-channel scalp mean "
              f"(dropped {bundle.X.shape[1] - len(ch)} non-cortical channels "
              f"AND cancelled their contribution)", flush=True)
        return X, list(ch)
    return bundle.X, list(c.ch_names())


def build_rois(kind: str, ch_names) -> Dict[str, List[int]]:
    """The ROI set the features are computed over.

    `language` is the hypothesis-driven set: Broca and Wernicke with their right
    homologues, so a lateralisation contrast is available. `central` is the
    sensorimotor cap, split in two so connectivity has a pair inside it -- it is
    the region the project's amplitude work has always used, and running both
    separates "phase carries nothing" from "phase carries nothing HERE".
    """
    if kind == "language":
        return LR.all_roi_indices(ch_names)
    if kind == "central":
        try:
            c = central_roi_indices(ch_names)
        except ValueError:
            # After re-referencing, KaraOne's axis is its 62 SCALP channels, not
            # the 68-channel cache axis the registry describes. Its ROI indices
            # are not a constant offset apart -- M1 sits at index 32, in the
            # middle -- so they must be resolved against the axis in hand.
            from src.preprocessing.karaone_rois import _indices
            c = _indices("speech_motor", tuple(ch_names), "scalp axis")
        return {"central_a": c[:len(c) // 2], "central_b": c[len(c) // 2:]}
    raise ValueError(f"unknown ROI set {kind!r}")


def features(X: np.ndarray, c, family: str, rois: Dict[str, List[int]],
             measure: str, ch_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    """(n_trials, n_features) and their names, for one family."""
    kw = dict(sfreq=c.sfreq, ch_names=ch_names, rois=rois, tmin_s=c.tmin_s)
    parts: List[Tuple[np.ndarray, List[str]]] = []
    if family in ("conn", "all"):
        parts.append(C.connectivity_features(X, measure=measure, **kw))
    if family in ("pac", "all"):
        parts.append(C.pac_features(X, **kw))
    if family in ("phase", "all"):
        parts.append(C.phase_features(X, **kw))
    if not parts:
        raise ValueError(f"unknown family {family!r}")
    return (np.concatenate([p[0] for p in parts], axis=1),
            [n for p in parts for n in p[1]])


def make_splits(bundle, c, protocol: str, seed: int):
    """(generator, protocol constant) for one protocol name.

    `within_subject` is pooled 5-fold, which for ds003626 puts trials from the
    SAME recording session on both sides of the split. The manuscript labels
    that protocol optimistic for exactly that reason. `honest` is the one it
    reports: leave-one-session-out where sessions exist, leave-one-block-out
    where they do not.

    The S15 content cells were run under the optimistic protocol. That makes
    their null STRONGER rather than weaker -- the easier protocol also found
    nothing -- but the two must not be compared against each other, and a
    manuscript table mixing them would be doing exactly that.
    """
    if protocol == "loso":
        return P.loso(bundle.trials, seed=seed, val_frac=0.2), P.LOSO
    if protocol == "within_subject":
        return (P.within_subject_kfold(bundle.trials, seed=seed, k=5,
                                       val_frac=0.2),
                P.WITHIN_SUBJECT_KFOLD)
    if protocol == "honest":
        n_sessions = len({t.session for t in bundle.trials})
        if n_sessions > 1:
            return P.losso(bundle.trials, seed=seed, val_frac=0.2), P.LOSSO
        return (P.leave_one_block_out(bundle.trials, seed=seed, n_blocks=3,
                                      val_frac=0.2),
                P.LEAVE_ONE_BLOCK_OUT)
    raise ValueError(f"unknown protocol {protocol!r}")


def make_classifier(seed: int, C_reg: float = 0.1):
    """The same deliberately simple model the band-power reference uses.

    Not proposed as a better classifier. It is an instrument for measuring what
    is present in the features, so that "the decoder did not find it" can be
    separated from "it was not there". Strong L2 because the feature count is in
    the tens and the trial count per class per subject can be twelve.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C_reg, max_iter=2000, random_state=seed))


def run_cell(c, family: str, protocol: str, seed: int, roi_kind: str,
             measure: str, bundle, y: np.ndarray) -> Dict:
    from sklearn.preprocessing import LabelEncoder

    key = (f"{c.name}_{family}_{roi_kind}_"
           f"{ {'within_subject': 'within', 'loso': 'loso', 'honest': 'honest'}[protocol] }")
    print(f"\n{'=' * 72}\n{key}  seed={seed}\n{'=' * 72}", flush=True)
    t0 = time.time()

    X, ch = prepare(bundle, c)
    rois = build_rois(roi_kind, ch)
    F, names = features(X, c, family, rois, measure, ch)
    n_classes = int(y.max()) + 1
    print(f"  {F.shape[1]} features over {len(rois)} ROIs "
          f"({', '.join(f'{k}:{len(v)}ch' for k, v in rois.items())})", flush=True)
    print(f"  null level for {measure}: "
          f"{C.null_level(measure, X.shape[-1]):.4f} "
          f"(what this measure reads on unrelated channels)", flush=True)

    gen, const = make_splits(bundle, c, protocol, seed)

    logger = ResultLogger(
        model=f"{family}_lr", dataset=c.dataset,
        protocol={"loso": "LOSO", "within_subject": "within-subject-5fold",
                  "honest": "within-subject-honest"}[protocol],
        task=f"{n_classes}class_S15_{family}_{roi_kind}",
        class_names=list(bundle.manifest.get("class_names", {}).keys()),
        config={"model": f"logreg on {family} features",
                "feature_family": family, "n_features": int(F.shape[1]),
                "feature_names": names,
                "connectivity_measure": measure if family in ("conn", "all") else None,
                "roi_set": roi_kind,
                "rois": {k: [ch[i] for i in v] for k, v in rois.items()},
                "rereferenced_to_scalp_mean": c.channels == "karaone68",
                "n_channels_used": len(ch),
                "bands": {k: list(v) for k, v in C.DEFAULT_BANDS.items()},
                "C": 0.1, "seed": seed, "corpus": c.name, "cache": c.cache,
                "drop_emg_flagged": c.drop_emg_flagged},
        seed=seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=c.cache, cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="train_fitted_standard_scaler",
        uses_target_unlabelled=False,
        notes=(f"S15 phase/connectivity decoding, {c.name}, family={family}, "
               f"ROIs={roi_kind}. The connectivity and PAC families are "
               f"validated against injected ground truth in "
               f"tests/test_connectivity_validation.py; the phase family is NOT "
               f"validated under realistic latency jitter and its cells are "
               f"exploratory. Zero-lag measures are excluded by construction "
               f"because every cache here is common-average referenced."))

    by_subject: "OrderedDict[str, Dict]" = OrderedDict()
    for tr_idx, va_idx, te_idx, meta in gen:
        # No model selection, so val is legitimately unused and folded into
        # train; require_val=False says that rather than carving a set we would
        # never read.
        tr_idx = np.concatenate([tr_idx, va_idx])
        assert_split_valid(subset(bundle.trials, tr_idx), [],
                           subset(bundle.trials, te_idx), const,
                           require_val=False)
        h = split_hash(subset(bundle.trials, tr_idx), [],
                       subset(bundle.trials, te_idx))
        clf = make_classifier(seed)
        clf.fit(F[tr_idx], y[tr_idx])              # TRAIN ROWS ONLY
        pred = clf.predict(F[te_idx])
        a = by_subject.setdefault(meta["test_subject"],
                                  {"t": [], "p": [], "h": [], "n_train": 0})
        a["t"].append(y[te_idx]); a["p"].append(pred)
        a["h"].append(h); a["n_train"] += len(tr_idx)

    per_subject = []
    for sub, a in by_subject.items():
        m = logger.add_fold(sub, np.concatenate(a["t"]), np.concatenate(a["p"]),
                            split_hash=a["h"][0], n_train=a["n_train"], n_val=0)
        per_subject.append(m["accuracy"])
        print(f"  {sub}: acc={m['accuracy']:.3f}", flush=True)
    logger.write()

    acc = float(np.mean(per_subject))
    dt = time.time() - t0
    chance = 1.0 / n_classes
    print(f"\n  -> {key}: acc={acc:.4f}  (chance {chance:.4f})  "
          f"({dt:.0f} s)", flush=True)

    # Tripwires from PROTOCOL.md. Named, not silently passed over.
    if n_classes >= 4 and protocol == "loso" and acc > 0.40:
        print("  ** TRIPWIRE: 4-class LOSO above 0.40. Run "
              "scripts/verify_breakthrough.py before quoting this.", flush=True)
    if n_classes == 2 and acc > 0.85 and c.name != "karaone_state":
        print("  ** TRIPWIRE: binary content above 0.85. Run "
              "scripts/verify_breakthrough.py before quoting this.", flush=True)

    return {"key": key, "corpus": c.name, "family": family, "roi_set": roi_kind,
            "measure": measure, "protocol": protocol, "seed": seed,
            "n_features": int(F.shape[1]), "run_id": logger.run_id,
            "accuracy": acc, "chance": chance,
            "per_subject": [float(x) for x in per_subject],
            "subjects": [f["fold_id"] for f in logger.folds],
            "n_test": [int(f["n_test"]) for f in logger.folds],
            "n_classes": n_classes, "wall_clock_s": round(dt, 1)}


def main(a):
    from sklearn.preprocessing import LabelEncoder

    c = corpora.get(a.corpus)
    bundle = corpora.load(a.corpus)
    y = LabelEncoder().fit_transform(bundle.y)
    if int(y.max()) + 1 != c.n_classes:
        raise SystemExit(
            f"{c.name}: cache has {int(y.max()) + 1} classes, registry says "
            f"{c.n_classes}. Fix the registry rather than the assertion.")

    families = list(FAMILIES[:-1]) if a.family == "all_separately" else [a.family]
    protocols = (["within_subject", "loso"] if a.protocol == "both"
                 else ["honest", "loso"] if a.protocol == "honest_and_loso"
                 else [a.protocol])
    roi_kinds = (["language", "central"] if a.rois == "both" else [a.rois])

    out_p = Path(a.out or f"result_logs/s15_connectivity_{a.corpus}_cells.json")
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text(encoding="utf-8"))
    done = {(r["key"], r["seed"]) for r in results}

    print(f"S15 connectivity decoding on {c.name}")
    print(f"  {c.note}")
    print(f"  {c.n_trials} trials, {c.n_classes} classes, "
          f"epoch {c.tmin_s:g}-{c.tmax_s:g} s, chance {1 / c.n_classes:.4f}")
    print(f"  families={families}  rois={roi_kinds}  protocols={protocols}")
    print(f"  writing {out_p}")
    if c.name == "karaone_state":
        print("  NOTE: this is the IMPLEMENTATION CHECK, not a scientific "
              "result. Band power reaches 0.6515 here. See DATASETS.md 2.5.")

    for fam in families:
        for roi_kind in roi_kinds:
            for protocol in protocols:
                key = (f"{c.name}_{fam}_{roi_kind}_"
                       f"{ {'within_subject': 'within', 'loso': 'loso', 'honest': 'honest'}[protocol] }")
                if (key, a.seed) in done:
                    print(f"  skip {key} (already done)")
                    continue
                results.append(run_cell(c, fam, protocol, a.seed, roi_kind,
                                        a.measure, bundle, y))
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="karaone_state",
                    choices=sorted(corpora.CORPORA),
                    help="defaults to the implementation check")
    ap.add_argument("--family", default="all_separately",
                    choices=list(FAMILIES) + ["all_separately"],
                    help="conn: inter-ROI phase lag. pac: cross-frequency "
                         "coupling. phase: phase at a reference latency (NOT "
                         "validated under realistic jitter). all: one "
                         "concatenated vector. all_separately (default): each "
                         "family as its own cell, which is what an ablation "
                         "needs.")
    ap.add_argument("--measure", default="wplis", choices=list(C.MEASURES),
                    help="connectivity measure. The signed variants carry lag "
                         "DIRECTION, which a magnitude-only measure discards. "
                         "'plv' is a negative control and must not be used as a "
                         "feature on these common-average-referenced caches.")
    ap.add_argument("--rois", default="both",
                    choices=["language", "central", "both"])
    ap.add_argument("--protocol", default="both",
                    choices=["both", "within_subject", "loso", "honest",
                             "honest_and_loso"],
                    help="'within_subject' is pooled 5-fold, which the "
                         "manuscript labels optimistic because it puts trials "
                         "from the same session on both sides of a ds003626 "
                         "split. 'honest' is leave-one-session-out where "
                         "sessions exist and leave-one-block-out where they do "
                         "not, which is what the manuscript reports.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true")
    main(ap.parse_args())
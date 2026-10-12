#!/usr/bin/env python3
"""
The detection floor for a decoder that can actually read band power.

Why this exists
---------------
The EEGNet sweep (scripts/synthetic_floor.py) returned CHANCE at k=0.80 — the
largest effect on the grid, an 80% desynchronization worth ~4.3 uV peak over the
central ROI. That is not a null result about the data. Three checks say the
injected effect is enormous and the model is what fails:

  1. log band power 8-30 Hz -> logistic regression, within-subject, on the SAME
     injected arrays: 0.2655 at k=0, 0.7884 at k=0.20, 0.9807 at k=0.80.
  2. the information survives the trainer's own per-trial per-channel z-score:
     0.9594 at k=0.80 after `scripts.train.zscore`. So normalization is not the
     culprit either.
  3. EEGNet cannot FIT it. 100 epochs on one subject at k=0.80: train accuracy
     0.25 -> 0.32, loss flat at ln(4)=1.386. It never learns, so this is not
     overfitting or early stopping — it is an inability to represent the feature.

The mechanism is architectural. The injected effect is an amplitude/variance
modulation of an oscillation. EEGNet applies ELU and then AVERAGE-pools; the
mean of a zero-mean oscillation is ~0 whatever its amplitude, and ELU is nearly
linear around zero so it barely rectifies. Band power is therefore largely
annihilated before the classifier ever sees it. ShallowConvNet (Schirrmeister
et al. 2017) uses square -> mean-pool -> log for exactly this reason.

This is independently corroborated by S2 C8's band sweep on real data: 8-13 Hz
0.2368, 13-20 Hz 0.2615, 20-30 Hz 0.2564 — all at chance — while 1-8 Hz gave
0.3494. EEGNet in this project has only ever decoded low-frequency/evoked
structure, never oscillatory structure.

What this script measures
-------------------------
The same k grid, the same real substrate, the same splits from
src/eval/protocols.py, the same significance machinery — but with a decoder
whose features ARE band power:

    log mean power, 8-30 Hz, over the injected plateau, per channel
      -> StandardScaler (fitted on TRAIN ONLY)
      -> multinomial logistic regression, L2

It is deliberately the simplest thing that can see the effect. It is not
proposed as a better model; it is an instrument for measuring what is present in
the data, so that "the pipeline did not detect it" can be separated from "it was
not there".

Leakage rules are the project's, unchanged: splits come from protocols.py,
assert_split_valid is called before every fit, and the scaler and the classifier
are fitted on training rows only.

Usage
-----
    python scripts/synthetic_floor_reference.py            # full grid, both protocols
    python scripts/synthetic_floor_reference.py --k 0.05,0.1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                       # noqa: E402
from scripts.synthetic_floor import K_GRID, NO_VARIABILITY       # noqa: E402
from src.eval import protocols as P                              # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset  # noqa: E402
from src.models.bandpower import (                               # noqa: E402
    bandpower_features, make_classifier,
)
from src.models.riemann_pipeline import (                        # noqa: E402
    covariances, make_riemann_clf, pca_projection, recenter, reduce_cov,
    riemann_reference, tangent_dim,
)
from src.synthetic import corpora                                # noqa: E402
from src.synthetic.injection import EFFECTS, inject              # noqa: E402
from src.utils.result_logger import ResultLogger                 # noqa: E402


def feature_window(cfg) -> Tuple[float, float]:
    """The injected envelope's plateau, in absolute epoch time.

    Features are taken here rather than over the whole epoch because the effect
    is time-limited; averaging over silent samples only dilutes it. The choice
    is made from the INJECTION parameters, which are ours and known -- it uses
    no labels and no test data, so it is not a selection on the outcome.

    Derived rather than hardcoded so it follows each corpus's own epoch. For the
    ds003626 action window this returns exactly (1.25, 2.50), the constant it
    replaces, so the historical cells are unaffected.
    """
    return (cfg.onset_s + cfg.ramp_s, cfg.onset_s + cfg.duration_s)


def features(X: np.ndarray, band: Tuple[float, float], c, cfg) -> np.ndarray:
    """(n_trials, n_channels) log mean in-band power over the plateau."""
    return bandpower_features(X, c.sfreq, c.tmin_s, feature_window(cfg), [band])


def cell_key(k: float, protocol: str, variability: str,
             corpus: str, effect: str, decoder: str = "bandpower") -> str:
    """Cell identity. ds003626 + erd keeps its historical unsuffixed key.

    The 12 cells already in result_logs/synthetic_floor_reference_cells.json
    were all ds003626 + erd, so suffixing them would make the resume logic
    re-run them -- or, worse, let a cell from one corpus overwrite a logged
    result from another.
    """
    key = f"k{k:.2f}_{'within' if protocol == 'within_subject' else 'loso'}"
    if variability != "realistic":
        key += "_novar"
    if corpus != "ds003626":
        key += f"_{corpus}"
    if effect != "erd":
        key += f"_{effect}"
    if decoder != "bandpower":
        key += f"_{decoder}"
    return key


def fit_predict(F_tr, y_tr, F_te, seed: int):
    clf = make_classifier(seed)
    clf.fit(F_tr, y_tr)                 # TRAIN ROWS ONLY — scaler included
    return clf.predict(F_te)


# ── the Riemannian arm ──────────────────────────────────────────────────────
#
# A second decoder family on the IDENTICAL injected arrays and the IDENTICAL
# splits, so a difference between the two floors is attributable to the
# representation and to nothing else.
#
# It is here rather than in its own script for exactly that reason. Band power
# and a tangent-space model read the same second-order statistics in different
# geometries: band power takes the diagonal of the covariance, the Riemannian
# model takes the whole matrix on its own manifold. Where the two floors differ,
# the difference IS the off-diagonal -- the spatial covariance structure -- and
# that is a result worth having per effect type.

def cov_features(X: np.ndarray, band: Tuple[float, float], c, cfg) -> np.ndarray:
    """(n_trials, n_ch, n_ch) sample covariances of the band-limited plateau.

    Sample, not OAS: `riemann_pipeline.covariances` documents why. The
    congruence identity cov(WX) = W cov(X) W^T, which the PCA reduction below
    depends on, holds for the sample covariance and NOT for a shrunk one.
    Shrinkage is applied after the reduction by `reduce_cov`, which is also
    where it belongs -- the ill-conditioning it exists to fix is a property of
    the dimension the classifier works in.
    """
    from src.synthetic.injection import band_component
    lo, hi = feature_window(cfg)
    i0 = max(int(round((lo - c.tmin_s) * c.sfreq)), 0)
    i1 = min(int(round((hi - c.tmin_s) * c.sfreq)), X.shape[2])
    return covariances(band_component(X, c.sfreq, band)[:, :, i0:i1], "scm")


# THE ADAPTIVE RANK CONFOUNDS PROTOCOL WITH CAPACITY. READ THIS BEFORE
# COMPARING A LOSO CELL AGAINST A WITHIN-SUBJECT ONE.
#
# `auto_n_pca` ties the spatial rank to the training-set size, which is the
# statistically correct thing to do per fold and the wrong thing to do across
# protocols. A LOSO fold on ds003626 trains on ~2,000 rows and gets rank 24; a
# within-subject fold trains on ~144 and gets rank 7. Measured on the identical
# injected arrays at k=0.20, erd:
#
#     Riemannian LOSO            0.4637
#     Riemannian within-subject  0.3455
#
# LOSO beating within-subject is a RELATIONAL TRIPWIRE in PROTOCOL.md, and it
# fires here. It is not leakage -- every split is checked by
# `assert_split_valid` and the PCA basis, the Riemannian reference, the scaler
# and the classifier are all fitted on training rows only. It is the training-set
# size effect, amplified because the adaptive rank lets the larger training set
# buy capacity as well as data. The same inversion appears for EEGNet elsewhere
# in this project and is independent support for the trial-count conclusion.
#
# For a clean cross-protocol comparison pass a FIXED `--n_pca` (7 or 8 is the
# largest legal value for a ds003626 within-subject fold). The default stays
# adaptive because a fixed rank of 16 puts a within-subject cell at 94% of
# n_train, and a floor measured there says more about over-parameterisation than
# about the data.

def phase_family_features(X: np.ndarray, c, cfg, decoder: str) -> np.ndarray:
    """(n_trials, n_features) from the Phase 3 feature families.

    WHY THESE BELONG IN THE FLOOR SWEEP. The S15 content runs found nothing in
    36 cells, and two of the three families had been validated against injected
    ground truth first, so that null is about the recordings rather than the
    code. But it carries no SIZE bound: it says these structures were not found,
    not how large one would have had to be. That is exactly the gap the
    microvolt floor closes for amplitude, and running the same k sweep with
    these decoders closes it here.

    Pair each with the effect it reads. `conn` reads the `conn` effect, a
    class-dependent inter-ROI phase lag; `pac` reads `cfc`. Pairing them the
    other way measures nothing, by construction rather than by accident.

    THE ROI SET FOLLOWS THE EFFECT, NOT THE DECODER, and getting that backwards
    silently measures a region the effect never reached. `conn` is injected
    between two LANGUAGE ROIs by construction. Every other effect weights a
    shared blob centred 15 degrees anterior of the vertex, which is the CENTRAL
    sensorimotor cap; the language ROIs receive 0.0005 to 0.017 of that weight
    against the central ROI's 0.36. An earlier version of this function read the
    language ROIs for both, and the cfc/pac cells consequently reported a floor
    of "none" for a family that separates the same effect at F = 289 when
    pointed at the right place.

    `assert_roi_receives_the_effect` makes that a runtime failure rather than a
    silent null.
    """
    from src.preprocessing import connectivity as CN

    ch = c.ch_names()
    rois = roi_set_for(cfg.effect, ch)
    assert_roi_receives_the_effect(rois, cfg, ch)
    kw = dict(sfreq=c.sfreq, ch_names=ch, rois=rois, tmin_s=c.tmin_s,
              window=feature_window(cfg))
    if decoder == "conn":
        return CN.connectivity_features(X, measure="wplis", **kw)[0]
    if decoder == "pac":
        return CN.pac_features(X, **kw)[0]
    raise ValueError(f"unknown decoder {decoder!r}")


def roi_set_for(effect: str, ch_names):
    """The ROIs the injected effect actually reaches, for this effect type."""
    from src.preprocessing import language_rois as LR
    from src.synthetic.injection import central_roi_indices
    if effect == "conn":
        return LR.all_roi_indices(ch_names)
    cen = central_roi_indices(ch_names)
    half = len(cen) // 2
    return {"central_a": cen[:half], "central_b": cen[half:]}


def assert_roi_receives_the_effect(rois, cfg, ch_names, min_weight=0.05):
    """Raise if the chosen ROIs sit outside the injected effect's footprint.

    Reconstructs the topography the injector would build for the first subject
    and checks the weight actually landing on these channels. A cell whose ROIs
    receive nothing produces a clean, confident, meaningless null, and nothing
    downstream would reveal it.

    Skipped for `conn`, whose footprint IS its ROI pair by construction.
    """
    import numpy as np
    from src.synthetic.injection import (resolve_positions, shared_topography,
                                         subject_topographies)
    if cfg.effect == "conn" or cfg.k == 0.0:
        return
    pos, _ = resolve_positions(list(ch_names), on_missing="zero")
    rng = np.random.default_rng([cfg.seed, 0, 20260731])
    topo, _, centres = subject_topographies(pos, cfg, rng)
    w = (shared_topography(pos, centres, cfg) if cfg.effect in ("phase", "cfc")
         else topo.max(axis=0))
    idx = sorted({i for v in rois.values() for i in v})
    got = float(w[idx].mean())
    if got < min_weight:
        raise ValueError(
            f"effect {cfg.effect!r} delivers only {got:.4f} of its weight to "
            f"the chosen ROIs {sorted(rois)}, below the {min_weight} floor. "
            f"These features would measure a region the effect never reached "
            f"and report a confident null. Fix `roi_set_for`, do not lower "
            f"this threshold.")


def auto_n_pca(n_train: int, n_channels: int, cap: int = 24) -> int:
    """The largest spatial rank whose tangent vector stays under n_train / 5.

    S9 sets that guideline for a reason this project has already paid for: a
    128-channel covariance gives an 8,256-dimensional tangent vector from ~1,000
    training trials, and the leading directions of variation in it are subject
    identity rather than task. Fixing the rank instead would make the Riemannian
    floor an artifact of the protocol -- 16 components is 7% of a LOSO training
    set and 94% of a within-subject fold, so one number cannot serve both.

    Depends only on the TRAINING row count, so it selects nothing from test.
    """
    budget = max(n_train / 5.0, 3.0)
    k = 4
    while k + 1 <= min(cap, n_channels) and (k + 1) * (k + 2) / 2 <= budget:
        k += 1
    return k


def fit_predict_riemann(C_tr, y_tr, C_te, seed: int, n_pca):
    """PCA reduction -> re-centring -> tangent space -> logistic regression.

    EVERY fitted quantity comes from training rows only: the PCA basis from the
    mean TRAINING covariance, the Riemannian reference from the TRAINING
    covariances, the scaler and the classifier from the training tangent
    vectors. The test covariances are only ever transformed.
    """
    if n_pca in (None, "auto"):
        n_pca = auto_n_pca(len(y_tr), C_tr.shape[1])
    W = pca_projection(C_tr, n_pca)                  # train rows only
    R_tr, R_te = reduce_cov(C_tr, W), reduce_cov(C_te, W)
    ref = riemann_reference(R_tr)                    # train rows only
    R_tr, R_te = recenter(R_tr, ref), recenter(R_te, ref)
    clf = make_riemann_clf("ts_lr", seed)
    clf.fit(R_tr, y_tr)
    return clf.predict(R_te)


def run_cell(k: float, protocol: str, seed: int, band, variability: str,
             bundle, y: np.ndarray, subjects: List[str],
             c, effect: str, decoder: str = "bandpower",
             n_pca="auto") -> Dict:
    key = cell_key(k, protocol, variability, c.name, effect, decoder)
    print(f"\n{'=' * 72}\nREFERENCE  {key}  seed={seed}  "
          f"[{c.name} / {effect}]\n{'=' * 72}", flush=True)
    t0 = time.time()

    cfg = c.injection_config(
        k, effect=effect, seed=seed, band=band,
        **(NO_VARIABILITY if variability == "none" else {}))
    X, inj = inject(bundle.X, y, subjects, cfg, sfreq=c.sfreq, tmin_s=c.tmin_s,
                    ch_names=c.ch_names())

    # Features are read from the mode's OWN nominal band, not from `band`:
    # an ERP lives near 2 Hz and a cross-frequency effect modulates 13-30 Hz,
    # so reading 8-30 Hz for all four would measure the wrong place for two of
    # them and understate what band power can see.
    feat_band = cfg.nominal_band()
    if decoder == "bandpower":
        F = features(X, feat_band, c, cfg)
    elif decoder == "riemann":
        F = cov_features(X, feat_band, c, cfg)
    else:
        F = phase_family_features(X, c, cfg, decoder)
    n_classes = int(y.max()) + 1
    if k > 0:
        unit = inj.get("peak_effect_uv_central_roi")
        print(f"  injected [{effect}] over {c.name}: "
              + (f"peak {unit:.3f} uV" if unit is not None
                 else f"{inj['effect_unit']} (no amplitude change)")
              + f"; features from {feat_band[0]:.1f}-{feat_band[1]:.1f} Hz over "
                f"{feature_window(cfg)[0]:g}-{feature_window(cfg)[1]:g} s "
                f"({c.epoch_fraction_covered:.0%} of the epoch)", flush=True)

    gen = (P.loso(bundle.trials, seed=seed, val_frac=0.2) if protocol == "loso"
           else P.within_subject_kfold(bundle.trials, seed=seed, k=5, val_frac=0.2))
    const = P.LOSO if protocol == "loso" else P.WITHIN_SUBJECT_KFOLD

    logger = ResultLogger(
        model={"bandpower": "bandpower_lr", "riemann": "riemann_ts_lr",
               "conn": "conn_lr", "pac": "pac_lr"}[decoder],
        dataset=c.dataset,
        protocol="LOSO" if protocol == "loso" else "within-subject-5fold",
        task=f"{n_classes}class_SYNTHREF_{effect}_k{k:.2f}"
             + ("" if variability == "realistic" else "_novar"),
        class_names=list(bundle.manifest.get("class_names", {}).keys()),
        config={"model": (f"logreg on log {feat_band[0]:g}-{feat_band[1]:g} Hz "
                          f"band power" if decoder == "bandpower" else
                          f"PCA({n_pca}) -> Riemannian re-centring -> tangent "
                          f"space -> logreg, on {feat_band[0]:g}-"
                          f"{feat_band[1]:g} Hz covariances"),
                "decoder": decoder, "n_pca": n_pca,
                "feature_window_s": list(feature_window(cfg)),
                "feature_band_hz": list(feat_band), "C": 0.1, "seed": seed,
                "cache": c.cache, "drop_emg_flagged": c.drop_emg_flagged,
                "corpus": c.name,
                "epoch_fraction_covered": c.epoch_fraction_covered,
                "synthetic_k": k, "synthetic_cell": key,
                "synthetic_effect": effect,
                "synthetic_variability": variability,
                "synthetic_injection": inj["config"]},
        seed=seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=c.cache, cache_sha256=bundle.cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=(f"S2-SYN reference decoder, {c.name} / {effect}. Measures what is "
               f"PRESENT in the injected data. For the `phase` and `cfc` modes a "
               f"band-power decoder is EXPECTED to sit at chance -- those modes "
               f"put no class information in any band power, by construction -- "
               f"and that chance result is the measurement, not a failure. "
               f"Not proposed as a better model."))

    from collections import OrderedDict
    by_subject: "OrderedDict[str, Dict]" = OrderedDict()
    dims: List[float] = []
    ranks: List[int] = []
    for tr_idx, va_idx, te_idx, meta in gen:
        # This model does no model selection, so val is legitimately unused and
        # is folded into train. require_val=False says that honestly rather than
        # carving a val set we would never read.
        tr_idx = np.concatenate([tr_idx, va_idx])
        assert_split_valid(subset(bundle.trials, tr_idx), [],
                           subset(bundle.trials, te_idx), const,
                           require_val=False)
        h = split_hash(subset(bundle.trials, tr_idx), [],
                       subset(bundle.trials, te_idx))
        if decoder in ("bandpower", "conn", "pac"):
            pred = fit_predict(F[tr_idx], y[tr_idx], F[te_idx], seed)
        else:
            k_eff = (auto_n_pca(len(tr_idx), F.shape[1])
                     if n_pca in (None, "auto") else int(n_pca))
            pred = fit_predict_riemann(F[tr_idx], y[tr_idx], F[te_idx],
                                       seed, k_eff)
            ranks.append(k_eff)
            dims.append(tangent_dim(k_eff) / max(len(tr_idx), 1))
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

    # S9 asks for a tangent dimensionality below n_train/5. Reported rather
    # than enforced, because a cell that violates it is still interpretable --
    # it is simply a floor for an over-parameterised model, and saying so is
    # more useful than refusing to run it.
    if dims:
        worst = max(dims)
        print(f"  PCA rank {min(ranks)}-{max(ranks)} across folds; "
              f"tangent dim / n_train: worst fold {worst:.3f} "
              + ("(over the 0.200 guideline -- the model is "
                 "over-parameterised on this protocol; lower --n_pca)"
                 if worst > 0.2 else "(within the 0.200 guideline)"), flush=True)

    acc = float(np.mean(per_subject))
    dt = time.time() - t0
    print(f"  -> {key}: acc={acc:.4f}  ({dt:.0f} s)", flush=True)
    return {"key": key, "k": k, "protocol": protocol, "seed": seed,
            "variability": variability, "band": list(band),
            "corpus": c.name, "effect": effect, "decoder": decoder,
            "roi_set": ("language" if effect == "conn" else "central"),
            "n_pca": (n_pca if decoder == "riemann" else None),
            "pca_rank_per_fold": (ranks or None),
            "tangent_dim_over_n_train": (max(dims) if dims else None),
            "feature_band": list(feat_band),
            "epoch_fraction_covered": c.epoch_fraction_covered,
            "run_id": logger.run_id, "accuracy": acc,
            "per_subject": [float(x) for x in per_subject],
            "subjects": [f["fold_id"] for f in logger.folds],
            "n_test": [int(f["n_test"]) for f in logger.folds],
            "n_classes": n_classes, "wall_clock_s": round(dt, 1),
            "injection": {kk: vv for kk, vv in inj.items() if kk != "per_subject"}}


def default_out(corpus: str, effect: str, decoder: str = "bandpower") -> str:
    """One cells file per (corpus, effect). The historical pair keeps its name.

    Mixing corpora or effect types into one file would be worse than untidy:
    result_logs/synthetic_floor.md reads that file as a single curve, so a
    KaraOne cell landing in the ds003626 file would silently become a point on
    the ds003626 curve.
    """
    if corpus == "ds003626" and effect == "erd" and decoder == "bandpower":
        return "result_logs/synthetic_floor_reference_cells.json"
    tag = f"{corpus}_{effect}" + ("" if decoder == "bandpower" else f"_{decoder}")
    if decoder in ("conn", "pac"):
        # The ROI set is part of a phase-family cell's identity, and naming it
        # is what stops a corrected run from overwriting an uncorrected one.
        # The first cfc/pac sweep read the language ROIs, where that effect
        # never lands; its cells are retained under the old name and superseded
        # by `result_logs/floor_cell_corrections.json`.
        tag += "_" + ("language" if effect == "conn" else "central")
    return f"result_logs/synthetic_floor_reference_{tag}_cells.json"


def main(a):
    from sklearn.preprocessing import LabelEncoder

    c = corpora.get(a.corpus)
    band = tuple(float(x) for x in a.band.split(","))
    ks = [float(x) for x in a.k.split(",")] if a.k else list(K_GRID)
    protocols = (["within_subject", "loso"] if a.protocol == "both"
                 else [a.protocol])

    bundle = corpora.load(a.corpus)
    y = LabelEncoder().fit_transform(bundle.y)
    subjects = [t.subject for t in bundle.trials]
    if int(y.max()) + 1 != c.n_classes:
        raise SystemExit(
            f"{c.name}: cache has {int(y.max()) + 1} classes, registry says "
            f"{c.n_classes}. Fix the registry rather than the assertion.")

    out_p = Path(a.out or default_out(a.corpus, a.effect, a.decoder))
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text())
    done = {(r["key"], r["seed"], tuple(r["band"])) for r in results}

    plan = [(k, p, s, a.variability) for k in ks for p in protocols
            for s in [int(x) for x in a.seeds.split(",")]]
    print(f"reference decoder on {c.name}: {c.n_trials} trials, "
          f"{c.n_classes} classes, epoch {c.tmin_s:g}-{c.tmax_s:g} s")
    print(f"  {c.note}")
    print(f"  effect={a.effect}  decoder={a.decoder}  cells={len(plan)}  "
          f"band={band}  variability={a.variability}")
    print(f"  injection covers {c.epoch_fraction_covered:.0%} of the epoch")
    print(f"  writing {out_p}")

    for k, protocol, seed, var in plan:
        key = cell_key(k, protocol, var, c.name, a.effect, a.decoder)
        if (key, seed, band) in done:
            print(f"  skip {key} seed={seed} (already done)")
            continue
        results.append(run_cell(k, protocol, seed, band, var, bundle, y,
                                subjects, c, a.effect, a.decoder, a.n_pca))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", default=None)
    ap.add_argument("--protocol", default="both",
                    choices=["both", "within_subject", "loso"])
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--band", default="8,30")
    ap.add_argument("--variability", default="realistic",
                    choices=["realistic", "none"])
    ap.add_argument("--corpus", default="ds003626",
                    choices=sorted(corpora.CORPORA),
                    help="which corpus to measure the floor on. Each is a "
                         "different instrument -- class count, epoch length, "
                         "montage and trials per class all differ -- so a floor "
                         "measured on one does not transfer to another.")
    ap.add_argument("--effect", default="erd", choices=list(EFFECTS),
                    help="erd: multiplicative desynchronization (the historical "
                         "mode). erp: additive phase-locked deflection. phase: "
                         "class-dependent phase locking with NO power change. "
                         "cfc: theta-phase/beta-amplitude coupling. A band-power "
                         "decoder is expected to sit at chance on the last two, "
                         "and that is the measurement.")
    ap.add_argument("--decoder", default="bandpower",
                    choices=["bandpower", "riemann", "conn", "pac"],
                    help="bandpower: log in-band power per channel -> logreg. "
                         "riemann: covariances -> train-fitted PCA -> "
                         "Riemannian re-centring -> tangent space -> logreg. "
                         "Both run on the IDENTICAL injected arrays and splits, "
                         "so a difference between their floors is attributable "
                         "to the representation alone.")
    ap.add_argument("--n_pca", default="auto",
                    help="spatial components for the Riemannian arm, fitted on "
                         "TRAINING rows only. 'auto' (the default) picks the "
                         "largest rank per fold whose tangent vector stays "
                         "under n_train/5, which is S9's guideline; a fixed "
                         "integer overrides it. A fixed rank cannot serve both "
                         "protocols -- 16 components is 7% of a LOSO training "
                         "set and 94% of a within-subject fold.")
    ap.add_argument("--out", default=None,
                    help="default is one file per (corpus, effect); the "
                         "historical ds003626+erd pair keeps its original name")
    ap.add_argument("--fresh", action="store_true")
    main(ap.parse_args())

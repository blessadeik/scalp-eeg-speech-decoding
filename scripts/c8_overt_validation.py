#!/usr/bin/env python3
"""
S2 control C8 — is the ds003626 overt positive control neural, or EMG?

The question
------------
Our only above-threshold word-decoding result is ds003626 PRONOUNCED speech
(cond0 after the S0-PRE-A relabel), 4-class, within-subject 5-fold: 0.3422
against a 0.325 per-subject threshold, 6/10 subjects above, Wilcoxon p=0.00195
(run 20260727_153100). It is what licenses the claim that this pipeline finds
signal where signal exists — which is what makes every null result in the
project interpretable.

But S0-PRE-A measured EXG 20-45 Hz power at 1.51x baseline over the exact
1.0-3.5 s analysis window for this condition, and the dataset authors
deliberately excluded cond0 from their EMG control, so 0 of their 115 flagged
trials fall in it. The contamination is unmeasured, not absent. If 0.3422 is
articulator EMG, the pipeline has never been validated on neural speech signal
at all.

The cells
---------
C8a  band-limited     1-8 / 8-13 / 13-20 / 20-30 / 30-45 Hz, each alone.
                      Neural speech-motor signal lives in 8-30 Hz (mu/beta
                      ERD). Concentration in 30-45 Hz indicates EMG.
C8b  channel subsets  central sensorimotor cap (40 ch) / peripheral-temporal
                      rim (52 ch) / the 8 EXG electrodes alone. An EXG-only
                      decoder above its threshold settles C8 on its own.
C8c  rejection        aggressive peak-to-peak and gradient rejection.
C8d  EMG criterion    the authors' own criterion (validated to reproduce their
                      115 flags exactly, see src/eval/emg_control.py), applied
                      to cond0. Three cells:
                        d1  drop every flagged trial      — their criterion verbatim
                        d2  cleanest half within subject  — matched n
                        d3  dirtiest half within subject  — matched n

C8d2/C8d3 are the informative pair. Dropping flagged trials outright (d1)
removes 75% of the data and leaves several subjects with nothing, so a low
accuracy there is confounded with sample size. The within-subject median split
holds n, class balance and subject identity constant and varies only EMG
contamination. If the clean half collapses toward chance while the dirty half
retains accuracy, the decoder was reading muscle.

Protocol is fixed to run 20260727_153100's recorded configuration
(within-subject 5-fold, EEGNet, epochs=100, patience=8) so every cell is
comparable to the 0.3422 baseline and to every other cell.

Usage
-----
    python scripts/c8_overt_validation.py --cells all
    python scripts/c8_overt_validation.py --cells baseline,c8b_exg
    python scripts/c8_overt_validation.py --cells c8d2 --n_shuffle 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                      # noqa: E402
from scripts.train import (                                     # noqa: E402
    SHUFFLE_CKPT_DIR, get_device, rng_state, run_protocol, set_rng_state,
    set_seed, shuffle_fingerprint,
)
from src.eval import stats as S                                 # noqa: E402
from src.preprocessing.channel_rois import (                    # noqa: E402
    BIOSEMI128_ORDER, EXG_CHANNELS, ROIS, roi_indices,
)
from src.utils.result_logger import ResultLogger                # noqa: E402

CACHE_ACTION = "inner_speech_c0_action_128.0hz_1.0-45.0"
CACHE_FULL = "inner_speech_c0_full_128.0hz_1.0-45.0"
CACHE_EXG = "inner_speech_c0_action_EXG_128.0hz_1.0-45.0"
CACHE_EXG_CUE = "inner_speech_c0_cue_EXG_128.0hz_1.0-45.0"

# The full-epoch cache is -0.5..4.0 s at 128 Hz; the action window 1.0-3.5 s is
# samples 192..512 inclusive. Verified bit-identical to CACHE_ACTION.
ACTION_SLICE = slice(192, 513)

BANDS: List[Tuple[str, float, float]] = [
    ("1-8", 1.0, 8.0),
    ("8-13", 8.0, 13.0),
    ("13-20", 13.0, 20.0),
    ("20-30", 20.0, 30.0),
    ("30-45", 30.0, 45.0),
]

BASELINE_RUN = "20260727_153100_eegnet_inner_speech_within-subject-5fold"
BASELINE_ACC = 0.34224074074074073

# Aggressive rejection thresholds for C8c, calibrated against the data rather
# than guessed. Over the 1128 cond0 trials the worst-channel peak-to-peak has
# median 91 uV and p90 196 uV; the worst-channel gradient has median 45 uV and
# p90 86 uV. The values below sit near p90 on both, rejecting 14.5% of trials —
# strict enough to be a real test, while leaving all 10 subjects at least 46
# trials and at least 9 per class, which a stratified 5-fold needs.
#
# An earlier pair (100 uV / 25 uV) sat BELOW the median and rejected 96.3% of
# trials, leaving 4 subjects and as little as 1 trial each. That would not have
# been a strict control; it would have been a broken one.
REJECT_PTP = 300e-6      # peak-to-peak per channel
REJECT_GRAD = 75e-6      # max sample-to-sample step per channel

# A cell must never abort the sweep. Subjects too small for the protocol are
# dropped and named instead.
MIN_TRIALS_PER_SUBJECT = 40
MIN_PER_CLASS = 5        # StratifiedKFold(n_splits=5) needs >= 5 of each class


# ── the training configuration, pinned to the baseline run ──────────────────

def baseline_args(seed: int = 42, F1: int = 8, D: int = 2) -> argparse.Namespace:
    """Exactly run 20260727_153100's recorded config. Do not tune.

    F1/D default to the historical 8/2 so the July cells reproduce exactly.
    The 2026-09-30 re-run passes F1=16, D=4 (PROTOCOL.md operating rule 1);
    nothing else changes.
    """
    return argparse.Namespace(
        model="eegnet", eval="within_subject", n_folds=5, val_frac=0.2,
        seed=seed, epochs=100, batch_size=32, lr=1e-3, wd=1e-4, dropout=0.3,
        patience=8, eval_every=5, F1=F1, D=D, kern_length=64,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, kern=16,
    )


# ── output and checkpoint paths ─────────────────────────────────────────────
# result_logs/ is append-only. The July cells live in c8_cells.json and were
# produced at F1=8, D=2; a re-run at any other capacity writes its own file, and
# nothing may ever rerun the historical file from scratch.
HISTORICAL_OUT = PROJECT_ROOT / "result_logs" / "c8_cells.json"


def default_out(F1: int, D: int) -> Path:
    if (F1, D) == (8, 2):
        return HISTORICAL_OUT
    return PROJECT_ROOT / "result_logs" / f"c8_cells_F{F1}D{D}.json"


def check_out(out: Path, F1: int, D: int, fresh: bool) -> None:
    """Refuse any write that could alter the historical cells."""
    if Path(out).resolve() == HISTORICAL_OUT.resolve():
        if (F1, D) != (8, 2):
            raise SystemExit(
                f"refusing to write F1={F1}, D={D} cells into {HISTORICAL_OUT.name}, "
                f"which holds the F1=8, D=2 cells; use {default_out(F1, D).name}")
        if fresh:
            raise SystemExit(
                f"refusing --fresh on {HISTORICAL_OUT.name}: result_logs/ is "
                f"append-only and that file is the record behind Paper A1")


def shuffle_checkpoint(cell_key: str, args, cache_sha256: str, device) -> Tuple[Path, str]:
    """Per-cell checkpoint path and fingerprint for the 50-draw null.

    Reuses scripts/train.py's fingerprint, which includes OMP_NUM_THREADS, the
    torch version and the device, so a relaunch under a different thread count
    starts fresh rather than mixing two pipelines into one null.
    """
    fp = shuffle_fingerprint(argparse.Namespace(**vars(args), cell=cell_key),
                             cache_sha256, device)
    return SHUFFLE_CKPT_DIR / f"c8_{cell_key}_{fp[:16]}.json", fp


# ── cell definition ─────────────────────────────────────────────────────────

@dataclass
class Cell:
    key: str
    group: str                 # C8a / C8b / C8c / C8d / baseline
    label: str
    interpretation: str        # what this cell tells us, filled per outcome later
    build: Callable[[], Tuple[np.ndarray, np.ndarray, tuple, Dict]]
    normalization_mode: str = "per_channel_z"


@dataclass
class CellResult:
    key: str
    group: str
    label: str
    run_id: str
    accuracy: float
    per_subject: List[float]
    n_test: int
    n_classes: int
    subjects: List[str]
    extra: Dict = field(default_factory=dict)


# ── data builders ───────────────────────────────────────────────────────────

_CACHE: Dict[str, object] = {}


def _bundle(key: str):
    if key not in _CACHE:
        # drop_emg_flagged=False: cond0 carries ZERO author flags by
        # construction, so the flag has no effect here; setting it False keeps
        # this comparable to the 2026-07-27 baseline, which predates the flag.
        _CACHE[key] = load_cache(key, load_X=True, drop_emg_flagged=False)
    return _CACHE[key]


def build_baseline():
    b = _bundle(CACHE_ACTION)
    return b.X, b.y, b.trials, {"n_channels": b.X.shape[1], "cache": CACHE_ACTION}


def build_band(lo: float, hi: float):
    """
    Band-limit, filtering the FULL 4.5 s epoch and cropping afterwards.

    Filtering the 2.5 s action window directly is not an option: a 1 Hz
    transition band needs ~3.3 s of signal, so MNE's filter length would exceed
    the segment and the output would be distorted — silently, and differently
    per band, which would make the C8a comparison meaningless. This is the same
    trap documented in inner_speech_derivatives_loader.py.
    """
    def _build():
        import mne
        mne.set_log_level("ERROR")
        b = _bundle(CACHE_FULL)
        X = mne.filter.filter_data(
            b.X.astype(np.float64), sfreq=128.0, l_freq=lo, h_freq=hi,
            verbose=False).astype(np.float32)[:, :, ACTION_SLICE]
        return X, b.y, b.trials, {"n_channels": X.shape[1], "band_hz": [lo, hi],
                                  "cache": CACHE_FULL,
                                  "filtered_on": "full 4.5 s epoch, then cropped"}
    return _build


def build_roi(roi: str, cache: Optional[str] = None):
    def _build():
        if roi.startswith("exg"):
            key = cache or CACHE_EXG
            b = _bundle(key)
            idx = roi_indices(roi, EXG_CHANNELS)
            return b.X[:, idx], b.y, b.trials, {
                "n_channels": len(idx), "cache": key,
                "channels": ROIS[roi]}
        b = _bundle(CACHE_ACTION)
        idx = roi_indices(roi, BIOSEMI128_ORDER)
        return b.X[:, idx], b.y, b.trials, {
            "n_channels": len(idx), "cache": CACHE_ACTION,
            "channels": ROIS[roi]}
    return _build


def _drop_undersized_subjects(rows: np.ndarray, y: np.ndarray,
                              trials, min_trials: int = MIN_TRIALS_PER_SUBJECT):
    """
    Keep only subjects that can actually support the protocol.

    A stratified 5-fold over 4 classes needs at least MIN_PER_CLASS of each
    class. A subject below that raises inside StratifiedKFold, which would
    abort the whole sweep partway through — so undersized subjects are removed
    here and NAMED in the run config, never silently.
    """
    subs = np.array([trials[i].subject for i in rows])
    classes = np.unique(y)
    # Iterate the FULL roster, not just subjects still present in `rows`. A
    # subject whose trials were ALL removed has no rows left and would
    # otherwise vanish from the report entirely — and "100% of this subject's
    # overt trials are EMG-flagged" is exactly the kind of fact this control
    # exists to surface.
    roster = sorted({t.subject for t in trials})
    kept, dropped = [], []
    for sub in roster:
        sel = rows[subs == sub] if len(rows) else np.array([], dtype=int)
        labels = y[sel]
        per_class = [int((labels == c).sum()) for c in classes]
        if len(sel) >= min_trials and min(per_class) >= MIN_PER_CLASS:
            kept.extend(sel.tolist())
        else:
            dropped.append({"subject": sub, "n_left": int(len(sel)),
                            "min_per_class": int(min(per_class))})
    return np.array(sorted(kept), dtype=int), dropped


def build_aggressive_rejection():
    """Drop trials exceeding a peak-to-peak or gradient bound on any channel."""
    b = _bundle(CACHE_ACTION)
    X = b.X
    ptp = X.max(axis=2) - X.min(axis=2)                 # (n, ch)
    grad = np.abs(np.diff(X, axis=2)).max(axis=2)       # (n, ch)
    bad = (ptp > REJECT_PTP).any(axis=1) | (grad > REJECT_GRAD).any(axis=1)
    keep, dropped = _drop_undersized_subjects(
        np.flatnonzero(~bad), b.y, b.trials)
    if len(keep) == 0:
        raise RuntimeError("C8c: no subject retains enough trials")
    info = {"n_channels": X.shape[1], "cache": CACHE_ACTION,
            "reject_ptp_v": REJECT_PTP, "reject_grad_v": REJECT_GRAD,
            "n_before": int(len(X)), "n_after": int(len(keep)),
            "rejection_rate": float(bad.mean()),
            "subjects_dropped": dropped}
    return X[keep], b.y[keep], tuple(b.trials[i] for i in keep), info


# ── C8d: the authors' EMG criterion applied to cond0 ────────────────────────

_EMG: Dict[str, object] = {}


def emg_power_per_trial() -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-trial EMG statistic for every row of the c0 cache, in cache order.

    Returns (flagged, power) where `power` is the max of the two EXG channels'
    windowed energy expressed as a MULTIPLE of that channel's own threshold, so
    the two electrodes are on a common scale and >1 means "flagged".
    """
    if "power" in _EMG:
        return _EMG["flagged"], _EMG["power"]

    from src.eval.emg_control import run_emg_control

    res = run_emg_control(verbose=False)
    res.validate_against_report(strict=True)     # the gate — raises if it drifts

    by_key: Dict[Tuple[str, str, int], Tuple[bool, float]] = {}
    for s in res.sessions:
        ses = str(int(s.session.replace("ses-", "")))
        r7 = s.power_exg7 / s.threshold_7
        r8 = s.power_exg8 / s.threshold_8
        ratio = np.maximum(r7, r8)
        for i in range(s.n_epochs):
            by_key[(s.subject, ses, i)] = (bool(s.exceeds[i]), float(ratio[i]))

    b = _bundle(CACHE_ACTION)
    flagged = np.zeros(len(b.trials), dtype=bool)
    power = np.zeros(len(b.trials), dtype=float)
    for r, t in enumerate(b.trials):
        k = (t.subject, str(int(t.session)), int(t.trial_index))
        if k not in by_key:
            raise RuntimeError(
                f"no EMG statistic for cache row {r} -> {k}; the EXG/EEG trial "
                f"join is broken and C8d must not be reported")
        flagged[r], power[r] = by_key[k]

    _EMG["flagged"], _EMG["power"] = flagged, power
    return flagged, power


def build_emg_drop_flagged(min_trials_per_subject: int = 40):
    """
    C8d1 — the authors' criterion verbatim: drop every flagged cond0 trial.

    Subjects left with too few trials to run a stratified 5-fold 4-class CV are
    dropped and NAMED. That exclusion is itself a result, not a nuisance: it
    quantifies how much of the overt condition is EMG-contaminated by the
    dataset authors' own standard.
    """
    def _build():
        b = _bundle(CACHE_ACTION)
        flagged, _ = emg_power_per_trial()
        kept_rows, dropped_subjects = _drop_undersized_subjects(
            np.flatnonzero(~flagged), b.y, b.trials, min_trials_per_subject)
        if len(kept_rows) == 0:
            raise RuntimeError("C8d1: no subject retains enough trials")

        info = {"n_channels": b.X.shape[1], "cache": CACHE_ACTION,
                "n_before": int(len(b.y)), "n_flagged": int(flagged.sum()),
                "flag_rate": float(flagged.mean()),
                "n_after": int(len(kept_rows)),
                "subjects_dropped": dropped_subjects,
                "min_trials_per_subject": min_trials_per_subject}
        return (b.X[kept_rows], b.y[kept_rows],
                tuple(b.trials[i] for i in kept_rows), info)
    return _build


def build_emg_half(half: str):
    """
    C8d2 / C8d3 — within-subject median split on EMG power, class-balanced.

    The split is computed WITHIN each subject and WITHIN each class, so the two
    halves have the same subjects, the same per-subject trial counts and the
    same class balance. The only systematic difference between them is EMG
    contamination. That is what makes the comparison interpretable where
    C8d1's is not.
    """
    assert half in ("clean", "dirty")

    def _build():
        b = _bundle(CACHE_ACTION)
        _, power = emg_power_per_trial()
        subs = np.array([t.subject for t in b.trials])

        rows: List[int] = []
        per_subject_ratio = {}
        for sub in sorted(set(subs.tolist())):
            for cls in np.unique(b.y):
                sel = np.flatnonzero((subs == sub) & (b.y == cls))
                if len(sel) < 2:
                    continue
                order = sel[np.argsort(power[sel], kind="stable")]
                n_half = len(order) // 2       # equal halves; drop the median
                rows.extend((order[:n_half] if half == "clean"
                             else order[-n_half:]).tolist())
            ssel = subs == sub
            per_subject_ratio[sub] = {
                "median_emg_ratio": float(np.median(power[ssel])),
                "n": int(ssel.sum())}
        rows = np.array(sorted(rows), dtype=int)

        info = {"n_channels": b.X.shape[1], "cache": CACHE_ACTION,
                "half": half, "n_before": int(len(b.y)), "n_after": int(len(rows)),
                "emg_ratio_mean_in_half": float(power[rows].mean()),
                "emg_ratio_median_in_half": float(np.median(power[rows])),
                "frac_flagged_in_half": float((power[rows] > 1.0).mean()),
                "split": "within subject x class, median split on EXG7/8 "
                         "windowed energy relative to the authors' threshold",
                "per_subject": per_subject_ratio}
        return (b.X[rows], b.y[rows], tuple(b.trials[i] for i in rows), info)
    return _build


# ── the cell registry ───────────────────────────────────────────────────────

def all_cells() -> "Dict[str, Cell]":
    cells: Dict[str, Cell] = {
        "baseline": Cell(
            "baseline", "baseline", "all 128 ch, 1-45 Hz (reproduces 0.3422)",
            "the number under audit", build_baseline),
    }
    for name, lo, hi in BANDS:
        cells[f"c8a_{name}"] = Cell(
            f"c8a_{name}", "C8a", f"band {name} Hz only",
            "neural speech-motor signal should live in 8-30 Hz",
            build_band(lo, hi))
    cells["c8b_central"] = Cell(
        "c8b_central", "C8b", "central sensorimotor cap (40 ch)",
        "where a cortical speech-motor signal must be largest",
        build_roi("central_sensorimotor"))
    cells["c8b_peripheral"] = Cell(
        "c8b_peripheral", "C8b", "peripheral/temporal rim (52 ch)",
        "nearest the jaw/temporalis musculature and the eyes",
        build_roi("peripheral_temporal"))
    cells["c8b_exg"] = Cell(
        "c8b_exg", "C8b", "EXG1-8 only (8 ch, no cortex)",
        "above threshold here settles C8 on its own",
        build_roi("exg_only"))
    # C8e — decompose the EXG block by DOCUMENTED electrode placement.
    # The class labels are directions cued by arrows, so horizontal EOG spans
    # left/right and vertical EOG spans up/down: between them the ocular pair
    # covers the whole 4-class label set with no cortex involved. Separating
    # them from the orbicularis-oris (mouth) pair is what distinguishes an
    # OCULAR account of a high EXG-only accuracy from an ARTICULATORY one.
    cells["c8e_exg_eog"] = Cell(
        "c8e_exg_eog", "C8e", "EOG only: EXG3-6 (H+V eye movement)",
        "arrow-directed gaze spans all four direction labels",
        build_roi("exg_eog"))
    cells["c8e_exg_eog_h"] = Cell(
        "c8e_exg_eog_h", "C8e", "horizontal EOG: EXG3-4 (temples)",
        "separates left from right",
        build_roi("exg_eog_horizontal"))
    cells["c8e_exg_eog_v"] = Cell(
        "c8e_exg_eog_v", "C8e", "vertical EOG: EXG5-6",
        "separates up from down",
        build_roi("exg_eog_vertical"))
    cells["c8e_exg_oris"] = Cell(
        "c8e_exg_oris", "C8e", "mouth EMG: EXG7-8 (orbicularis oris)",
        "the authors' own EMG channels — the articulatory account",
        build_roi("exg_oris"))
    cells["c8e_exg_ref"] = Cell(
        "c8e_exg_ref", "C8e", "earlobe reference: EXG1-2 (negative control)",
        "no neural and no ocular signal; must land at chance",
        build_roi("exg_reference"))
    cells["c8e_exg_cue"] = Cell(
        "c8e_exg_cue", "C8e", "all EXG, CUE window 0-0.5 s",
        "if the arrow drives it, the cue window decodes too",
        build_roi("exg_only", cache=CACHE_EXG_CUE))
    cells["c8c_reject"] = Cell(
        "c8c_reject", "C8c", "aggressive amplitude/gradient rejection",
        "does the result survive strict artifact rejection",
        build_aggressive_rejection)
    cells["c8d1_drop_flagged"] = Cell(
        "c8d1_drop_flagged", "C8d", "authors' EMG criterion, flagged dropped",
        "their criterion verbatim; n collapses, read with care",
        build_emg_drop_flagged())
    cells["c8d2_clean_half"] = Cell(
        "c8d2_clean_half", "C8d", "cleanest half within subject (matched n)",
        "the decisive cell: least EMG, same subjects and class balance",
        build_emg_half("clean"))
    cells["c8d3_dirty_half"] = Cell(
        "c8d3_dirty_half", "C8d", "dirtiest half within subject (matched n)",
        "the decisive cell's partner: most EMG, otherwise identical",
        build_emg_half("dirty"))
    return cells


# ── runner ──────────────────────────────────────────────────────────────────

def run_cell(cell: Cell, args, device, n_shuffle: int = 0) -> CellResult:
    from sklearn.preprocessing import LabelEncoder

    print(f"\n{'=' * 72}\n{cell.group}  {cell.key}  —  {cell.label}\n{'=' * 72}",
          flush=True)
    t0 = time.time()
    X, y_raw, trials, info = cell.build()
    le = LabelEncoder().fit(y_raw)
    y = le.transform(y_raw)
    n_classes = len(le.classes_)
    subjects = sorted({t.subject for t in trials})

    print(f"X={X.shape}  classes={n_classes}  subjects={len(subjects)}  "
          f"trials={len(y)}", flush=True)
    for k in ("n_flagged", "flag_rate", "rejection_rate", "n_after",
              "emg_ratio_median_in_half", "frac_flagged_in_half"):
        if k in info:
            print(f"  {k}: {info[k]}", flush=True)
    if info.get("subjects_dropped"):
        print(f"  subjects dropped for insufficient trials: "
              f"{[d['subject'] + '(' + str(d['n_left']) + ')' for d in info['subjects_dropped']]}",
              flush=True)

    class_names = [f"pronounced/{n}" for n in ("up", "down", "right", "left")]
    if n_classes != len(class_names):
        class_names = [str(c) for c in le.classes_]

    cfg = dict(vars(args))
    cfg.update({"cell": cell.key, "cell_group": cell.group,
                "cell_label": cell.label, **info})

    cache_sha = _bundle(info["cache"]).cache_sha256
    logger = ResultLogger(
        model="eegnet", dataset="inner_speech", protocol="within-subject-5fold",
        task=f"4class_action_C8_{cell.key}", class_names=class_names,
        config=cfg, seed=args.seed, device=str(device),
        val_source="held-out fraction of training folds (StratifiedShuffleSplit)",
        cache=info.get("cache"), cache_sha256=cache_sha,
        alignment_mode="none", normalization_mode=cell.normalization_mode,
        uses_target_unlabelled=False, parent_run_id=BASELINE_RUN,
        notes=(f"S2 control C8 ({cell.group}) — overt positive-control "
               f"validation. {cell.interpretation}. Baseline under audit: "
               f"{BASELINE_RUN} at {BASELINE_ACC:.4f}."))

    set_seed(args.seed)
    per_subject = run_protocol(X, y, trials, args, device, logger)

    ckpt = None
    if n_shuffle:
        from src.eval.shuffle_control import run_shuffle_control
        observed = float(np.mean(per_subject))
        ckpt, fingerprint = shuffle_checkpoint(cell.key, args, cache_sha, device)
        print(f"\n  empirical null: {n_shuffle} draws of the FULL pipeline\n"
              f"  checkpoint: {ckpt}  -- saved after every draw; re-run the SAME "
              f"command to resume", flush=True)
        subs_list = [t.subject for t in trials]

        def run_once(permuted, draw):
            return float(np.mean(run_protocol(X, permuted, trials, args, device,
                                              logger=None, verbose=False)))

        summary = run_shuffle_control(
            run_once, y, subs_list, n_shuffle=n_shuffle, seed=args.seed,
            observed=observed, chance=1.0 / n_classes,
            checkpoint=ckpt, fingerprint=fingerprint,
            get_rng_state=rng_state, set_rng_state=set_rng_state,
            progress_every=1)
        summary["checkpoint_fingerprint"] = fingerprint
        logger.set_shuffle_control(summary)

    logger.write()

    # Renamed, never deleted (same convention as scripts/train.py).
    if ckpt is not None and ckpt.exists():
        done = ckpt.with_name(f"{ckpt.stem}.complete-{logger.run_id}.json")
        ckpt.replace(done)
        print(f"  shuffle checkpoint retired to {done.name}", flush=True)
    dt = time.time() - t0
    acc = float(np.mean(per_subject))
    print(f"\n  -> {cell.key}: acc={acc:.4f}  ({dt / 60:.1f} min)", flush=True)

    return CellResult(
        key=cell.key, group=cell.group, label=cell.label, run_id=logger.run_id,
        accuracy=acc, per_subject=[float(a) for a in per_subject],
        n_test=int(sum(f["n_test"] for f in logger.folds)),
        n_classes=n_classes, subjects=[f["fold_id"] for f in logger.folds],
        extra={k: v for k, v in info.items() if k != "per_subject"})


def main(a):
    device = get_device()
    args = baseline_args(seed=a.seed, F1=a.F1, D=a.D)
    cells = all_cells()
    out_p = Path(a.out) if a.out else default_out(a.F1, a.D)
    check_out(out_p, a.F1, a.D, a.fresh)
    print(f"EEGNet F1={a.F1}, D={a.D}  ->  {out_p}  "
          f"OMP_NUM_THREADS={__import__('os').environ.get('OMP_NUM_THREADS')}")

    if a.cells == "all":
        keys = list(cells)
    else:
        keys = [k.strip() for k in a.cells.split(",")]
        unknown = [k for k in keys if k not in cells]
        if unknown:
            raise SystemExit(f"unknown cell(s) {unknown}; have {list(cells)}")

    print(f"device={device}  cells={len(keys)}  seed={a.seed}")
    print(f"config pinned to {BASELINE_RUN} (epochs=100, patience=8)")

    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text(encoding="utf-8"))
        done = {r["key"] for r in results}
        keys = [k for k in keys if k not in done]
        print(f"resuming: {len(done)} cell(s) already in {out_p}")

    t_all = time.time()
    for i, k in enumerate(keys, 1):
        n_shuf = a.n_shuffle if k in a.null_cells.split(",") else 0
        r = run_cell(cells[k], args, device, n_shuffle=n_shuf)
        results.append(vars(r))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
        el = time.time() - t_all
        print(f"\n[{i}/{len(keys)}] elapsed {el / 60:.1f} min; "
              f"projected total {el / i * len(keys) / 60:.1f} min", flush=True)

    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_shuffle", type=int, default=200,
                    help="draws for the empirical null, on --null_cells only")
    ap.add_argument("--null_cells", default="",
                    help="comma-separated cells that get the permutation null")
    ap.add_argument("--F1", type=int, default=8,
                    help="EEGNet temporal filters; 8 reproduces the July cells")
    ap.add_argument("--D", type=int, default=2, help="EEGNet depth multiplier")
    ap.add_argument("--out", default=None,
                    help="defaults to result_logs/c8_cells.json at F1=8, D=2 and "
                         "to result_logs/c8_cells_F{F1}D{D}.json otherwise")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore an existing --out and rerun every cell")
    main(ap.parse_args())

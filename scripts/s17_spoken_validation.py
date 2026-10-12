#!/usr/bin/env python3
"""
S17 — is the KaraOne SPOKEN residual neural, or muscular?

THE QUESTION
------------
This project has no validated positive control. S2 C8 showed the ds003626 overt
result to be MUSCULAR: two electrodes on the lip decoded 0.6708 against the
128-channel scalp montage's 0.3422, and nothing survived in 8-30 Hz. Until
something demonstrates this pipeline decoding speech CONTENT, "no content here"
and "cannot find content anywhere" are not distinguishable, and every null in
result_logs/ inherits that ambiguity.

KaraOne spoken is the cheapest remaining route: 1,133 trials already cached,
phonologically designed prompts with no direction confound, and — the control
ds003626 could never support — a DEDICATED EMG channel.

WHAT IS UNDER AUDIT
-------------------
    spoken 7-phoneme within-subject  0.1712  thr 0.218  3/13  p=0.0399
        run 20260819_081011_eegnet_karaone_within-subject-5fold
    spoken 7-phoneme LOSO            0.1543  thr 0.218  1/13  p=0.0957
        run 20260819_084343_eegnet_karaone_LOSO

Both were run with `--channels all`: all 68 cached channels, INCLUDING the
dedicated EMG channel, on OVERT speech. That is the single most artifact-exposed
configuration available, and J2 already measured what it costs — on the Route B
state contrast the EMG channel alone carried 98.3% of the above-chance accuracy
of all 68, and all-68 gave 0.9802 where scalp+reref gave 0.6515.

So `baseline_scalp` is not one control among several. It is the honest reference
the audited numbers should have been measured against, and it is reported first.

THE CELLS
---------
baseline  all68        the audited configuration, re-run under this campaign's
                       pinned thread count so every cell here is comparable
          scalp        62 scalp channels re-referenced to the scalp mean — the
                       only subsetting that actually excludes the six non-scalp
                       channels (see src/preprocessing/channels.py)

V1        5 bands      1-8 / 8-13 / 13-20 / 20-30 / 30-45 Hz, each alone, on the
                       scalp montage. NEURAL: signal in 8-30 Hz (mu/beta motor).
                       MUSCULAR: concentrated in 30-45 Hz. C8 found the only
                       band carrying overt ds003626 signal was 1-8 Hz, inside
                       the authors' own movement-artifact criterion band; if
                       that repeats here it is reported as such.

V2        speech_motor 21 ch frontocentral/central/centroparietal strip
          peripheral   22 ch outer rim, nearest temporalis and masseter
          nonscalp     the 6 non-cortical channels (M1/M2/VEO/HEO/EKG/EMG)
          emg          THE dedicated EMG channel, alone
          ocular       VEO + HEO, alone
                       An EMG-only decoder at or above the scalp result settles
                       this on its own.

V3        the shuffle control (PROTOCOL.md invariant 5) on whatever survives.

TWO DECODERS, AND WHY BOTH ARE REQUIRED
---------------------------------------
The audited number is an EEGNet number, so EEGNet must be run. But EEGNet alone
cannot answer this stage's question, for a reason specific to the artifact
cells:

`scripts/train.py` z-scores every trial per channel over time. On a MULTI-channel
input that leaves the relative amplitude ACROSS channels intact, which is what
EEGNet's spatial filter reads. On a ONE-channel input it leaves nothing — the
EMG channel's trial-to-trial power, which is the entire muscular signal, is
divided out before the model sees it. An EEGNet null on `v2_emg` would therefore
be an artifact of the normalization, not evidence about muscle.

So every cell also runs the band-power decoder of src/models/bandpower.py, whose
features ARE log in-band power and which retains exactly what the z-score
removes. Its sensitivity on these pipelines is measured (it detects a 0.54 uV
class-dependent desynchronization; EEGNet, at this same F1=16/D=4, has never
been shown to detect any injected effect at all — see result_logs/synthetic_
floor.md). It costs seconds per cell rather than minutes, so it also carries the
200-draw shuffle controls that would be infeasible for EEGNet.

Where the two disagree, the disagreement is the result.

BAND-LIMITING
-------------
The audited cache is a 2.0 s epoch. A 1 Hz high-pass needs ~3.3 s of signal, so
band-limiting it directly would distort the output — silently, and differently
per band, which would make the V1 comparison meaningless. This is the trap
documented in inner_speech_derivatives_loader.py and worked around in C8 by
filtering the full epoch and cropping.

The same fix is used here: a WIDE cache (-1.5 to 3.5 s, otherwise byte-identical
preprocessing) is band-limited over its full 5.0 s and then cropped back to
0-2.0 s, so every band filter sees real adjacent recording as context rather
than padding. `assert_wide_cache_matches` proves the crop reproduces the audited
cache before any band cell runs; if it does not, this script refuses to run.

The band-limiting itself is `src.synthetic.injection.band_component` — brick-wall
rFFT masking — the same operation the band-power instrument uses internally, so
the two arms are band-limited identically rather than by two different filters.

Usage
-----
    python scripts/s17_spoken_validation.py --decoder bandpower --cells all
    python scripts/s17_spoken_validation.py --decoder eegnet --cells all
    python scripts/s17_spoken_validation.py --decoder bandpower --cells baseline_scalp \\
        --null_cells baseline_scalp --n_shuffle 200
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cache import load_cache                              # noqa: E402
from src.eval import protocols as P                                     # noqa: E402
from src.eval.protocols import assert_split_valid, split_hash, subset   # noqa: E402
from src.models.bandpower import bandpower_features, make_classifier    # noqa: E402
from src.preprocessing.channels import select_channels                  # noqa: E402
from src.preprocessing.karaone_rois import ROIS, cache_roi_indices, scalp_roi_indices  # noqa: E402
from src.synthetic.injection import band_component                      # noqa: E402
from src.utils.result_logger import ResultLogger                        # noqa: E402

CACHE = "karaone_spoken_phonemes_t0.0-2.0_128.0hz_1.0-45.0"
CACHE_WIDE = "karaone_spoken_phonemes_t-1.5-3.5_128.0hz_1.0-45.0"

# V4: the only cache in this project that reaches above 45 Hz. Every other cache
# — all 15 of them — is band-limited to 1-45 Hz at 128 Hz, so nothing above
# 45 Hz has ever been examined here. Read the result the right way round: if the
# effect JUMPS above 45 Hz during articulation, the first hypothesis is muscle,
# not gamma-band speech coding.
CACHE_V4 = "karaone_spoken_phonemes_t0.0-2.0_512.0hz_1.0-200.0"
SFREQ_V4 = 512.0
# The loader notches 60 Hz only, so the 45-100 Hz band contains one notched line
# frequency and no un-notched harmonic (120, 180 Hz sit above it). That is why
# V4 stops at 100 Hz rather than running to the 200 Hz passband edge.
V4_BANDS: List[Tuple[str, float, float]] = [
    ("8-30", 8.0, 30.0),      # the motor reference, at the new sample rate
    ("30-45", 30.0, 45.0),    # the top of every other cache in the project
    ("45-100", 45.0, 100.0),  # never examined before
]

# ── data source ─────────────────────────────────────────────────────────────
# 2026-10-05: the "spoken" caches above are not speech, and 8% of their trials
# carry a neighbouring trial's label (docs/DATASETS.md 2.1). --source preimagery
# runs the identical battery on caches rebuilt by
# scripts/build_karaone_preimagery_cache.py, whose windows start at the end of
# rest. The default stays "spoken" so the 19 August record is reproducible.
SOURCE = "spoken"
TASK_PREFIX = "S17"
_SOURCES = {
    "spoken": ("karaone_spoken_phonemes_t0.0-2.0_128.0hz_1.0-45.0",
               "karaone_spoken_phonemes_t-1.5-3.5_128.0hz_1.0-45.0",
               "karaone_spoken_phonemes_t0.0-2.0_512.0hz_1.0-200.0", "S17"),
    "preimagery": ("karaone_preimagery_phonemes_t0.0-2.0_128.0hz_1.0-45.0",
                   "karaone_preimagery_phonemes_t-1.5-3.5_128.0hz_1.0-45.0",
                   "karaone_preimagery_phonemes_t0.0-2.0_512.0hz_1.0-200.0", "S17pre"),
}


def set_source(source: str) -> None:
    """Point every cell builder at one family of caches."""
    global SOURCE, CACHE, CACHE_WIDE, CACHE_V4, TASK_PREFIX
    CACHE, CACHE_WIDE, CACHE_V4, TASK_PREFIX = _SOURCES[source]
    SOURCE = source
    _BUNDLES.clear()


SHUFFLE_CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints" / "shuffle"


def shuffle_checkpoint(cell_key: str, protocol: str, targs, cache_sha256: str,
                       device) -> Tuple[Path, str]:
    """
    Per-cell checkpoint for an EEGNet null, saved after every draw.

    2026-10-06: three 20-draw EEGNet controls were lost at draws 1-6 when their
    console windows were closed, because this path kept the null in memory.
    The fingerprint is scripts/train.py's (thread count, torch version, device,
    every training argument) plus the cell, protocol and data source, so a
    relaunch resumes only its own null.
    """
    from scripts.train import shuffle_fingerprint
    fp = shuffle_fingerprint(argparse.Namespace(**vars(targs), cell=cell_key,
                                                s17_protocol=protocol, source=SOURCE),
                             cache_sha256, device)
    return SHUFFLE_CKPT_DIR / f"s17_{SOURCE}_{cell_key}_{protocol}_{fp[:16]}.json", fp


def default_out(decoder: str) -> str:
    if SOURCE == "spoken":
        return "result_logs/s17_cells.json"
    return f"result_logs/s17_preimagery_cells_{decoder}.json"


SFREQ = 128.0
WINDOW_S = (0.0, 2.0)          # the audited analysis window, absolute epoch time
WIDE_TMIN = -1.5

# The audited runs, quoted in the report beside this campaign's re-measurement.
AUDITED = {
    "within_subject": ("20260819_081011_eegnet_karaone_within-subject-5fold", 0.17120570192859352),
    "loso": ("20260819_084343_eegnet_karaone_LOSO", 0.15433381879165012),
}

BANDS: List[Tuple[str, float, float]] = [
    ("1-8", 1.0, 8.0),
    ("8-13", 8.0, 13.0),
    ("13-20", 13.0, 20.0),
    ("20-30", 20.0, 30.0),
    ("30-45", 30.0, 45.0),
]
FULL_BAND = (1.0, 45.0)        # the cache's own passband

PROTOCOL_LABEL = {"loso": "LOSO", "within_subject": "within-subject-5fold"}


# ── the training configuration, pinned to the audited runs ──────────────────

def eegnet_args(protocol: str, seed: int = 42) -> argparse.Namespace:
    """
    Exactly the audited runs' recorded config. Do not tune.

    F1=16/D=4 per PROTOCOL.md operating rule 1; epochs=100/patience=8 because
    every logged KaraOne EEGNet run used them and comparability with those runs
    is the reason the EEGNet arm exists.
    """
    return argparse.Namespace(
        model="eegnet", eval=protocol, n_folds=5, val_frac=0.2, seed=seed,
        epochs=100, batch_size=32, lr=1e-3, wd=1e-4, dropout=0.3,
        patience=8, eval_every=5, F1=16, D=4, kern_length=64,
    )


# ── cell definition ─────────────────────────────────────────────────────────

@dataclass
class Cell:
    key: str
    group: str                 # baseline / V1 / V2
    label: str
    interpretation: str
    build: Callable[[], Tuple[np.ndarray, List[str], Dict]]


@dataclass
class CellResult:
    key: str
    group: str
    label: str
    decoder: str
    protocol: str
    run_id: str
    accuracy: float
    per_subject: List[float]
    subjects: List[str]
    n_test: int
    n_classes: int
    n_channels: int
    wall_clock_s: float
    shuffle: Optional[Dict] = None
    extra: Dict = field(default_factory=dict)


# ── cached source arrays ────────────────────────────────────────────────────

_BUNDLES: Dict[str, object] = {}


def bundle(key: str):
    if key not in _BUNDLES:
        # drop_emg_flagged=True matches the audited runs. KaraOne carries no
        # author EMG flags (emg_flag == -1 throughout), so it is a no-op here —
        # set explicitly rather than left to a default that could change.
        _BUNDLES[key] = load_cache(key, load_X=True, drop_emg_flagged=True)
    return _BUNDLES[key]


def _wide_slice(n_times_wide: int) -> slice:
    """Samples of the wide epoch covering the audited 0.0-2.0 s window."""
    i0 = int(round((WINDOW_S[0] - WIDE_TMIN) * SFREQ))
    n = int(round((WINDOW_S[1] - WINDOW_S[0]) * SFREQ)) + 1
    if i0 < 0 or i0 + n > n_times_wide:
        raise RuntimeError(
            f"the {WINDOW_S} s window does not fit in a {n_times_wide}-sample "
            f"epoch starting at {WIDE_TMIN} s")
    return slice(i0, i0 + n)


def assert_wide_cache_matches(atol: float = 1e-9) -> Dict:
    """
    Prove the wide cache reproduces the audited cache over 0.0-2.0 s.

    The KaraOne loader filters and re-references the CONTINUOUS recording and
    only then epochs, so widening the epoch cannot change what lands in the
    0-2.0 s region. That is the argument; this is the check. Without it, every
    V1 band cell would be measured on an array nobody had verified is the same
    data the audited number came from, and a mismatch in trial ORDER — which no
    accuracy would reveal — would silently relabel every trial.
    """
    b, w = bundle(CACHE), bundle(CACHE_WIDE)
    if len(b.trials) != len(w.trials):
        raise RuntimeError(
            f"wide cache has {len(w.trials)} trials, audited cache has "
            f"{len(b.trials)}. Epoching at {WIDE_TMIN}..3.5 s dropped trials "
            f"that fell outside the recording; the caches are not comparable "
            f"and no band cell may be reported from this wide cache.")
    mism = [i for i, (t1, t2) in enumerate(zip(b.trials, w.trials))
            if (t1.subject, t1.trial_index, t1.label) != (t2.subject, t2.trial_index, t2.label)]
    if mism:
        raise RuntimeError(
            f"wide/audited cache trial order differs at {len(mism)} row(s), "
            f"first at row {mism[0]}. Refusing to proceed.")

    sl = _wide_slice(w.X.shape[2])
    Xc = w.X[:, :, sl]
    if Xc.shape != b.X.shape:
        raise RuntimeError(f"cropped wide cache {Xc.shape} != audited {b.X.shape}")
    d = float(np.abs(Xc.astype(np.float64) - b.X.astype(np.float64)).max())
    scale = float(np.abs(b.X).max())
    # float32 storage plus a resample over a longer segment: identical up to
    # float32 rounding is the standard being asserted, not bit equality.
    tol = max(atol, scale * 1e-5)
    ok = d <= tol
    info = {"max_abs_diff_v": d, "tolerance_v": tol, "signal_max_v": scale,
            "n_trials": int(len(b.trials)), "crop": [sl.start, sl.stop],
            "matches": bool(ok)}
    if not ok:
        raise RuntimeError(
            f"cropping the wide cache to {WINDOW_S} s does NOT reproduce the "
            f"audited cache: max |diff| = {d:.3e} V against a tolerance of "
            f"{tol:.3e} V. The band cells would not be measuring the audited "
            f"data. Refusing to proceed.\n{info}")
    print(f"  wide-cache crop check: max|diff|={d:.3e} V <= {tol:.3e} V  OK",
          flush=True)
    return info


# ── channel views ───────────────────────────────────────────────────────────

def _scalp(X: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """62 scalp channels, re-referenced to the scalp mean (see channels.py)."""
    Xs, names = select_channels(X, "scalp", rereference=True)
    if Xs.shape[1] != 62:
        raise RuntimeError(f"expected 62 scalp channels, got {Xs.shape[1]}")
    return Xs, names


def build_all68():
    b = bundle(CACHE)
    from src.preprocessing.channels import KARAONE_CHANNELS
    return (b.X, list(KARAONE_CHANNELS),
            {"cache": CACHE, "channels": "all", "rereference_subset": False,
             "band_hz": list(FULL_BAND), "sfreq": SFREQ,
             "l_freq": 1.0, "h_freq": 45.0})


def build_scalp():
    X, names = _scalp(bundle(CACHE).X)
    return X, names, {"cache": CACHE, "channels": "scalp",
                      "rereference_subset": True, "band_hz": list(FULL_BAND),
                      "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0}


def build_v4_band(lo: float, hi: float):
    """
    A band of the 512 Hz / 1-200 Hz cache, on the scalp montage.

    No wide-epoch trick here: band_component is a brick-wall rFFT mask, which
    has no filter-length constraint at all, and every V4 band is masked on the
    same 2.0 s epoch — so whatever circular-wrap leakage the mask introduces is
    applied identically to 8-30, 30-45 and 45-100 Hz. The V4 comparison is
    internal to those three cells and that is what makes it fair. It is NOT
    directly comparable to the V1 cells, which are masked on 5.0 s of context at
    128 Hz; the report keeps the two families apart for that reason.
    """
    def _build():
        w = bundle(CACHE_V4)
        Xs, names = _scalp(w.X)
        Xb = band_component(Xs, SFREQ_V4, (lo, hi))
        return Xb.astype(np.float32), names, {
            "cache": CACHE_V4, "channels": "scalp", "rereference_subset": True,
            "band_hz": [lo, hi], "sfreq": SFREQ_V4, "l_freq": 1.0,
            "h_freq": 200.0,
            "band_method": "brick-wall rFFT mask on the 0.0-2.0 s epoch",
            "note": "the only cache in this project reaching above 45 Hz"}
    return _build


def build_band(lo: float, hi: float):
    """Band-limit the WIDE epoch, then crop to the audited window."""
    def _build():
        w = bundle(CACHE_WIDE)
        Xs, names = _scalp(w.X)
        Xb = band_component(Xs, SFREQ, (lo, hi))[:, :, _wide_slice(w.X.shape[2])]
        return Xb.astype(np.float32), names, {
            "cache": CACHE_WIDE, "channels": "scalp",
            "rereference_subset": True, "band_hz": [lo, hi],
            "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
            "band_limited_on": "the full -1.5..3.5 s epoch, then cropped to "
                               "0.0-2.0 s, so the filter sees real adjacent "
                               "recording rather than padding",
            "band_method": "brick-wall rFFT mask "
                           "(src.synthetic.injection.band_component)"}
    return _build


def build_scalp_roi(roi: str):
    """
    An ROI of the SCALP montage: subset to scalp, re-reference, then slice.

    Doing it in that order matters. Re-referencing the 62 scalp channels removes
    the six non-scalp channels' contribution exactly; slicing the ROI afterwards
    leaves both ROIs in the SAME reference space, so central-vs-peripheral is a
    comparison of location and nothing else. Re-referencing each ROI to its own
    mean instead would additionally remove each ROI's common-mode signal — a
    different, larger operation applied unequally to the two sides.
    """
    def _build():
        X, names = _scalp(bundle(CACHE).X)
        idx = scalp_roi_indices(roi)
        return X[:, idx], [names[i] for i in idx], {
            "cache": CACHE, "channels": f"scalp:{roi}",
            "rereference_subset": True, "band_hz": list(FULL_BAND),
            "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
            "roi_channels": ROIS[roi],
            "note": "scalp subset re-referenced to the 62-channel scalp mean, "
                    "then the ROI columns taken — both ROIs share a reference"}
    return _build


def build_artifact(subset_key: str, roi: Optional[str] = None):
    """
    Non-cortical channels, UNREFERENCED. See karaone_rois.py for why.

    Briefly: a 1-channel subset cannot be re-referenced to its own mean (the
    result is identically zero), so these carry `orig - mean_68`. That leaves
    essentially the whole artifact channel plus a faint negative copy of the
    scalp average, which biases these decoders UPWARD — the safe direction for
    an artifact control.
    """
    def _build():
        b = bundle(CACHE)
        if roi is not None:
            idx = cache_roi_indices(roi)
            from src.preprocessing.channels import KARAONE_CHANNELS
            return b.X[:, idx], [KARAONE_CHANNELS[i] for i in idx], {
                "cache": CACHE, "channels": f"cache:{roi}",
                "rereference_subset": False, "band_hz": list(FULL_BAND),
                "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
                "roi_channels": ROIS[roi],
                "note": "unreferenced; stored values are orig - mean_68, an "
                        "upward-biased view of the artifact channel"}
        X, names = select_channels(b.X, subset_key, rereference=False)
        return X, names, {"cache": CACHE, "channels": subset_key,
                          "rereference_subset": False,
                          "band_hz": list(FULL_BAND),
                          "sfreq": SFREQ, "l_freq": 1.0, "h_freq": 45.0,
                          "note": "unreferenced; stored values are orig - mean_68"}
    return _build


# ── the cell registry ───────────────────────────────────────────────────────

def all_cells() -> "OrderedDict[str, Cell]":
    cells: "OrderedDict[str, Cell]" = OrderedDict()
    cells["baseline_all68"] = Cell(
        "baseline_all68", "baseline",
        "all 68 cached channels, incl. EMG (the audited configuration)",
        "reproduces the number under audit", build_all68)
    cells["baseline_scalp"] = Cell(
        "baseline_scalp", "baseline",
        "62 scalp channels, re-referenced to the scalp mean",
        "the honest reference the audited number should have used",
        build_scalp)
    for name, lo, hi in BANDS:
        cells[f"v1_{name}"] = Cell(
            f"v1_{name}", "V1", f"scalp, band {name} Hz only",
            "neural speech-motor signal should live in 8-30 Hz; "
            "concentration in 30-45 Hz indicates EMG",
            build_band(lo, hi))
    cells["v2_speech_motor"] = Cell(
        "v2_speech_motor", "V2", f"scalp speech-motor strip ({len(ROIS['speech_motor'])} ch)",
        "where a cortical speech-motor signal must be largest",
        build_scalp_roi("speech_motor"))
    cells["v2_peripheral"] = Cell(
        "v2_peripheral", "V2", f"scalp peripheral/temporal rim ({len(ROIS['peripheral_temporal'])} ch)",
        "nearest temporalis, masseter and the eyes",
        build_scalp_roi("peripheral_temporal"))
    cells["v2_nonscalp"] = Cell(
        "v2_nonscalp", "V2", "the 6 non-cortical channels (M1/M2/VEO/HEO/EKG/EMG)",
        "no cortex at all; KaraOne's analogue of C8's EXG-only cell",
        build_artifact("nonscalp"))
    cells["v2_emg"] = Cell(
        "v2_emg", "V2", "EMG channel ALONE (1 ch)",
        "at or above the scalp result, this settles S17 on its own",
        build_artifact("emg", roi="emg"))
    cells["v2_ocular"] = Cell(
        "v2_ocular", "V2", "VEO+HEO ocular only (2 ch)",
        "separates an ocular account from an articulatory one",
        build_artifact("ocular", roi="ocular"))
    for name, lo, hi in V4_BANDS:
        cells[f"v4_{name}"] = Cell(
            f"v4_{name}", "V4", f"scalp, band {name} Hz (512 Hz cache)",
            "if the effect jumps above 45 Hz during articulation, the first "
            "hypothesis is muscle, not gamma-band speech coding",
            build_v4_band(lo, hi))
    return cells


# ── runners ─────────────────────────────────────────────────────────────────

def _splits(trials, protocol: str, seed: int, k: int = 5):
    if protocol == "loso":
        return P.loso(trials, seed=seed, val_frac=0.2), P.LOSO
    return (P.within_subject_kfold(trials, seed=seed, k=k, val_frac=0.2),
            P.WITHIN_SUBJECT_KFOLD)


def _common_config(cell: Cell, info: Dict, names: List[str], a) -> Dict:
    # `info` carries sfreq / l_freq / h_freq / band_hz / cache per cell — the V4
    # cells are a different sample rate and passband from the rest, so these are
    # never hardcoded here.
    return {"cell": cell.key, "cell_group": cell.group, "cell_label": cell.label,
            "n_channels": len(names), "channel_names": names,
            "omp_num_threads": a.omp, "seed": a.seed,
            "tmin": WINDOW_S[0], "tmax": WINDOW_S[1], **info}


def _notes(cell: Cell, protocol: str, decoder: str) -> str:
    rid, acc = AUDITED[protocol]
    where = ("SPOKEN" if SOURCE == "spoken" else
             "PRE-IMAGERY (rebuilt from the end of rest; "
             "scripts/build_karaone_preimagery_cache.py)")
    return (f"S17 pipeline validation on KaraOne {where} ({cell.group}, "
            f"{decoder}). {cell.interpretation}. Under audit: {rid} at "
            f"{acc:.4f} (all 68 channels including the dedicated EMG channel). "
            f"The project has no validated positive control since S2 C8 "
            f"returned MUSCULAR on ds003626 overt speech.")


def run_bandpower_cell(cell: Cell, protocol: str, a) -> CellResult:
    from sklearn.preprocessing import LabelEncoder

    t0 = time.time()
    X, names, info = cell.build()
    b = bundle(info["cache"])
    le = LabelEncoder().fit(b.y)
    y = le.transform(b.y)
    n_classes = len(le.classes_)

    band = tuple(info["band_hz"])
    sfreq = float(info["sfreq"])
    tmin_of_X = WINDOW_S[0]     # every builder returns the audited window
    F = bandpower_features(X, sfreq, tmin_of_X, WINDOW_S, [band])
    print(f"  features: {F.shape[1]} ({len(names)} ch x 1 band {band} Hz "
          f"@ {sfreq:g} Hz)", flush=True)

    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone", protocol=PROTOCOL_LABEL[protocol],
        task=f"7class_action_{TASK_PREFIX}_{cell.key}", task_name=f"{TASK_PREFIX}_{cell.key}",
        class_names=list(b.manifest.get("class_names", {}).keys()),
        config={**_common_config(cell, info, names, a),
                "model": "logreg on log band power", "C": 0.1,
                "feature_bands_hz": [list(band)], "n_features": int(F.shape[1]),
                "feature_window_s": list(WINDOW_S)},
        seed=a.seed, device="cpu",
        val_source="none — this model performs no model selection; it is fitted "
                   "once on the training rows and scored once on test",
        cache=info["cache"], cache_sha256=b.cache_sha256,
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False, parent_run_id=AUDITED[protocol][0],
        notes=_notes(cell, protocol, "band-power reference decoder"))

    def score(labels: np.ndarray, log: Optional[ResultLogger]):
        gen, const = _splits(b.trials, protocol, a.seed)
        by_sub: "OrderedDict[str, Dict]" = OrderedDict()
        for tr, va, te, meta in gen:
            # No model selection, so val is folded into train rather than
            # carved out and never read. require_val=False says so honestly.
            tr = np.concatenate([tr, va])
            trials_lab = [dataclasses.replace(t, label=int(l))
                          for t, l in zip(b.trials, labels)]
            assert_split_valid(subset(trials_lab, tr), [],
                               subset(trials_lab, te), const, require_val=False)
            h = split_hash(subset(trials_lab, tr), [], subset(trials_lab, te))
            clf = make_classifier(a.seed)
            clf.fit(F[tr], labels[tr])
            pred = clf.predict(F[te])
            r = by_sub.setdefault(meta["test_subject"],
                                  {"t": [], "p": [], "h": [], "n_train": 0})
            r["t"].append(labels[te]); r["p"].append(pred)
            r["h"].append(h); r["n_train"] += len(tr)
        accs = []
        for sub, r in by_sub.items():
            yt, yp = np.concatenate(r["t"]), np.concatenate(r["p"])
            if log is not None:
                m = log.add_fold(sub, yt, yp, split_hash=r["h"][0],
                                 n_train=r["n_train"], n_val=0)
            else:
                from src.utils.result_logger import fold_metrics
                m = fold_metrics(yt, yp)
            accs.append(m["accuracy"])
        return accs

    per_subject = score(y, logger)
    shuffle = _maybe_shuffle(cell, a, logger, y, b, n_classes,
                             lambda perm, draw: float(np.mean(score(perm, None))),
                             float(np.mean(per_subject)))
    logger.write()
    return _result(cell, "bandpower_lr", protocol, logger, per_subject,
                   n_classes, len(names), time.time() - t0, shuffle, info)


def run_eegnet_cell(cell: Cell, protocol: str, a) -> CellResult:
    from sklearn.preprocessing import LabelEncoder

    from scripts.train import get_device, run_protocol, set_seed

    t0 = time.time()
    X, names, info = cell.build()
    b = bundle(info["cache"])
    le = LabelEncoder().fit(b.y)
    y = le.transform(b.y)
    n_classes = len(le.classes_)
    device = get_device()
    targs = eegnet_args(protocol, a.seed)

    logger = ResultLogger(
        model="eegnet", dataset="karaone", protocol=PROTOCOL_LABEL[protocol],
        task=f"7class_action_{TASK_PREFIX}_{cell.key}", task_name=f"{TASK_PREFIX}_{cell.key}",
        class_names=list(b.manifest.get("class_names", {}).keys()),
        config={**vars(targs), **_common_config(cell, info, names, a)},
        seed=a.seed, device=str(device),
        val_source=("held-out training subjects (GroupShuffleSplit)"
                    if protocol == "loso"
                    else "held-out fraction of training folds "
                         "(StratifiedShuffleSplit)"),
        cache=info["cache"], cache_sha256=b.cache_sha256,
        alignment_mode="none", normalization_mode="per_channel_z",
        uses_target_unlabelled=False, parent_run_id=AUDITED[protocol][0],
        notes=(_notes(cell, protocol, "EEGNet") +
               (" NOTE: train.py z-scores each trial per channel over time, so "
                "on a 1-channel input the trial-to-trial power that carries the "
                "muscular signal is divided out before the model sees it. Read "
                "the paired band-power cell, not this one, for that question."
                if len(names) == 1 else "")))

    set_seed(a.seed)
    per_subject = run_protocol(X, y, b.trials, targs, device, logger)
    ckpt = shuffle_checkpoint(cell.key, protocol, targs, b.cache_sha256, device)
    shuffle = _maybe_shuffle(
        cell, a, logger, y, b, n_classes,
        lambda perm, draw: float(np.mean(run_protocol(
            X, perm, b.trials, targs, device, logger=None, verbose=False))),
        float(np.mean(per_subject)), ckpt=ckpt)
    logger.write()
    if shuffle is not None and ckpt[0].exists():
        # a finished null is kept, renamed so a fresh run never resumes it
        ckpt[0].rename(ckpt[0].with_name(f"{ckpt[0].stem}.complete-{logger.run_id}.json"))
    return _result(cell, "eegnet", protocol, logger, per_subject, n_classes,
                   len(names), time.time() - t0, shuffle, info)


def _maybe_shuffle(cell, a, logger, y, b, n_classes, run_once, observed,
                   ckpt: Optional[Tuple[Path, str]] = None):
    if cell.key not in [c.strip() for c in a.null_cells.split(",") if c.strip()]:
        return None
    from src.eval.shuffle_control import run_shuffle_control
    print(f"\n  V3 shuffle control: {a.n_shuffle} draws of the FULL pipeline",
          flush=True)
    kw = {}
    if ckpt is not None:            # EEGNet: resumable, saved after every draw
        from scripts.train import rng_state, set_rng_state
        print(f"  checkpoint: {ckpt[0]}  -- re-run the SAME command to resume",
              flush=True)
        kw = dict(checkpoint=ckpt[0], fingerprint=ckpt[1], get_rng_state=rng_state,
                  set_rng_state=set_rng_state, progress_every=1)
    summary = run_shuffle_control(
        run_once, y, [t.subject for t in b.trials], n_shuffle=a.n_shuffle,
        seed=a.seed, observed=observed, chance=1.0 / n_classes, **kw)
    logger.set_shuffle_control(summary)
    return summary


def _result(cell, decoder, protocol, logger, per_subject, n_classes,
            n_channels, dt, shuffle, info) -> CellResult:
    acc = float(np.mean(per_subject))
    print(f"  -> {cell.key} [{decoder}/{protocol}]: acc={acc:.4f} "
          f"({dt:.0f} s)  run_id={logger.run_id}", flush=True)
    return CellResult(
        key=cell.key, group=cell.group, label=cell.label, decoder=decoder,
        protocol=protocol, run_id=logger.run_id, accuracy=acc,
        per_subject=[float(x) for x in per_subject],
        subjects=[f["fold_id"] for f in logger.folds],
        n_test=int(sum(f["n_test"] for f in logger.folds)),
        n_classes=n_classes, n_channels=n_channels,
        wall_clock_s=round(dt, 1), shuffle=shuffle,
        extra={k: v for k, v in info.items() if k != "roi_channels"})


# ── main ────────────────────────────────────────────────────────────────────

def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    set_source(a.source)
    if a.out is None:
        a.out = default_out(a.decoder)

    cells = all_cells()
    keys = (list(cells) if a.cells == "all"
            else [k.strip() for k in a.cells.split(",")])
    unknown = [k for k in keys if k not in cells]
    if unknown:
        raise SystemExit(f"unknown cell(s) {unknown}; have {list(cells)}")
    protocols = (["within_subject", "loso"] if a.protocols == "both"
                 else [a.protocols])

    print(f"S17 — KaraOne {SOURCE} validation\n"
          f"  decoder={a.decoder}  cells={len(keys)}  protocols={protocols}\n"
          f"  seed={a.seed}  OMP_NUM_THREADS={a.omp}")

    b = bundle(CACHE)
    print(f"  cache={CACHE}\n    sha256={b.cache_sha256[:16]}…  X={b.X.shape}  "
          f"subjects={len(b.subject_order)}")

    # The wide cache is only needed by the band cells; check it only if one runs.
    if any(cells[k].group == "V1" for k in keys):
        assert_wide_cache_matches()

    out_p = Path(a.out)
    results: List[Dict] = []
    if out_p.exists() and not a.fresh:
        results = json.loads(out_p.read_text(encoding="utf-8"))
        print(f"  resuming: {len(results)} cell-result(s) already in {out_p}")
    done = {(r["key"], r["decoder"], r["protocol"]) for r in results}

    todo = [(k, p) for k in keys for p in protocols
            if (k, "bandpower_lr" if a.decoder == "bandpower" else "eegnet", p)
            not in done]
    print(f"  to run: {len(todo)} cell x protocol\n")

    t_all = time.time()
    for i, (k, protocol) in enumerate(todo, 1):
        cell = cells[k]
        print(f"\n{'=' * 74}\n{cell.group}  {cell.key}  [{a.decoder}/{protocol}]"
              f"\n  {cell.label}\n{'=' * 74}", flush=True)
        runner = run_bandpower_cell if a.decoder == "bandpower" else run_eegnet_cell
        r = runner(cell, protocol, a)
        results.append(dataclasses.asdict(r))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
        el = time.time() - t_all
        print(f"[{i}/{len(todo)}] elapsed {el / 60:.1f} min; projected total "
              f"{el / i * len(todo) / 60:.1f} min", flush=True)

    print(f"\nwrote {out_p}  ({len(results)} cell results)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", default="bandpower",
                    choices=["bandpower", "eegnet"])
    ap.add_argument("--cells", default="all")
    ap.add_argument("--protocols", default="both",
                    choices=["both", "loso", "within_subject"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--null_cells", default="",
                    help="comma-separated cells that get the V3 shuffle control")
    ap.add_argument("--n_shuffle", type=int, default=200)
    ap.add_argument("--omp", type=int, default=4,
                    help="OMP_NUM_THREADS, pinned and recorded for the whole "
                         "campaign — thread count alone moves accuracy by "
                         "~0.0018 (PROTOCOL.md operating rule 3)")
    ap.add_argument("--source", default="spoken", choices=sorted(_SOURCES),
                    help="spoken = the 19 August caches (reproduces the record); "
                         "preimagery = rebuilt from the end of rest")
    ap.add_argument("--out", default=None,
                    help="default: result_logs/s17_cells.json for spoken, "
                         "result_logs/s17_preimagery_cells_<decoder>.json otherwise")
    ap.add_argument("--fresh", action="store_true")
    raise SystemExit(main(ap.parse_args()))

"""
Phase-based connectivity and cross-frequency coupling — stage S15, finally built.

WHY THIS EXISTS, AND WHY NOW
----------------------------
Every feature this project has ever computed is amplitude, band power, or
covariance. No phase or connectivity measure has been calculated on any corpus,
at any band, at any point. `spectral_input.py` computes the Hilbert transform
and then discards the angle.

Phase 2 turned that from an oversight into a measured, quantified blind spot.
Injecting a class-dependent PHASE effect into real recordings and running the
project's own decoders over it: **0 of 60 cells detected**, on three corpora,
with both band-power and Riemannian decoders, up to an injection that raises
inter-trial phase coherence from 0.118 to 0.391. Cross-frequency coupling: 1 of
60. Amplitude effects, by contrast, were detected in 48 of 60
(`result_logs/phase2_floor_grid.md`).

So the project's null result is bounded for amplitude effects and is not bounded
at all for the two feature families that Proix et al. (2022, Nat Commun 13:48)
report carry imagined speech in intracranial recordings. This module computes
those families.

THE MEASURE MUST DISCARD ZERO LAG. THIS IS NOT A REFINEMENT.
------------------------------------------------------------
Every cache in this project is common-average referenced. CAR subtracts one
shared signal from every channel, which injects a common component into all of
them and therefore manufactures zero-lag phase agreement between electrodes that
share nothing. Raw PLV and raw coherence report that artifact as connectivity,
and they report it most strongly exactly where the data are noisiest.

Imaginary coherency (Nolte et al. 2004, Clin Neurophysiol 115:2292-2307) and the
phase-lag index (Stam et al. 2007, Hum Brain Mapp 28:1178-1193) both discard the
zero-lag component and are the standard fix. Two true signals interacting with a
conduction delay produce a non-zero phase lag; a shared reference does not.

`plv()` is implemented here ONLY as a negative control, and
`tests/test_connectivity.py` requires it to inflate under CAR while the other
three do not. A measure that cannot be shown to fail on the artifact it is
supposed to reject has not been shown to reject it.

WHAT IS COMPUTED
----------------
Per trial, per band, per ROI pair:

    icoh   |Im(coherency)|            magnitude of the lagged interaction
    pli    |mean sign(Im S_xy)|       sign-only, so amplitude-blind and robust
    wpli   |mean Im S|/mean|Im S|     magnitude-weighted, less small-sample bias
    plv    |mean exp(i dphi)|         NEGATIVE CONTROL -- CAR inflates this

and, across bands:

    pac    mean a_hi exp(i phi_lo) / mean a_hi       Canolty-style mean vector,
                                                     phase from the low band,
                                                     amplitude from the high.
                                                     COMPLEX -- see `pac_vector`.

and, per ROI rather than per pair:

    phase  cos and sin of the analytic phase at a reference latency

THREE FAMILIES, BECAUSE THEY READ THREE DIFFERENT THINGS
--------------------------------------------------------
This was nearly a single family, and building it that way would have produced a
null that meant nothing. Checked against Phase 2's injected arrays before any
decoding was run:

  * The `phase` injection rotates every channel in an ROI toward the SAME target
    phase, so the phase DIFFERENCE between channels is unchanged. Connectivity
    moves by +0.002 on it. Connectivity is the wrong reader for that effect, by
    design rather than by defect -- the right reader is `phase_features`, and the
    classes separate there by mean phase.

  * The `cfc` injection carries its class in the PREFERRED COUPLING PHASE, and
    the modulus of the coupling vector is flat across classes to three decimals.
    A magnitude-only PAC feature is class-blind on it. `pac_features` therefore
    returns real and imaginary parts.

  * Connectivity has NO validation target in Phase 2 at all, which is why
    `injection.py` gained a fifth effect type, `conn`: a class-dependent phase
    LAG between two ROIs, with band power preserved. Without it, a connectivity
    null on real data could not be distinguished from a broken implementation --
    the precise failure mode this project has been trying to escape since S2 C8.

A PHASE EFFECT LOCKED TO A JITTERED EVENT IS UNREADABLE AT A FIXED LATENCY
--------------------------------------------------------------------------
This qualifies a Phase 2 headline and is not a small point.

`phase_features` works. On the injected `phase` arrays with the latency jitter
switched OFF, reading at the injection's own reference time, the class
separation is F = 200. With the default realistic jitter it is F = 4.0, which is
nothing, and no band helps: delta 2.9, theta 1.3, alpha 1.4, beta 1.0 against a
clean baseline of 1.6, computed within subject so that a constant per-subject
offset -- an orthogonal rotation of the (cos, sin) pair, which a linear model
absorbs for free -- is not counted against it.

The arithmetic is unforgiving. A per-trial latency jitter of sd 0.10 s is a phase
spread of 2*pi*f*sd, which at the 8-30 Hz centre is 11.9 rad, nearly two full
cycles, i.e. uniform. Even in delta the surviving resultant is about 0.29, and
the shared spatial blob delivers only ~0.36 of the nominal weight at the central
ROI, so roughly 8% of the alignment reaches a fixed-latency reader.

Two consequences, both of which must be stated rather than assumed:

1. Phase 2 reported 0 of 60 cells detecting the `phase` effect. That is true, and
   the reason is NOT only that band-power and Riemannian decoders discard phase.
   Part of it is that the effect was constructed to lock to a jittered internal
   event, which makes it close to undetectable at 8-30 Hz by ANY fixed-latency
   decoder, including this one. The Phase 2 null on that mode is therefore a
   weaker statement about the decoders than it first appears.

2. `phase` is consequently NOT a usable validation target for this feature
   family, and this module does not claim it as one. The families that DO have a
   working positive control are connectivity, validated against the `conn`
   injection, and phase-amplitude coupling, validated against `cfc`. Both are
   reported in `tests/test_connectivity_validation.py` with the numbers behind
   them.

Detecting a jittered phase effect at all would need a decoder that estimates each
trial's own alignment time -- a latency-search or a time-warping step -- which is
a different piece of work and is not built here.

PER TRIAL, WHICH IS THE HARD PART
---------------------------------
Connectivity is normally averaged over trials or tapers. A decoder needs one
value per trial, so the average runs over TIME within a single epoch instead --
320 samples on the ds003626 action window. That is a noisy estimator, and its
bias is positive: all four measures are bounded below by zero and take a
non-zero value on independent signals at finite sample size.

The bias is not corrected, because it does not need to be. Every trial has the
same length, so the bias is a constant offset shared by every class, and a
classifier is invariant to it. What it does mean is that an ABSOLUTE
connectivity value from this module is not interpretable on its own -- only
differences between conditions are. `null_level()` reports the bias so it can be
stated rather than assumed.

FEATURE COUNT IS DELIBERATELY SMALL
-----------------------------------
Four ROIs give six between-ROI pairs; four bands give 24 features for a
phase measure. The binding constraint in this project is trials per class per
subject -- as few as 12 on KaraOne -- so a feature vector in the tens is the
point, not a limitation. This is the opposite end of the scale from the 8,256
-dimensional tangent vector that `riemann_pipeline.py` exists to avoid.

BANDS
-----
Delta is included, which the S15 spec did not ask for. Its 4 Hz floor predates
the finding that low-frequency structure is where the intracranial literature
puts imagined speech, and every cache here is high-passed at 1.0 Hz, so 1-4 Hz
is available at no cost. Below 1 Hz is unrecoverable without rebuilding the
caches from raw, which is a separate decision.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# Language-network rationale, extended below the S15 spec's 4 Hz floor.
DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),      # as low as the caches' 1 Hz high-pass allows
    "theta": (4.0, 8.0),      # syllabic rate; the S15 spec's lower band
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),     # articulatory / motor; the S15 spec's upper band
}

# Phase band drives, amplitude band is driven. Theta-gamma is the canonical
# speech pairing but gamma is outside every 1-45 Hz cache here, so theta-beta is
# what these recordings can actually support and it is what Phase 2's `cfc`
# injection used.
DEFAULT_PAC_PAIRS: Tuple[Tuple[str, str], ...] = (("theta", "beta"),)

# "wplis" is the DEFAULT for features and the unsigned "wpli" is not, for the
# same reason `pac_features` returns real and imaginary parts: a class carried by
# the DIRECTION of a lag is invisible to a measure that takes |.| first.
MEASURES: Tuple[str, ...] = ("icoh", "pli", "wpli", "icohs", "wplis", "plv")
SIGNED: Tuple[str, ...] = ("icohs", "wplis")


# ── band-limited analytic signal ────────────────────────────────────────────

def analytic_band(X: np.ndarray, sfreq: float,
                  band: Tuple[float, float]) -> np.ndarray:
    """(..., n_times) complex analytic signal of X, band-limited to `band`.

    Built by masking the FFT rather than by an IIR/FIR filter followed by a
    Hilbert transform. On a 2.5 s segment a 4 Hz lower edge needs a filter
    longer than the segment -- the trap documented in
    `inner_speech_derivatives_loader.py` -- so time-domain filtering would
    distort the phase silently, which is the one quantity this module exists to
    measure. Masking is exactly band-limited by construction.

    The analytic signal is formed in the same pass: positive in-band frequencies
    are doubled and everything else is zeroed, which is the definition of the
    analytic signal of the band-limited signal, at one FFT pair instead of two.
    """
    x = np.asarray(X, dtype=np.float64)
    n = x.shape[-1]
    F = np.fft.fft(x, axis=-1)
    f = np.fft.fftfreq(n, d=1.0 / sfreq)

    keep = np.zeros(n, dtype=float)
    pos = (f > 0) & (f >= band[0]) & (f <= band[1])
    keep[pos] = 2.0
    if n % 2 == 0:                       # Nyquist is its own conjugate
        nyq = n // 2
        if band[0] <= abs(f[nyq]) <= band[1]:
            keep[nyq] = 1.0
    return np.fft.ifft(F * keep, axis=-1)


# ── the four phase measures, on one pair of analytic signals ────────────────
#
# Each takes (n_trials, n_times) complex arrays and returns (n_trials,).
# The average runs over TIME within a trial; see the module docstring.

def _cross(Zx: np.ndarray, Zy: np.ndarray) -> np.ndarray:
    return Zx * np.conj(Zy)


def icoh(Zx: np.ndarray, Zy: np.ndarray) -> np.ndarray:
    """|Im(coherency)|. Nolte et al. 2004, Clin Neurophysiol 115:2292-2307."""
    S = _cross(Zx, Zy).mean(axis=-1)
    px = (np.abs(Zx) ** 2).mean(axis=-1)
    py = (np.abs(Zy) ** 2).mean(axis=-1)
    return np.abs(np.imag(S)) / np.sqrt(np.maximum(px * py, 1e-300))


def pli(Zx: np.ndarray, Zy: np.ndarray) -> np.ndarray:
    """|mean sign(Im S_xy)|. Stam et al. 2007, Hum Brain Mapp 28:1178-1193."""
    return np.abs(np.sign(np.imag(_cross(Zx, Zy))).mean(axis=-1))


def wpli(Zx: np.ndarray, Zy: np.ndarray) -> np.ndarray:
    """Debiased-magnitude PLI. Vinck et al. 2011, NeuroImage 55:1548-1565."""
    I = np.imag(_cross(Zx, Zy))
    return np.abs(I.mean(axis=-1)) / np.maximum(np.abs(I).mean(axis=-1), 1e-300)


def plv(Zx: np.ndarray, Zy: np.ndarray) -> np.ndarray:
    """|mean exp(i dphi)|. NEGATIVE CONTROL ONLY.

    Retains the zero-lag component, so common-average referencing inflates it.
    Never use this as a feature on these caches; it is here so that the failure
    the other three avoid can be demonstrated rather than asserted. See
    `tests/test_connectivity.py::test_car_inflates_plv_but_not_the_lagged_measures`.
    """
    S = _cross(Zx, Zy)
    return np.abs((S / np.maximum(np.abs(S), 1e-300)).mean(axis=-1))


def icoh_signed(Zx: np.ndarray, Zy: np.ndarray) -> np.ndarray:
    """Im(coherency), WITH its sign. Range [-1, 1].

    The sign says which region leads. That is not a detail: exactly as with
    `pac_vector`, a class difference carried by the DIRECTION of a lag is
    invisible to any measure that takes an absolute value first. Two lags of
    +60 and -60 degrees are opposite interactions and identical magnitudes.

    Still immune to the CAR artifact, because a zero-lag common component
    contributes nothing to the imaginary part whether or not the sign is kept.
    """
    S = _cross(Zx, Zy).mean(axis=-1)
    px = (np.abs(Zx) ** 2).mean(axis=-1)
    py = (np.abs(Zy) ** 2).mean(axis=-1)
    return np.imag(S) / np.sqrt(np.maximum(px * py, 1e-300))


def wpli_signed(Zx: np.ndarray, Zy: np.ndarray) -> np.ndarray:
    """Weighted phase-lag index with its sign kept. Range [-1, 1]."""
    I = np.imag(_cross(Zx, Zy))
    return I.mean(axis=-1) / np.maximum(np.abs(I).mean(axis=-1), 1e-300)


_MEASURE_FN = {"icoh": icoh, "pli": pli, "wpli": wpli, "plv": plv,
               "icohs": icoh_signed, "wplis": wpli_signed}


def pac_vector(Z_low: np.ndarray, Z_high: np.ndarray) -> np.ndarray:
    """COMPLEX mean vector: phase from Z_low, amplitude from Z_high.

    Canolty et al. 2006, Science 313:1626-1628. Normalised by mean amplitude so
    it does not simply track power in the high band -- without that division a
    "coupling" feature would be a power feature wearing a different name, which
    is exactly the confusion this module exists to avoid.

    RETURNED COMPLEX, AND THAT IS THE WHOLE POINT. The conventional summary is
    the modulus |MVL|, the coupling STRENGTH. But strength is not where class
    information lives when what differs between conditions is the PREFERRED
    COUPLING PHASE. Measured on Phase 2's injected `cfc` arrays, where the class
    is carried entirely by that preferred phase:

        class 0  |MVL| 0.0776   angle   +1.8 deg
        class 1  |MVL| 0.0782   angle  +90.5 deg
        class 2  |MVL| 0.0785   angle (wraps)
        class 3  |MVL| 0.0780   angle  -84.6 deg

    The modulus is flat to three decimal places; the angle separates the classes
    outright. A magnitude-only PAC feature would have been class-blind BY
    CONSTRUCTION, and the resulting null would have said nothing about the data.
    `pac_features` therefore exposes the real and imaginary parts, which carry
    strength and preferred phase together and are linear, so a linear model can
    use them directly.
    """
    a = np.abs(Z_high)
    num = (a * np.exp(1j * np.angle(Z_low))).mean(axis=-1)
    return num / np.maximum(a.mean(axis=-1), 1e-300)


def pac(Z_low: np.ndarray, Z_high: np.ndarray) -> np.ndarray:
    """|mean vector length| -- coupling STRENGTH only.

    Kept because it is the conventional quantity to report, and used by
    `injection.py` to describe how much coupling was injected. Do NOT use it as
    a classifier feature: see `pac_vector` for why it cannot carry a
    preferred-phase effect.
    """
    return np.abs(pac_vector(Z_low, Z_high))


# ── ROI-pair aggregation ────────────────────────────────────────────────────

def _pairwise(Za: np.ndarray, Zb: np.ndarray, fn) -> np.ndarray:
    """Mean of `fn` over every channel pair between two ROIs. (n_trials,).

    Averaging the MEASURE over channel pairs, not the signals over channels
    first. Averaging signals within an ROI before measuring would let opposite
    phases inside an ROI cancel, so a strong but spatially heterogeneous
    interaction would read as no interaction.
    """
    out = np.zeros(Za.shape[0],
                   dtype=np.complex128 if fn is pac_vector else float)
    n = 0
    for i in range(Za.shape[1]):
        for j in range(Zb.shape[1]):
            out += fn(Za[:, i, :], Zb[:, j, :])
            n += 1
    return out / max(n, 1)


def connectivity_features(
    X: np.ndarray, sfreq: float, ch_names: Sequence[str], *,
    measure: str = "wplis",
    bands: Dict[str, Tuple[float, float]] | None = None,
    rois: Dict[str, List[int]] | None = None,
    n_roi_channels: int = 6,
    window: Tuple[float, float] | None = None,
    tmin_s: float = 0.0,
) -> Tuple[np.ndarray, List[str]]:
    """(n_trials, n_features) connectivity, plus the feature names.

    One feature per (band, ROI pair). With the four default bands and the four
    language ROIs that is 4 x 6 = 24 features.

    `window` crops to (start, end) in ABSOLUTE epoch time before measuring, so
    the estimate comes from the interval the effect is expected in rather than
    being diluted across an epoch that is mostly task-free.
    """
    from src.preprocessing import language_rois as LR

    if measure not in _MEASURE_FN:
        raise ValueError(f"unknown measure {measure!r}; have {sorted(_MEASURE_FN)}")
    bands = dict(bands or DEFAULT_BANDS)
    rois = rois or LR.all_roi_indices(ch_names, n=n_roi_channels)
    pairs = LR.roi_pairs(list(rois))
    fn = _MEASURE_FN[measure]

    Xw = _crop(X, sfreq, tmin_s, window)
    feats, names = [], []
    for bname, band in bands.items():
        Z = analytic_band(Xw, sfreq, band)              # (n, ch, T) complex
        for a, b in pairs:
            feats.append(_pairwise(Z[:, rois[a], :], Z[:, rois[b], :], fn))
            names.append(f"{measure}_{bname}_{a}__{b}")
    return np.stack(feats, axis=1), names


def pac_features(
    X: np.ndarray, sfreq: float, ch_names: Sequence[str], *,
    band_pairs: Sequence[Tuple[str, str]] = DEFAULT_PAC_PAIRS,
    bands: Dict[str, Tuple[float, float]] | None = None,
    rois: Dict[str, List[int]] | None = None,
    n_roi_channels: int = 6,
    window: Tuple[float, float] | None = None,
    tmin_s: float = 0.0,
) -> Tuple[np.ndarray, List[str]]:
    """(n_trials, n_features) phase-amplitude coupling, plus the feature names.

    Both WITHIN an ROI (phase and amplitude from the same region) and BETWEEN
    ROIs in both directions, because the direction is the informative part: theta
    in frontal cortex modulating beta in temporal cortex is a different claim
    from the reverse, and a symmetric feature set could not distinguish them.

    Four ROIs give 16 ordered (phase, amplitude) combinations, each yielding a
    REAL and an IMAGINARY part: 32 features per band pair. The complex form is
    not optional -- see `pac_vector`.
    """
    from src.preprocessing import language_rois as LR

    bands = dict(bands or DEFAULT_BANDS)
    rois = rois or LR.all_roi_indices(ch_names, n=n_roi_channels)
    names_r = list(rois)

    Xw = _crop(X, sfreq, tmin_s, window)
    feats, names = [], []
    for lo_name, hi_name in band_pairs:
        Zlo = analytic_band(Xw, sfreq, bands[lo_name])
        Zhi = analytic_band(Xw, sfreq, bands[hi_name])
        for a in names_r:                       # phase source
            for b in names_r:                   # amplitude source
                v = _pairwise(Zlo[:, rois[a], :], Zhi[:, rois[b], :], pac_vector)
                feats.append(np.real(v))
                names.append(f"pac_re_{lo_name}phase_{a}__{hi_name}amp_{b}")
                feats.append(np.imag(v))
                names.append(f"pac_im_{lo_name}phase_{a}__{hi_name}amp_{b}")
    return np.stack(feats, axis=1), names


def phase_features(
    X: np.ndarray, sfreq: float, ch_names: Sequence[str], *,
    bands: Dict[str, Tuple[float, float]] | None = None,
    rois: Dict[str, List[int]] | None = None,
    n_roi_channels: int = 6,
    latencies_s: Sequence[float] | None = None,
    window: Tuple[float, float] | None = None,
    tmin_s: float = 0.0,
) -> Tuple[np.ndarray, List[str]]:
    """(n_trials, n_features) phase at a reference latency, plus feature names.

    Not a connectivity measure. This reads the phase of an ROI's own signal at a
    fixed latency, which is what carries a phase-locking effect -- an effect that
    shifts every channel's phase together and therefore leaves every
    inter-channel measure untouched.

    Returned as cos and sin rather than as an angle, for two reasons. A linear
    model cannot use a wrapped quantity: 359 degrees and 1 degree are adjacent on
    the circle and maximally distant on the line. And the pair (cos, sin)
    together encode the phase without a branch cut, so no trial lands on a
    discontinuity.

    The ROI's channels are averaged as COMPLEX analytic signals before the phase
    is taken, which is coherent averaging: channels whose phases agree reinforce
    and noise cancels. That is the correct order here precisely because the
    effect being read is one that aligns phases within an ROI.

    Defaults to a single latency at the centre of `window` (or of the epoch),
    giving 4 bands x 4 ROIs x 2 = 32 features. More latencies multiply that, and
    the trial counts in this project do not support many.
    """
    from src.preprocessing import language_rois as LR

    bands = dict(bands or DEFAULT_BANDS)
    rois = rois or LR.all_roi_indices(ch_names, n=n_roi_channels)

    Xw = _crop(X, sfreq, tmin_s, window)
    t0 = tmin_s if window is None else window[0]
    n_t = Xw.shape[-1]
    if latencies_s is None:
        latencies_s = [t0 + 0.5 * n_t / sfreq]

    idx = []
    for lat in latencies_s:
        i = int(round((lat - t0) * sfreq))
        if not 0 <= i < n_t:
            raise ValueError(
                f"latency {lat:g} s is outside the analysed window "
                f"[{t0:g}, {t0 + n_t / sfreq:g}] s")
        idx.append(i)

    feats, names = [], []
    for bname, band in bands.items():
        Z = analytic_band(Xw, sfreq, band)
        for roi, chans in rois.items():
            zr = Z[:, chans, :].mean(axis=1)          # coherent ROI average
            for lat, i in zip(latencies_s, idx):
                ang = np.angle(zr[:, i])
                feats.append(np.cos(ang)); names.append(f"phcos_{bname}_{roi}_t{lat:g}")
                feats.append(np.sin(ang)); names.append(f"phsin_{bname}_{roi}_t{lat:g}")
    return np.stack(feats, axis=1), names


def _crop(X: np.ndarray, sfreq: float, tmin_s: float,
          window: Tuple[float, float] | None) -> np.ndarray:
    if window is None:
        return np.asarray(X)
    i0 = max(int(round((window[0] - tmin_s) * sfreq)), 0)
    i1 = min(int(round((window[1] - tmin_s) * sfreq)), np.asarray(X).shape[-1])
    if i1 - i0 < 32:
        raise ValueError(
            f"window {window} leaves only {i1 - i0} samples; a per-trial phase "
            f"estimate on that little data is dominated by its own bias")
    return np.asarray(X)[..., i0:i1]


# ── the estimator's own bias, measured rather than assumed ──────────────────

def null_level(measure: str, n_times: int, n_trials: int = 400,
               seed: int = 0) -> float:
    """What this measure reads on INDEPENDENT signals at this epoch length.

    All four measures are bounded below by zero, so at finite sample size they
    take a positive value on unrelated channels. Quote this beside any absolute
    connectivity value; it is the level that means "nothing".
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_trials, n_times))
    y = rng.standard_normal((n_trials, n_times))
    Zx = analytic_band(x, 128.0, (8.0, 30.0))
    Zy = analytic_band(y, 128.0, (8.0, 30.0))
    return float(_MEASURE_FN[measure](Zx, Zy).mean())
"""
Class-dependent effects injected into REAL recordings, on any of three corpora.

Four effect types are available -- see "Four effect types" below. The module
began as ERD-only on ds003626, and most of the text below still describes that
mode because it remains the default and the one the published floor was measured
with; everything said about the substrate, the subject variability and the band
construction applies to all four.

Why this exists
---------------
S2 C8 returned MUSCULAR: the 0.3422 overt "positive control" is articulator
EMG, not neural speech signal (result_logs/c8_overt_validation.md). Every other
candidate control in this project is contaminated by something — Route B's
speech-vs-rest contrast is untested for drift and EMG, and the visualized
condition inherits the same arrow/gaze confound as the speech conditions. So
the pipeline has never been shown to find a neural effect where one exists,
which is what makes a null result interpretable.

A synthetic control is contaminated by nothing, because we put the effect there
ourselves. What it buys is not "the pipeline works" but the quantitative
version: the smallest class-dependent effect this pipeline reliably detects.
The inner-speech null then reads "we would have detected anything above X"
rather than "we found nothing."

The substrate is REAL
---------------------
Injection goes into the real cond1 (inner speech) recordings, which sit at
chance (0.2392 within-subject, 0.2485 LOSO). Nothing about the noise is
simulated: the channel covariance, the drift, the blinks, the per-subject SNR
and the trial counts are all the real recording's. Only the class-dependent
effect is ours. Generating synthetic noise instead would measure the pipeline's
behaviour on a fiction.

What is injected, and why in this form
--------------------------------------
A genuine speech-motor effect is an event-related DESYNCHRONIZATION: mu/beta
power drops over sensorimotor cortex while articulation is prepared and
executed. So the injection is multiplicative, not additive:

    X_out = X - depth(trial, channel, t) * bandpass(X, 8-30 Hz)

Subtracting a scaled copy of the trial's OWN in-band component reduces in-band
power by exactly `depth`, and does so with the phase, spectral shape and
spatial covariance of that subject's real ongoing rhythm. An added synthetic
oscillator would carry foreign phase statistics that a decoder could exploit in
ways a real ERD does not permit — it would flatter the pipeline.

`depth` factorises as

    depth = k * amp_subject * topography[class, channel] * envelope(t)

so k is exactly the peak effect size in multiples of that channel's own in-band
standard deviation, which is what makes the detection floor convertible to
microvolts. `depth` is clipped at MAX_DEPTH < 1 because a desynchronization
cannot exceed 100%; the clip rate is reported, and at k <= 0.4 it is zero.

Subject variability is the whole difficulty of the LOSO task
------------------------------------------------------------
An effect identical across subjects would be trivially decodable across
subjects and would give a meaningless LOSO floor — the number would say more
about our generosity than about the pipeline. Four independent sources of
variation are therefore drawn per subject, all from documented distributions
and all reported in the run JSON:

    rigid rotation      the whole 4-class topography constellation is rotated
                        about the vertex by phi ~ N(0, 20 deg) and tilted by
                        psi ~ N(0, 8 deg) about a random horizontal axis
                        — individual anatomy and cap placement
    per-class wobble    each class centre is additionally displaced by an
                        isotropic Gaussian, sigma = 10 mm, drawn independently
                        per class — so the class -> topography MAPPING differs
                        between people, not just its global orientation. This
                        is the term that makes LOSO hard.
    amplitude           a_s ~ LogNormal(0, 0.35), median 1.0 — per-subject SNR
    latency             tau_s ~ N(0, 0.15 s), clipped to +/-0.35 s

plus a per-TRIAL latency jitter tau_i ~ N(0, 0.10 s) clipped to +/-0.25 s,
which is what stops the within-subject task from degenerating into detecting a
perfectly time-locked template and keeps the within-subject floor honest too.

Band construction
-----------------
The band component is extracted by masking the rFFT, not by an IIR/FIR filter.
On a 2.5 s segment an 8 Hz lower edge needs a filter longer than the segment
(the trap documented in inner_speech_derivatives_loader.py and in
scripts/c8_overt_validation.py's band cells), so time-domain filtering here
would distort the injected effect silently. FFT masking is exactly band-limited
by construction, and the smooth 1.5 s envelope that multiplies it has ~1 Hz of
bandwidth, so the injected effect stays inside the nominal band.

Four effect types, and where the class information lives
--------------------------------------------------------
The ERD mechanism above is multiplicative on an existing band component. It is
therefore phase-preserving and power-reducing BY CONSTRUCTION, and cannot
express an evoked deflection, a phase effect, or cross-frequency coupling. A
floor measured with it alone bounds the null only for effects of its own kind,
which is a much weaker statement than it looks. Proix et al. (2022, Nat Commun
13:48) report imagined speech in intracranial recordings carried by
low-frequency and CROSS-FREQUENCY features -- precisely what this mechanism
cannot produce. Hence `cfg.effect`:

    effect   mechanism                              class information in   k is
    ------   ------------------------------------   --------------------  --------------
    erd      subtract depth x own in-band component  topography            frac of in-band SD
    erp      ADD a phase-locked Gabor deflection     topography            frac of broadband SD
    phase    rotate the analytic phase toward a      the target phase      frac of full
             class-specific target; |envelope|       theta_class           alignment
             is untouched
    cfc      modulate amplitude-band envelope by     the preferred         modulation
             phase-band phase, RMS-renormalised      coupling phase psi    depth

**For `phase` and `cfc` the spatial weight is a single SHARED blob, not a
class-dependent topography, and this is load-bearing rather than incidental.**
If the topography also carried the class, a band-power decoder would solve the
task through the topography and the cell would be measuring spatial sensitivity
while claiming to measure phase sensitivity. Putting all class information in
the phase quantity is what makes these two cells a test of the blind spot. It
also means their k has no microvolt reading: nothing about the amplitude
changes. The reported units are inter-trial phase coherence for `phase` and
mean vector length for `cfc`, both measured on the injected arrays rather than
assumed from the construction.

`erd` and `erp` are complementary in the way that matters for this project's
open question about EEGNet. `erd` is an amplitude modulation with no
phase-locking, so it survives no trial average and is invisible to a decoder
that average-pools a near-linear activation. `erp` is additive and phase-locked,
so it survives trial averaging and is exactly what a temporally-convolved model
is built to see. Running both on the same substrate separates "the pipeline is
blind" from "this decoder is blind to this kind of effect".

k = 0 is a literal no-op in every mode: `inject` returns the input array
unchanged, so the k=0 cell must reproduce the real at-chance result bit for bit.
That is the null check the whole curve rests on.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

# A desynchronization cannot remove more than all of the rhythm. The clip binds
# only for large k on high-amplitude subjects; `inject` reports how often.
MAX_DEPTH = 0.95

# Arc distance from the constellation centre to each class centre, on the
# scalp. 40 mm on a 95 mm head is ~24 deg — far enough apart that the four
# topographies are distinguishable, close enough that they overlap heavily,
# which is what a somatotopic articulator map looks like.
CLASS_OFFSET_M = 0.040

# The constellation sits 15 deg anterior of the vertex, i.e. around FCz rather
# than Cz, per "central/frontocentral".
CONSTELLATION_TILT_DEG = 15.0

# Raised-cosine transition width on each edge of the band mask, in Hz.
#
# Zero — i.e. a brick wall — measured cleaner than any taper we tried, and the
# reason is worth recording because it bounds what "8-30 Hz" can mean here. The
# out-of-band energy is NOT dominated by the mask's sinc tails; it is dominated
# by the 1.5 s envelope, whose 250 ms raised-cosine ramps have a few Hz of
# bandwidth of their own. Tapering the mask only adds energy in the skirts it
# creates. The residue is therefore intrinsic: any effect that switches on in
# 250 ms has finite bandwidth, and a real ERD is no different. Measured at
# k=0.8, 98.4% of the injected energy lies in 8-30 Hz and 99.7% in 6-32 Hz;
# `inject` additionally reports the leakage as a fraction of the REAL data's
# power in the neighbouring bands, which is the number that decides whether a
# decoder could read the leakage instead of the effect.
TAPER_HZ = 0.0

# The four effect types. See the module docstring for what each expresses and,
# more importantly, for what each CANNOT express.
EFFECTS = ("erd", "erp", "phase", "cfc", "conn")

# Montages tried, in order, when placing a channel list. Measured coverage:
#
#   ds003626  BIOSEMI128_ORDER (128)  -> biosemi128,    128/128 exact
#   KaraOne   KARAONE_CHANNELS (68)   -> standard_1005,  52 exact + 10 by case
#                                        + 6 unplaced: CB1, CB2, VEO, HEO, EKG, EMG
#   BCIC2020  BCIC_CHANNELS (64)      -> standard_1005,  64/64 exact
#
# The six unplaced KaraOne channels are the right ones to lose. VEO, HEO, EKG
# and EMG are not scalp sites and a sensorimotor ERD has no business being
# injected into them. CB1/CB2 are genuine electrodes (Neuroscan's inferior
# occipital pair, in no standard montage) but sit ~120 mm from a constellation
# centred 15 deg anterior of the vertex with a 35 mm blob, so their topography
# weight would be below 1e-3 -- `test_unplaced_karaone_channels_are_negligible`
# asserts that against their nearest placed neighbours rather than assuming it.
MONTAGES = ("biosemi128", "standard_1005")


@dataclass(frozen=True)
class InjectionConfig:
    """Every knob, so the run JSON records the synthetic task's difficulty."""
    k: float
    band: Tuple[float, float] = (8.0, 30.0)
    onset_s: float = 1.0                 # absolute epoch time, cue at t=0
    duration_s: float = 1.5              # including both ramps
    ramp_s: float = 0.25                 # raised-cosine rise and fall
    blob_sigma_m: float = 0.035          # topography width, metres
    subj_rot_deg: float = 20.0
    subj_tilt_deg: float = 8.0
    subj_class_wobble_m: float = 0.010
    subj_amp_lognorm_sigma: float = 0.35
    subj_latency_sd_s: float = 0.15
    subj_latency_clip_s: float = 0.35
    trial_latency_sd_s: float = 0.10
    trial_latency_clip_s: float = 0.25
    seed: int = 42

    # Effect type. "erd" is the historical behaviour and is bit-identical to it.
    effect: str = "erd"

    # "erp": a Gabor -- one cycle of a sinusoid under a Gaussian window, peak
    # amplitude normalised to 1 so k reads at the peak. DC-free by construction,
    # which matters because every cache is high-passed at 1.0 Hz and a monophasic
    # bump would put a third of its energy in a band the recording cannot contain.
    #
    # THE DEFAULTS ARE SET BY TWO CONSTRAINTS THAT NEARLY CONFLICT, and a first
    # attempt at 4.0 Hz / 0.10 s violated the first badly enough that the mode
    # failed its own trial-averaging test:
    #
    #   the waveform must be SLOW relative to the per-trial latency jitter, or
    #   it does not survive a trial average and is not an evoked response in any
    #   operational sense. Averaging a sinusoid over Gaussian latency jitter of
    #   sd tau attenuates it by exp(-(2 pi f tau)^2 / 2), which at tau = 0.10 s
    #   is 0.042 at 4 Hz -- complete destruction -- and 0.454 at 2 Hz.
    #
    #   it must also stay ABOVE the caches' 1.0 Hz high-pass, or it injects
    #   energy the real recording could not have contained. A Gabor's bandwidth
    #   is 1/(2 pi sigma), so slowing it down pushes energy under that edge:
    #   1.5 Hz / 0.25 s puts 3.6% below 1 Hz.
    #
    # 2.0 Hz with sigma = 0.20 s is the point that satisfies both: 45% survives
    # the jitter, 0.9% of the energy falls below 1 Hz, and the 471 ms FWHM is a
    # standard ERP component width rather than a number chosen to pass a test.
    erp_freq_hz: float = 2.0
    erp_width_s: float = 0.20            # Gaussian sigma; FWHM ~471 ms
    # None means "the centre of the injection window", which is 1.75 s for the
    # ds003626 action cache (onset 1.0 + duration 1.5 / 2) and follows the window
    # automatically on the other two corpora, whose epochs start at t=0. Pinning
    # 1.75 s here would have put the KaraOne deflection 1.75 s into a window that
    # the injection envelope leaves at t=1.5 -- outside the effect entirely.
    erp_peak_s: "float | None" = None       # absolute epoch time of the deflection

    # "cfc": phase band drives, amplitude band is driven.
    cfc_phase_band: Tuple[float, float] = (4.0, 8.0)
    cfc_amp_band: Tuple[float, float] = (13.0, 30.0)

    # "conn": the two language ROIs whose phase lag carries the class. The left
    # frontal-temporal pair is the Broca-Wernicke axis; see
    # src/preprocessing/language_rois.py.
    conn_rois: Tuple[str, str] = ("frontal_left", "temporal_left")

    def __post_init__(self):
        if self.effect not in EFFECTS:
            raise ValueError(f"unknown effect {self.effect!r}; have {EFFECTS}")
        if self.k < 0:
            raise ValueError(f"k must be non-negative, got {self.k}")

    def erp_peak_time(self) -> float:
        """Absolute epoch time of the ERP deflection."""
        if self.erp_peak_s is not None:
            return float(self.erp_peak_s)
        return float(self.onset_s + 0.5 * self.duration_s)

    def nominal_band(self) -> Tuple[float, float]:
        """The band the injected energy should land in, for leakage reporting.

        Not the same as `band` for every mode: an ERP Gabor occupies roughly
        f0 +/- 2 * (1 / 2*pi*sigma), and a cross-frequency effect modulates the
        AMPLITUDE band while reading the phase band.
        """
        if self.effect == "erp":
            half = 2.0 / (2.0 * np.pi * max(self.erp_width_s, 1e-9))
            return (max(0.5, self.erp_freq_hz - half), self.erp_freq_hz + half)
        if self.effect == "cfc":
            return self.cfc_amp_band
        return self.band

    def as_dict(self) -> Dict:
        d = asdict(self)
        d["band"] = list(self.band)
        d["cfc_phase_band"] = list(self.cfc_phase_band)
        d["cfc_amp_band"] = list(self.cfc_amp_band)
        d["nominal_band"] = list(self.nominal_band())
        d["erp_peak_time_s"] = self.erp_peak_time()
        d["max_depth"] = MAX_DEPTH
        d["class_offset_m"] = CLASS_OFFSET_M
        d["constellation_tilt_deg"] = CONSTELLATION_TILT_DEG
        return d


# ── geometry ────────────────────────────────────────────────────────────────

def resolve_positions(ch_names: Sequence[str], *, on_missing: str = "raise"
                      ) -> Tuple[np.ndarray, Dict]:
    """((n_ch, 3) positions in metres, info), from the best-covering montage.

    Tries each montage in MONTAGES and keeps the one that places the most
    channels, matching exactly first and then case-insensitively -- KaraOne
    stores its 10-20 names in UPPERCASE (`FP1`, `CZ`), which no standard MNE
    montage uses, so an exact-match-only lookup places 52 of its 68 channels
    where a case-insensitive one places 62.

    `on_missing="raise"` is the historical behaviour and the default: a silently
    smaller montage would move the topographies without changing any reported
    number. `on_missing="zero"` fills unplaced rows with NaN and is what
    `inject` uses, having first checked that those rows receive exactly zero
    weight -- the alternative, injecting a sensorimotor rhythm into an EKG
    electrode, is worse than dropping it.
    """
    import mne

    if on_missing not in ("raise", "zero"):
        raise ValueError(f"on_missing must be 'raise' or 'zero', got {on_missing!r}")

    names = list(ch_names)
    best = None
    for mname in MONTAGES:
        pos = mne.channels.make_standard_montage(mname).get_positions()["ch_pos"]
        lower = {k.lower(): k for k in pos}
        keys = [c if c in pos else lower.get(c.lower()) for c in names]
        n_placed = sum(k is not None for k in keys)
        if best is None or n_placed > best[1]:
            best = (mname, n_placed, pos, keys)

    mname, n_placed, pos, keys = best
    missing = [c for c, k in zip(names, keys) if k is None]
    if missing and on_missing == "raise":
        raise ValueError(
            f"{len(missing)} channel(s) absent from every montage in {MONTAGES} "
            f"(best was {mname!r}, {n_placed}/{len(names)}): {missing[:6]}")

    out = np.full((len(names), 3), np.nan, dtype=float)
    for i, k in enumerate(keys):
        if k is not None:
            out[i] = pos[k]

    info = {
        "montage": mname,
        "n_channels": len(names),
        "n_placed": int(n_placed),
        "unplaced": missing,
        "n_matched_case_insensitively":
            int(sum(1 for c, k in zip(names, keys) if k is not None and k != c)),
    }
    return out, info


def electrode_positions(ch_names: Sequence[str]) -> np.ndarray:
    """(n_ch, 3) positions in metres. Raises on any channel it cannot place.

    Thin strict wrapper over `resolve_positions`; kept because callers and tests
    predate the multi-corpus generalisation and want the raising behaviour.
    """
    return resolve_positions(ch_names, on_missing="raise")[0]


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotation matrix about `axis` by `angle_rad` (Rodrigues' formula)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


def canonical_class_centres(radius: float, n_classes: int = 4) -> np.ndarray:
    """(n_classes, 3) class centres before any per-subject perturbation.

    Four centres placed anterior / posterior / left / right of a frontocentral
    origin, on the scalp surface. The arrangement is deliberately somatotopic
    in flavour: distinct articulations recruit neighbouring, overlapping
    sensorimotor territory, not disjoint regions.
    """
    tilt = np.radians(CONSTELLATION_TILT_DEG)
    origin = radius * np.array([0.0, np.sin(tilt), np.cos(tilt)])

    # Tangent basis at `origin`: e_lat points right (+x), e_ap points anterior.
    n = origin / np.linalg.norm(origin)
    e_lat = np.array([1.0, 0.0, 0.0])
    e_lat = e_lat - np.dot(e_lat, n) * n
    e_lat /= np.linalg.norm(e_lat)
    e_ap = np.cross(n, e_lat)
    e_ap /= np.linalg.norm(e_ap)
    if e_ap[1] < 0:                       # keep +anterior
        e_ap = -e_ap

    theta = CLASS_OFFSET_M / radius       # arc length -> angle

    if n_classes == 4:
        # FROZEN. ds003626's four direction words, in class order. A ring of
        # four evenly spaced directions would be the same four points in a
        # DIFFERENT class order -- up / right / down / left rather than
        # up / down / right / left -- which changes the class-to-topography
        # mapping and so changes every historical floor cell. The general
        # branch below is therefore not allowed to subsume this one.
        dirs = [e_ap, -e_ap, e_lat, -e_lat]
    else:
        # Evenly spaced around the tangent circle. Used by the 5-class BCIC2020-3
        # and 7-class KaraOne caches, neither of which has a directional
        # semantics for the classes to respect.
        ang = 2.0 * np.pi * np.arange(n_classes) / n_classes
        dirs = [np.cos(a) * e_ap + np.sin(a) * e_lat for a in ang]

    out = []
    for d in dirs:
        out.append(radius * (np.cos(theta) * n + np.sin(theta) * d))
    return np.array(out)


def subject_topographies(pos: np.ndarray, cfg: InjectionConfig,
                         rng: np.random.Generator,
                         n_classes: int = 4) -> Tuple[np.ndarray, Dict]:
    """((n_classes, n_ch) weights in [0, 1], info, (n_classes, 3) centres).

    The constellation is rigidly rotated (anatomy / cap placement), then each
    class centre is independently displaced (the class -> topography mapping
    itself differs between people). Weights are Gaussian in Euclidean distance
    and max-normalised, so `k` is interpretable at the peak channel.
    """
    radius = float(np.nanmean(np.linalg.norm(pos, axis=1)))
    centres = canonical_class_centres(radius, n_classes)

    phi = np.radians(rng.normal(0.0, cfg.subj_rot_deg))
    psi = np.radians(rng.normal(0.0, cfg.subj_tilt_deg))
    horiz_angle = rng.uniform(0.0, 2.0 * np.pi)
    horiz_axis = np.array([np.cos(horiz_angle), np.sin(horiz_angle), 0.0])
    R = _rodrigues(np.array([0.0, 0.0, 1.0]), phi) @ _rodrigues(horiz_axis, psi)

    centres = centres @ R.T
    wobble = rng.normal(0.0, cfg.subj_class_wobble_m, size=centres.shape)
    centres = centres + wobble
    centres = radius * centres / np.linalg.norm(centres, axis=1, keepdims=True)

    d2 = ((pos[None, :, :] - centres[:, None, :]) ** 2).sum(axis=2)
    topo = np.exp(-d2 / (2.0 * cfg.blob_sigma_m ** 2))
    # Channels with no montage position carry NaN through the distance and must
    # end up at EXACTLY zero weight, never at NaN (which would silently poison
    # the whole trial) and never at some small nonzero value.
    topo = np.where(np.isfinite(topo), topo, 0.0)
    topo /= np.maximum(topo.max(axis=1, keepdims=True), 1e-12)

    info = {
        "rotation_deg": float(np.degrees(phi)),
        "tilt_deg": float(np.degrees(psi)),
        "tilt_axis_deg": float(np.degrees(horiz_angle)),
        "class_centres_m": centres.round(5).tolist(),
        "peak_channel_per_class": [int(i) for i in topo.argmax(axis=1)],
        "mean_pairwise_topo_corr": float(_mean_offdiag_corr(topo)),
    }
    return topo, info, centres


def shared_topography(pos: np.ndarray, centres: np.ndarray,
                      cfg: InjectionConfig) -> np.ndarray:
    """(n_ch,) one blob at the constellation centre, class-INDEPENDENT.

    Used by the `phase` and `cfc` modes, where every class shares a spatial
    extent and the class is carried entirely by a phase. Built from this
    subject's already-perturbed class centres, so it inherits the same rotation,
    tilt and wobble as the class topographies rather than sitting at a canonical
    location the classes have moved away from.
    """
    radius = float(np.nanmean(np.linalg.norm(pos, axis=1)))
    c = centres.mean(axis=0)
    c = radius * c / np.linalg.norm(c)
    d2 = ((pos - c[None, :]) ** 2).sum(axis=1)
    w = np.exp(-d2 / (2.0 * cfg.blob_sigma_m ** 2))
    w = np.where(np.isfinite(w), w, 0.0)
    return w / max(w.max(), 1e-12)


def _mean_offdiag_corr(topo: np.ndarray) -> float:
    """How similar the class topographies are — 1.0 would mean no class info."""
    c = np.corrcoef(topo)
    iu = np.triu_indices_from(c, k=1)
    return float(c[iu].mean())


# ── time and band ───────────────────────────────────────────────────────────

def envelope(times_s: np.ndarray, onset_s: float, duration_s: float,
             ramp_s: float) -> np.ndarray:
    """Raised-cosine on/off envelope in [0, 1] over an absolute time axis.

    Samples outside the epoch simply are not observed — a subject whose
    jittered onset falls before the window start has the leading part of the
    ramp cut off, which is exactly what a fixed analysis window does to a real
    early responder.
    """
    e = np.zeros_like(times_s, dtype=float)
    ramp = max(ramp_s, 1e-9)
    plateau = max(duration_s - 2.0 * ramp, 0.0)
    t = times_s - onset_s

    rise = (t >= 0) & (t < ramp)
    e[rise] = 0.5 * (1.0 - np.cos(np.pi * t[rise] / ramp))
    flat = (t >= ramp) & (t < ramp + plateau)
    e[flat] = 1.0
    fall = (t >= ramp + plateau) & (t < 2.0 * ramp + plateau)
    e[fall] = 0.5 * (1.0 + np.cos(np.pi * (t[fall] - ramp - plateau) / ramp))
    return e


def band_mask(freqs: np.ndarray, band: Tuple[float, float],
              taper_hz: float = TAPER_HZ) -> np.ndarray:
    """Band mask: unity on [lo, hi], falling to zero over `taper_hz`.

    taper_hz=0 (the default, see TAPER_HZ) makes this a brick wall.
    """
    lo, hi = band
    m = np.zeros_like(freqs, dtype=float)
    m[(freqs >= lo) & (freqs <= hi)] = 1.0
    if taper_hz > 0:
        rise = (freqs > lo - taper_hz) & (freqs < lo)
        m[rise] = 0.5 * (1.0 - np.cos(np.pi * (freqs[rise] - (lo - taper_hz)) / taper_hz))
        fall = (freqs > hi) & (freqs < hi + taper_hz)
        m[fall] = 0.5 * (1.0 + np.cos(np.pi * (freqs[fall] - hi) / taper_hz))
    return m


def band_component(X: np.ndarray, sfreq: float,
                   band: Tuple[float, float],
                   taper_hz: float = TAPER_HZ) -> np.ndarray:
    """In-band component of X, by tapered rFFT masking. X is (..., n_times)."""
    n = X.shape[-1]
    F = np.fft.rfft(X.astype(np.float64), axis=-1)
    f = np.fft.rfftfreq(n, d=1.0 / sfreq)
    return np.fft.irfft(F * band_mask(f, band, taper_hz), n=n, axis=-1)


def inband_sd(X: np.ndarray, sfreq: float,
              band: Tuple[float, float]) -> np.ndarray:
    """(n_ch,) in-band standard deviation, pooled over trials and time."""
    Xb = band_component(X, sfreq, band)
    return Xb.reshape(-1, Xb.shape[1], Xb.shape[2]).transpose(1, 0, 2) \
             .reshape(Xb.shape[1], -1).std(axis=1)


# ── measuring what was injected, on the injected arrays ─────────────────────
#
# Every mode reports the quantity a reader would need to convert its k into
# something physical, and every one is MEASURED on the arrays that were
# actually produced rather than derived from the construction. The two are not
# the same: `erd`'s depth clips, `phase`'s rotation is applied through a
# time-varying weight, and `cfc`'s renormalisation is approximate by design.

def analytic_phase(Xb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(instantaneous phase, envelope) of a band-limited real signal."""
    from scipy.signal import hilbert
    Z = hilbert(Xb.astype(np.float64), axis=-1)
    return np.angle(Z), np.abs(Z)


def itpc(phase_at_ref: np.ndarray, y_rows: np.ndarray, n_classes: int
         ) -> np.ndarray:
    """(n_ch,) inter-trial phase coherence at one sample, averaged over classes.

    |mean over trials of exp(i*phi)| within each class, then averaged. 0 is
    uniform phase; 1 is perfect locking. Computed WITHIN class because the
    `phase` mode aligns each class to a different target, so pooling classes
    would cancel the very effect being measured.
    """
    out = []
    for c in range(n_classes):
        m = y_rows == c
        if m.sum() < 2:
            continue
        out.append(np.abs(np.exp(1j * phase_at_ref[m]).mean(axis=0)))
    return np.mean(out, axis=0) if out else np.zeros(phase_at_ref.shape[1])


def mean_vector_length(phase: np.ndarray, amplitude: np.ndarray,
                       weight: np.ndarray) -> np.ndarray:
    """(n_ch,) Canolty-style phase-amplitude coupling, averaged over trials.

    |sum_t w a exp(i phi)| / sum_t w a, over the injection window. The weight is
    the injection envelope, so the statistic is computed where the effect is
    rather than diluted across an epoch that is mostly untouched.
    """
    w = weight[:, None, :]
    num = np.abs((w * amplitude * np.exp(1j * phase)).sum(axis=-1))
    den = (w * amplitude).sum(axis=-1) + 1e-30
    return (num / den).mean(axis=0)


# ── the four effect kernels ─────────────────────────────────────────────────
#
# Each takes one subject's rows and returns (X_out, extra). `extra` carries the
# private keys `_n_clipped` / `_n_elements`, which `inject` pops and aggregates,
# and whatever units that mode reports. Every kernel is a pure function of its
# arguments, which is what lets the tests drive them directly.

def _inject_erd(Xs, y_rows, *, topo, shared, amp, env, shift, cfg, sfreq, times,
                Xb, central, n_classes, rois=None):
    """Multiplicative desynchronization -- the historical mechanism, unchanged.

    Subtracting `depth` times the trial's OWN in-band component reduces in-band
    power by exactly `depth`, with the phase, spectral shape and spatial
    covariance of that subject's real ongoing rhythm.
    """
    depth = (cfg.k * amp
             * topo[y_rows][:, :, None]
             * env[:, None, :])
    n_clipped = int((depth > MAX_DEPTH).sum())
    np.clip(depth, 0.0, MAX_DEPTH, out=depth)
    sd = Xb.transpose(1, 0, 2).reshape(Xb.shape[1], -1).std(axis=1)
    return Xs - depth * Xb, {
        "_n_clipped": n_clipped, "_n_elements": int(depth.size),
        "depth_clip_rate": n_clipped / max(depth.size, 1),
        "scale_sd_uv": float(sd[central].mean() * 1e6),
        "scale_sd_kind": "in-band SD over the central ROI",
        "peak_effect_uv": float(cfg.k * amp * sd[central].mean() * 1e6),
    }


def _inject_erp(Xs, y_rows, *, topo, shared, amp, env, shift, cfg, sfreq, times,
                Xb, central, n_classes, rois=None):
    """Additive, phase-locked Gabor deflection -- an evoked response.

    This is the mode `erd` cannot express. Because it is ADDED rather than
    multiplied, it survives a trial average; because it is phase-locked to the
    (jittered) event rather than to the ongoing rhythm, a decoder that
    average-pools a near-linear activation can see it. `erd` fails both tests,
    which is why the two together separate "the pipeline is blind" from "this
    decoder is blind to oscillatory amplitude".

    k multiplies the channel's BROADBAND standard deviation, not its in-band
    one, because an evoked deflection is a broadband event. The two scales
    differ by roughly a factor of three on these caches, so k is NOT comparable
    across modes -- the microvolt figure is, and it is what gets reported.
    """
    sigma = max(cfg.erp_width_s, 1e-9)
    t = times[None, :] - (cfg.erp_peak_time() + shift[:, None])     # (n, T)
    w = np.sin(2.0 * np.pi * cfg.erp_freq_hz * t) * np.exp(-t ** 2 / (2 * sigma ** 2))

    # Normalise by the CONTINUOUS peak, computed on a 16x oversampled grid, so
    # the scale does not depend on where the sample lattice happens to fall.
    tt = np.arange(-4 * sigma, 4 * sigma, 1.0 / (sfreq * 16))
    peak = float(np.abs(np.sin(2.0 * np.pi * cfg.erp_freq_hz * tt)
                        * np.exp(-tt ** 2 / (2 * sigma ** 2))).max())
    w = w / max(peak, 1e-12)

    sd_bb = Xs.transpose(1, 0, 2).reshape(Xs.shape[1], -1).std(axis=1)
    A = cfg.k * amp * topo[y_rows][:, :, None] * sd_bb[None, :, None]
    out = Xs + A * w[:, None, :]
    realised = float(np.abs(A * w[:, None, :])[:, central, :].max() * 1e6)
    return out, {
        "_n_clipped": 0, "_n_elements": int(A.size * w.shape[1]),
        "depth_clip_rate": 0.0,
        "scale_sd_uv": float(sd_bb[central].mean() * 1e6),
        "scale_sd_kind": "broadband SD over the central ROI",
        "peak_effect_uv": float(cfg.k * amp * sd_bb[central].mean() * 1e6),
        "realised_peak_uv_central": realised,
        "sampled_waveform_peak": float(np.abs(w).max()),
    }


def _inject_phase(Xs, y_rows, *, topo, shared, amp, env, shift, cfg, sfreq,
                  times, Xb, central, n_classes, rois=None):
    """Class-dependent phase locking with NO change in power.

    The in-band component's analytic signal is rotated toward a class-specific
    target phase. A phase rotation preserves the modulus exactly, so the
    envelope -- and therefore band power -- is untouched, while the phase at the
    window centre becomes class-consistent. k is the fraction of the way to full
    alignment: at k=1 with unit spatial weight the phase is set exactly to the
    target, at k=0.1 it is nudged a tenth of the way.

    The spatial weight is the SHARED blob, so no class information whatsoever is
    available to a decoder reading power or topography. That is the point: this
    cell measures whether the pipeline can see phase, and it can only measure
    that if phase is the only thing there.
    """
    phi, _ = analytic_phase(Xb)
    from scipy.signal import hilbert
    Z = hilbert(Xb.astype(np.float64), axis=-1)

    t_ref = cfg.onset_s + shift + 0.5 * cfg.duration_s
    i_ref = np.clip(np.round((t_ref - times[0]) * sfreq).astype(int),
                    0, len(times) - 1)
    rows = np.arange(len(y_rows))
    phi0 = phi[rows, :, i_ref]                                       # (n, ch)

    target = 2.0 * np.pi * (y_rows.astype(float) / max(n_classes, 1))
    delta = np.angle(np.exp(1j * (target[:, None] - phi0)))          # (-pi, pi]

    w = cfg.k * amp * shared[None, :, None] * env[:, None, :]
    n_clipped = int((w > 1.0).sum())
    np.clip(w, 0.0, 1.0, out=w)                 # >1 would rotate past the target

    Zr = Z * np.exp(1j * w * delta[:, :, None])
    out = Xs - Xb + np.real(Zr)

    before = itpc(phi0, y_rows, n_classes)
    after = itpc(np.angle(Zr)[rows, :, i_ref], y_rows, n_classes)
    p_before = float((Xb[:, central, :] ** 2).mean())
    p_after = float((np.real(Zr)[:, central, :] ** 2).mean())

    # ITPC IS STRONGLY BIASED UPWARD AT SMALL n AND THE BIAS IS NOT SMALL HERE.
    # This kernel runs per subject, so with 40 trials over 4 classes there are 10
    # trials per class and the Rayleigh expectation under uniform phase is
    # sqrt(pi)/(2*sqrt(n)) = 0.280 -- which is what `itpc_central_before`
    # measures on real data. Read the CHANGE, never the level: an
    # `itpc_central_after` of 0.28 would be no effect at all, not a moderate one.

    # A CAUTION ON `phase` AS A VALIDATION TARGET, added 2026-09-03.
    # The ITPC rise reported below is measured at each trial's OWN reference
    # sample, which a decoder does not know. Read at a FIXED latency the effect
    # is largely destroyed by the per-trial latency jitter: 0.10 s at 19 Hz is
    # 1.9 cycles of phase. Phase-feature separation on these arrays is F = 200
    # with the jitter off and F = 4 with it on. So a null on this mode is partly
    # a statement about event-locking, not only about the decoder. See the
    # matching note in src/preprocessing/connectivity.py.
    n_per_class = len(y_rows) / max(n_classes, 1)
    return out, {
        "_n_clipped": n_clipped, "_n_elements": int(w.size),
        "depth_clip_rate": n_clipped / max(w.size, 1),
        "scale_sd_uv": None, "scale_sd_kind": "none -- amplitude is unchanged",
        "peak_effect_uv": None,
        "itpc_central_before": float(before[central].mean()),
        "itpc_central_after": float(after[central].mean()),
        "itpc_chance_rayleigh": float(np.sqrt(np.pi) / (2 * np.sqrt(max(n_per_class, 1)))),
        "n_trials_per_class": float(n_per_class),
        "inband_power_ratio_central": p_after / max(p_before, 1e-30),
    }


def _inject_conn(Xs, y_rows, *, topo, shared, amp, env, shift, cfg, sfreq, times,
                 Xb, central, n_classes, rois=None):
    """Class-dependent PHASE LAG between two ROIs, with band power preserved.

    THE VALIDATION TARGET CONNECTIVITY OTHERWISE HAS NONE. `phase` rotates every
    channel toward one shared target, so the phase DIFFERENCE between channels
    does not move and no inter-channel measure can see it -- measured at +0.002
    on the injected arrays. `cfc` is within-channel. Neither is a lagged
    inter-regional interaction, which is the only thing a connectivity measure is
    built to detect. Without this mode, a connectivity null on real data could
    not be told apart from a broken implementation, which is the exact failure
    this project has been trying to escape since S2 C8 returned MUSCULAR.

    Mechanism. The driver is ROI A's coherently-averaged analytic signal. Each
    channel of ROI B is mixed toward a copy of that driver carrying ROI B's OWN
    amplitude envelope and the driver's phase plus a class-specific lag, then
    renormalised to its original in-window RMS. The envelope, and therefore band
    power, is preserved; the only thing that changes is the phase relationship
    between the two regions.

    The lags are SIGNED and placed away from 0 and 180 degrees, at
    -90 + 180 * (c + 0.5) / n_classes, giving -67.5, -22.5, +22.5 and +67.5
    degrees for four classes. Both choices are load-bearing. A lag of 0 or 180
    degrees has no imaginary part at all and would be invisible to the very
    measures being validated. And unsigned lags of equal magnitude -- +60 and
    -60 -- are opposite interactions that a magnitude-only measure cannot
    separate, which is the same trap that makes a modulus-only PAC feature
    class-blind.
    """
    if not rois or cfg.conn_rois[0] not in rois or cfg.conn_rois[1] not in rois:
        raise ValueError(
            f"the conn effect needs the ROIs {cfg.conn_rois}; got "
            f"{sorted(rois or [])}. inject() resolves them from ch_names.")
    A, B = rois[cfg.conn_rois[0]], rois[cfg.conn_rois[1]]

    from scipy.signal import hilbert
    Z = hilbert(Xb.astype(np.float64), axis=-1)
    drive_ang = np.angle(Z[:, A, :].mean(axis=1))        # coherent ROI average

    lag = np.radians(-90.0 + 180.0 * (y_rows.astype(float) + 0.5)
                     / max(n_classes, 1))
    w = cfg.k * amp * env
    n_clipped = int((w > 1.0).sum())
    np.clip(w, 0.0, 1.0, out=w)
    e_max = max(float(env.max()), 1e-12)

    out = Xs.copy()
    for j in B:
        Zj = Z[:, j, :]
        target = np.abs(Zj) * np.exp(1j * (drive_ang + lag[:, None]))
        mixed = (1.0 - w) * Zj + w * target
        num = np.sqrt((env * np.real(Zj) ** 2).sum(axis=-1) + 1e-30)
        den = np.sqrt((env * np.real(mixed) ** 2).sum(axis=-1) + 1e-30)
        gain = 1.0 + (num / den - 1.0)[:, None] * (env / e_max)
        out[:, j, :] = Xs[:, j, :] - Xb[:, j, :] + np.real(mixed) * gain

    # Measured on the arrays actually produced, not derived from the construction.
    from src.preprocessing.connectivity import analytic_band, wpli_signed

    def pair_wplis(arr):
        Za = analytic_band(arr[:, A, :], sfreq, cfg.band)
        Zb2 = analytic_band(arr[:, B, :], sfreq, cfg.band)
        return np.mean([wpli_signed(Za[:, i, :], Zb2[:, j2, :])
                        for i in range(len(A)) for j2 in range(len(B))], axis=0)

    before, after = pair_wplis(Xs), pair_wplis(out)
    p0 = float((Xb[:, B, :] ** 2).mean())
    p1 = float((band_component(out, sfreq, cfg.band)[:, B, :] ** 2).mean())
    return out, {
        "_n_clipped": n_clipped, "_n_elements": int(w.size),
        "depth_clip_rate": n_clipped / max(w.size, 1),
        "scale_sd_uv": None, "scale_sd_kind": "none -- band power is preserved",
        "peak_effect_uv": None,
        "conn_rois": list(cfg.conn_rois),
        "conn_lag_deg_per_class": [
            -90.0 + 180.0 * (c + 0.5) / max(n_classes, 1)
            for c in range(n_classes)],
        "conn_wplis_abs_before": float(np.abs(before).mean()),
        "conn_wplis_abs_after": float(np.abs(after).mean()),
        "conn_band_power_ratio_roi_b": p1 / max(p0, 1e-30),
    }


def _inject_cfc(Xs, y_rows, *, topo, shared, amp, env, shift, cfg, sfreq, times,
                Xb, central, n_classes, rois=None):
    """Class-dependent theta-phase / beta-amplitude coupling.

    The amplitude band is multiplied by `1 + w cos(phi_phase - psi_class)` and
    then renormalised so its in-window power is preserved, leaving the COUPLING
    -- and specifically the preferred coupling phase -- as the only new
    information. As with `phase`, the spatial weight is the shared blob, so a
    power or topography decoder has nothing to read.

    The renormalisation is applied through the envelope so the correction is
    continuous at the window edge; that makes it approximate rather than exact,
    which is why the realised power ratio is measured and reported instead of
    being asserted from the algebra.
    """
    Xp = band_component(Xs, sfreq, cfg.cfc_phase_band)
    Xa = band_component(Xs, sfreq, cfg.cfc_amp_band)
    phi_p, _ = analytic_phase(Xp)
    _, env_a = analytic_phase(Xa)

    psi = 2.0 * np.pi * (y_rows.astype(float) / max(n_classes, 1))
    w = cfg.k * amp * shared[None, :, None] * env[:, None, :]
    n_clipped = int((w > 0.99).sum())
    np.clip(w, 0.0, 0.99, out=w)                # 1 + w cos must stay positive

    m = 1.0 + w * np.cos(phi_p - psi[:, None, None])
    Xa_mod = Xa * m

    wgt = env[:, None, :]
    num = np.sqrt((wgt * Xa ** 2).sum(axis=-1) + 1e-30)
    den = np.sqrt((wgt * Xa_mod ** 2).sum(axis=-1) + 1e-30)
    e_max = max(float(env.max()), 1e-12)
    gain = 1.0 + (num / den - 1.0)[:, :, None] * (env[:, None, :] / e_max)
    Xa_new = Xa_mod * gain
    out = Xs - Xa + Xa_new

    _, env_new = analytic_phase(Xa_new)
    before = mean_vector_length(phi_p, env_a, env)
    after = mean_vector_length(phi_p, env_new, env)
    p_before = float((wgt * Xa ** 2)[:, central, :].sum())
    p_after = float((wgt * Xa_new ** 2)[:, central, :].sum())
    return out, {
        "_n_clipped": n_clipped, "_n_elements": int(w.size),
        "depth_clip_rate": n_clipped / max(w.size, 1),
        "scale_sd_uv": None, "scale_sd_kind": "none -- band power is preserved",
        "peak_effect_uv": None,
        "coupling_mvl_central_before": float(before[central].mean()),
        "coupling_mvl_central_after": float(after[central].mean()),
        "amp_band_power_ratio_central": p_after / max(p_before, 1e-30),
    }


_KERNELS = {"erd": _inject_erd, "erp": _inject_erp,
            "phase": _inject_phase, "cfc": _inject_cfc, "conn": _inject_conn}


# ── the injection ───────────────────────────────────────────────────────────

def inject(X: np.ndarray, y: np.ndarray, subjects: Sequence[str],
           cfg: InjectionConfig, *, sfreq: float, tmin_s: float,
           ch_names: Sequence[str]) -> Tuple[np.ndarray, Dict]:
    """Return (X_injected, report).

    Parameters
    ----------
    X : (n_trials, n_channels, n_times) float32, in volts, REAL data.
    y : (n_trials,) integer class codes, already 0-based and contiguous.
    subjects : per-trial subject id; the per-subject draws are keyed on it.
    tmin_s : absolute epoch time of sample 0 (1.0 for the action cache).

    At cfg.k == 0 the input array is returned unchanged — identity, not a
    round-trip through the FFT — so the null cell is bit-identical to the real
    run it must reproduce.
    """
    if cfg.k == 0.0:
        return X, {"k": 0.0, "effect": cfg.effect, "no_op": True,
                   "config": cfg.as_dict(),
                   "note": "k=0 is the identity; X returned unchanged"}

    X = np.asarray(X)
    y = np.asarray(y)
    n_classes = int(y.max()) + 1
    n_times = X.shape[2]
    times = tmin_s + np.arange(n_times) / sfreq
    # on_missing="zero" rather than "raise": four of KaraOne's 68 channels are
    # VEO/HEO/EKG/EMG, which no montage places and into which a sensorimotor
    # rhythm has no business being injected. `subject_topographies` gives every
    # unplaced channel EXACTLY zero weight, and the count is reported.
    pos, montage_info = resolve_positions(ch_names, on_missing="zero")
    central = central_roi_indices(ch_names)
    # Resolved only for the mode that needs them, so a montage with no language
    # ROIs still supports the other four effects.
    lang_rois = None
    if cfg.effect == "conn":
        from src.preprocessing.language_rois import all_roi_indices
        lang_rois = all_roi_indices(ch_names)

    out = X.copy()
    subs = np.asarray(subjects)
    roster = sorted(set(subs.tolist()))

    per_subject: Dict[str, Dict] = {}
    clipped_total = 0
    elements_total = 0
    sd_rows: List[np.ndarray] = []

    for s_i, sub in enumerate(roster):
        rows = np.flatnonzero(subs == sub)
        # One generator per subject, keyed on (seed, subject rank), so a
        # subject's draw does not depend on how many other subjects precede it
        # in some other cell's roster.
        rng = np.random.default_rng([cfg.seed, s_i, 20260731])

        topo, geo, centres = subject_topographies(pos, cfg, rng, n_classes)
        shared = shared_topography(pos, centres, cfg)
        amp = float(np.exp(rng.normal(0.0, cfg.subj_amp_lognorm_sigma)))
        tau_s = float(np.clip(rng.normal(0.0, cfg.subj_latency_sd_s),
                              -cfg.subj_latency_clip_s, cfg.subj_latency_clip_s))
        tau_trial = np.clip(rng.normal(0.0, cfg.trial_latency_sd_s, size=len(rows)),
                            -cfg.trial_latency_clip_s, cfg.trial_latency_clip_s)

        Xs = X[rows]
        Xb = band_component(Xs, sfreq, cfg.band)
        sd = Xb.transpose(1, 0, 2).reshape(Xb.shape[1], -1).std(axis=1)
        sd_rows.append(sd)

        env = np.stack([
            envelope(times, cfg.onset_s + tau_s + t_i, cfg.duration_s, cfg.ramp_s)
            for t_i in tau_trial
        ])                                            # (n_rows, n_times)

        # Every mode shares the same per-subject draws, the same envelope and
        # the same latency, so a comparison ACROSS modes varies the effect type
        # and nothing else.
        Xs_out, extra = _KERNELS[cfg.effect](
            Xs, y[rows], topo=topo, shared=shared, amp=amp, env=env,
            shift=tau_s + tau_trial, cfg=cfg, sfreq=sfreq, times=times,
            Xb=Xb, central=central, n_classes=n_classes, rois=lang_rois)

        clipped_total += int(extra.pop("_n_clipped", 0))
        elements_total += int(extra.pop("_n_elements", 0))
        out[rows] = Xs_out.astype(X.dtype)

        per_subject[sub] = {
            **geo,
            "amplitude_scale": amp,
            "latency_shift_s": tau_s,
            "n_trials": int(len(rows)),
            "inband_sd_median_uv": float(np.median(sd) * 1e6),
            "inband_sd_central_uv": float(sd[central].mean() * 1e6),
            **extra,
        }

    sd_all = np.stack(sd_rows)                        # (n_subjects, n_ch)
    report = {
        "k": cfg.k,
        "effect": cfg.effect,
        "no_op": False,
        "config": cfg.as_dict(),
        "n_trials": int(len(y)),
        "n_classes": n_classes,
        "subjects": roster,
        "montage": montage_info,
        "central_roi_size": len(central),
        "per_subject": per_subject,
        "depth_clip_rate": clipped_total / max(elements_total, 1),
        "inband_sd_uv": {
            "median_over_subjects_and_channels":
                float(np.median(sd_all) * 1e6),
            "central_roi_mean": float(sd_all[:, central].mean() * 1e6),
            "central_roi_sd_across_subjects":
                float(sd_all[:, central].mean(axis=1).std(ddof=1) * 1e6),
        },
        "mean_pairwise_topo_corr":
            float(np.mean([v["mean_pairwise_topo_corr"] for v in per_subject.values()])),
    }

    # The mode's own unit, averaged over subjects. `peak_effect_uv_central_roi`
    # is None for `phase` and `cfc` and that is not an omission: those modes
    # change no amplitude, so there is no microvolt figure to quote and a reader
    # who saw one would be misled about what the floor bounds.
    report.update(_summarise_units(cfg, per_subject))

    if cfg.effect in ("erd", "erp"):
        # EXACTLY the pre-2026-09 expression: k x mean(amplitude_scale) x the
        # ROI's mean scale, a product of means. `_summarise_units` computes a
        # mean of per-subject products, which is arguably the better statistic
        # and differs in the fifth significant figure. It is NOT substituted
        # here, because this is the quantity the manuscript's 0.54 uV detection
        # floor was derived from and moving it silently is precisely the class
        # of change this project's rules forbid. Both are reported; only this
        # one keeps the historical name.
        report["peak_effect_uv_central_roi"] = float(
            cfg.k * np.mean([v["amplitude_scale"] for v in per_subject.values()])
            * np.mean([v["scale_sd_uv"] for v in per_subject.values()]))

    # Band confinement, measured on this cell's actual data rather than assumed
    # from the construction. Subsampled because it costs a full FFT pair.
    probe = np.random.default_rng(0).choice(
        len(y), size=min(200, len(y)), replace=False)
    # Neighbours are taken ADJACENT to this mode's own nominal band rather than
    # from the erd-era default of 1-8 and 30-45 Hz, which for an ERP at 0.5-3.6
    # Hz would have reported the nominal band itself as its own neighbour.
    lo, hi = cfg.nominal_band()
    report["spectral_leakage"] = spectral_leakage(
        X[probe], out[probe], sfreq, (lo, hi),
        neighbours=((max(0.5, lo - 7.0), lo), (hi, hi + 15.0)))

    return out, report


def spectral_leakage(X: np.ndarray, X_injected: np.ndarray, sfreq: float,
                     band: Tuple[float, float],
                     neighbours: Sequence[Tuple[float, float]] =
                     ((1.0, 8.0), (30.0, 45.0))) -> Dict:
    """How much of the injected effect landed outside its nominal band.

    Reported two ways, because they answer different questions:

    `frac_of_injected_energy_*` says how band-limited the injection is — a
    property of the construction. `frac_of_real_power_in_band` says whether a
    decoder could plausibly read the spillover instead of the effect, by
    expressing the leaked energy as a fraction of the REAL recording's power in
    that same neighbouring band. That second number is the one that matters for
    the band-specificity claim, and it is the one to quote.
    """
    d = X_injected.astype(np.float64) - X.astype(np.float64)
    n = d.shape[-1]
    f = np.fft.rfftfreq(n, d=1.0 / sfreq)
    Pd = np.abs(np.fft.rfft(d, axis=-1)) ** 2
    Px = np.abs(np.fft.rfft(X.astype(np.float64), axis=-1)) ** 2
    total = Pd.sum()
    lo, hi = band

    out: Dict = {
        "frac_of_injected_energy_in_nominal_band":
            float(Pd[..., (f >= lo) & (f <= hi)].sum() / total),
        "frac_of_injected_energy_within_2hz_guard":
            float(Pd[..., (f >= lo - 2) & (f <= hi + 2)].sum() / total),
        "neighbour_bands": {},
    }
    for b_lo, b_hi in neighbours:
        # A degenerate neighbour arises when the nominal band already starts at
        # the 0.5 Hz floor, as the ERP mode's does. Skipping it beats reporting
        # a 0/0 ratio that reads as a real measurement.
        if b_hi - b_lo < 0.5:
            continue
        sel = (f >= b_lo) & (f <= b_hi)
        out["neighbour_bands"][f"{b_lo:g}-{b_hi:g}Hz"] = {
            "frac_of_injected_energy": float(Pd[..., sel].sum() / total),
            "frac_of_real_power_in_band": float(Pd[..., sel].sum() / Px[..., sel].sum()),
        }
    return out


def _summarise_units(cfg: InjectionConfig, per_subject: Dict[str, Dict]) -> Dict:
    """Aggregate whichever unit this effect type reports, over subjects."""
    def mean_of(key):
        vals = [v[key] for v in per_subject.values()
                if v.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    out = {"effect_unit": {"erd": "microvolts (peak in-band reduction)",
                           "erp": "microvolts (peak deflection)",
                           "phase": "inter-trial phase coherence",
                           "cfc": "phase-amplitude mean vector length",
                           "conn": "signed inter-ROI weighted phase-lag index",
                           }[cfg.effect],
           "peak_effect_uv_central_roi": mean_of("peak_effect_uv"),
           # The mean of per-subject products. `inject` OVERWRITES the key above
           # with the historical product-of-means for erd and erp; this one
           # keeps the better statistic under its own name so both are visible.
           "peak_effect_uv_mean_over_subjects": mean_of("peak_effect_uv")}
    if cfg.effect == "phase":
        out["itpc_central_before"] = mean_of("itpc_central_before")
        out["itpc_central_after"] = mean_of("itpc_central_after")
        out["itpc_chance_rayleigh"] = mean_of("itpc_chance_rayleigh")
        out["inband_power_ratio_central"] = mean_of("inband_power_ratio_central")
    elif cfg.effect == "cfc":
        out["coupling_mvl_central_before"] = mean_of("coupling_mvl_central_before")
        out["coupling_mvl_central_after"] = mean_of("coupling_mvl_central_after")
        out["amp_band_power_ratio_central"] = mean_of("amp_band_power_ratio_central")
    elif cfg.effect == "erp":
        out["realised_peak_uv_central"] = mean_of("realised_peak_uv_central")
    elif cfg.effect == "conn":
        out["conn_wplis_abs_before"] = mean_of("conn_wplis_abs_before")
        out["conn_wplis_abs_after"] = mean_of("conn_wplis_abs_after")
        out["conn_band_power_ratio_roi_b"] = mean_of("conn_band_power_ratio_roi_b")
    return out


def central_roi_indices(ch_names: Sequence[str]) -> List[int]:
    """Indices of the central / speech-motor ROI, dispatched by montage family.

    Each corpus already has a validated ROI registry and none of them is
    interchangeable: ds003626's BioSemi 128 is named A1-D32 and its ROIs are
    FROZEN geometric derivations, KaraOne's are UPPERCASE 10-20 over a 68-channel
    axis that includes six non-cortical sites, and BCIC2020-3's are mixed-case
    10-10 with no FCz. So this dispatches to the right registry rather than
    re-deriving anything -- `channel_rois.py` in particular carries a warning
    that a float boundary once silently moved its sensorimotor ROI by 16
    electrodes, and it is not to be regenerated.

    All three registries RAISE on a channel list they do not describe, so the
    try/except cannot silently return a shrunken or empty ROI.
    """
    names = list(ch_names)

    from src.preprocessing.channel_rois import roi_indices
    try:
        return roi_indices("central_sensorimotor", names)
    except (ValueError, KeyError):
        pass

    from src.preprocessing.channels import KARAONE_CHANNELS
    if tuple(names) == tuple(KARAONE_CHANNELS):
        from src.preprocessing.karaone_rois import cache_roi_indices
        return cache_roi_indices("speech_motor")

    from src.preprocessing.bcic2020_channels import (
        BCIC_CHANNELS, CENTRAL_STRIP, channel_indices)
    if tuple(names) == tuple(BCIC_CHANNELS):
        return channel_indices(CENTRAL_STRIP)

    raise ValueError(
        f"no central ROI registry describes this {len(names)}-channel montage "
        f"(first five: {names[:5]}). Add one rather than falling back to "
        f"geometry: an ROI derived on the fly would change what every "
        f"microvolt figure in the floor is measured over.")


def _central_idx(ch_names: Sequence[str]) -> List[int]:
    """Deprecated alias for `central_roi_indices`, kept for existing callers."""
    return central_roi_indices(ch_names)

"""
Positive controls for the new feature families, against injected ground truth.

WHY THIS FILE IS THE POINT OF PHASE 3
-------------------------------------
Every feature family this project has added before was judged only by whether it
found something in real data, which cannot distinguish "no signal" from "broken
code". That ambiguity is what S2 C8 and S17 spent two stages failing to resolve.

Phase 2's injector gives a way out: put an effect of a KNOWN kind into real
recordings and require the new features to find it. A family that cannot recover
its own injected effect is not measuring what it claims, and any null it later
produces on real data is uninterpretable.

WHAT IS AND IS NOT VALIDATED HERE, STATED PLAINLY
-------------------------------------------------
    connectivity   VALIDATED against `conn`  -- F ~ 1800 vs ~5 clean
    PAC            VALIDATED against `cfc`   -- F ~ 12 vs ~2.5 clean
    phase          NOT VALIDATED with realistic jitter, and the reason is
                   measured rather than guessed: F = 200 with jitter off,
                   F = 4 with it on. See the note in connectivity.py.

The last row is left failing-by-omission on purpose. Claiming a validated phase
decoder on the strength of the zero-jitter number would be exactly the kind of
overclaim the rest of this file exists to prevent.

The specificity assertions matter as much as the detection ones. A feature family
that lit up on every effect would be reading something generic -- power, or trial
order -- rather than the structure it names.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import language_rois as LR
from src.preprocessing.channel_rois import BIOSEMI128_ORDER
from src.preprocessing.connectivity import (
    connectivity_features, pac_features, phase_features,
)
from src.synthetic.injection import (
    InjectionConfig, band_component, central_roi_indices, inject,
)

SF = 128.0
TMIN = 1.0
WINDOW = (1.25, 2.50)          # the injection plateau
N_TR = 400
BANDS = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]


@pytest.fixture(scope="module")
def substrate():
    """400 pink-noise trials, 10 subjects, 4 balanced classes, 128 channels."""
    rng = np.random.default_rng(11)
    w = rng.standard_normal((N_TR, 128, 321))
    F = np.fft.rfft(w, axis=-1)
    f = np.fft.rfftfreq(321, 1.0 / SF)
    X = (np.fft.irfft(F / np.sqrt(np.maximum(f, 1.0))[None, None, :],
                      n=321, axis=-1) * 8e-6).astype(np.float32)
    y = np.tile(np.arange(4), N_TR // 4)
    subs = ["s%d" % (i // 40) for i in range(N_TR)]
    return X, y, subs


def _inject(substrate, effect, k=0.8, **kw):
    X, y, subs = substrate
    if k == 0.0:
        return X
    return inject(X, y, subs, InjectionConfig(k=k, effect=effect, **kw),
                  sfreq=SF, tmin_s=TMIN, ch_names=BIOSEMI128_ORDER)[0]


def _central_pair():
    """The central ROI split in two, so connectivity has a pair inside it."""
    c = central_roi_indices(BIOSEMI128_ORDER)
    return {"central_a": c[:20], "central_b": c[20:]}


def _best_F(M, y):
    """Largest one-way ANOVA F over classes, across features. Chance ~ 1."""
    return float(max(stats.f_oneway(*[M[y == k, j] for k in range(4)]).statistic
                     for j in range(M.shape[1])))


def _bandpower_F(A, y):
    """The most generous band-power decoder: best of six bands after the fact."""
    c = central_roi_indices(BIOSEMI128_ORDER)
    best = 0.0
    for b in BANDS:
        Xb = band_component(A, SF, b)[:, c, :]
        p = np.log(np.maximum((Xb ** 2).mean(axis=(1, 2)), 1e-30))
        best = max(best, float(stats.f_oneway(
            *[p[y == k] for k in range(4)]).statistic))
    return best


# ── connectivity, validated against the `conn` injection ────────────────────

def test_connectivity_recovers_an_injected_inter_roi_phase_lag(substrate):
    """The positive control connectivity would otherwise not have.

    `conn` puts a class-dependent phase LAG between two language ROIs and
    renormalises so band power is preserved. If the module cannot find that, no
    connectivity null it later produces on real data means anything.
    """
    _, y, _ = substrate
    rois = LR.all_roi_indices(BIOSEMI128_ORDER)
    clean = connectivity_features(_inject(substrate, "conn", k=0.0), SF,
                                  BIOSEMI128_ORDER, rois=rois,
                                  tmin_s=TMIN, window=WINDOW)[0]
    inj = connectivity_features(_inject(substrate, "conn"), SF,
                                BIOSEMI128_ORDER, rois=rois,
                                tmin_s=TMIN, window=WINDOW)[0]
    f_clean, f_inj = _best_F(clean, y), _best_F(inj, y)
    assert f_inj > 20 * f_clean, (
        f"connectivity did not recover its own injected effect: F={f_inj:.1f} "
        f"against {f_clean:.1f} clean")


def test_the_conn_effect_is_invisible_to_band_power(substrate):
    """Specificity. If band power could see it, the connectivity detection
    above would prove nothing that the project's existing decoders cannot
    already do."""
    _, y, _ = substrate
    assert _bandpower_F(_inject(substrate, "conn"), y) < 3.0


def test_conn_preserves_band_power_in_the_driven_roi(substrate):
    """The mechanism must change the phase relationship and not the amplitude,
    or 'connectivity' would be a power feature under another name."""
    X, y, subs = substrate
    _, rep = inject(X, y, subs, InjectionConfig(k=0.8, effect="conn"),
                    sfreq=SF, tmin_s=TMIN, ch_names=BIOSEMI128_ORDER)
    assert abs(rep["conn_band_power_ratio_roi_b"] - 1.0) < 0.15
    assert rep["conn_wplis_abs_after"] > 3 * rep["conn_wplis_abs_before"]


def test_conn_lags_avoid_zero_and_180_degrees(substrate):
    """A lag of 0 or 180 degrees has no imaginary part, so it would be
    invisible to the very measures being validated. The lags must also be
    signed, or two classes of equal magnitude could not be separated."""
    X, y, subs = substrate
    _, rep = inject(X, y, subs, InjectionConfig(k=0.8, effect="conn"),
                    sfreq=SF, tmin_s=TMIN, ch_names=BIOSEMI128_ORDER)
    lags = rep["per_subject"][subs[0]]["conn_lag_deg_per_class"]
    assert len(lags) == 4 and len(set(lags)) == 4
    assert min(lags) < 0 < max(lags), "the lags must be signed"
    for L in lags:
        assert 10 < abs(L) < 170, f"lag {L} deg is too close to 0 or 180"


# ── PAC, validated against the `cfc` injection ──────────────────────────────

def test_pac_recovers_an_injected_cross_frequency_coupling(substrate):
    _, y, _ = substrate
    rois = _central_pair()
    clean = pac_features(_inject(substrate, "cfc", k=0.0), SF, BIOSEMI128_ORDER,
                         rois=rois, tmin_s=TMIN, window=WINDOW)[0]
    inj = pac_features(_inject(substrate, "cfc"), SF, BIOSEMI128_ORDER,
                       rois=rois, tmin_s=TMIN, window=WINDOW)[0]
    f_clean, f_inj = _best_F(clean, y), _best_F(inj, y)
    assert f_inj > 3 * f_clean, (
        f"PAC did not recover its own injected coupling: F={f_inj:.1f} against "
        f"{f_clean:.1f} clean")


def test_the_cfc_effect_is_invisible_to_band_power(substrate):
    _, y, _ = substrate
    assert _bandpower_F(_inject(substrate, "cfc"), y) < 3.0


def test_pac_needs_the_complex_form_to_see_it(substrate):
    """The modulus of the coupling vector is class-blind on this effect, because
    the class is carried by the PREFERRED COUPLING PHASE. This is why
    `pac_features` returns real and imaginary parts; a magnitude-only feature
    set would have produced a confident null about nothing."""
    _, y, _ = substrate
    rois = _central_pair()
    F, names = pac_features(_inject(substrate, "cfc"), SF, BIOSEMI128_ORDER,
                            rois=rois, tmin_s=TMIN, window=WINDOW)
    re = [i for i, n in enumerate(names) if n.startswith("pac_re_")]
    im = [i for i, n in enumerate(names) if n.startswith("pac_im_")]
    mag = np.sqrt(F[:, re] ** 2 + F[:, im] ** 2)          # the modulus
    assert _best_F(mag, y) < 3.0, "the modulus should be class-blind here"
    assert _best_F(F, y) > 3 * _best_F(mag, y)


# ── phase: honest about what is NOT validated ───────────────────────────────

def test_phase_features_work_when_the_effect_is_not_jittered(substrate):
    """The feature family is sound. Read at the injection's own reference time
    with the latency jitter off, the classes separate overwhelmingly."""
    _, y, _ = substrate
    no_jitter = dict(trial_latency_sd_s=0.0, trial_latency_clip_s=0.0,
                     subj_latency_sd_s=0.0, subj_latency_clip_s=0.0)
    M = phase_features(_inject(substrate, "phase", **no_jitter), SF,
                       BIOSEMI128_ORDER, rois=_central_pair(),
                       tmin_s=TMIN, latencies_s=[1.75])[0]
    assert _best_F(M, y) > 50


def test_a_jittered_phase_effect_is_not_readable_at_a_fixed_latency(substrate):
    """The limitation, asserted so it cannot be quietly forgotten.

    This is why Phase 2's '0 of 60 phase cells detected' is a weaker statement
    about the decoders than it looks, and why this module does NOT claim a
    validated phase decoder. A per-trial jitter of 0.10 s at the 8-30 Hz centre
    is 1.9 cycles of phase.
    """
    _, y, _ = substrate
    M = phase_features(_inject(substrate, "phase"), SF, BIOSEMI128_ORDER,
                       rois=_central_pair(), tmin_s=TMIN, latencies_s=[1.75])[0]
    assert _best_F(M, y) < 10, (
        "the jittered phase effect became readable — if this now passes, either "
        "the jitter or the reader changed, and the Phase 2 caveat needs revising")


# ── specificity across the whole matrix ─────────────────────────────────────

@pytest.mark.parametrize("effect", ["erd", "phase"])
def test_connectivity_does_not_fire_on_effects_that_are_not_connectivity(
        substrate, effect):
    """`erd` is an amplitude effect and `phase` shifts every channel together;
    neither changes an inter-channel phase relationship. A connectivity measure
    that lit up on them would be reading something generic."""
    _, y, _ = substrate
    rois = _central_pair()
    clean = connectivity_features(_inject(substrate, effect, k=0.0), SF,
                                  BIOSEMI128_ORDER, rois=rois,
                                  tmin_s=TMIN, window=WINDOW)[0]
    inj = connectivity_features(_inject(substrate, effect), SF,
                                BIOSEMI128_ORDER, rois=rois,
                                tmin_s=TMIN, window=WINDOW)[0]
    assert _best_F(inj, y) < 2.0 * _best_F(clean, y) + 3.0


def test_band_power_still_sees_the_amplitude_effect(substrate):
    """The running check that the substrate and statistic are working at all:
    the one effect the project's existing decoders CAN see must still be seen."""
    _, y, _ = substrate
    assert _bandpower_F(_inject(substrate, "erd"), y) > 10.0
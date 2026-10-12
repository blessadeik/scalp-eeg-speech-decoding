"""
Each effect type must produce the structure it claims, and ONLY that structure.

Why this file is separate from `test_injection.py`
--------------------------------------------------
`test_injection.py` tests the ERD mechanism, which was the only one until
2026-09-02. These tests exist because a detection floor measured with an effect
type that quietly fails to be what it says it is would be worse than no floor:
it would put a microvolt number on a bound that does not hold. So every mode is
made to prove its defining property, and -- more importantly -- to prove the
ABSENCE of the properties it is supposed not to have.

The decisive test in this file is
`test_phase_and_cfc_hide_the_class_from_every_band_power_feature`. The whole
purpose of the `phase` and `cfc` modes is to measure whether the pipeline can
see class information that is NOT in band power or topography. If any class
information leaked into band power, those cells would be measuring the pipeline's
well-established spatial sensitivity while claiming to measure phase sensitivity,
and the resulting floor would be meaningless in a way no reader could detect.
`test_erd_does_put_the_class_into_band_power` is its companion, and is not
redundant: without it, a bug that injected nothing at all would pass the
decisive test perfectly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.bcic2020_channels import BCIC_CHANNELS
from src.preprocessing.channel_rois import BIOSEMI128_ORDER
from src.preprocessing.channels import KARAONE_CHANNELS
from src.synthetic.injection import (
    EFFECTS, InjectionConfig, band_component, central_roi_indices, inject,
    resolve_positions, shared_topography, subject_topographies,
)

SFREQ = 128.0
TMIN_S = 1.0
N_TIMES = 321                     # the real action cache: 1.0-3.5 s at 128 Hz
BANDS = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]


@pytest.fixture(scope="module")
def fake():
    """400 pink-noise trials over 10 subjects, 4 balanced classes.

    Pink rather than white: the 1/sqrt(f) weighting gives the substrate a
    plausible spectral slope, so a band-power statistic computed on it behaves
    the way it does on real data rather than being flat across bands.
    """
    rng = np.random.default_rng(11)
    w = rng.standard_normal((400, 128, N_TIMES))
    F = np.fft.rfft(w, axis=-1)
    f = np.fft.rfftfreq(N_TIMES, 1.0 / SFREQ)
    X = (np.fft.irfft(F / np.sqrt(np.maximum(f, 1.0))[None, None, :],
                      n=N_TIMES, axis=-1) * 8e-6).astype(np.float32)
    y = np.tile(np.arange(4), 100)
    subjects = ["sub-%02d" % (i // 40) for i in range(400)]
    return X, y, subjects


def _inject(fake, k, effect, **kw):
    X, y, subs = fake
    cfg = InjectionConfig(k=k, effect=effect, **kw)
    return inject(X, y, subs, cfg, sfreq=SFREQ, tmin_s=TMIN_S,
                  ch_names=BIOSEMI128_ORDER)


def _roi():
    return central_roi_indices(BIOSEMI128_ORDER)


def _band_power_class_F(A, y):
    """Largest one-way ANOVA F over classes, on ROI log band power, over bands.

    This is deliberately the most generous possible band-power decoder: it gets
    to pick the best of six bands after seeing the answer. If it cannot find the
    class, no honest band-power decoder can.
    """
    c = _roi()
    best = 0.0
    for b in BANDS:
        Xb = band_component(A, SFREQ, b)[:, c, :]
        p = np.log(np.maximum((Xb ** 2).mean(axis=(1, 2)), 1e-30))
        best = max(best, float(stats.f_oneway(
            *[p[y == k] for k in range(4)]).statistic))
    return best


# ── 1. contract ─────────────────────────────────────────────────────────────

def test_unknown_effect_is_rejected_at_construction():
    with pytest.raises(ValueError, match="unknown effect"):
        InjectionConfig(k=0.2, effect="high_gamma")


def test_negative_k_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        InjectionConfig(k=-0.1)


def test_default_effect_is_erd_so_historical_cells_are_unchanged():
    assert InjectionConfig(k=0.2).effect == "erd"


@pytest.mark.parametrize("effect", EFFECTS)
def test_k0_is_the_identity_in_every_mode(fake, effect):
    """The null cell must reproduce the real at-chance result bit for bit."""
    X, _, _ = fake
    out, rep = _inject(fake, 0.0, effect)
    assert out is X
    assert rep["no_op"] is True and rep["effect"] == effect


@pytest.mark.parametrize("effect", EFFECTS)
def test_nonzero_k_changes_the_data_in_every_mode(fake, effect):
    X, _, _ = fake
    out, _ = _inject(fake, 0.4, effect)
    assert not np.array_equal(out, X)
    assert np.isfinite(out).all()
    assert out.dtype == X.dtype


@pytest.mark.parametrize("effect", EFFECTS)
def test_every_mode_reports_its_own_unit(fake, effect):
    _, rep = _inject(fake, 0.4, effect)
    assert rep["effect_unit"]
    # A microvolt figure exists exactly where an amplitude actually changes.
    # Quoting one for `phase` or `cfc` would misdescribe what the floor bounds.
    has_uv = rep["peak_effect_uv_central_roi"] is not None
    assert has_uv == (effect in ("erd", "erp"))


# ── 2. the decisive pair ────────────────────────────────────────────────────

@pytest.mark.parametrize("effect", ["phase", "cfc"])
def test_phase_and_cfc_hide_the_class_from_every_band_power_feature(fake, effect):
    """No band-power feature may carry the class in the phase-carried modes.

    Measured against the UNINJECTED substrate rather than against a fixed
    threshold, so the test cannot be passed by injecting nothing: the companion
    test below requires `erd` to fail this same statistic by a wide margin.
    """
    X, y, _ = fake
    clean = _band_power_class_F(X, y)
    out, _ = _inject(fake, 0.8, effect)
    injected = _band_power_class_F(out, y)
    assert injected < max(1.5 * clean, 2.5), (
        f"{effect}: band power carries class information "
        f"(F={injected:.2f} vs {clean:.2f} on the clean substrate). "
        f"The floor measured by this mode would be a spatial-sensitivity "
        f"floor wearing a phase-sensitivity label.")


def test_erd_does_put_the_class_into_band_power(fake):
    """The companion that stops the test above from being vacuous."""
    X, y, _ = fake
    clean = _band_power_class_F(X, y)
    out, _ = _inject(fake, 0.8, "erd")
    injected = _band_power_class_F(out, y)
    assert injected > 10 * clean, (
        f"erd should be trivially visible to band power, got F={injected:.2f} "
        f"against {clean:.2f} clean")


# ── 3. each mode's defining property ────────────────────────────────────────

def test_erd_reduces_in_band_power_and_never_raises_it(fake):
    X, _, _ = fake
    out, _ = _inject(fake, 0.8, "erd")
    c = _roi()
    p0 = (band_component(X, SFREQ, (8, 30))[:, c, :] ** 2).mean()
    p1 = (band_component(out, SFREQ, (8, 30))[:, c, :] ** 2).mean()
    assert p1 < p0


def _phase_locking(A, X, subjects):
    """rms(trial average) / rms(single trial), within subject.

    Computed on the injected DIFFERENCE `A - X`, so the recording's own noise
    plays no part and the statistic measures the effect's structure alone.

    1.0 means perfectly phase-locked to the event. 1/sqrt(n) is the value for an
    effect whose phase is random from trial to trial, because averaging n
    independent zero-mean waveforms shrinks the RMS by exactly that factor. The
    baseline is therefore known analytically rather than estimated, which is
    what makes this test sharp.

    An earlier version of this test used a max over channels and time instead of
    an RMS. It failed on all four modes for the same reason: the maximum of
    ~13,000 noisy samples is dominated by the noise floor, not by the effect.
    """
    d = A.astype(np.float64) - X.astype(np.float64)
    c = _roi()
    out = []
    for s in sorted(set(subjects)):
        di = d[np.asarray(subjects) == s][:, c, :]
        out.append(np.sqrt((di.mean(axis=0) ** 2).mean())
                   / max(np.sqrt((di ** 2).mean()), 1e-30))
    return float(np.mean(out))


def test_only_the_erp_mode_is_phase_locked(fake):
    """The property that separates `erp` from every other mode.

    An evoked response is phase-locked to the event, so a trial average
    concentrates it; a modulation of an ongoing rhythm has random phase from
    trial to trial, so the same average destroys it. This is precisely the
    distinction that decides whether a temporally-convolved decoder can see an
    effect, and it is why both amplitude modes are needed.

    The expected value for `erp` is not arbitrary. Averaging a sinusoid over
    Gaussian latency jitter of sd tau attenuates it by exp(-(2 pi f tau)^2 / 2),
    which at f = 2 Hz and tau = 0.10 s is 0.454; the measured 0.42 agrees, so
    the mode behaves as the construction predicts and not merely in the
    direction the test wants.
    """
    X, _, subjects = fake
    n_per_subject = len(subjects) // len(set(subjects))
    baseline = 1.0 / np.sqrt(n_per_subject)

    erp = _phase_locking(_inject(fake, 0.8, "erp")[0], X, subjects)
    assert erp > 2.0 * baseline, (
        f"the ERP mode is not phase-locked: {erp:.3f} against a random-phase "
        f"baseline of {baseline:.3f}")
    assert abs(erp - 0.454) < 0.12, (
        f"phase-locking {erp:.3f} does not match the analytic jitter "
        f"attenuation of 0.454 -- the waveform or the jitter has changed")

    for eff in ("erd", "phase", "cfc"):
        v = _phase_locking(_inject(fake, 0.8, eff)[0], X, subjects)
        assert v < 1.3 * baseline, (
            f"{eff} is phase-locked ({v:.3f} vs baseline {baseline:.3f}); only "
            f"the erp mode should be")


def test_phase_preserves_in_band_power_essentially_exactly(fake):
    """A phase rotation preserves the modulus, so power must not move.

    The tolerance is 0.5%, which is far tighter than the 5% a merely
    "approximately power-preserving" construction would need. If this loosens,
    the mode has stopped being a pure phase effect.
    """
    _, rep = _inject(fake, 0.8, "phase")
    assert abs(rep["inband_power_ratio_central"] - 1.0) < 5e-3


def test_phase_raises_inter_trial_phase_coherence(fake):
    _, rep = _inject(fake, 0.8, "phase")
    assert rep["itpc_central_after"] > rep["itpc_central_before"] + 0.10
    # The pre-injection level is the finite-sample chance level, not a real
    # effect, and must be reported so nobody reads 0.28 as a moderate one.
    assert abs(rep["itpc_central_before"] - rep["itpc_chance_rayleigh"]) < 0.05


def test_cfc_preserves_amplitude_band_power(fake):
    """The renormalisation is applied through the envelope, so it is
    approximate by design -- 2% is the honest tolerance, and the realised value
    is reported rather than assumed."""
    _, rep = _inject(fake, 0.8, "cfc")
    assert abs(rep["amp_band_power_ratio_central"] - 1.0) < 2e-2


def test_cfc_raises_phase_amplitude_coupling(fake):
    _, rep = _inject(fake, 0.8, "cfc")
    assert (rep["coupling_mvl_central_after"]
            > 1.5 * rep["coupling_mvl_central_before"])


@pytest.mark.parametrize("effect", EFFECTS)
def test_effect_magnitude_grows_with_k(fake, effect):
    X, _, _ = fake
    d = [float(np.abs(_inject(fake, k, effect)[0].astype(np.float64)
                      - X.astype(np.float64)).mean())
         for k in (0.1, 0.4, 0.8)]
    assert d[0] < d[1] < d[2], f"{effect} is not monotone in k: {d}"


# ── 4. montage generalisation ───────────────────────────────────────────────

@pytest.mark.parametrize("names,montage,placed", [
    (BIOSEMI128_ORDER, "biosemi128", 128),
    (KARAONE_CHANNELS, "standard_1005", 62),
    (BCIC_CHANNELS, "standard_1005", 64),
])
def test_every_corpus_resolves_to_a_montage(names, montage, placed):
    _, info = resolve_positions(names, on_missing="zero")
    assert info["montage"] == montage
    assert info["n_placed"] == placed


def test_karaone_needs_case_insensitive_matching():
    """KaraOne stores 10-20 names UPPERCASE, which no MNE montage uses.

    Exact matching alone places 52 of 68; case-insensitive matching places 62.
    A silently smaller montage would move every topography without changing any
    reported number, which is the failure this asserts against.
    """
    _, info = resolve_positions(KARAONE_CHANNELS, on_missing="zero")
    assert info["n_matched_case_insensitively"] == 10


def test_unplaced_channels_raise_unless_explicitly_allowed():
    with pytest.raises(ValueError, match="absent from every montage"):
        resolve_positions(KARAONE_CHANNELS)          # on_missing="raise"


def test_unplaced_karaone_channels_get_exactly_zero_weight():
    """Six KaraOne channels have no montage position. They must receive
    EXACTLY zero injection -- not NaN, which would poison the whole trial, and
    not a small nonzero value, which would put a sensorimotor rhythm on an
    EKG electrode."""
    pos, info = resolve_positions(KARAONE_CHANNELS, on_missing="zero")
    unplaced = [KARAONE_CHANNELS.index(c) for c in info["unplaced"]]
    assert unplaced, "expected KaraOne to have unplaced channels"

    cfg = InjectionConfig(k=0.8)
    topo, _, centres = subject_topographies(
        pos, cfg, np.random.default_rng([42, 0, 20260731]))
    shared = shared_topography(pos, centres, cfg)
    assert np.isfinite(topo).all() and np.isfinite(shared).all()
    assert (topo[:, unplaced] == 0.0).all()
    assert (shared[unplaced] == 0.0).all()


def test_unplaced_karaone_channels_are_negligible_anyway():
    """CB1/CB2 are real electrodes in no standard montage, so they ARE a genuine
    loss -- unlike VEO/HEO/EKG/EMG, which should never be injected into. The
    loss is acceptable only because they sit far from a frontocentral
    constellation. Asserted against their nearest placed neighbours rather than
    assumed: O1 and O2 must themselves carry negligible weight."""
    pos, _ = resolve_positions(KARAONE_CHANNELS, on_missing="zero")
    cfg = InjectionConfig(k=0.8)
    topo, _, centres = subject_topographies(
        pos, cfg, np.random.default_rng([42, 0, 20260731]))
    occipital = [KARAONE_CHANNELS.index(c) for c in ("O1", "O2")]
    assert topo[:, occipital].max() < 0.01, (
        "the constellation reaches the occipital rim, so dropping CB1/CB2 is "
        "no longer negligible and they need explicit positions")


@pytest.mark.parametrize("names,size", [
    (BIOSEMI128_ORDER, 40), (KARAONE_CHANNELS, 21), (BCIC_CHANNELS, 20)])
def test_central_roi_dispatches_to_the_right_registry(names, size):
    assert len(central_roi_indices(names)) == size


def test_central_roi_refuses_an_unknown_montage():
    """Better to raise than to derive an ROI on the fly: a geometric fallback
    would change what every microvolt figure is measured over, silently."""
    with pytest.raises(ValueError, match="no central ROI registry"):
        central_roi_indices(["X1", "X2", "X3"])
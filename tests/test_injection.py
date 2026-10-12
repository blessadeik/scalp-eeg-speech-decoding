"""
Tests for src/synthetic/injection.py — written before the sweep was run.

The detection floor is only meaningful if the injected effect is what the
docstring claims it is. Four properties carry that claim, and each is asserted
here rather than inspected by eye:

  1. k=0 is the identity, bit for bit. The whole curve is anchored on the k=0
     cell reproducing the real at-chance result exactly; if injection perturbs
     the array at k=0, that anchor is fiction.
  2. the injected effect is confined to the nominal band and to the nominal
     time window — otherwise "8-30 Hz, 1.0-2.5 s" in the report is decoration.
  3. it is a DESYNCHRONIZATION: in-band power goes down, never up.
  4. it is genuinely subject-variable — the class->topography mapping differs
     between subjects, which is the term that makes the LOSO floor higher than
     the within-subject floor.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.channel_rois import BIOSEMI128_ORDER
from src.synthetic.injection import (
    InjectionConfig, band_component, canonical_class_centres, envelope,
    inject, subject_topographies, electrode_positions,
)

SFREQ = 128.0
TMIN = 1.0
N_TIMES = 321          # the real action cache: 1.0-3.5 s at 128 Hz


@pytest.fixture(scope="module")
def fake():
    """Pink-ish noise standing in for real EEG: 3 subjects, 4 classes, 128 ch."""
    rng = np.random.default_rng(0)
    n_per_sub = 40
    subs, ys, Xs = [], [], []
    for s in range(3):
        X = rng.normal(0, 1e-5, size=(n_per_sub, 128, N_TIMES)).astype(np.float32)
        Xs.append(X)
        ys.append(rng.integers(0, 4, size=n_per_sub))
        subs.extend([f"sub-{s:02d}"] * n_per_sub)
    return np.concatenate(Xs), np.concatenate(ys), subs


def _inject(fake, k, **kw):
    X, y, subs = fake
    return inject(X, y, subs, InjectionConfig(k=k, **kw),
                  sfreq=SFREQ, tmin_s=TMIN, ch_names=BIOSEMI128_ORDER)


# ── 1. the null check ───────────────────────────────────────────────────────

def test_k0_is_the_identity(fake):
    X, _, _ = fake
    out, rep = _inject(fake, 0.0)
    assert out is X, "k=0 must return the input array itself, not a copy"
    assert rep["no_op"] is True


def test_nonzero_k_actually_changes_the_data(fake):
    X, _, _ = fake
    out, _ = _inject(fake, 0.4)
    assert not np.array_equal(out, X)


# ── 2. band and time confinement ────────────────────────────────────────────

def test_effect_is_confined_to_the_injected_band(fake):
    """
    The injected effect must live in 8-30 Hz.

    Not to machine precision — it cannot. The effect is time-limited with 250 ms
    ramps, so it has a few Hz of intrinsic bandwidth, exactly as a real ERD
    does. The bound asserted here is the one the report quotes.
    """
    from src.synthetic.injection import spectral_leakage

    X, _, _ = fake
    out, _ = _inject(fake, 0.8)
    leak = spectral_leakage(X, out, SFREQ, (8.0, 30.0))

    assert leak["frac_of_injected_energy_in_nominal_band"] > 0.98
    assert leak["frac_of_injected_energy_within_2hz_guard"] > 0.99

    # The claim that matters: the spillover is negligible against the REAL
    # recording's own power in the neighbouring bands, so no decoder could read
    # the leakage in place of the effect.
    for band, v in leak["neighbour_bands"].items():
        assert v["frac_of_real_power_in_band"] < 0.02, (band, v)


def test_effect_is_confined_to_the_injected_time_window(fake):
    """
    Nothing before the earliest possible onset, nothing after the latest offset.

    Earliest onset = 1.0 s - (subject clip 0.35 + trial clip 0.25) = 0.40 s,
    which is before the epoch starts, so the leading edge is untestable here.
    The trailing edge is: latest offset = 1.0 + 0.6 + 1.5 = 3.1 s, leaving
    3.2-3.5 s that must be exactly untouched.
    """
    X, _, _ = fake
    out, _ = _inject(fake, 0.8)
    delta = np.abs(out.astype(np.float64) - X.astype(np.float64))

    times = TMIN + np.arange(N_TIMES) / SFREQ
    quiet = times >= 3.2
    assert quiet.sum() > 10
    # rFFT masking spreads a little energy in time (Gibbs), so compare against
    # the in-window scale rather than demanding exact zero.
    active = (times >= 1.5) & (times <= 2.0)
    assert delta[..., quiet].max() < 0.01 * delta[..., active].max()


# ── 3. it is a desynchronization ────────────────────────────────────────────

def test_inband_power_decreases_never_increases(fake):
    X, y, subs = fake
    out, _ = _inject(fake, 0.4)
    times = TMIN + np.arange(N_TIMES) / SFREQ
    win = (times >= 1.4) & (times <= 2.2)          # inside the plateau

    p_before = (band_component(X, SFREQ, (8.0, 30.0))[..., win] ** 2).mean(axis=2)
    p_after = (band_component(out, SFREQ, (8.0, 30.0))[..., win] ** 2).mean(axis=2)
    # Per (trial, channel): power may be unchanged where the topography is ~0,
    # but must never rise.
    assert (p_after <= p_before * 1.02).all()
    assert p_after.mean() < p_before.mean()


def test_depth_scales_with_k(fake):
    X, _, _ = fake
    mags = []
    for k in (0.05, 0.10, 0.20, 0.40, 0.80):
        out, _ = _inject(fake, k)
        mags.append(np.abs(out.astype(np.float64) - X.astype(np.float64)).mean())
    assert all(b > a for a, b in zip(mags, mags[1:])), mags
    # Linear in k while the clip does not bind.
    assert mags[3] / mags[0] == pytest.approx(0.40 / 0.05, rel=0.05)


def test_clip_does_not_bind_below_k_0_4(fake):
    for k in (0.05, 0.10, 0.20, 0.40):
        _, rep = _inject(fake, k)
        assert rep["depth_clip_rate"] == 0.0, (k, rep["depth_clip_rate"])


# ── 4. subject variability ──────────────────────────────────────────────────

def test_class_topographies_are_distinct_within_a_subject(fake):
    """If the four topographies were identical there would be no class signal."""
    pos = electrode_positions(BIOSEMI128_ORDER)
    rng = np.random.default_rng(1)
    topo, info, _ = subject_topographies(pos, InjectionConfig(k=0.2), rng)
    assert topo.shape == (4, 128)
    assert len(set(info["peak_channel_per_class"])) == 4
    assert info["mean_pairwise_topo_corr"] < 0.95


def test_topographies_differ_across_subjects(fake):
    """
    The class -> topography mapping must differ between people, or LOSO is a
    free lunch and the floor it reports is meaningless.
    """
    pos = electrode_positions(BIOSEMI128_ORDER)
    cfg = InjectionConfig(k=0.2)
    maps = [subject_topographies(pos, cfg, np.random.default_rng([42, s, 20260731]))[0]
            for s in range(10)]
    # Correlate class 0's topography between every pair of subjects.
    corrs = [np.corrcoef(maps[i][0], maps[j][0])[0, 1]
             for i in range(len(maps)) for j in range(i + 1, len(maps))]
    assert np.mean(corrs) < 0.9, f"subject topographies too similar: {np.mean(corrs):.3f}"
    assert np.std(corrs) > 0.02, "no spread across subject pairs"


def test_topographies_are_central(fake):
    """The effect must live over the sensorimotor cap, not wherever."""
    from src.preprocessing.channel_rois import roi_indices
    pos = electrode_positions(BIOSEMI128_ORDER)
    central = set(roi_indices("central_sensorimotor", BIOSEMI128_ORDER))
    peaks = []
    for s in range(10):
        topo, _, _ = subject_topographies(
            pos, InjectionConfig(k=0.2), np.random.default_rng([42, s, 20260731]))
        peaks.extend(topo.argmax(axis=1).tolist())
    frac = np.mean([p in central for p in peaks])
    assert frac > 0.8, f"only {frac:.0%} of class peaks fall in the central ROI"


NO_VARIABILITY = dict(
    subj_rot_deg=0.0, subj_tilt_deg=0.0, subj_class_wobble_m=0.0,
    subj_amp_lognorm_sigma=0.0, subj_latency_sd_s=0.0, subj_latency_clip_s=0.0,
    trial_latency_sd_s=0.0, trial_latency_clip_s=0.0,
)


def test_zero_variability_gives_an_identical_signal_in_every_subject(fake):
    """
    The upper-bound bracket cell is only an upper bound if the effect really is
    stereotyped. `rng.normal(0, 0)` returning exactly 0.0 is the behaviour the
    whole comparison rests on, so it is asserted rather than assumed.
    """
    _, rep = _inject(fake, 0.2, **NO_VARIABILITY)
    subs = list(rep["per_subject"].values())
    assert len(subs) > 1
    first = subs[0]
    for s in subs[1:]:
        assert s["class_centres_m"] == first["class_centres_m"]
        assert s["peak_channel_per_class"] == first["peak_channel_per_class"]
        assert s["amplitude_scale"] == 1.0
        assert s["latency_shift_s"] == 0.0
        assert s["rotation_deg"] == 0.0 and s["tilt_deg"] == 0.0


def test_zero_variability_is_easier_than_the_realistic_model(fake):
    """
    A cheap proxy for "the bracket cell is an upper bound": with no variability
    the class-mean injected patterns are more consistent across subjects than
    under the realistic model. If this ever inverted, the two floors would not
    be comparable.
    """
    X, y, subs = fake

    def consistency(**kw):
        out, _ = _inject(fake, 0.4, **kw)
        d = out.astype(np.float64) - X.astype(np.float64)
        roster = sorted(set(subs))
        # per (subject, class) mean spatial pattern of the injected effect
        pats = {}
        for s in roster:
            rows = [i for i, v in enumerate(subs) if v == s]
            for c in range(4):
                sel = [i for i in rows if y[i] == c]
                if sel:
                    pats[(s, c)] = np.abs(d[sel]).mean(axis=(0, 2))
        cors = []
        for c in range(4):
            v = [pats[(s, c)] for s in roster if (s, c) in pats]
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    cors.append(np.corrcoef(v[i], v[j])[0, 1])
        return float(np.mean(cors))

    assert consistency(**NO_VARIABILITY) > consistency()


def test_subject_draws_are_deterministic_in_the_seed(fake):
    a, ra = _inject(fake, 0.2, seed=7)
    b, rb = _inject(fake, 0.2, seed=7)
    c, rc = _inject(fake, 0.2, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert ra["per_subject"] == rb["per_subject"]


# ── supporting pieces ───────────────────────────────────────────────────────

def test_envelope_shape():
    t = np.linspace(0, 4, 4 * 128)
    e = envelope(t, onset_s=1.0, duration_s=1.5, ramp_s=0.25)
    assert e.min() == 0.0
    assert e.max() == pytest.approx(1.0)
    assert e[t < 1.0].max() == 0.0
    assert e[t > 2.5].max() == pytest.approx(0.0, abs=1e-9)
    assert e[(t > 1.3) & (t < 2.2)].min() == pytest.approx(1.0)


def test_canonical_centres_are_on_the_scalp_and_separated():
    R = 0.095
    c = canonical_class_centres(R)
    assert c.shape == (4, 3)
    assert np.allclose(np.linalg.norm(c, axis=1), R)
    d = [np.linalg.norm(c[i] - c[j]) for i in range(4) for j in range(i + 1, 4)]
    assert min(d) > 0.04, f"class centres too close: {min(d):.3f} m"


def test_band_component_is_band_limited():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 8, N_TIMES))
    Xb = band_component(X, SFREQ, (8.0, 30.0))
    F = np.abs(np.fft.rfft(Xb, axis=-1))
    f = np.fft.rfftfreq(N_TIMES, d=1.0 / SFREQ)
    assert F[..., (f < 8.0) | (f > 30.0)].max() < 1e-9

"""
Tests for src/models/shallow.py — written before the model was run.

ShallowConvNet is not being added because we want a better decoder. It is being
added as an INSTRUMENT: result_logs/synthetic_floor.md claims EEGNet is blind to
the injected band-power effect because ELU -> AvgPool destroys amplitude
information, and that claim is currently an argument. ShallowConvNet's
square -> mean-pool -> log is the explicit band-power readout EEGNet lacks, so
running it on the identical arrays converts the argument into a measurement.

For that to work three things must be true, and each is asserted here rather
than assumed:

  1. the square and the log ARE in the forward path, in that order around the
     pool. If they are not, the model under test is not the model claimed, and
     a null result would say nothing about the mechanism.
  2. the parameter count stays within ~2x EEGNet's. Otherwise a positive result
     is confounded with capacity — "a bigger model found it" is not the claim.
  3. the forward pass is finite on the REAL cache, not just on random input.
     The log is the risk: it is fed a mean of squares, which underflows to zero
     if a channel is silent, and real EEG caches do contain flat channels.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.eegnet import EEGNet
from src.models.shallow import SafeLog, ShallowConvNet, Square

# The real ds003626 inner-speech action cache: 128 channels, 1.0-3.5 s at 128 Hz.
N_CH, N_TIMES, N_CLASSES = 128, 321, 4
CACHE = "inner_speech_c1_action_128.0hz_1.0-45.0"


def _n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def test_square_and_log_are_in_the_forward_path():
    """The readout under test must actually be square -> pool -> log."""
    m = ShallowConvNet(N_CLASSES, N_CH, N_TIMES)
    assert isinstance(m.square, Square)
    assert isinstance(m.log, SafeLog)
    assert isinstance(m.pool, torch.nn.AvgPool2d)

    # Order matters: square BEFORE the mean, log AFTER it. Squaring after
    # pooling would square the mean of a zero-mean oscillation (~0) instead of
    # meaning the square (its power), which is precisely EEGNet's failure.
    seen = []
    for name, mod in [("square", m.square), ("pool", m.pool), ("log", m.log)]:
        mod.register_forward_hook(
            lambda _m, _i, _o, n=name: seen.append(n))
    m.eval()
    m(torch.randn(2, 1, N_CH, N_TIMES))
    assert seen == ["square", "pool", "log"], seen


def test_square_and_log_do_what_their_names_say():
    x = torch.tensor([[-3.0, 2.0], [0.0, 1.5]])
    assert torch.allclose(Square()(x), x ** 2)
    # The clamp must bind only at zero, never distort a real pooled power.
    lg = SafeLog(eps=1e-6)
    assert torch.isfinite(lg(torch.zeros(3))).all()
    assert torch.allclose(lg(torch.tensor([2.0])), torch.log(torch.tensor([2.0])))


def test_amplitude_reaches_the_classifier():
    """
    The mechanism claim in one assertion.

    Feed two zero-mean sinusoids differing ONLY in amplitude. Under
    square->pool->log the pooled features must differ by ~2*log(ratio); under
    EEGNet's ELU->AvgPool a zero-mean oscillation pools to ~0 either way. This
    is the property the whole comparison rests on, so it is tested directly on
    the layers rather than inferred from a decoding score.
    """
    t = torch.arange(N_TIMES, dtype=torch.float32) / 128.0
    osc = torch.sin(2 * np.pi * 12.0 * t)
    m = ShallowConvNet(N_CLASSES, N_CH, N_TIMES).eval()

    small = m.log(m.pool(m.square(osc[None, None, None, :])))
    large = m.log(m.pool(m.square(2.0 * osc[None, None, None, :])))
    assert torch.allclose(large - small, torch.full_like(small,
                                                         float(np.log(4.0))),
                          atol=1e-3)

    # And the contrast EEGNet faces, for the record: average-pooling the raw
    # oscillation returns ~0 regardless of amplitude.
    avg = torch.nn.AvgPool2d((1, 75), stride=(1, 15))
    assert avg(osc[None, None, None, :]).abs().max() < 0.05
    assert avg(2.0 * osc[None, None, None, :]).abs().max() < 0.05


def test_parameter_count_within_2x_eegnet():
    """A positive result must not be attributable to capacity."""
    eeg = EEGNet(N_CLASSES, N_CH, N_TIMES, F1=8, D=2, kern_length=64, dropout=0.3)
    shallow = ShallowConvNet(N_CLASSES, N_CH, N_TIMES, dropout=0.5)
    assert _n_params(shallow) <= 2 * _n_params(eeg), (
        f"shallow {_n_params(shallow)} vs eegnet {_n_params(eeg)}")


def test_output_shape_and_finiteness_on_random_input():
    m = ShallowConvNet(N_CLASSES, N_CH, N_TIMES).eval()
    out = m(torch.randn(8, 1, N_CH, N_TIMES))
    assert out.shape == (8, N_CLASSES)
    assert torch.isfinite(out).all()


def test_forward_is_finite_on_a_silent_channel():
    """A flat channel makes the pooled square exactly zero — the log's only risk."""
    x = torch.randn(4, 1, N_CH, N_TIMES)
    x[:, :, 0, :] = 0.0
    m = ShallowConvNet(N_CLASSES, N_CH, N_TIMES).eval()
    out = m(x)
    assert torch.isfinite(out).all()


def test_depthwise_variant_matches_eegnets_spatial_structure():
    """
    The tighter control: groups=n_filters_time gives the same depthwise spatial
    convolution EEGNet uses, so the two models then differ ONLY in the readout.
    """
    m = ShallowConvNet(N_CLASSES, N_CH, N_TIMES, n_filters_time=16,
                       spatial_groups=16)
    assert m.conv_spat.groups == 16
    assert torch.isfinite(m.eval()(torch.randn(2, 1, N_CH, N_TIMES))).all()


@pytest.mark.skipif(
    not (Path.home() / "eeg_cache" / CACHE).exists(),
    reason="real cache not present on this machine")
def test_forward_is_finite_on_the_real_cache():
    """
    The assertion the prompt asks for by name. Random input is Gaussian and
    well-conditioned; the real cache has drift, blinks, flat stretches and a
    per-trial per-channel z-score applied on top, and the log is where that
    would show up as a NaN.
    """
    from scripts.build_cache import load_cache
    from scripts.train import zscore

    b = load_cache(CACHE, load_X=True, drop_emg_flagged=False)
    X = zscore(b.X[:16])
    assert X.shape[1:] == (N_CH, N_TIMES), X.shape

    m = ShallowConvNet(N_CLASSES, N_CH, N_TIMES).eval()
    out = m(torch.tensor(X[:, None], dtype=torch.float32))
    assert torch.isfinite(out).all()

    # Gradients too — an inf in the log's backward would stall training
    # silently rather than raising.
    m.train()
    loss = torch.nn.CrossEntropyLoss()(
        m(torch.tensor(X[:, None], dtype=torch.float32)),
        torch.zeros(16, dtype=torch.long))
    loss.backward()
    assert all(torch.isfinite(p.grad).all()
               for p in m.parameters() if p.grad is not None)

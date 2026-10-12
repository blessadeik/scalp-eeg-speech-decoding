"""
Tests for the R1b ablation flags on src/models/eegnet.py — written before the flags.

R1b STEP 3 changes one component of EEGNet at a time to find which single
change makes it trainable on power input. That is only a controlled experiment
if (1) the DEFAULT model is byte-for-byte the model every logged run used, and
(2) each flag changes exactly the component it names. Both are asserted here.

The default-invariance anchor is the parameter count and state-dict key set of
the pinned R1 configuration (n_classes=4, C=128, T=321, F1=8, D=2,
kern_length=64): 3,796 parameters — the value recorded in every synthetic
sweep cell and quoted in result_logs/synthetic_floor.md. If a flag's default
changes either, a logged run's meaning has changed and this file must fail.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.eegnet import EEGNet  # noqa: E402

CFG = dict(n_classes=4, n_channels=128, n_times=321, F1=8, D=2,
           kern_length=64, dropout=0.3)
PINNED_N_PARAMS = 3796
PINNED_KEYS = {
    "conv1.weight", "bn1.weight", "bn1.bias", "bn1.running_mean",
    "bn1.running_var", "bn1.num_batches_tracked",
    "conv2.weight", "bn2.weight", "bn2.bias", "bn2.running_mean",
    "bn2.running_var", "bn2.num_batches_tracked",
    "conv3.weight", "conv4.weight", "bn3.weight", "bn3.bias",
    "bn3.running_mean", "bn3.running_var", "bn3.num_batches_tracked",
    "classifier.weight", "classifier.bias",
}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def fwd(m: nn.Module) -> torch.Tensor:
    torch.manual_seed(0)
    return m(torch.randn(4, 1, CFG["n_channels"], CFG["n_times"]))


# ── 1. the default is the logged model, unchanged ───────────────────────────

def test_default_param_count_and_keys_unchanged():
    m = EEGNet(**CFG)
    assert n_params(m) == PINNED_N_PARAMS
    assert set(m.state_dict().keys()) == PINNED_KEYS


def test_default_components_are_the_originals():
    m = EEGNet(**CFG)
    assert isinstance(m.act1, nn.ELU) and isinstance(m.act2, nn.ELU)
    assert isinstance(m.pool1, nn.AvgPool2d) and isinstance(m.pool2, nn.AvgPool2d)
    assert isinstance(m.conv1, nn.Conv2d) and isinstance(m.bn1, nn.BatchNorm2d)


# ── 2. each flag changes exactly the component it names ─────────────────────

def test_no_temporal_conv_removes_conv1_params_only():
    m = EEGNet(**CFG, temporal_conv=False)
    keys = set(m.state_dict().keys())
    assert not any(k.startswith("conv1.") for k in keys)
    # everything else still present
    assert {"conv2.weight", "classifier.weight"} <= keys
    out = fwd(m)
    assert out.shape == (4, 4) and torch.isfinite(out).all()


def test_no_bn1_removes_bn1_only():
    m = EEGNet(**CFG, use_bn1=False)
    keys = set(m.state_dict().keys())
    assert not any(k.startswith("bn1.") for k in keys)
    assert any(k.startswith("conv1.") for k in keys)
    out = fwd(m)
    assert out.shape == (4, 4) and torch.isfinite(out).all()


@pytest.mark.parametrize("act,cls", [("relu", nn.ReLU), ("identity", nn.Identity),
                                     ("elu", nn.ELU)])
def test_activation_flag(act, cls):
    m = EEGNet(**CFG, activation=act)
    assert isinstance(m.act1, cls) and isinstance(m.act2, cls)
    assert n_params(m) == PINNED_N_PARAMS          # activations carry no params
    out = fwd(m)
    assert out.shape == (4, 4) and torch.isfinite(out).all()


@pytest.mark.parametrize("pool,cls", [("max", nn.MaxPool2d), ("avg", nn.AvgPool2d)])
def test_pool_flag(pool, cls):
    m = EEGNet(**CFG, pool=pool)
    assert isinstance(m.pool1, cls) and isinstance(m.pool2, cls)
    assert n_params(m) == PINNED_N_PARAMS
    out = fwd(m)
    assert out.shape == (4, 4) and torch.isfinite(out).all()


def test_dense_spatial_flag():
    m_default = EEGNet(**CFG)
    assert m_default.conv2.groups == CFG["F1"]          # depthwise, unchanged
    assert n_params(m_default) == PINNED_N_PARAMS
    m = EEGNet(**CFG, dense_spatial=True)
    assert m.conv2.groups == 1                          # dense spatial mixing
    # dense costs F1x more spatial weights: F1*D*F1*C vs F1*D*C
    assert n_params(m) == PINNED_N_PARAMS + (CFG["F1"] - 1) * \
        CFG["F1"] * CFG["D"] * CFG["n_channels"]
    out = fwd(m)
    assert out.shape == (4, 4) and torch.isfinite(out).all()


def test_unknown_flag_values_raise():
    with pytest.raises(ValueError):
        EEGNet(**CFG, activation="tanh")
    with pytest.raises(ValueError):
        EEGNet(**CFG, pool="stochastic")


def test_variants_train_one_step():
    # Every variant must accept a gradient step without NaN.
    for kw in ({"temporal_conv": False}, {"use_bn1": False},
               {"activation": "relu"}, {"activation": "identity"},
               {"pool": "max"}, {"kern_length": 16}):
        cfg = dict(CFG)
        cfg.update(kw)
        m = EEGNet(**cfg)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        x = torch.randn(8, 1, CFG["n_channels"], CFG["n_times"])
        y = torch.randint(0, 4, (8,))
        loss = nn.CrossEntropyLoss()(m(x), y)
        loss.backward()
        opt.step()
        assert np.isfinite(float(loss))

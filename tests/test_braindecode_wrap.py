"""
The modern-architecture wrapper must adapt shapes, never reshape into agreement.

A silent transpose would train a model on the transpose of the data and still
return an accuracy, which is the failure class this project keeps paying for.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

braindecode = pytest.importorskip("braindecode")

from src.models.braindecode_wrap import (  # noqa: E402
    BRAINDECODE_MODELS, BraindecodeWrapper, build_braindecode,
)

SHAPES = [("ds003626", 4, 128, 321), ("bcic2020", 5, 64, 398),
          ("karaone", 7, 62, 640)]


@pytest.mark.parametrize("name", BRAINDECODE_MODELS)
@pytest.mark.parametrize("corpus,n_cls,n_ch,n_t", SHAPES)
def test_builds_and_returns_class_logits(name, corpus, n_cls, n_ch, n_t):
    m = build_braindecode(name, n_cls, n_ch, n_t)
    out = m(torch.randn(2, 1, n_ch, n_t))          # the trainer's convention
    assert out.shape == (2, n_cls)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", BRAINDECODE_MODELS)
def test_accepts_the_bare_three_axis_form_too(name):
    m = build_braindecode(name, 4, 128, 321)
    assert m(torch.randn(2, 128, 321)).shape == (2, 4)


def test_a_wrong_channel_count_raises_rather_than_reshaping():
    m = build_braindecode("shallowfbcsp", 4, 128, 321)
    with pytest.raises(ValueError, match="refusing to reshape"):
        m(torch.randn(2, 1, 64, 321))


def test_a_transposed_input_raises():
    """(N, 1, T, C) instead of (N, 1, C, T). Accepting it would train on the
    transpose of the data and still produce a number."""
    m = build_braindecode("shallowfbcsp", 4, 128, 321)
    with pytest.raises(ValueError, match="refusing to reshape"):
        m(torch.randn(2, 1, 321, 128))


def test_a_non_singleton_second_axis_raises():
    m = build_braindecode("shallowfbcsp", 4, 128, 321)
    with pytest.raises(ValueError, match="singleton second axis"):
        m(torch.randn(2, 3, 128, 321))


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown braindecode model"):
        build_braindecode("eegnetv4", 4, 128, 321)


def test_the_trainer_can_build_them():
    from scripts.synthetic_floor import baseline_args
    from scripts.train import build_model
    for name in BRAINDECODE_MODELS:
        m = build_model(name, 4, 128, 321, baseline_args(42, "within_subject"))
        assert isinstance(m, BraindecodeWrapper)


def test_parameter_counts_are_what_the_prediction_assumes():
    """section 4.8's argument turns on parameters per training row, so the
    counts the docstring quotes must be the counts the models actually have."""
    counts = {n: sum(p.numel() for p in
                     build_braindecode(n, 4, 128, 321).parameters())
              for n in BRAINDECODE_MODELS}
    assert counts["shallowfbcsp"] == 208_324
    assert counts["conformer"] == 488_132

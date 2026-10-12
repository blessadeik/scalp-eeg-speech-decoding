"""
The corpus registry must describe each cache correctly, or the floor lies.

The failure this guards against is silent and total: if the injection window is
placed outside a corpus's epoch, the envelope is all zeros, nothing is injected,
and the cell reports a floor for an effect of size k that was never there. It
would look like a corpus in which the pipeline is simply blind.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.synthetic import corpora
from src.synthetic.injection import EFFECTS, central_roi_indices, resolve_positions

ALL = sorted(corpora.CORPORA)


@pytest.mark.parametrize("name", ALL)
def test_injection_window_lies_inside_the_epoch(name):
    c = corpora.get(name)
    cfg = c.injection_config(0.4)
    assert cfg.onset_s >= c.tmin_s
    assert cfg.onset_s + cfg.duration_s <= c.tmax_s + 1e-9, (
        f"{name}: the 1.5 s injection window runs past the end of a "
        f"{c.epoch_s:.2f} s epoch, so part of the effect would fall outside it")


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("effect", EFFECTS)
def test_erp_deflection_lands_inside_the_epoch(name, effect):
    c = corpora.get(name)
    cfg = c.injection_config(0.4, effect=effect)
    assert c.tmin_s <= cfg.erp_peak_time() <= c.tmax_s


@pytest.mark.parametrize("name", ALL)
def test_every_corpus_has_a_montage_and_a_central_roi(name):
    c = corpora.get(name)
    ch = c.ch_names()
    _, info = resolve_positions(ch, on_missing="zero")
    assert info["n_placed"] >= 0.9 * len(ch)
    roi = central_roi_indices(ch)
    assert 15 <= len(roi) <= 50, f"{name}: central ROI is {len(roi)} channels"
    assert max(roi) < len(ch)


@pytest.mark.parametrize("name", ALL)
def test_registry_matches_the_cache_manifest(name):
    """Trial count and class count come from the cache, not from memory."""
    c = corpora.get(name)
    man = Path.home() / "eeg_cache" / c.cache / "manifest.json"
    if not man.exists():
        pytest.skip(f"{c.cache} is not built on this machine")
    j = json.loads(man.read_text(encoding="utf-8"))
    assert j["n_trials"] == c.n_trials
    assert len(j["class_names"]) == c.n_classes
    assert list(j["window_sec"]) == pytest.approx([c.tmin_s, c.tmax_s])


@pytest.mark.parametrize("name", ALL)
def test_epoch_fraction_is_reported_and_plausible(name):
    """The 1.5 s window covers a different share of each corpus's epoch, which
    is a real confound in any cross-corpus comparison and must stay visible."""
    c = corpora.get(name)
    assert 0.2 < c.epoch_fraction_covered <= 1.0


def test_unknown_corpus_raises():
    with pytest.raises(KeyError, match="unknown corpus"):
        corpora.get("ds006104")


def test_the_three_corpora_are_genuinely_different_instruments():
    """If two corpora agreed on everything, one of them is misdescribed."""
    cs = [corpora.get(n) for n in ALL]
    assert len({c.n_classes for c in cs}) == len(cs)
    assert len({c.cache for c in cs}) == len(cs)
    assert len({round(c.epoch_s, 3) for c in cs}) == len(cs)
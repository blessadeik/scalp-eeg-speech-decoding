"""
The KaraOne pre-imagery cache must take its windows from the right place.

The historical "spoken" caches took each window from speaking_inds[2i], whose
even/odd alternation breaks in MM15, MM16 and MM20 (docs/DATASETS.md 2.1). The
rebuild anchors each window on the end of rest (clearing_inds[i][1]) instead.
These tests pin the three properties that make that rebuild trustworthy:

  * windows start at the end of rest, one per trial, carrying THAT trial's
    prompt -- never a neighbour's;
  * a trial whose rest-to-imagery gap is shorter than the window is dropped,
    so no window ever reaches into imagery;
  * the BIDS export's imagery events must coincide sample-for-sample with
    thinking_inds, or the build refuses: that equality is what proves the
    export and epoch_inds.mat share a time base.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.build_karaone_preimagery_cache as pc  # noqa: E402

SF = 1000.0


def _trials(gaps_s, prompts):
    """Synthetic clearing/thinking segments with the given rest-to-imagery gaps."""
    clearing, thinking, t = [], [], 10_000
    for g in gaps_s:
        clearing.append((t, t + 5000))
        thinking.append((t + 5000 + int(round(g * SF)), t + 5000 + int(round(g * SF)) + 5000))
        t = thinking[-1][1] + 2500
    return clearing, thinking, list(prompts)


def test_windows_start_at_end_of_rest_with_own_prompt():
    c, th, p = _trials([2.05, 2.03, 2.07], ["/iy/", "pat", "/m/"])
    kept, dropped = pc.preimagery_windows(c, th, p, SF, window_s=2.0)
    assert dropped == []
    assert [k.onset_sample for k in kept] == [seg[1] for seg in c]
    assert [k.prompt for k in kept] == p
    assert [k.trial for k in kept] == [0, 1, 2]


def test_short_gap_is_dropped_not_truncated():
    c, th, p = _trials([2.05, 1.95, 2.01], ["/iy/", "pat", "/m/"])
    kept, dropped = pc.preimagery_windows(c, th, p, SF, window_s=2.0)
    assert [k.trial for k in kept] == [0, 2]
    assert dropped == [1]


def test_rest_ending_after_imagery_starts_raises():
    c, th, p = _trials([2.05], ["/iy/"])
    c[0] = (c[0][0], th[0][0] + 5)
    with pytest.raises(ValueError):
        pc.preimagery_windows(c, th, p, SF, window_s=2.0)


def test_alignment_check_passes_on_exact_match():
    c, th, p = _trials([2.05, 2.03], ["/iy/", "pat"])
    imag = [(seg[0], f"imagined/{lab}") for seg, lab in zip(th, p)]
    pc.assert_bids_alignment(imag, th, p)


@pytest.mark.parametrize("break_it", ["shift", "label", "count"])
def test_alignment_check_refuses_any_mismatch(break_it):
    c, th, p = _trials([2.05, 2.03], ["/iy/", "pat"])
    imag = [(seg[0], f"imagined/{lab}") for seg, lab in zip(th, p)]
    if break_it == "shift":
        imag[1] = (imag[1][0] + 1, imag[1][1])
    elif break_it == "label":
        imag[0] = (imag[0][0], "imagined//m/")
    else:
        imag = imag[:1]
    with pytest.raises(RuntimeError):
        pc.assert_bids_alignment(imag, th, p)


def test_cache_key_is_distinct_from_the_spoken_caches():
    k = pc.cache_key("phonemes", 0.0, 2.0, 128.0, 1.0, 45.0)
    assert k == "karaone_preimagery_phonemes_t0.0-2.0_128.0hz_1.0-45.0"
    assert "spoken" not in k

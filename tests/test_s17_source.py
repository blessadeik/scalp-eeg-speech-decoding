"""
The S17 battery can run on the clean pre-imagery caches without touching the
historical run.

`--source spoken` (the default) must keep every historical cache key, task
name and output file exactly as they were, so the 19 August record stays
reproducible; `--source preimagery` must point every cell at the rebuilt
caches and write somewhere else.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.s17_spoken_validation as s17  # noqa: E402


def test_default_source_is_the_historical_one():
    s17.set_source("spoken")
    assert s17.CACHE == "karaone_spoken_phonemes_t0.0-2.0_128.0hz_1.0-45.0"
    assert s17.CACHE_WIDE == "karaone_spoken_phonemes_t-1.5-3.5_128.0hz_1.0-45.0"
    assert s17.CACHE_V4 == "karaone_spoken_phonemes_t0.0-2.0_512.0hz_1.0-200.0"
    assert s17.TASK_PREFIX == "S17"
    assert s17.default_out("bandpower") == "result_logs/s17_cells.json"


def test_eegnet_shuffle_checkpoint_is_per_cell_protocol_and_source():
    """A relaunch must resume its OWN null, never another cell's (2026-10-06:
    three 20-draw EEGNet controls were lost when their windows were closed)."""
    import argparse
    args = s17.eegnet_args("loso")
    try:
        s17.set_source("preimagery")
        p1, f1 = s17.shuffle_checkpoint("v1_8-13", "loso", args, "sha", "cpu")
        p1b, f1b = s17.shuffle_checkpoint("v1_8-13", "loso", args, "sha", "cpu")
        p2, _ = s17.shuffle_checkpoint("v2_speech_motor", "loso", args, "sha", "cpu")
        p3, _ = s17.shuffle_checkpoint("v1_8-13", "within_subject",
                                       s17.eegnet_args("within_subject"), "sha", "cpu")
        s17.set_source("spoken")
        p4, _ = s17.shuffle_checkpoint("v1_8-13", "loso", args, "sha", "cpu")
    finally:
        s17.set_source("spoken")
    assert (p1, f1) == (p1b, f1b)                      # stable: a relaunch finds it
    assert len({p1, p2, p3, p4}) == 4                  # never shared
    assert p1.parent == s17.SHUFFLE_CKPT_DIR
    assert p1.name.startswith("s17_preimagery_v1_8-13_loso_")


def test_preimagery_source_switches_every_cache_and_output():
    try:
        s17.set_source("preimagery")
        for k in (s17.CACHE, s17.CACHE_WIDE, s17.CACHE_V4):
            assert k.startswith("karaone_preimagery_phonemes_")
        assert s17.CACHE_V4.endswith("_512.0hz_1.0-200.0")
        assert s17.TASK_PREFIX == "S17pre"
        assert "preimagery" in s17.default_out("eegnet")
        assert s17.default_out("eegnet") != s17.default_out("bandpower")
    finally:
        s17.set_source("spoken")

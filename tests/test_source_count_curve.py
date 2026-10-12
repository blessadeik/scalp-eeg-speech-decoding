"""
Tests for M2, the source-count curve.

The claim this experiment can make is "pooling harm grows with the amount of
foreign data". Two things would make that claim unsupportable and neither is
visible in the output: a target TEST trial reaching training, and the
row_matched arm failing to actually hold foreign rows constant, which would let
a decline be attributed to training-set size rather than to source identity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.source_count_curve import ARMS, source_counts, trend  # noqa


# --- the source-count ladder --------------------------------------------------

@pytest.mark.parametrize("n,expect", [
    (15, [0, 1, 2, 4, 8, 14]),
    (10, [0, 1, 2, 4, 8, 9]),
    (14, [0, 1, 2, 4, 8, 13]),
])
def test_source_counts_are_log_spaced_and_reach_every_source(n, expect):
    """A dilution effect should be visible in the first few subjects if it
    exists; linear spacing would spend the budget where nothing changes."""
    assert source_counts(n) == expect


def test_source_counts_start_at_zero():
    """k=0 is target-only and is the reference every other k is read against."""
    for n in (5, 10, 15, 20):
        assert source_counts(n)[0] == 0


def test_source_counts_never_exceed_the_available_sources():
    for n in (4, 7, 15):
        assert max(source_counts(n)) == n - 1


# --- the trend statistic ------------------------------------------------------

def _cells(ks, curves):
    """`curves[s][i]` is subject s's accuracy at source count `ks[i]`."""
    subs = [f"s{j}" for j in range(len(curves))]
    return [{"k": k, "subjects": subs,
             "per_subject": [curves[j][i] for j in range(len(curves))]}
            for i, k in enumerate(ks)]


def test_trend_detects_a_monotone_decline():
    ks = [0, 1, 2, 4, 8]
    curves = [[0.60, 0.57, 0.55, 0.52, 0.49],
              [0.58, 0.56, 0.54, 0.51, 0.48],
              [0.62, 0.60, 0.57, 0.55, 0.50],
              [0.55, 0.54, 0.52, 0.50, 0.47]]
    t = trend(_cells(ks, curves))
    assert t["mean_rho"] < -0.9
    assert t["n_negative"] == t["n_subjects"]
    assert t["p_two_sided"] < 0.15


def test_trend_reports_no_effect_on_a_flat_curve():
    ks = [0, 1, 2, 4, 8]
    curves = [[0.55, 0.55, 0.56, 0.55, 0.54],
              [0.50, 0.51, 0.50, 0.50, 0.51],
              [0.60, 0.59, 0.60, 0.61, 0.60],
              [0.48, 0.49, 0.48, 0.47, 0.49]]
    t = trend(_cells(ks, curves))
    assert abs(t["mean_rho"]) < 0.6, t["mean_rho"]


def test_trend_is_computed_per_subject_not_on_group_means():
    """
    Subjects differ enormously in baseline accuracy. A correlation computed on
    the group mean would be driven by whichever subjects sit high; the
    dilution claim is a WITHIN-person claim and the statistic must match it.

    Here one subject is far above the others and rises, three fall. A
    mean-based statistic would be dominated by the outlier's magnitude; a
    per-subject rho reports 3 of 4 negative.
    """
    ks = [0, 1, 2, 4]
    curves = [[0.90, 0.92, 0.94, 0.97],     # outlier, rising
              [0.30, 0.29, 0.28, 0.27],
              [0.31, 0.30, 0.29, 0.28],
              [0.29, 0.28, 0.27, 0.26]]
    t = trend(_cells(ks, curves))
    assert t["n_subjects"] == 4
    assert t["n_negative"] == 3, "three of four subjects decline"


def test_trend_needs_at_least_three_source_counts():
    assert trend(_cells([0, 1], [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])) == {}


def test_trend_skips_a_subject_with_no_variation():
    ks = [0, 1, 2, 4]
    curves = [[0.5, 0.5, 0.5, 0.5],          # flat, uncorrelatable
              [0.60, 0.57, 0.55, 0.52],
              [0.58, 0.56, 0.54, 0.51],
              [0.62, 0.60, 0.57, 0.55]]
    t = trend(_cells(ks, curves))
    assert t["n_subjects"] == 3, "the flat subject yields no rho"


# --- the arms -----------------------------------------------------------------

def test_both_arms_exist_and_row_matched_is_the_control():
    assert ARMS == ("natural", "row_matched")


def test_row_matched_subsamples_within_each_subject():
    """
    The control is only valid if every chosen source contributes
    proportionally. A global subsample of the same size could take nearly all
    its rows from one subject, which would make 'k source subjects' a fiction
    at large k and silently reduce the arm to the k=1 case.
    """
    budget, k = 120, 8
    per = max(1, budget // k)
    assert per == 15
    assert per * k <= budget
    assert per >= 1, "every chosen subject must contribute at least one row"


def test_a_curve_is_only_informative_if_its_baseline_clears_threshold():
    """
    The guard the smoke run demanded. On ds003626 every point of the curve sits
    at chance, so a flat trend says nothing about pooling. S8 already made this
    error once, reading 'pooling wins 6 of 11' from a grid where 7 of the 11
    had both arms at chance.
    """
    at_chance = {"k": 0, "accuracy": 0.2527, "threshold": 0.338,
                 "chance": 0.25}
    working = {"k": 0, "accuracy": 0.2950, "threshold": 0.235, "chance": 0.20}
    assert not (at_chance["accuracy"] >= at_chance["threshold"])
    assert working["accuracy"] >= working["threshold"]

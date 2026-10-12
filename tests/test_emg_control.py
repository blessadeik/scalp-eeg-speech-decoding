"""
The load-bearing test for S2 C8d.

C8d applies the ds003626 authors' EMG rejection criterion to the PRONOUNCED
condition, which they excluded from it. The resulting cond0 flag rate is only
meaningful if our reimplementation IS their criterion. The only way to know
that is to run it where they did run it — cond1 and cond2 — and require an
exact match against the flags shipped in report.pkl.

If this test fails, no number produced by C8d may be quoted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.emg_control import (  # noqa: E402
    DEFAULT_DERIV, PRONOUNCED_ID, calculate_power_windowed,
    compute_session_emg, run_emg_control,
)

CACHE = Path.home() / "eeg_cache" / "emg_control_recompute.npz"


def _has_derivatives() -> bool:
    return (DEFAULT_DERIV / "sub-01" / "ses-01" /
            "sub-01_ses-01_exg-epo.fif").exists()


requires_data = pytest.mark.skipif(
    not _has_derivatives(), reason="ds003626 derivatives not present locally")


# ── the port itself ─────────────────────────────────────────────────────────

def test_power_windowed_matches_reference_semantics():
    """
    The authors' loop tests `final_sample <= last_sample` before recomputing
    `final_sample`, so the number of windows is fixed by that ordering. A
    'tidier' rewrite changes the window count and therefore the mean energy.
    """
    fc = 256
    x = np.ones(fc * 5)
    m, sd = calculate_power_windowed(x, fc, window_len=0.5, window_step=0.05,
                                     t_min=1.0, t_max=3.5)
    # constant signal -> every window has unit energy regardless of count
    assert m == pytest.approx(1.0)
    assert sd == pytest.approx(0.0)

    # energy is mean-square, not sum: scaling the signal by k scales power k^2
    m2, _ = calculate_power_windowed(3.0 * x, fc, t_min=1.0, t_max=3.5)
    assert m2 == pytest.approx(9.0)


def test_power_windowed_indexes_samples_not_epoch_time():
    """
    t_min is a raw sample offset, not a time relative to the epoch's tmin.
    This is the subtlety that makes the authors' EMG window 0.5-3.0 s in epoch
    time rather than 1.0-3.5 s. Pin it, because 'fixing' it would silently
    break the reproduction below.
    """
    fc = 100
    x = np.zeros(1000)
    x[100:150] = 1.0          # samples 100-149 == t_min*fc for t_min=1.0
    m, _ = calculate_power_windowed(x, fc, window_len=0.5, window_step=0.05,
                                    t_min=1.0, t_max=1.0)
    assert m > 0, "window must start at sample round(t_min*fc)"

    y = np.zeros(1000)
    y[0:50] = 1.0             # epoch-time start, if tmin were honoured
    m2, _ = calculate_power_windowed(y, fc, window_len=0.5, window_step=0.05,
                                     t_min=1.0, t_max=1.0)
    assert m2 == 0.0


# ── the reproduction ────────────────────────────────────────────────────────

@requires_data
def test_single_session_reproduces_author_flags():
    """Fast smoke version of the full check, on one session."""
    s = compute_session_emg(DEFAULT_DERIV, "sub-01", "ses-01")
    assert s.n_epochs == 200
    np.testing.assert_array_equal(s.our_flags_non_pronounced, s.author_flags)


@requires_data
def test_full_reproduction_exact_and_cond0_unmeasured():
    """
    Every session, every trial. Three assertions:

      1. our criterion, with their cond0 exclusion applied, reproduces their
         shipped flags EXACTLY (this licenses C8d);
      2. their flags contain zero cond0 trials (the premise of C8d);
      3. our criterion, WITHOUT the exclusion, does flag cond0 trials — i.e.
         cond0 contamination was unmeasured, not absent.
    """
    res = run_emg_control(verbose=False)
    assert len(res.sessions) == 30, f"expected 30 sessions, got {len(res.sessions)}"

    summary = res.validate_against_report(strict=True)
    assert summary["n_mismatch"] == 0
    assert summary["n_author_flags"] == 115, (
        f"expected the 115 flags established in S0-PRE-A, got "
        f"{summary['n_author_flags']}")
    assert summary["n_our_flags_non_pronounced"] == 115

    n_author_cond0 = sum(
        int((s.author_flags & (s.condition == PRONOUNCED_ID)).sum())
        for s in res.sessions)
    assert n_author_cond0 == 0, "premise of C8d violated: authors flagged cond0"

    rates = res.flag_rate_by_condition()
    assert rates[0]["n"] == 1128
    assert rates[1]["n"] == 2236
    assert rates[2]["n"] == 2276
    assert rates[0]["flagged"] > 0, (
        "our criterion flags no cond0 trial at all — that would mean overt "
        "speech produces no EXG7/EXG8 excursion, contradicting S0-PRE-A")


@requires_data
def test_flag_rate_ordering_pronounced_highest():
    """
    Overt speech must be the most EMG-contaminated condition. If it is not,
    either the criterion port is wrong or the condition relabel is.
    """
    res = _cached_result()
    rates = res.flag_rate_by_condition()
    assert rates[0]["rate"] > rates[1]["rate"]
    assert rates[0]["rate"] > rates[2]["rate"]


_CACHED = {}


def _cached_result():
    if "res" not in _CACHED:
        _CACHED["res"] = run_emg_control(verbose=False)
    return _CACHED["res"]

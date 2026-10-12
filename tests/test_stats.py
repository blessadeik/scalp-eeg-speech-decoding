"""Acceptance tests for src/eval/stats.py (stage S1).

The threshold values below are the hand-checked expectations from
docs/ANALYSIS_PLAN.md S1. They are EXACT-binomial values. The published
Combrisson & Jerbi lookup table (n=20, c=4 -> 0.40) comes from their normal
approximation and is deliberately NOT used as an acceptance test here.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from src.eval import stats


# --------------------------------------------------------------------------
# 1. Exact binomial significance threshold
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n,n_classes,expected",
    [
        (113, 4, 0.327),
        (50, 4, 0.380),
        (273, 2, 0.553),
        (1128, 4, 0.272),
    ],
)
def test_exact_threshold_reproduces_handcheck(n, n_classes, expected):
    """The four hand-checked values in the S1 prompt must reproduce exactly."""
    got = stats.binom_sig_threshold(n, n_classes)
    assert round(got, 3) == expected, f"n={n} c={n_classes}: {got:.4f} != {expected}"


def test_threshold_is_smallest_k_over_n_clearing_alpha():
    """Definition check: k/n is the threshold iff P(X>=k) <= alpha < P(X>=k-1)."""
    from scipy.stats import binom

    for n, c in [(20, 4), (113, 4), (50, 4), (273, 2), (1128, 4)]:
        thr = stats.binom_sig_threshold(n, c, alpha=0.05)
        k = round(thr * n)
        assert binom.sf(k - 1, n, 1.0 / c) <= 0.05
        assert binom.sf(k - 2, n, 1.0 / c) > 0.05


def test_threshold_is_above_chance_and_monotone_in_n():
    """More trials -> a lower accuracy suffices, and never below chance."""
    prev = 1.0
    for n in (20, 50, 113, 273, 1128, 4000):
        thr = stats.binom_sig_threshold(n, 4)
        assert thr > 0.25
        assert thr <= prev
        prev = thr


def test_exact_and_normal_approx_diverge_at_small_n_converge_at_large_n():
    """The reason the S1 prompt mandates exact: the estimators disagree at small n.

    gnaw-vs-knew is n=25 per held-out subject, which is exactly this regime.
    """
    small_gap = abs(stats.binom_sig_threshold(25, 2) - stats.normal_approx_threshold(25, 2))
    large_gap = abs(stats.binom_sig_threshold(4000, 2) - stats.normal_approx_threshold(4000, 2))
    assert small_gap > large_gap
    assert large_gap < 0.01


def test_normal_approx_reproduces_published_binary_lookup():
    """C&J's published n=20, c=2 -> 0.70 comes from the normal approximation."""
    assert stats.normal_approx_threshold(20, 2, discretize=True) == pytest.approx(0.70)
    # ... and the exact binomial does NOT agree at that n. This is the whole point.
    assert stats.binom_sig_threshold(20, 2) == pytest.approx(0.75)
    assert stats.binom_sig_threshold(20, 4) == pytest.approx(0.45)


def test_threshold_rejects_bad_input():
    for bad in [(0, 4), (-1, 4), (10, 1), (10, 0)]:
        with pytest.raises(ValueError):
            stats.binom_sig_threshold(*bad)


# --------------------------------------------------------------------------
# 2. Per-subject exact binomial p
# --------------------------------------------------------------------------

def test_per_subject_p_one_sided_exact():
    # At chance, p should be large; well above chance, small.
    assert stats.per_subject_binomial_p(28, 113, 4) > 0.4
    assert stats.per_subject_binomial_p(45, 113, 4) < 0.01
    # p at exactly the threshold accuracy must be <= alpha
    thr = stats.binom_sig_threshold(113, 4)
    assert stats.per_subject_binomial_p(round(thr * 113), 113, 4) <= 0.05


def test_per_subject_p_accepts_accuracy_or_count():
    assert stats.per_subject_binomial_p(0.33, 113, 4) == pytest.approx(
        stats.per_subject_binomial_p(round(0.33 * 113), 113, 4)
    )


# --------------------------------------------------------------------------
# 3. Group-level test
# --------------------------------------------------------------------------

INNER_LOSO = [0.33, 0.33, 0.26, 0.22, 0.26, 0.30, 0.25, 0.29, 0.24, 0.22]


def test_group_test_reproduces_inner_loso_wilcoxon():
    """S1 acceptance: this vector must give one-sided Wilcoxon p ~= 0.10."""
    res = stats.group_test(INNER_LOSO, chance=0.25)
    assert res["wilcoxon_p"] == pytest.approx(0.1016, abs=5e-4)
    assert res["n"] == 10
    assert res["mean"] == pytest.approx(np.mean(INNER_LOSO))


def test_two_of_ten_subjects_clear_their_own_threshold():
    """S1 acceptance: 2/10 above threshold, at the per-subject n of 113."""
    thr = stats.binom_sig_threshold(113, 4)
    assert sum(a > thr for a in INNER_LOSO) == 2


def test_group_test_ci_brackets_the_mean():
    res = stats.group_test(INNER_LOSO, chance=0.25)
    assert res["ci95_lo"] < res["mean"] < res["ci95_hi"]
    assert res["ci_method"].startswith("BCa")


def test_group_test_detects_a_real_effect():
    accs = [0.60, 0.58, 0.71, 0.55, 0.63, 0.66, 0.59, 0.62]
    res = stats.group_test(accs, chance=0.50)
    assert res["wilcoxon_p"] < 0.01
    assert res["ttest_p"] < 0.01
    assert res["ci95_lo"] > 0.50


def test_group_test_is_one_sided_below_chance_is_not_significant():
    accs = [0.10, 0.12, 0.09, 0.15, 0.11, 0.08]
    res = stats.group_test(accs, chance=0.25)
    assert res["wilcoxon_p"] > 0.9


def test_group_test_degenerate_inputs_do_not_raise():
    res = stats.group_test([0.25], chance=0.25)
    assert math.isnan(res["wilcoxon_p"])
    res = stats.group_test([0.25] * 6, chance=0.25)
    assert res["wilcoxon_p"] >= 0.5


# --------------------------------------------------------------------------
# 5. Benjamini-Hochberg
# --------------------------------------------------------------------------

def test_fdr_bh_matches_hand_checked_step_up():
    """BH step-up: reject the largest i with p_(i) <= i*alpha/m, and all below it.

    Hand-check for m=10, alpha=0.05: critical values are 0.005, 0.010, 0.015, ...
    so 0.001 and 0.008 clear theirs and 0.039 > 0.015 does not. Two rejections.
    This is the cell that matters — an off-by-one here would silently inflate
    the contrast battery's hit rate.
    """
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    rejected, p_adj = stats.fdr_bh(p, alpha=0.05)
    assert list(map(bool, rejected)) == [True, True] + [False] * 8
    assert all(a >= b for a, b in zip(p_adj, p))  # adjusted p never below raw p
    assert all(a <= b for a, b in zip(p_adj, p_adj[1:]))  # monotone in sorted order


def test_fdr_bh_order_is_preserved():
    """Adjusted p must come back aligned to the INPUT order, not sorted order."""
    p = [0.9, 0.001, 0.5, 0.008]
    rejected, p_adj = stats.fdr_bh(p, alpha=0.05)
    assert list(map(bool, rejected)) == [False, True, False, True]
    assert p_adj[1] < p_adj[0]


def test_fdr_bh_is_less_conservative_than_bonferroni():
    p = [0.01] * 5
    rejected, p_adj = stats.fdr_bh(p, alpha=0.05)
    assert rejected.all()
    assert (p_adj < 0.05).all()


def test_fdr_bh_all_null():
    rejected, _ = stats.fdr_bh([0.4, 0.6, 0.8, 0.99], alpha=0.05)
    assert not rejected.any()


# --------------------------------------------------------------------------
# 7. summarize_run against the real logged runs
# --------------------------------------------------------------------------

def _load(run_id):
    from src.eval.stats import LOG_ROOT

    return json.loads((LOG_ROOT / "runs" / f"{run_id}.json").read_text())


def test_summarize_run_on_a_legacy_schema_run():
    """Runs predating S0 carry no top-level accuracy; it must come from folds."""
    s = stats.summarize_run(_load("20260727_145403_eegnet_inner_speech_LOSO"))
    assert s["n_subjects"] == 10
    assert s["n_test"] == 1128
    assert s["accuracy"] == pytest.approx(0.2444, abs=1e-3)
    assert s["chance"] == 0.25
    assert s["sig_thr_pooled"] == pytest.approx(0.2722, abs=1e-3)
    assert s["n_above_thr"] == 0
    assert s["accuracy"] < s["sig_thr_pooled"]  # at chance, and must be reported so


def test_summarize_run_resolves_the_corrected_condition():
    """cond0 is PRONOUNCED (S0-PRE-A). The stored task string must not be trusted."""
    s = stats.summarize_run(_load("20260727_153100_eegnet_inner_speech_within-subject-5fold"))
    assert s["condition"] == "pronounced"
    s = stats.summarize_run(_load("20260728_213209_eegnet_inner_speech_within-subject-5fold"))
    assert s["condition"] == "inner"


def test_summarize_run_on_the_new_provenance_schema():
    s = stats.summarize_run(_load("20260731_081315_eegnet_inner_speech_LOSO"))
    assert s["n_test"] == 1128
    assert s["split_hash"]
    assert s["accuracy"] == pytest.approx(0.2444, abs=1e-3)


def test_subject_exactly_on_the_threshold_counts_as_significant():
    """The threshold IS the smallest accuracy whose p <= alpha, so == clears it.

    Regression: sub-05 of the overt within-subject positive control scored
    exactly 39/120 = 0.325 against a threshold of 0.325. A strict > dropped it
    and reported 5/10 where RESCUE_PLAN_v2 section 2 records 6/10.
    """
    s = stats.summarize_run(_load("20260727_153100_eegnet_inner_speech_within-subject-5fold"))
    assert s["n_above_thr"] == 6
    assert s["accuracy"] == pytest.approx(0.3422, abs=1e-3)
    assert s["wilcoxon_p"] == pytest.approx(0.002, abs=5e-4)


def test_shuffle_control_is_identified_by_task_not_notes():
    """A real run whose NOTES mention shuffle machinery is not a shuffle draw."""
    real = _load("20260731_081553_eegnet_karaone_LOSO")
    assert "shuffle" in real["notes"].lower()          # notes mention it...
    assert not stats.is_shuffle_control(stats.summarize_run(real))  # ...but it is a real run
    sanity = stats.summarize_run(_load("20260721_111305_eegnet_inner_speech_LOSO"))
    assert stats.is_shuffle_control(sanity)


def test_shuffle_control_above_threshold_is_not_worded_as_a_finding():
    """A shuffle draw clearing its line must never read like a positive result."""
    s = stats.summarize_run(_load("20260721_111305_eegnet_inner_speech_LOSO"))
    assert s["accuracy"] > s["sig_thr_pooled"]     # 0.280 vs 0.272
    assert "shuffle control" in s["verdict"].lower()
    assert not s["verdict"].startswith("above chance")


def test_invalid_run_reports_its_logged_reason():
    s = stats.summarize_run(_load("20260731_081553_eegnet_karaone_LOSO"))
    assert s["verdict"].startswith("INVALID")
    assert s["invalid_reason"]


def test_summarize_run_emits_every_required_column():
    """S1 requires n, chance, threshold, #above, group test, and a CI on every row."""
    required = {
        "run_id", "accuracy", "macro_f1", "n_test", "chance", "sig_thr_pooled",
        "sig_thr_per_subject", "n_above_thr", "n_subjects", "wilcoxon_p",
        "ci95_lo", "ci95_hi",
    }
    s = stats.summarize_run(_load("20260728_152259_eegnet_karaone_route_b_LOSO"))
    assert required <= set(s)
    assert all(s[k] is not None for k in required)


def test_route_b_clears_threshold_in_every_subject():
    """The one strong result: it must be reported as clearing, not hedged away."""
    s = stats.summarize_run(_load("20260728_215905_riemann_karaone_route_b_LOSO"))
    assert s["n_above_thr"] == s["n_subjects"] == 14
    assert s["wilcoxon_p"] < 0.001


def test_per_subject_flags_agree_with_the_count_on_every_run():
    """The bolded subjects and the #>thr column must never disagree.

    Fold sizes differ (100-120 trials per ds003626 subject), so judging the
    per-subject list against a single median threshold silently disagreed with
    the count that uses each fold's own n.
    """
    for _p, run in stats.load_runs():
        s = stats.summarize_run(run)
        if s["n_above_thr"] is None:
            continue
        assert sum(stats.subject_clears_threshold(s)) == s["n_above_thr"], s["run_id"]


def test_markdown_row_has_no_empty_cells():
    row = stats.summarize_run_markdown(_load("20260727_155436_eegnet_karaone_LOSO"))
    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    assert len(cells) >= 12
    assert all(cells), "a blank cell means a field failed to resolve"


# --------------------------------------------------------------------------
# 4 & 6. Deferred functions must fail loudly, never silently return a wrong number
# --------------------------------------------------------------------------

def test_permutation_null_runs_a_small_null():
    rng = np.random.default_rng(0)

    def run_fn(seed):
        return float(rng.random() * 0.1 + 0.20)

    res = stats.permutation_null(run_fn, n_perm=50, seed=1, observed=0.60)
    assert len(res["null"]) == 50
    assert res["p"] < 0.05
    assert res["pct95"] < 0.60


def test_cluster_permutation_1d_finds_a_planted_cluster():
    rng = np.random.default_rng(0)
    n_subj, n_times = 12, 40
    x = 0.5 + rng.normal(0, 0.03, size=(n_subj, n_times))
    x[:, 15:25] += 0.12  # planted sustained effect
    res = stats.cluster_permutation_1d(x, chance=0.5, n_perm=500, seed=0)
    assert res["clusters"], "planted cluster was not detected"
    best = min(res["clusters"], key=lambda c: c["p"])
    assert best["p"] < 0.05
    assert best["start"] <= 17 and best["stop"] >= 22


def test_cluster_permutation_1d_finds_nothing_in_noise():
    rng = np.random.default_rng(1)
    x = 0.5 + rng.normal(0, 0.03, size=(12, 40))
    res = stats.cluster_permutation_1d(x, chance=0.5, n_perm=500, seed=0)
    assert all(c["p"] > 0.05 for c in res["clusters"])

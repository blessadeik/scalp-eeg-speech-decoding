"""
Paired within-subject tests, for comparisons where each subject supplies both
conditions.

Why this exists separately from `group_test`
--------------------------------------------
`src/eval/stats.group_test` asks "is this decoder above chance?" — one accuracy
per subject, tested against 1/n_classes. That is the right question for a
headline result and the wrong one for S2 control C8d.

C8d compares the same subjects decoded twice: once on their EMG-cleanest
trials, once on their EMG-dirtiest, with matched n, matched class balance and
matched subjects. The scientific claim is about the DIFFERENCE — "does removing
muscle artifact cost accuracy?" — and each subject is their own control. Testing
each half against chance separately throws away the pairing and answers a
question nobody asked; worse, halving n raises each half's own binomial
threshold to ~0.35-0.37, so both halves can sit below their thresholds while
differing from each other by a mile, or not at all.

The exact test
--------------
Under the null "the EMG split carries no information", the sign of each
subject's difference is exchangeable: subject i was equally likely to show
+d_i as -d_i. With 10 subjects there are 2^10 = 1024 sign assignments, so the
permutation distribution can be enumerated EXHAUSTIVELY rather than sampled.
The p-value is then exact, not an estimate, and it costs milliseconds — which
is why the 200-draw pipeline-level null (~66 h at ~20 min per draw on this
hardware) is not merely infeasible here but unnecessary: it answers the
above-chance question, not the paired one.

Two-sided by default. Both directions are findings: dirty > clean indicts the
decoder as reading muscle, clean > dirty would be a genuine surprise demanding
its own explanation. That is the opposite of the one-sided convention in
`group_test`, where a below-chance decoder is not a claim anyone would make.

Reference for the exchangeability argument: Ernst (2004), Permutation Methods:
A Basis for Exact Inference, Statist. Sci. 19(4):676-685.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.stats import wilcoxon

from src.eval.stats import DEFAULT_ALPHA, _bca_ci

MAX_EXHAUSTIVE = 20          # 2^20 = ~1e6 sign vectors; beyond this, sample


def sign_flip_test(
    diffs: Sequence[float],
    n_perm: int = 100_000,
    seed: int = 42,
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    """Exact sign-flip permutation test on paired differences.

    Enumerates all 2^n sign assignments when n <= MAX_EXHAUSTIVE, so the
    p-value is exact; falls back to Monte Carlo sampling above that. The
    returned dict always records which was used and how many assignments were
    evaluated, because "exact" is a claim that has to be checkable.

    The test statistic is the mean difference. p is computed with the standard
    +1 correction, which keeps it strictly positive and the test valid.
    """
    d = np.asarray(list(diffs), dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        raise ValueError("no finite paired differences")

    obs = float(d.mean())
    exhaustive = n <= MAX_EXHAUSTIVE

    if exhaustive:
        signs = np.array(list(product((1.0, -1.0), repeat=n)))   # (2^n, n)
        null = signs @ d / n
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((1.0, -1.0), size=(n_perm, n))
        null = signs @ d / n

    if alternative == "two-sided":
        hits = int(np.sum(np.abs(null) >= abs(obs) - 1e-15))
    elif alternative == "greater":
        hits = int(np.sum(null >= obs - 1e-15))
    elif alternative == "less":
        hits = int(np.sum(null <= obs + 1e-15))
    else:
        raise ValueError(f"bad alternative {alternative!r}")

    n_assign = int(null.size)
    # Exhaustive enumeration already contains the observed assignment, so the
    # ratio is exact as it stands. The +1 correction applies to sampling only.
    p = hits / n_assign if exhaustive else (hits + 1) / (n_assign + 1)

    return {
        "n": int(n),
        "mean_diff": obs,
        "p": float(p),
        "exhaustive": bool(exhaustive),
        "n_assignments": n_assign,
        "alternative": alternative,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=0)),
        "null_q025": float(np.quantile(null, 0.025)),
        "null_q975": float(np.quantile(null, 0.975)),
    }


def paired_comparison(
    a: Sequence[float],
    b: Sequence[float],
    labels: Sequence[str] = ("a", "b"),
    alpha: float = DEFAULT_ALPHA,
    n_boot: int = 10_000,
    seed: int = 42,
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    """Full paired comparison of two within-subject accuracy vectors.

    Returns the exact sign-flip p, a paired Wilcoxon signed-rank p, the mean
    difference with a BCa bootstrap CI, and the per-subject differences. `a`
    and `b` must be aligned subject-for-subject; this raises if they are not
    the same length, because a silent zip() truncation would compare different
    subjects and still produce a p-value.
    """
    x = np.asarray(list(a), dtype=float)
    y = np.asarray(list(b), dtype=float)
    if x.shape != y.shape:
        raise ValueError(
            f"paired vectors must align subject-for-subject: "
            f"{labels[0]} has {x.shape}, {labels[1]} has {y.shape}")

    d = x - y
    out: Dict[str, Any] = {
        "labels": list(labels),
        "n": int(d.size),
        f"mean_{labels[0]}": float(x.mean()),
        f"mean_{labels[1]}": float(y.mean()),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "per_subject_diff": [float(v) for v in d],
        "n_positive": int((d > 0).sum()),
        "n_negative": int((d < 0).sum()),
        "n_zero": int((d == 0).sum()),
    }

    out["sign_flip"] = sign_flip_test(d, seed=seed, alternative=alternative)

    if d.size >= 3 and not np.allclose(d, 0):
        try:
            out["wilcoxon_p"] = float(
                wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)
        except ValueError:
            out["wilcoxon_p"] = float("nan")
    else:
        out["wilcoxon_p"] = 1.0 if d.size >= 3 else float("nan")

    lo, hi, method = _bca_ci(d, alpha=alpha, n_boot=n_boot, seed=seed)
    out["diff_ci95_lo"], out["diff_ci95_hi"], out["ci_method"] = lo, hi, method
    return out


def equivalence_note(res: Dict[str, Any], rope: float = 0.02) -> str:
    """
    One line on what the CI supports, including the null case.

    A non-significant paired test is not by itself evidence of no effect. When
    the whole CI on the difference lies inside +/- `rope` (a region of
    practical equivalence, default 2 accuracy points), the data actively
    support "no meaningful difference" rather than merely failing to reject.
    Anything wider is genuinely inconclusive and must be described that way.
    """
    lo, hi = res["diff_ci95_lo"], res["diff_ci95_hi"]
    a, b = res["labels"]
    if res["sign_flip"]["p"] < 0.05:
        direction = f"{a} > {b}" if res["mean_diff"] > 0 else f"{b} > {a}"
        return (f"difference is significant ({direction}, "
                f"{res['mean_diff']:+.4f}, 95% CI [{lo:.4f}, {hi:.4f}])")
    if lo > -rope and hi < rope:
        return (f"no difference, and the 95% CI [{lo:.4f}, {hi:.4f}] excludes "
                f"any effect larger than {rope:.2f} — this supports equivalence, "
                f"not merely absence of evidence")
    return (f"no significant difference, but the 95% CI [{lo:.4f}, {hi:.4f}] "
            f"is too wide to claim equivalence — inconclusive")

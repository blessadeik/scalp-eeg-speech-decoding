"""Significance statistics for decoding results (stage S1).

Every number this project reports must carry, per PROTOCOL.md invariant 6:
n, chance, a binomial significance threshold, a group-level test across
subjects, and a 95% CI. This module is the single implementation of all five.

THE ESTIMATOR RULE — READ BEFORE CHANGING ANYTHING HERE
------------------------------------------------------
We report the EXACT binomial threshold everywhere. Combrisson & Jerbi's
published lookup table (n=20, 4 classes -> 40%; n=20, 2 classes -> 70%) is
computed from their NORMAL APPROXIMATION, which is anticonservative at small n:
the exact binomial gives 45% and 75% for those same cells. `normal_approx_
threshold` exists only to reproduce published tables for comparison. It must
never be used to decide whether one of our own results is significant.

This matters concretely: the S6 contrast battery introduces small-n tasks
(gnaw-vs-knew is n=25 per held-out subject) where the two estimators disagree
by several accuracy points, i.e. by more than the effects we are chasing.

References
----------
Combrisson & Jerbi (2015). Exceeding chance level by chance: the caveat of
    theoretical chance levels in brain signal classification and statistical
    assessment of decoding accuracy. J Neurosci Methods 250:126-136.
    doi:10.1016/j.jneumeth.2015.01.010
Maris & Oostenveld (2007). Nonparametric statistical testing of EEG- and
    MEG-data. J Neurosci Methods 164:177-190.
    doi:10.1016/j.jneumeth.2007.03.024
Benjamini & Hochberg (1995). Controlling the false discovery rate. J R Stat
    Soc B 57:289-300.
Efron (1987). Better bootstrap confidence intervals. JASA 82:171-185.
    (BCa interval used by `group_test`.)
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.stats import binom, norm, ttest_1samp, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_ROOT = PROJECT_ROOT / "result_logs"

DEFAULT_ALPHA = 0.05

# Tolerance for "accuracy meets its threshold". Both sides are k/n ratios, so
# exact equality usually holds, but never let a representation wobble decide
# whether a subject counts as significant.
_EPS = 1e-12


# ==========================================================================
# 1. Binomial significance thresholds
# ==========================================================================

def binom_sig_threshold(n: int, n_classes: int, alpha: float = DEFAULT_ALPHA) -> float:
    """Smallest accuracy significantly above chance, EXACT binomial.

    Returns the smallest k/n such that P(X >= k) <= alpha under
    X ~ Binomial(n, 1/n_classes) — i.e. the accuracy a decoder must EXCEED OR
    MEET for its result not to be attributable to chance at level alpha,
    one-sided.

    Combrisson & Jerbi (2015), J Neurosci Methods 250:126-136,
    doi:10.1016/j.jneumeth.2015.01.010. Their published table uses the normal
    approximation; see `normal_approx_threshold` and the module docstring.

    Hand-checked values (exact):
        n=113,  c=4 -> 0.327     one held-out ds003626 subject
        n=50,   c=4 -> 0.380     one held-out KaraOne subject
        n=273,  c=2 -> 0.553     one KaraOne subject, speech-vs-rest
        n=1128, c=4 -> 0.272     ds003626 pooled over all subjects
    """
    n = int(n)
    n_classes = int(n_classes)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    p_chance = 1.0 / n_classes
    # binom.sf(k-1, n, p) == P(X >= k). Smallest such k, then express as k/n.
    for k in range(1, n + 1):
        if binom.sf(k - 1, n, p_chance) <= alpha:
            return k / n
    return 1.0  # unreachable for alpha < 1, but never return something below chance


def normal_approx_threshold(
    n: int,
    n_classes: int,
    alpha: float = DEFAULT_ALPHA,
    discretize: bool = False,
) -> float:
    """Normal-approximation threshold — FOR REPRODUCING PUBLISHED TABLES ONLY.

        thr = p + z_(1-alpha) * sqrt(p (1-p) / n),    p = 1/n_classes

    This is the estimator behind the Combrisson & Jerbi (2015) lookup table.
    It is anticonservative at small n and MUST NOT be used to assess our own
    results — use `binom_sig_threshold`. With discretize=True the value is
    rounded up to the nearest attainable k/n, which is what recovers their
    published n=20, c=2 -> 0.70 cell.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")
    p = 1.0 / n_classes
    thr = p + norm.ppf(1.0 - alpha) * math.sqrt(p * (1.0 - p) / n)
    if discretize:
        thr = math.ceil(thr * n) / n
    return min(thr, 1.0)


# Kept as explicit aliases so call sites read unambiguously about which
# estimator they are asking for.
exact_threshold = binom_sig_threshold


# ==========================================================================
# 2. Per-subject exact binomial p-value
# ==========================================================================

def per_subject_binomial_p(correct: float, n: int, n_classes: int) -> float:
    """One-sided exact binomial p for a single subject's accuracy.

    P(X >= correct) under X ~ Binomial(n, 1/n_classes).

    `correct` is a count of correct trials. As a convenience it may also be
    given as an accuracy in [0, 1], in which case it is converted with
    round(accuracy * n) — a value of exactly 1 is read as one correct trial,
    not as 100% accuracy, so pass a count when n is small.
    """
    n = int(n)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")
    k = round(correct * n) if 0.0 < correct < 1.0 else round(correct)
    k = int(min(max(k, 0), n))
    return float(binom.sf(k - 1, n, 1.0 / n_classes))


# ==========================================================================
# 3. Group-level test across subjects
# ==========================================================================

def _bca_ci(
    x: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float, str]:
    """Bias-corrected and accelerated bootstrap CI on the mean (Efron 1987).

    Falls back to the percentile interval when the BCa correction is
    undefined (zero variance, or every bootstrap replicate on one side), and
    says so in the returned method string rather than silently substituting.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return (float("nan"), float("nan"), "undefined (n<2)")

    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(n_boot, n), replace=True).mean(axis=1)

    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    theta = x.mean()

    prop = float(np.mean(boot < theta))
    if prop <= 0.0 or prop >= 1.0:
        return (
            float(np.quantile(boot, lo_q)),
            float(np.quantile(boot, hi_q)),
            "percentile (BCa undefined: bias correction degenerate)",
        )
    z0 = norm.ppf(prop)

    # Jackknife acceleration.
    jack = np.array([np.delete(x, i).mean() for i in range(n)])
    dev = jack.mean() - jack
    denom = 6.0 * (np.sum(dev ** 2) ** 1.5)
    if denom == 0:
        return (
            float(np.quantile(boot, lo_q)),
            float(np.quantile(boot, hi_q)),
            "percentile (BCa undefined: zero jackknife variance)",
        )
    a = float(np.sum(dev ** 3) / denom)

    def adjust(q: float) -> float:
        z = norm.ppf(q)
        return float(norm.cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z))))

    return (
        float(np.quantile(boot, adjust(lo_q))),
        float(np.quantile(boot, adjust(hi_q))),
        f"BCa bootstrap, {n_boot} resamples",
    )


def group_test(
    subject_accs: Sequence[float],
    chance: float,
    alpha: float = DEFAULT_ALPHA,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Group-level test of per-subject accuracies against chance.

    Subjects are the unit of analysis, which is the correct level for a LOSO
    or within-subject design: pooling trials across subjects would treat
    within-subject trials as independent observations and inflate n.

    Returns one-sided (greater-than-chance) Wilcoxon signed-rank and
    one-sample t-test p-values, the mean, the median, and a BCa bootstrap 95%
    CI on the mean. Both tests are one-sided because a below-chance decoder is
    not a finding we would ever claim.

    Degenerate inputs return NaN p-values rather than raising — a run with one
    subject still has to appear in the table, with its statistics honestly
    absent.
    """
    x = np.asarray(list(subject_accs), dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    out: Dict[str, Any] = {
        "n": int(n),
        "mean": float(x.mean()) if n else float("nan"),
        "median": float(np.median(x)) if n else float("nan"),
        "sd": float(x.std(ddof=1)) if n > 1 else float("nan"),
        "chance": float(chance),
    }

    d = x - chance
    if n < 3 or np.allclose(d, 0):
        # scipy needs >=1 non-zero difference and is meaningless at n<3.
        out["wilcoxon_p"] = float("nan") if n < 3 else 1.0
        out["ttest_p"] = float("nan") if n < 3 else 1.0
    else:
        try:
            out["wilcoxon_p"] = float(
                wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue
            )
        except ValueError:
            out["wilcoxon_p"] = float("nan")
        out["ttest_p"] = float(
            ttest_1samp(x, popmean=chance, alternative="greater").pvalue
        )

    lo, hi, method = _bca_ci(x, alpha=alpha, n_boot=n_boot, seed=seed)
    out["ci95_lo"], out["ci95_hi"], out["ci_method"] = lo, hi, method
    return out


# ==========================================================================
# 5. Benjamini-Hochberg FDR
# ==========================================================================

def fdr_bh(
    pvals: Sequence[float], alpha: float = DEFAULT_ALPHA
) -> Tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR correction over a family of tests.

    Benjamini & Hochberg (1995), J R Stat Soc B 57:289-300.

    Returns (rejected, p_adjusted), both in the input order. Required for the
    S6 contrast battery: ~15 contrasts at alpha=0.05 will produce a
    significant cell by chance roughly half the time uncorrected.
    """
    p = np.asarray(list(pvals), dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)

    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]  # enforce monotonicity
    adj = np.clip(adj, 0.0, 1.0)

    p_adj = np.empty(m)
    p_adj[order] = adj
    return p_adj <= alpha, p_adj


# ==========================================================================
# 4. Permutation null over a full pipeline
# ==========================================================================

def permutation_null(
    run_fn: Callable[[int], float],
    n_perm: int = 1000,
    seed: int = 42,
    observed: float | None = None,
) -> Dict[str, Any]:
    """Empirical null by re-running the FULL pipeline on permuted labels.

    `run_fn(seed) -> metric` must permute labels WITHIN subject and re-run
    everything downstream, including alignment and normalization. That is the
    point: Euclidean/Riemannian alignment and adversarial training can shift
    the null away from the analytic chance level, so the binomial threshold is
    not a valid reference for those pipelines. Label permutation must stay
    within subject, otherwise the permuted problem also destroys the
    subject-level structure and the null comes out too low.

    Returns the null distribution, its 95th percentile, and the empirical
    p-value (r+1)/(n+1) — the +1 is the standard convention (Phipson &
    Smyth 2010) and keeps p strictly positive.
    """
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=n_perm)
    null = np.array([float(run_fn(int(s))) for s in seeds], dtype=float)

    out: Dict[str, Any] = {
        "null": null,
        "n_perm": int(n_perm),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)) if null.size > 1 else float("nan"),
        "pct95": float(np.quantile(null, 0.95)),
        "seed": seed,
    }
    if observed is not None:
        out["observed"] = float(observed)
        out["p"] = float((np.sum(null >= observed) + 1) / (null.size + 1))
        out["exceeds_pct95"] = bool(observed > out["pct95"])
    return out


# ==========================================================================
# 6. Cluster-based permutation over a 1-D (time) axis
# ==========================================================================

def cluster_permutation_1d(
    x: np.ndarray,
    chance: float,
    n_perm: int = 10_000,
    cluster_alpha: float = DEFAULT_ALPHA,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cluster-based permutation test over a 1-D axis, for sliding-window curves.

    Maris & Oostenveld (2007), J Neurosci Methods 164:177-190.

    `x` is (n_subjects, n_times) of per-subject accuracies. Per time point a
    one-sample t-statistic against `chance` is computed; contiguous suprathreshold
    points form clusters; the cluster mass (summed t) is compared against the
    max-cluster-mass null built by randomly sign-flipping each subject's
    deviation from chance. Sign-flipping is the correct exchangeability
    assumption for a one-sample design.

    This controls the family-wise error rate over the whole time axis, which a
    per-time-point threshold does not: 90 sliding windows at alpha=0.05 yield
    ~4.5 spurious significant windows by construction.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"x must be (n_subjects, n_times), got shape {x.shape}")
    n_subj, n_times = x.shape
    if n_subj < 3:
        raise ValueError(f"need >= 3 subjects for a sign-flip null, got {n_subj}")

    d = x - chance
    t_crit = float(-norm.ppf(cluster_alpha))  # one-sided, normal approx to t

    def tstat(dev: np.ndarray) -> np.ndarray:
        m = dev.mean(axis=0)
        sd = dev.std(axis=0, ddof=1)
        sd = np.where(sd == 0, np.inf, sd)  # zero variance -> no evidence
        return m / (sd / math.sqrt(n_subj))

    def clusters_of(t: np.ndarray) -> List[Tuple[int, int, float]]:
        found, start = [], None
        for i in range(n_times):
            if t[i] > t_crit and start is None:
                start = i
            elif t[i] <= t_crit and start is not None:
                found.append((start, i - 1, float(t[start:i].sum())))
                start = None
        if start is not None:
            found.append((start, n_times - 1, float(t[start:].sum())))
        return found

    observed = clusters_of(tstat(d))

    rng = np.random.default_rng(seed)
    max_mass = np.zeros(n_perm)
    for i in range(n_perm):
        flip = rng.choice([-1.0, 1.0], size=(n_subj, 1))
        cl = clusters_of(tstat(d * flip))
        max_mass[i] = max((c[2] for c in cl), default=0.0)

    out_clusters = [
        {
            "start": int(s),
            "stop": int(e),
            "mass": float(m),
            "p": float((np.sum(max_mass >= m) + 1) / (n_perm + 1)),
        }
        for s, e, m in observed
    ]
    for c in out_clusters:
        c["significant"] = bool(c["p"] <= alpha)

    return {
        "clusters": out_clusters,
        "n_perm": int(n_perm),
        "t_crit": t_crit,
        "max_mass_null": max_mass,
    }


# ==========================================================================
# 7. Run summarization
# ==========================================================================

_LABEL_CORRECTIONS_PATH = LOG_ROOT / "label_corrections.json"
_CACHE_COND_RE = re.compile(r"_c(\d)_")


def _condition_code_to_name() -> Dict[str, str]:
    """The S0-PRE-A corrected mapping, read from the machine-readable record."""
    try:
        rec = json.loads(_LABEL_CORRECTIONS_PATH.read_text())
        return dict(rec["condition_code_to_name"])
    except Exception:  # noqa: BLE001 — a missing record must not break reporting
        return {"0": "pronounced", "1": "inner", "2": "visualized"}


def resolve_condition(run: Dict[str, Any]) -> str:
    """Resolve a ds003626 run's condition from the CACHE CODE, not its task string.

    S0-PRE-A established that the loader had cond0 and cond1 transposed for the
    entire project, so every `task` string logged before 2026-07-30 names the
    wrong condition. The cached arrays were always correct because caches
    select by condition CODE, so the code embedded in the cache name is
    authoritative. label_corrections.json states this resolution rule; the run
    JSONs are append-only and are not edited.
    """
    if run.get("dataset") != "inner_speech":
        return ""
    cache = str(run.get("cache") or run.get("config", {}).get("cache") or "")
    codes = _CACHE_COND_RE.findall(cache)
    if not codes:
        return "unknown"
    mapping = _condition_code_to_name()
    seen: List[str] = []
    for c in codes:
        name = mapping.get(c, f"code{c}")
        if name not in seen:
            seen.append(name)
    return "+".join(seen)


def _per_subject(run: Dict[str, Any]) -> Tuple[List[float], List[int], List[str]]:
    """Per-fold accuracies, test counts, and ids — works on both log schemas."""
    accs, ns, ids = [], [], []
    for f in run.get("folds") or []:
        if f.get("accuracy") is None:
            continue
        accs.append(float(f["accuracy"]))
        ns.append(int(f.get("n_test") or 0))
        ids.append(str(f.get("fold_id", "")))
    return accs, ns, ids


def _tripwire(run: Dict[str, Any], acc: float, n_classes: int, protocol: str) -> str:
    """PROTOCOL.md absolute tripwires. A trigger is an audit trigger, not a verdict."""
    task = f"{run.get('task','')} {run.get('config',{}).get('cache','')}".lower()
    is_state_task = "speech-vs-rest" in task or "route_b" in task
    proto = protocol.lower()

    if "loso" in proto and n_classes == 4 and acc > 0.40:
        return "TRIPWIRE 4-class LOSO > 0.40"
    if "loso" in proto and n_classes == 2 and acc > 0.85 and not is_state_task:
        return "TRIPWIRE binary LOSO content > 0.85"
    if "within" in proto and n_classes == 4 and acc > 0.55:
        return "TRIPWIRE within-subject 4-class > 0.55"
    return ""


def summarize_run(run: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the full statistical summary of one logged run.

    Returns a dict of every column PROTOCOL.md invariant 6 requires. Handles both
    log schemas: runs written before S0 carry no top-level accuracy, n_test or
    per-subject list, so those are reconstructed from `folds`, which every run
    has. Nothing is back-filled with a guess — a field that cannot be resolved
    stays None and renders as an explicit gap.

    Note on the two thresholds. `sig_thr_pooled` is computed at the summed
    n_test and is the threshold the RUN MEAN must clear. `sig_thr_per_subject`
    is computed at the median per-subject n_test and is the (higher) bar an
    INDIVIDUAL subject must clear; `n_above_thr` counts subjects against their
    OWN fold's n. Quoting only the pooled threshold overstates per-subject
    significance, and quoting only the per-subject one understates the group
    result — the S1 prompt requires both, and for the KaraOne binary contrasts
    the per-subject thresholds (0.60-0.72) sit above the target range, so
    significance there can only come from the group-level test.

    (Deviation from the S1 prompt, which specifies a markdown row as the return
    value: this returns the structured record and `summarize_run_markdown`
    formats it, so the CSV and the markdown cannot drift apart.)
    """
    accs, ns, _ids = _per_subject(run)
    agg = run.get("aggregate") or {}

    n_classes = int(run.get("n_classes") or 0) or None
    chance = run.get("chance", agg.get("chance"))
    chance = float(chance) if chance is not None else (1.0 / n_classes if n_classes else None)

    acc = run.get("accuracy")
    if acc is None:
        acc = agg.get("accuracy_mean")
    if acc is None and accs:
        acc = float(np.mean(accs))

    macro_f1 = run.get("macro_f1", agg.get("macro_f1_mean"))
    acc_std = run.get("acc_std", agg.get("accuracy_std"))
    if acc_std is None and len(accs) > 1:
        acc_std = float(np.std(accs, ddof=1))

    n_test = run.get("n_test")
    if n_test is None:
        n_test = int(sum(ns)) if ns else None

    protocol = str(run.get("protocol", ""))
    status = str(run.get("status", "OK") or "OK")

    s: Dict[str, Any] = {
        "run_id": run.get("run_id"),
        "timestamp": run.get("timestamp"),
        "status": status,
        "dataset": run.get("dataset"),
        "condition": resolve_condition(run),
        "task": run.get("task"),
        "protocol": protocol,
        "model": run.get("model"),
        "n_classes": n_classes,
        "chance": chance,
        "n_subjects": len(accs) or run.get("n_subjects"),
        "n_test": n_test,
        "accuracy": float(acc) if acc is not None else None,
        "acc_std": float(acc_std) if acc_std is not None else None,
        "macro_f1": float(macro_f1) if macro_f1 is not None else None,
        "per_subject_accuracy": accs,
        "per_subject_n": ns,
        "alignment_mode": run.get("alignment_mode"),
        "normalization_mode": run.get("normalization_mode"),
        "split_hash": run.get("split_hash"),
        "cache_sha256": run.get("cache_sha256"),
        "git_sha": run.get("git_sha", run.get("git_rev")),
        "notes": run.get("notes"),
    }

    sc = run.get("shuffle_control") or {}
    reasons = sc.get("reasons") or []
    s["invalid_reason"] = str(reasons[0])[:120] if reasons else None

    # --- thresholds -------------------------------------------------------
    if n_classes and n_test:
        s["sig_thr_pooled"] = binom_sig_threshold(n_test, n_classes)
    else:
        s["sig_thr_pooled"] = None

    per_subj_ns = [n for n in ns if n > 0]
    if n_classes and per_subj_ns:
        s["sig_thr_per_subject"] = binom_sig_threshold(
            int(np.median(per_subj_ns)), n_classes
        )
        # >= not >: the threshold IS the smallest accuracy whose one-sided p
        # is <= alpha, so a subject landing exactly on it is significant.
        # Strict > silently drops boundary subjects — it cost us one subject on
        # the overt within-subject positive control (5/10 instead of 6/10,
        # sub-05 at exactly 39/120 = 0.325).
        s["n_above_thr"] = int(
            sum(
                a >= binom_sig_threshold(n, n_classes) - _EPS
                for a, n in zip(accs, ns)
                if n > 0
            )
        )
    else:
        s["sig_thr_per_subject"] = None
        s["n_above_thr"] = None

    # --- group-level test -------------------------------------------------
    if accs and chance is not None:
        g = group_test(accs, chance)
        s.update(
            {
                "wilcoxon_p": g["wilcoxon_p"],
                "ttest_p": g["ttest_p"],
                "ci95_lo": g["ci95_lo"],
                "ci95_hi": g["ci95_hi"],
                "ci_method": g["ci_method"],
                "median_subject_acc": g["median"],
            }
        )
    else:
        for k in ("wilcoxon_p", "ttest_p", "ci95_lo", "ci95_hi", "median_subject_acc"):
            s[k] = None
        s["ci_method"] = None

    # --- verdict ----------------------------------------------------------
    s["tripwire"] = (
        _tripwire(run, float(acc), n_classes, protocol)
        if (acc is not None and n_classes)
        else ""
    )
    s["verdict"] = _verdict(s)
    return s


def is_shuffle_control(s: Dict[str, Any]) -> bool:
    """True for shuffle-label sanity runs, judged by TASK, not by free-text notes.

    A real run whose notes merely mention the shuffle-control machinery is not
    itself a shuffle draw, and must not be filed as one.
    """
    return "shuffle" in str(s.get("task", "")).lower()


def _verdict(s: Dict[str, Any]) -> str:
    """One-line reading of the run. Deliberately blunt about at-chance results."""
    if s.get("status") == "INVALID":
        reason = s.get("invalid_reason")
        return f"INVALID — {reason}" if reason else "INVALID"

    acc, thr, p = s.get("accuracy"), s.get("sig_thr_pooled"), s.get("wilcoxon_p")
    if acc is None or thr is None:
        return "insufficient data"

    if is_shuffle_control(s):
        # For a shuffle control "above chance" is the failure mode, not the
        # finding — never let it render with the same words as a real result.
        return (
            "shuffle control ABOVE its own threshold — one draw, expected ~5% "
            "of the time; needs the S0 empirical null"
            if acc >= thr - _EPS
            else "shuffle control at chance, as required"
        )

    if s["tripwire"]:
        return f"{s['tripwire']} — audit before quoting"

    above_pooled = acc >= thr - _EPS
    group_sig = p is not None and not math.isnan(p) and p < 0.05
    n_above = s.get("n_above_thr") or 0
    n_subj = s.get("n_subjects") or 0

    if above_pooled and group_sig:
        return f"above chance ({n_above}/{n_subj} subjects, group p={p:.3g})"
    if group_sig and not above_pooled:
        return f"group test significant (p={p:.3g}) but mean below pooled threshold"
    if above_pooled and not group_sig:
        return "mean above pooled threshold but NOT significant at group level"
    return "AT CHANCE"


# --- markdown formatting --------------------------------------------------

MD_COLUMNS = [
    "run_id", "dataset", "condition", "task", "protocol", "model",
    "n_subj", "n_test", "acc", "chance", "sig_thr(pooled)",
    "sig_thr(per-subj)", "#>thr", "Wilcoxon p", "95% CI", "verdict",
]


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return f"{v:.{nd}f}"
    return str(v)


def summarize_run_markdown(run: Dict[str, Any]) -> str:
    """One markdown table row for a run (the S1 item-7 deliverable)."""
    s = run if "sig_thr_pooled" in run else summarize_run(run)
    acc = _fmt(s["accuracy"])
    if s.get("acc_std") is not None and not math.isnan(s["acc_std"]):
        acc = f"{acc} ± {s['acc_std']:.3f}"
    ci = (
        f"[{s['ci95_lo']:.3f}, {s['ci95_hi']:.3f}]"
        if s.get("ci95_lo") is not None and not math.isnan(s["ci95_lo"])
        else "n/a"
    )
    p = s.get("wilcoxon_p")
    p_str = "n/a" if p is None or math.isnan(p) else f"{p:.4g}"
    cells = [
        s["run_id"],
        s["dataset"] or "n/a",
        s["condition"] or "—",
        s["task"] or "n/a",
        s["protocol"] or "n/a",
        s["model"] or "n/a",
        _fmt(s["n_subjects"]),
        _fmt(s["n_test"]),
        acc,
        _fmt(s["chance"]),
        _fmt(s["sig_thr_pooled"]),
        _fmt(s["sig_thr_per_subject"]),
        f"{s['n_above_thr']}/{s['n_subjects']}"
        if s.get("n_above_thr") is not None
        else "n/a",
        p_str,
        ci,
        s["verdict"],
    ]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def subject_clears_threshold(s: Dict[str, Any]) -> List[bool]:
    """Per-subject significance, each judged against its OWN fold's n.

    Fold sizes differ (100-120 trials for ds003626), so a single median
    threshold would mark the wrong subjects. This is the same rule that
    produces `n_above_thr`, exposed so the report cannot drift from the count.
    """
    accs = s.get("per_subject_accuracy") or []
    ns = s.get("per_subject_n") or []
    n_classes = s.get("n_classes")
    if not n_classes or len(ns) != len(accs):
        return [False] * len(accs)
    out = []
    for a, n in zip(accs, ns):
        out.append(bool(n > 0 and a >= binom_sig_threshold(n, n_classes) - _EPS))
    return out


def load_runs(log_root: Path | None = None) -> List[Tuple[Path, Dict[str, Any]]]:
    """Load every run JSON. Returns (path, parsed); parse failures are the caller's."""
    root = (log_root or LOG_ROOT) / "runs"
    out = []
    for p in sorted(root.glob("*.json")):
        out.append((p, json.loads(p.read_text())))
    return out


def sign_flip_permutation(subject_accs: Sequence[float], chance: float,
                          max_exact: int = 20, n_perm: int = 100_000,
                          seed: int = 42) -> Dict[str, Any]:
    """Exact one-sided permutation test that the group mean exceeds chance.

    Under the null that each subject's accuracy is exchangeable about `chance`,
    the sign of its departure d_i = acc_i - chance is equally likely to be
    positive or negative. The exact null distribution of the mean is therefore
    the 2^n assignments of signs to the observed |d_i|.

    This is the permutation analogue of a one-sample t-test and complements the
    Wilcoxon signed-rank test reported beside it: Wilcoxon ranks the departures
    and so discards their magnitude, while this conditions on the magnitudes and
    permutes only the signs. Neither substitutes for a shuffle-label control,
    which tests something else entirely -- whether the PIPELINE manufactures
    signal -- and is required by PROTOCOL.md invariant 5 before a positive is
    quoted.

    With n <= `max_exact` the 2^n null is enumerated exhaustively and the
    p-value is EXACT. Above that it is sampled, and `exact` says which happened
    so a reader is never left guessing.

    A subject exactly at chance contributes |d| = 0 and therefore the same value
    under every sign assignment; it is retained rather than dropped, which is
    the conservative choice.

    References
    ----------
    Ernst, M. D. (2004). Permutation methods: a basis for exact inference.
    *Statistical Science* 19(4):676-685.
    """
    d = np.asarray([float(a) - float(chance) for a in subject_accs],
                   dtype=float)
    n = d.size
    if n == 0:
        return {"p": float("nan"), "observed": float("nan"), "n": 0,
                "exact": False, "n_perm": 0}

    observed = float(d.mean())
    mag = np.abs(d)

    if n <= max_exact:
        # Signs as the bits of 0 .. 2^n - 1. n <= 20 is at most 1,048,576 rows.
        idx = np.arange(1 << n, dtype=np.int64)
        bits = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
        means = ((bits * 2.0 - 1.0) * mag).mean(axis=1)
        exact, n_used = True, int(means.size)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        means = (signs * mag).mean(axis=1)
        exact, n_used = False, int(n_perm)

    # +1 in numerator and denominator: the observed assignment is itself one of
    # the permutations, so a p-value of exactly 0 is not attainable.
    p = float((np.sum(means >= observed) + 1) / (n_used + 1))
    return {"p": p, "observed": observed, "n": n,
            "exact": exact, "n_perm": n_used,
            "null_mean": float(means.mean()),
            "null_p95": float(np.percentile(means, 95))}


def pooled_metrics_from_folds(run: Dict[str, Any]
                              ) -> Dict[str, List[float]]:
    """Per-subject accuracy, balanced accuracy and macro-F1, pooled correctly.

    A subject can span several folds. Accuracy is linear in the folds and can be
    averaged with n_test weights, but BALANCED ACCURACY and MACRO-F1 are not:
    both are computed from a confusion matrix, and the mean of per-fold values
    is not the value of the pooled matrix. Averaging them fold-wise understates
    or overstates depending on how the classes fall across folds.

    So the confusion matrices are SUMMED per subject and each metric computed
    once from the pooled matrix. Every fold record in this project carries
    `confusion`, so nothing needs re-running.

    Balanced accuracy is macro-averaged recall, which is what makes it robust to
    class imbalance and is why the referee asked for it beside accuracy.
    """
    by: Dict[str, np.ndarray] = {}
    for fd in run.get("folds") or []:
        C = fd.get("confusion")
        if C is None:
            continue
        sub = str(fd.get("fold_id", "")).split("/")[0]
        M = np.asarray(C, dtype=float)
        by[sub] = M if sub not in by else by[sub] + M

    acc, bal, f1 = [], [], []
    for M in by.values():
        tot = M.sum()
        if tot <= 0:
            continue
        support = M.sum(axis=1)
        # A matrix with fewer than two non-empty TRUE rows is degenerate: at
        # least one project run logs a single pooled fold whose 1,000 counts all
        # sit in row 0, and balanced accuracy and macro-F1 computed from it are
        # meaningless rather than merely noisy. Skipped, not silently averaged.
        if int((support > 0).sum()) < 2:
            continue
        pred = M.sum(axis=0)
        tp = np.diag(M)
        # This exact formulation was validated against the per-fold macro_f1 the
        # logger already recorded: 4,657 folds, zero mismatches beyond 1e-6.
        rec = np.divide(tp, support, out=np.zeros_like(tp, dtype=float),
                        where=support > 0)
        prec = np.divide(tp, pred, out=np.zeros_like(tp, dtype=float),
                         where=pred > 0)
        den = prec + rec
        cls_f1 = np.divide(2 * prec * rec, den,
                           out=np.zeros_like(tp, dtype=float), where=den > 0)
        acc.append(float(np.trace(M) / tot))
        bal.append(float(rec.mean()))
        f1.append(float(cls_f1.mean()))
    return {"accuracy": acc, "balanced_accuracy": bal, "macro_f1": f1}

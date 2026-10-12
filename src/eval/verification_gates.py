"""
S2B — the seven gates themselves.

Split from `src/eval/verification.py` so the reconstruction (which must be
exactly right, and is asserted) is separable from the judgements (which are
opinions with numbers attached). Each gate takes a `Recon` and returns a
verdict dict; none of them may raise, because `@gate` converts an exception to
FAIL.

READ THIS BEFORE ADDING A GATE
------------------------------
A gate that cannot run on a given corpus must return INCONCLUSIVE **and name
what was missing**. It must never return PASS. The distinction matters more
than it looks: BCIC2020-3 has no EOG, EMG or pre-cue baseline, so three of the
adversarial sub-controls that indicted ds003626 and KaraOne simply do not exist
there. Reporting the remaining ones as a clean sweep would manufacture
reassurance out of an absence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.eval.stats import binom_sig_threshold, group_test
from src.eval.verification import (FAIL, INCONCLUSIVE, PASS, Recon,
                                   _generator, gate)
from src.models.bandpower import FILTER_BANK, bandpower_features


def _mean(v) -> float:
    return float(np.mean(v)) if len(v) else float("nan")


# ── gate 1 ──────────────────────────────────────────────────────────────────

@gate(1, "shuffle control")
def gate_shuffle(r: Recon, n_perm: int = 200) -> Dict:
    """
    Permute labels within subject and re-run the identical pipeline.

    PASS needs both: the observed accuracy exceeds the null's 95th percentile,
    AND the null is not INFLATED above chance. See the module docstring of
    `verification.py` for why inflation-only rather than the spec's two-sided
    rule -- a within-subject null legitimately sits below chance.
    """
    from src.eval.shuffle_control import run_shuffle_control

    obs = r.reproduced_accuracy
    chance = 1.0 / r.n_classes
    s = run_shuffle_control(lambda perm, i: _mean(r.score(labels=perm)),
                            r.y, r.subj, n_shuffle=n_perm, seed=r.seed,
                            observed=obs, chance=chance, progress=False)
    inflated = bool(s.get("null_mean_above_chance"))
    above_p95 = obs > s["null_p95"]
    nums = {"observed": obs, "null_mean": s["null_mean"],
            "null_p95": s["null_p95"], "null_se": s["null_se"],
            "p_empirical": s["p_empirical"], "n_perm": s["n_shuffle"],
            "null_deflated": bool(s.get("null_mean_below_chance"))}
    if inflated:
        return {"verdict": FAIL, "numbers": nums,
                "detail": (f"the null MEAN is {s['null_mean']:.4f} against a "
                           f"chance of {chance:.3f} -- the pipeline "
                           f"manufactures signal from permuted labels")}
    if not above_p95:
        return {"verdict": FAIL, "numbers": nums,
                "detail": (f"observed {obs:.4f} does not exceed its own null's "
                           f"95th percentile {s['null_p95']:.4f}; the result "
                           f"is not distinguishable from its own null")}
    return {"verdict": PASS, "numbers": nums,
            "detail": (f"observed {obs:.4f} > null p95 {s['null_p95']:.4f} "
                       f"over {s['n_shuffle']} draws, null mean "
                       f"{s['null_mean']:.4f} not above chance"
                       + (" (deflated, which is expected under a "
                          "within-subject k-fold)"
                          if s.get("null_mean_below_chance") else ""))}


# ── gate 2 ──────────────────────────────────────────────────────────────────

@gate(2, "cache integrity and split stability")
def gate_rebuild(r: Recon, seeds=(7, 1234, 20260101)) -> Dict:
    """
    Does the result depend on the cache having drifted, or on a lucky split?

    The cache check is a WARNING rather than a FAIL when the sha differs,
    because this project's caches were legitimately rebuilt when it moved
    machines: a stale sha is expected on historical runs and proves nothing.
    What would prove something -- a run recording the sha of a DIFFERENT cache
    -- is caught by `tests/test_run_cache_provenance.py`, not here.
    """
    manifest = r.bundle.manifest
    recorded = r.run.get("cache_sha256")
    actual = manifest.get("cache_sha256")
    cache_match = (recorded == actual)

    accs = [r.reproduced_accuracy] + [_mean(r.score(seed=s)) for s in seeds]
    per_sub_sd = float(np.std(r.score(), ddof=1))
    spread = float(np.max(accs) - np.min(accs))
    ok = spread <= 2 * per_sub_sd
    nums = {"accuracies": accs, "spread": spread,
            "per_subject_sd": per_sub_sd, "tolerance": 2 * per_sub_sd,
            "cache_sha_matches": cache_match, "seeds": [r.seed, *seeds]}
    if not ok:
        return {"verdict": FAIL, "numbers": nums,
                "detail": (f"across 4 seeds the accuracy spans {spread:.4f}, "
                           f"more than 2 SD of the per-subject spread "
                           f"({2 * per_sub_sd:.4f}) -- the result depends on "
                           f"which split it got")}
    note = ("" if cache_match else
            "; NOTE the recorded cache sha differs from the manifest, which "
            "this project's machine move explains and which "
            "tests/test_run_cache_provenance.py is the real check for")
    return {"verdict": PASS, "numbers": nums,
            "detail": (f"4 seeds span {spread:.4f} against a 2 SD tolerance of "
                       f"{2 * per_sub_sd:.4f}{note}")}


# ── gate 3 ──────────────────────────────────────────────────────────────────

@gate(3, "external replication")
def gate_replication(r: Recon, logs: Path) -> Dict:
    """
    Does the same effect appear on another corpus?

    Leaks are dataset-specific; neurophysiology is not. This looks for sibling
    runs of the SAME task family on other corpora rather than re-running them,
    because the pairwise battery already computed exactly that grid.
    """
    fam = (r.run.get("task_name") or "").rsplit("_", 1)[0]
    if not fam:
        return {"verdict": INCONCLUSIVE,
                "detail": "the run records no task_name family to match on"}
    sibs: Dict[str, List[float]] = {}
    for p in sorted((logs / "runs").glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        cfg = d.get("config") or {}
        tn = d.get("task_name") or ""
        if (cfg.get("bandset") != (r.run.get("config") or {}).get("bandset")
                or d.get("protocol") != r.run.get("protocol")
                or d.get("accuracy") is None
                or not tn.startswith(fam.split("_")[0])):
            continue
        corp = cfg.get("corpus") or d.get("dataset")
        lift = d["accuracy"] - 1.0 / int(d["n_classes"])
        sibs.setdefault(corp, []).append(lift)
    others = {k: _mean(v) for k, v in sibs.items() if k != r.corpus}
    mine = _mean(sibs.get(r.corpus, [r.reproduced_accuracy
                                      - 1.0 / r.n_classes]))
    if not others:
        return {"verdict": INCONCLUSIVE,
                "numbers": {"this_corpus_lift": mine},
                "detail": ("no comparable cell exists on another corpus -- the "
                           "corpora share no classes, so this contrast cannot "
                           "be posed elsewhere without redefining it")}
    same_sign = [k for k, v in others.items() if v > 0]
    comparable = [k for k, v in others.items() if v >= 0.5 * mine]
    nums = {"this_corpus_lift": mine, "other_corpora_lift": others}
    if comparable:
        return {"verdict": PASS, "numbers": nums,
                "detail": (f"lift {mine:+.4f} here reproduces at comparable "
                           f"magnitude on {comparable}")}
    return {"verdict": FAIL, "numbers": nums,
            "detail": (f"lift {mine:+.4f} here; on other corpora "
                       + ", ".join(f"{k} {v:+.4f}" for k, v in others.items())
                       + f" -- same sign on {same_sign or 'none'} but none "
                       f"reaches half this magnitude, so the effect is "
                       f"corpus-specific")}


# ── gate 4 ──────────────────────────────────────────────────────────────────

@gate(4, "physiological plausibility")
def gate_physiology(r: Recon) -> Dict:
    """
    Where in frequency does the effect live, and is that where speech lives?

    Neural speech-motor activity is a mu/beta desynchronization. A result whose
    dominant band is the top of the spectrum is the myogenic profile
    (Muthukumaraswamy 2013), which is what indicted ds003626 overt speech and
    KaraOne spoken speech.
    """
    per_band = {}
    for lo, hi in FILTER_BANK:
        F = bandpower_features(r.X, r.sfreq, r.tmin, r.window, [(lo, hi)])
        per_band[f"{lo:g}-{hi:g}"] = _mean(r.score(F=F))
    top = max(per_band, key=per_band.get)
    thr = r.threshold()
    mu_beta = [v for k, v in per_band.items()
               if float(k.split("-")[1]) <= 30.0]
    high = [v for k, v in per_band.items()
            if float(k.split("-")[0]) >= 30.0]
    nums = {"per_band": per_band, "dominant_band": top, "threshold": thr,
            "mu_beta_best": max(mu_beta) if mu_beta else float("nan"),
            "high_best": max(high) if high else float("nan")}
    if top.startswith("30"):
        return {"verdict": FAIL, "numbers": nums,
                "detail": (f"the dominant band is {top} Hz at "
                           f"{per_band[top]:.4f} -- the myogenic profile, not "
                           f"a mu/beta desynchronization")}
    if mu_beta and max(mu_beta) < thr:
        return {"verdict": INCONCLUSIVE, "numbers": nums,
                "detail": (f"the dominant band is {top} Hz, which is "
                           f"neurally plausible, but no mu/beta band clears "
                           f"the {thr:.3f} threshold on its own so the "
                           f"topography question cannot be settled from the "
                           f"band split alone")}
    return {"verdict": PASS, "numbers": nums,
            "detail": (f"the dominant band is {top} Hz at {per_band[top]:.4f}, "
                       f"inside the mu/beta plateau where speech-motor "
                       f"activity lives")}


# ── gate 5 ──────────────────────────────────────────────────────────────────

@gate(5, "adversarial control decoders")
def gate_adversarial(r: Recon) -> Dict:
    """
    Train decoders that SHOULD fail. If one succeeds, name the confound.

    Which controls exist depends on the corpus, and the ones that do not exist
    are reported as unavailable rather than quietly dropped.
    """
    thr = r.threshold()
    got: Dict[str, float] = {}
    missing: List[str] = []

    # (a) trial index alone -- catches ordering and drift confounds. Always
    #     available, and the only control that needs no extra channels.
    ti = np.array([[t.trial_index] for t in r.trials], dtype=float)
    got["trial_index_only"] = _mean(r.score(F=ti))

    # (b) the top of the spectrum alone
    hi_lo, hi_hi = FILTER_BANK[-1]
    F_hi = bandpower_features(r.X, r.sfreq, r.tmin, r.window, [(hi_lo, hi_hi)])
    got[f"band_{hi_lo:g}_{hi_hi:g}_only"] = _mean(r.score(F=F_hi))

    # (c) the pre-cue baseline -- only where the epoch starts before the window
    if r.tmin < r.window[0] - 1e-9:
        F_pre = bandpower_features(r.X, r.sfreq, r.tmin,
                                   (r.tmin, r.window[0]), r.bands)
        got["pre_cue_baseline_only"] = _mean(r.score(F=F_pre))
    else:
        missing.append(
            f"pre-cue baseline (the cached epoch starts at {r.tmin:g} s, "
            f"which is the analysis window's own start, so there is no "
            f"task-free interval to decode)")

    # (d) artifact channels -- ds003626 has EXG, KaraOne a dedicated EMG
    try:
        from src.preprocessing.channels import select_channels
        Xa, _ = select_channels(r.X, "nonscalp", rereference=False)
        if Xa.shape[1]:
            F_a = bandpower_features(Xa, r.sfreq, r.tmin, r.window, r.bands)
            got["artifact_channels_only"] = _mean(r.score(F=F_a))
        else:
            raise ValueError("no non-scalp channels")
    except Exception:
        missing.append("artifact-channel decoder (this corpus stores no "
                       "EOG/EMG/EXG channels)")

    over = {k: v for k, v in got.items() if v >= thr}
    nums = {"threshold": thr, "controls": got, "unavailable": missing}
    if over:
        return {"verdict": FAIL, "numbers": nums,
                "detail": ("control decoder(s) that should fail cleared the "
                           f"{thr:.3f} threshold: "
                           + ", ".join(f"{k} {v:.4f}" for k, v in over.items())
                           + " -- name this confound in any report of the "
                             "parent result")}
    verdict = INCONCLUSIVE if missing else PASS
    return {"verdict": verdict, "numbers": nums,
            "detail": (", ".join(f"{k} {v:.4f}" for k, v in got.items())
                       + f" -- all below {thr:.3f}"
                       + (f"; UNAVAILABLE: {'; '.join(missing)}"
                          if missing else ""))}


# ── gate 6 ──────────────────────────────────────────────────────────────────

@gate(6, "graceful degradation")
def gate_degradation(r: Recon, fractions=(1.0, 0.75, 0.5, 0.25),
                     draws: int = 5) -> Dict:
    """
    Remove data and watch the accuracy fall.

    A leak does not need the data, so a leaked result stays flat under heavy
    ablation. A memorised fold-specific shortcut collapses the instant anything
    moves. Real signal declines smoothly.
    """
    rng = np.random.default_rng(r.seed)
    ch_curve, tr_curve = {}, {}
    n_bands = max(len(r.bands), 1)
    if r.F.shape[1] % n_bands:
        raise ValueError(
            f"feature matrix has {r.F.shape[1]} columns which is not a "
            f"multiple of {n_bands} bands, so channels cannot be recovered "
            f"from it -- refusing to guess which columns belong together")
    n_ch = r.F.shape[1] // n_bands
    for f in fractions:
        if f >= 1.0:
            ch_curve[f] = tr_curve[f] = r.reproduced_accuracy
            continue
        ch_runs, tr_runs = [], []
        for _ in range(draws):
            # Dropping a channel is dropping ITS FEATURE COLUMNS.
            # bandpower_features concatenates one (n_trials, n_channels) block
            # per band, so channel c lives at columns c, n_ch+c, 2*n_ch+c ...
            # Slicing F is exactly equivalent to recomputing band power from a
            # channel-subset X, and avoids an rFFT per draw.
            keep_ch = np.sort(rng.choice(n_ch, max(2, int(round(n_ch * f))),
                                         replace=False))
            cols = np.concatenate([keep_ch + b * n_ch
                                   for b in range(n_bands)])
            ch_runs.append(_mean(r.score(F=r.F[:, cols])))
            # Trials are dropped WITHIN subject and class so no fold loses a
            # class outright, which would fail the split guard rather than
            # measure degradation.
            keep = np.zeros(len(r.y), dtype=bool)
            for s in np.unique(r.subj):
                for c in np.unique(r.y):
                    idx = np.flatnonzero((r.subj == s) & (r.y == c))
                    k = max(2, int(round(len(idx) * f)))
                    keep[rng.choice(idx, k, replace=False)] = True
            tr_runs.append(_mean(r.score(keep=keep)))
        ch_curve[f], tr_curve[f] = _mean(ch_runs), _mean(tr_runs)

    ch = [ch_curve[f] for f in fractions]
    tr = [tr_curve[f] for f in fractions]
    chance = 1.0 / r.n_classes
    lift0 = r.reproduced_accuracy - chance
    # Flat under 75% removal is the leak signature; the tolerance is a quarter
    # of the original lift, so a genuinely small effect is not penalised for
    # having little to lose.
    flat_ch = abs(ch[-1] - ch[0]) < 0.25 * abs(lift0)
    flat_tr = abs(tr[-1] - tr[0]) < 0.25 * abs(lift0)
    nums = {"channel_curve": ch_curve, "trial_curve": tr_curve,
            "fractions": list(fractions), "lift_at_full": lift0}
    if flat_ch and flat_tr:
        return {"verdict": FAIL, "numbers": nums,
                "detail": ("accuracy barely moves when 75% of channels AND "
                           "75% of trials are removed -- a leak does not need "
                           "the data")}
    return {"verdict": PASS, "numbers": nums,
            "detail": (f"channels {ch[0]:.4f} -> {ch[-1]:.4f}, trials "
                       f"{tr[0]:.4f} -> {tr[-1]:.4f} at 25% retained")}


# ── gate 7 ──────────────────────────────────────────────────────────────────

@gate(7, "ordering sanity")
def gate_ordering(r: Recon, logs: Path) -> Dict:
    """
    within-subject > LOSO, on the same task.

    An inversion would mean other people's data tells the model more about a
    subject than that subject's own data does -- PROTOCOL.md's strongest
    relational tripwire. Recomputed here rather than read from a sibling run,
    so the comparison is split-matched and feature-matched by construction.
    """
    if r.protocol_key in ("loso", "LOSO"):
        return {"verdict": INCONCLUSIVE,
                "detail": ("this run IS the cross-subject arm; the ordering "
                           "check belongs on its within-subject counterpart")}
    lo = _mean(r.score(protocol_key="loso"))
    ws = r.reproduced_accuracy
    chance = 1.0 / r.n_classes
    thr = r.threshold()
    nums = {"within_subject": ws, "loso": lo, "margin": ws - lo,
            "chance": chance, "threshold": thr}
    if ws <= lo:
        both_at_chance = (ws < thr) and (lo < thr)
        if both_at_chance:
            return {"verdict": INCONCLUSIVE, "numbers": nums,
                    "detail": (f"LOSO {lo:.4f} >= within-subject {ws:.4f}, but "
                               f"both sit below the {thr:.3f} threshold -- two "
                               f"draws from the same null order arbitrarily, "
                               f"so the tripwire does not bite here")}
        return {"verdict": FAIL, "numbers": nums,
                "detail": (f"LOSO {lo:.4f} >= within-subject {ws:.4f} while "
                           f"the within-subject arm is above chance -- other "
                           f"subjects' data tells the model more about this "
                           f"subject than its own does")}
    return {"verdict": PASS, "numbers": nums,
            "detail": (f"within-subject {ws:.4f} > LOSO {lo:.4f}, margin "
                       f"{ws - lo:+.4f}")}


# ── the battery ─────────────────────────────────────────────────────────────

def run_all(r: Recon, logs: Path, n_perm: int = 200,
            only: Optional[List[int]] = None) -> List[Dict]:
    plan = [(1, lambda: gate_shuffle(r, n_perm)),
            (2, lambda: gate_rebuild(r)),
            (3, lambda: gate_replication(r, logs)),
            (4, lambda: gate_physiology(r)),
            (5, lambda: gate_adversarial(r)),
            (6, lambda: gate_degradation(r)),
            (7, lambda: gate_ordering(r, logs))]
    out = []
    from src.eval.verification import MUST_BE_DECIDED  # noqa: F401
    for num, fn in plan:
        if only and num not in only:
            out.append({"gate": num, "name": "(not requested)",
                        "verdict": INCONCLUSIVE, "numbers": {},
                        "detail": "skipped by --gates; a skipped gate is "
                                  "INCONCLUSIVE, never PASS",
                        "raised": False})
            continue
        out.append(fn())
    return out


def overall(gates: List[Dict]) -> str:
    """VERIFIED needs all seven PASS with gates 1, 2, 5 and 7 decided."""
    from src.eval.verification import (ARTIFACT, MUST_BE_DECIDED, UNRESOLVED,
                                       VERIFIED)
    by = {g["gate"]: g for g in gates}
    if any(g["verdict"] == FAIL for g in gates):
        return ARTIFACT
    if any(by.get(n, {}).get("verdict") != PASS for n in MUST_BE_DECIDED):
        return UNRESOLVED
    if all(g["verdict"] == PASS for g in gates):
        return VERIFIED
    return UNRESOLVED

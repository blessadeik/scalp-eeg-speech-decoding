"""
The automatic shuffle-label control, as a DISTRIBUTION.

PROTOCOL.md invariant 5 requires every experiment to ship its own shuffle control.
The part that is easy to get wrong is the verdict rule.

A single shuffle draw that clears the alpha=0.05 threshold means nothing: under
a clean pipeline about 5% of draws do, by construction. The project already has
one such draw on record — run 20260721_111305 at 0.2803 against a 0.272
threshold — and reading it as evidence of a defect would be a mistake. What
matters is the null's MEAN against chance, and where the observed metric falls
in the null.

So a run is marked INVALID when either:
  (a) the null's mean is significantly above chance — the pipeline manufactures
      signal from permuted labels, which is a real defect; or
  (b) the observed metric fails to exceed the 95th percentile of the null —
      the result is not distinguishable from its own null.

(b) will mark most of this project's 4-class runs INVALID, and that is the
correct reading of them: they are at chance. INVALID here means "not a usable
positive result", not "the code is broken". Both reasons are recorded so the
two cases are never confused.

Labels are permuted WITHIN subject, which destroys any relationship to the
signal while preserving each subject's class balance — so the null is a null
about decoding, not about class priors.

A CAVEAT ABOUT `p_empirical` UNDER WITHIN-SUBJECT PROTOCOLS
----------------------------------------------------------
Measured in S17, across 24 controlled cells on KaraOne spoken (7 classes,
chance 0.1429):

    within-subject 5-fold   null means 0.0620 - 0.1262   — BELOW chance
    LOSO                    null means 0.1420 - 0.1436   — on chance

Under LOSO the null behaves as one expects, and `p_empirical` reads as a test
against chance. Under a within-subject k-fold it does NOT. Permuting a
subject's labels and then training on k-1 of that subject's own folds does not
merely remove the signal — it trains the classifier on actively misleading
labels, and the fitted model then transfers that anti-correlation to the held-
out fold. The null therefore sits BELOW chance, and `p_empirical` becomes
anti-conservative as a test of "is this above chance".

The concrete failure mode: an S17 cell decoding at 0.1369 — *below* the 0.1429
chance level — cleared its own null at p=0.005. That is not a contradiction, it
is the column meaning something narrower than a reader assumes.

So: `p_empirical` answers "is this above what THIS pipeline produces with no
signal". Only where `null_mean_below_chance` is False does it also answer "is
this above chance". For the latter under a within-subject protocol, use the
exact binomial threshold and the group-level test from src/eval/stats.py. The
returned dict carries `null_mean_below_chance` so a reader need not rediscover
this from the numbers.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


def permute_within_subject(labels: np.ndarray, subjects: Sequence[str],
                           rng: np.random.Generator) -> np.ndarray:
    """Permute labels inside each subject, preserving per-subject balance."""
    out = np.array(labels, copy=True)
    subjects = np.asarray(subjects)
    for s in np.unique(subjects):
        idx = np.flatnonzero(subjects == s)
        out[idx] = rng.permutation(out[idx])
    return out


def _data_hash(labels, subjects) -> str:
    """Identity of the labels and subjects a null was built over.

    Computed from string forms so it works for integer and string labels alike,
    and only when checkpointing, so no existing caller pays for it.
    """
    h = hashlib.sha256()
    h.update("\x1e".join(str(v) for v in np.asarray(labels).tolist()).encode("utf-8"))
    h.update(b"\x1d")
    h.update("\x1f".join(str(x) for x in subjects).encode("utf-8"))
    return h.hexdigest()


def _write_checkpoint(path: Path, payload: Dict[str, object]) -> None:
    """Write atomically: a restart mid-write must leave the PREVIOUS checkpoint.

    os.replace is atomic on the same filesystem, so a reader only ever sees a
    complete file -- either the old one or the new one, never half of either.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def run_shuffle_control(run_once: Callable[[np.ndarray, int], float],
                        labels: np.ndarray,
                        subjects: Sequence[str],
                        n_shuffle: int = 200,
                        seed: int = 42,
                        observed: Optional[float] = None,
                        chance: Optional[float] = None,
                        progress: bool = True,
                        checkpoint: Optional[object] = None,
                        fingerprint: Optional[str] = None,
                        get_rng_state: Optional[Callable[[], Dict]] = None,
                        set_rng_state: Optional[Callable[[Dict], None]] = None,
                        progress_every: Optional[int] = None,
                        ) -> Dict[str, object]:
    """
    Build the empirical null and return the verdict.

    Parameters
    ----------
    run_once : called as run_once(permuted_labels, draw_index) and must run the
        IDENTICAL pipeline the parent run used — same alignment, same
        normalization, same protocol. Anything less and the null is not the
        null of the thing being tested.
    n_shuffle : 200 by default. Lower it with --n_shuffle for a quick pass; the
        number actually used is recorded, so a 20-draw null is never quoted as
        if it were a 200-draw one.

    checkpoint : optional path. When given, the null so far is written to disk
        after EVERY draw, atomically, together with the state of every random
        number generator a draw consumes; a relaunch with the same configuration
        resumes at the first unfinished draw. When None -- the default, and what
        every caller other than scripts/train.py passes -- behaviour, printed
        output and the returned dict are unchanged.
    fingerprint : identity of the pipeline configuration. A checkpoint whose
        fingerprint differs is REFUSED, not silently reused: a null assembled
        from two pipelines is the null of neither.
    get_rng_state, set_rng_state : hooks that capture and restore the caller's
        own generators. The permutation generator is handled here; the model's
        is the caller's business, and for scripts/train.py that is torch, numpy
        and python `random`. Restoring them is what makes a resumed null
        BIT-IDENTICAL to an uninterrupted one, rather than merely equivalent.
    progress_every : print every N draws. Defaults to 10% steps, as before.

    WHY CHECKPOINTING EXISTS. On 2026-09-09 a 50-draw control ran 4 h 01 min
    and was killed by a Windows Update planned restart after about 15 draws.
    Every draw was lost, because the null lived only in memory. It also printed
    only every fifth draw, about 75 minutes apart at ~15 min per draw, which
    made a healthy run look hung for over an hour.

    Returns a dict suitable for ResultLogger.set_shuffle_control().
    """
    rng = np.random.default_rng(seed)
    null: List[float] = []
    ckpt = Path(checkpoint) if checkpoint is not None else None
    data_hash = _data_hash(labels, subjects) if ckpt is not None else None
    resumed_from = 0

    if ckpt is not None and ckpt.exists():
        saved = json.loads(ckpt.read_text(encoding="utf-8"))
        problems: List[str] = []
        if saved.get("fingerprint") != fingerprint:
            problems.append(
                f"fingerprint {str(saved.get('fingerprint'))[:16]} does not match "
                f"{str(fingerprint)[:16]}, so the pipeline configuration changed")
        if int(saved.get("seed", -1)) != int(seed):
            problems.append(f"seed {saved.get('seed')} does not match {seed}")
        if saved.get("data_hash") != data_hash:
            problems.append("the labels or subjects differ from the checkpointed run")
        if (observed is not None and saved.get("observed") is not None
                and abs(float(saved["observed"]) - float(observed)) > 1e-9):
            problems.append(
                f"the parent run did not reproduce: observed {observed!r} now "
                f"against {saved['observed']!r} when the checkpoint was written")
        if problems:
            raise ValueError(
                f"refusing to resume the shuffle control from {ckpt}: "
                + "; ".join(problems)
                + ". A null assembled from two different pipelines is not the "
                  "null of either. Delete the checkpoint to start fresh.")
        null = [float(v) for v in saved["null"]][:n_shuffle]
        rng.bit_generator.state = saved["perm_rng_state"]
        if set_rng_state is not None and saved.get("rng_state") is not None:
            set_rng_state(saved["rng_state"])
        resumed_from = len(null)
        if progress:
            mean_so_far = float(np.mean(null)) if null else float("nan")
            print(f"    RESUMING shuffle control at draw {resumed_from + 1}/"
                  f"{n_shuffle}: {resumed_from} completed draws recovered from "
                  f"{ckpt.name}, null mean so far {mean_so_far:.4f}", flush=True)

    every = progress_every or max(1, n_shuffle // 10)
    t_start = time.time()
    for i in range(len(null), n_shuffle):
        permuted = permute_within_subject(labels, subjects, rng)
        null.append(float(run_once(permuted, i)))
        if ckpt is not None:
            # Captured AFTER the draw and BEFORE the next permutation, so the
            # saved state is exactly what the next draw would have started from.
            _write_checkpoint(ckpt, {
                "version": 1,
                "fingerprint": fingerprint,
                "seed": int(seed),
                "data_hash": data_hash,
                "observed": observed,
                "chance": chance,
                "null": null,
                "perm_rng_state": rng.bit_generator.state,
                "rng_state": (get_rng_state() if get_rng_state is not None
                              else None),
            })
        if progress and ((i + 1) % every == 0
                         or (ckpt is not None and i + 1 == n_shuffle)):
            msg = (f"    shuffle {i+1}/{n_shuffle}: "
                   f"null mean so far {np.mean(null):.4f}")
            if ckpt is not None:
                done = i + 1 - resumed_from
                rate = (time.time() - t_start) / max(done, 1)
                msg += (f"  ({rate / 60:.1f} min/draw, about "
                        f"{rate * (n_shuffle - i - 1) / 3600:.1f} h left, "
                        f"saved to disk)")
            print(msg, flush=True)

    arr = np.asarray(null, dtype=float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    se = sd / np.sqrt(len(arr)) if len(arr) else float("nan")
    p95 = float(np.percentile(arr, 95)) if len(arr) else float("nan")

    reasons: List[str] = []
    null_inflated = None
    # Not a defect and never a reason to invalidate — a reading flag. See the
    # module docstring: where this is True, p_empirical is anti-conservative as
    # a test against chance, because the null itself sits below chance.
    null_deflated = (bool(mean < chance - 2 * se)
                     if (chance is not None and len(arr) > 1 and se > 0)
                     else None)
    if chance is not None and len(arr) > 1 and se > 0:
        # One-sided: is the null's own mean above theoretical chance by more
        # than 2 standard errors? That is the pipeline-manufactures-signal test.
        z = (mean - chance) / se
        null_inflated = bool(z > 2.0)
        if null_inflated:
            reasons.append(
                f"null mean {mean:.4f} is {z:.1f} SE above chance {chance:.4f} "
                f"— the pipeline produces signal from permuted labels")

    p_emp = None
    below_null = None
    if observed is not None and len(arr):
        # Add-one empirical p-value: the observed value counts as one draw of
        # its own null, which keeps p from ever being exactly 0.
        p_emp = float((np.sum(arr >= observed) + 1) / (len(arr) + 1))
        below_null = bool(observed <= p95)
        if below_null:
            reasons.append(
                f"observed {observed:.4f} does not exceed the null's 95th "
                f"percentile {p95:.4f} (empirical p={p_emp:.3f})")

    verdict = "INVALID" if reasons else "OK"
    out = {
        "n_shuffle": int(len(arr)),
        "seed": seed,
        "null_mean": mean,
        "null_std": sd,
        "null_se": float(se),
        "null_p95": p95,
        "null_min": float(arr.min()) if len(arr) else None,
        "null_max": float(arr.max()) if len(arr) else None,
        "chance": chance,
        "observed": observed,
        "p_empirical": p_emp,
        "null_mean_above_chance": null_inflated,
        "null_mean_below_chance": null_deflated,
        "observed_within_null": below_null,
        "verdict": verdict,
        "reasons": reasons,
        "null_distribution": [round(v, 6) for v in null],
    }
    # Added only when checkpointing, so every other caller's run JSON keeps the
    # exact shape it had.
    if ckpt is not None:
        out["checkpointed"] = True
        out["resumed_from_draw"] = int(resumed_from)
    return out

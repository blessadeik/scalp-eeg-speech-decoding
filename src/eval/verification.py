"""
S2B — the seven-gate audit that decides whether a good number is real.

WHY THIS EXISTS
---------------
PROTOCOL.md's tripwire section says a trigger "does not mean the result is false;
it means the burden of proof has shifted". Until now there was nothing to shift
it to: `scripts/verify_breakthrough.py` was specified in S2B and never built,
so `/verify` has been broken for the whole project and every suspicious number
was audited by improvisation.

The concrete thing it has to settle: BCIC2020-3's pairwise mu effect separates
all 10 phrase pairs within subject in a band below the EMG floor, replicates on
neither other corpus, and transfers to no unseen subject. That is either this
project's first genuine positive or a corpus-specific artifact the band split
cannot catch, and no amount of further corpora will separate the two.

THE RULES THAT MAKE A GATE BATTERY WORTH ANYTHING
-------------------------------------------------
1. **An exception is a FAIL, never a PASS.** A gate that errors has not been
   satisfied. The `gate` decorator enforces this so no individual gate can
   forget, and so one raising gate cannot abort the battery and leave the rest
   unrun -- which would read as "we did not find a problem".
2. **A skipped gate is INCONCLUSIVE and must say why.** Silently dropping a
   gate turns a 5-of-7 audit into a 7-of-7 one.
3. **The battery must be able to return VERIFIED.** A test that can only ever
   fail tells you nothing, which is why `tests/test_verify_breakthrough.py`
   carries a synthetic-signal fixture as well as an injected-leak one.
4. **The reconstruction must reproduce the run.** Every gate re-runs the
   pipeline from the run's recorded provenance; if that reconstruction does not
   reproduce the logged accuracy, the gates are auditing a different
   experiment. `reconstruct()` asserts it rather than trusting it.

WHERE THIS DEVIATES FROM THE S2B SPEC, AND WHY
----------------------------------------------
The spec's Gate 1 requires "the null's mean is within 2 SE of theoretical
chance". That is right for LOSO and WRONG for a within-subject k-fold, and this
project has measured the difference: LOSO nulls land on chance (0.4999 over 40
cells) while within-subject nulls land BELOW it (0.4910), because permuting a
subject's labels and then training on that same subject's other folds trains on
actively misleading labels. Applying the literal rule would fail every
within-subject run for behaving exactly as `src/eval/shuffle_control.py`
documents. The implemented rule is therefore one-sided: the null must not be
INFLATED above chance. Deflation is expected, and is recorded rather than
penalised.
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.eval import protocols as P
from src.eval.stats import binom_sig_threshold, group_test
from src.models.bandpower import bandpower_features, make_classifier

PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"
VERIFIED, ARTIFACT, UNRESOLVED = "VERIFIED", "ARTIFACT", "INCONCLUSIVE"

# VERIFIED additionally requires these four to be DECIDED rather than skipped.
# They are the gates that can actually catch a leak; the others characterise a
# result that has already survived them.
MUST_BE_DECIDED = (1, 2, 5, 7)


def gate(number: int, name: str):
    """Wrap a gate so an exception becomes FAIL rather than aborting."""
    def deco(fn):
        @functools.wraps(fn)
        def inner(*a, **kw) -> Dict:
            try:
                out = fn(*a, **kw)
            except Exception as e:                       # noqa: BLE001
                return {"gate": number, "name": name, "verdict": FAIL,
                        "detail": f"{type(e).__name__}: {e}",
                        "numbers": {}, "raised": True}
            out.setdefault("gate", number)
            out.setdefault("name", name)
            out.setdefault("numbers", {})
            out.setdefault("raised", False)
            return out
        return inner
    return deco


# ── reconstruction ──────────────────────────────────────────────────────────

@dataclass
class Recon:
    """Everything needed to re-run a logged band-power experiment."""
    run: Dict
    bundle: object
    X: np.ndarray
    F: np.ndarray
    y: np.ndarray
    trials: List
    subj: np.ndarray
    rows: np.ndarray
    protocol_key: str
    seed: int
    n_classes: int
    corpus: str
    bands: List
    window: Sequence[float]
    tmin: float
    sfreq: float
    logged_accuracy: float
    reproduced_accuracy: float = field(default=float("nan"))

    def score(self, labels: Optional[np.ndarray] = None,
              F: Optional[np.ndarray] = None,
              keep: Optional[np.ndarray] = None,
              protocol_key: Optional[str] = None,
              seed: Optional[int] = None) -> List[float]:
        """
        Run the pipeline and return one accuracy per subject.

        This is the single primitive every gate is built from, so a gate cannot
        accidentally differ from the audited run in anything it did not mean to
        change. `keep` masks trials, `F` swaps the feature matrix, `seed` and
        `protocol_key` vary the split -- everything else is held fixed.
        """
        y = self.y if labels is None else np.asarray(labels)
        Fx = self.F if F is None else F
        pk = protocol_key or self.protocol_key
        sd = self.seed if seed is None else seed
        trials = self.trials
        if keep is not None:
            idx = np.flatnonzero(keep)
            trials = [trials[i] for i in idx]
            Fx, y = Fx[idx], y[idx]

        gen, _ = _generator(pk, trials, sd)
        by: Dict[str, Dict] = {}
        for tr, va, te, meta in gen:
            tr = np.concatenate([tr, va])
            if len(np.unique(y[tr])) < 2 or len(te) == 0:
                continue
            clf = make_classifier(sd).fit(Fx[tr], y[tr])
            r = by.setdefault(meta["test_subject"], {"c": 0, "n": 0})
            r["c"] += int((clf.predict(Fx[te]) == y[te]).sum())
            r["n"] += len(te)
        return [r["c"] / r["n"] for r in by.values() if r["n"]]

    def n_test_per_subject(self) -> int:
        folds = self.run.get("folds") or []
        if folds:
            return int(np.mean([f["n_test"] for f in folds]))
        return int(len(self.y) / max(len(set(self.subj)), 1))

    def threshold(self) -> float:
        return float(binom_sig_threshold(self.n_test_per_subject(),
                                         self.n_classes))


def _generator(key: str, trials, seed: int):
    if key in ("within_subject", "within-subject-5fold"):
        return (P.within_subject_kfold(trials, seed=seed, k=5, val_frac=0.2),
                P.WITHIN_SUBJECT_KFOLD)
    if key in ("loso", "LOSO"):
        return P.loso(trials, seed=seed, val_frac=0.2), P.LOSO
    raise ValueError(f"verification does not know protocol {key!r}")


def load_run(run_id: str, root: Path) -> Dict:
    p = root / "runs" / f"{run_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"no run {run_id} under {p.parent}")
    return json.loads(p.read_text(encoding="utf-8"))


def reconstruct(run: Dict, cache_dir: Optional[Path] = None,
                strict: bool = True) -> Recon:
    """
    Rebuild a logged band-power run from its recorded provenance.

    Raises if the reproduction does not match the logged accuracy, because
    every gate re-runs this pipeline: a reconstruction that differs would audit
    a different experiment than the one being questioned.
    """
    from sklearn.preprocessing import LabelEncoder

    from scripts.build_cache import load_cache

    cfg = run.get("config") or {}
    model = run.get("model")
    if model != "bandpower_lr":
        raise NotImplementedError(
            "reconstruction supports the band-power pipeline only; run "
            f"{run.get('run_id')} used model={model!r}. That covers 787 of "
            "this project's 975 runs and every cell S2B currently has to "
            "audit; an EEGNet reconstructor is a separate build.")

    key = cfg.get("cache") or run.get("cache")
    bundle = load_cache(key, **({"cache_dir": cache_dir} if cache_dir else {}))
    X = bundle.X
    if cfg.get("channels") == "scalp":
        from src.preprocessing.channels import select_channels
        X, _ = select_channels(X, "scalp", rereference=True)

    y_all = LabelEncoder().fit_transform(bundle.y)
    names = list(bundle.manifest.get("class_names", {}).keys())
    trials_all = bundle.trials

    # A pairwise task uses two of the cache's classes and relabels them binary.
    pair = cfg.get("pair")
    if pair:
        import dataclasses as _dc
        a, b = str(pair).split("|")
        ia, ib = names.index(a), names.index(b)
        rows = np.flatnonzero((y_all == ia) | (y_all == ib))
        y = (y_all[rows] == ib).astype(int)
        trials = [_dc.replace(t, label=int(v))
                  for t, v in zip([trials_all[i] for i in rows], y)]
    else:
        rows = np.arange(len(y_all))
        y = y_all
        trials = list(trials_all)

    bands = [tuple(b) for b in json.loads(str(cfg["feature_bands_hz"]))]
    window = (float(cfg.get("tmin", 0.0)), float(cfg.get("tmax", 0.0)))
    sfreq = float(cfg.get("sfreq", 128.0))
    # `window` is the ABSOLUTE epoch interval; bandpower_features needs the
    # epoch's own start to turn it into samples. ds003626 is the case that
    # matters: its action window begins 1.0 s into an epoch starting at -0.5 s.
    epoch_tmin = float((bundle.manifest.get("config") or {}).get("tmin",
                                                                window[0]))
    F = bandpower_features(X, sfreq, epoch_tmin, window, bands)[rows]

    r = Recon(run=run, bundle=bundle, X=X[rows], F=F, y=y, trials=trials,
              subj=np.array([t.subject for t in trials]), rows=rows,
              protocol_key=(cfg.get("protocol_key")
                            or ("loso" if run.get("protocol") == "LOSO"
                                else "within_subject")),
              seed=int(cfg.get("seed", run.get("seed") or 42)),
              n_classes=int(run["n_classes"]), corpus=cfg.get("corpus", ""),
              bands=bands, window=window, tmin=epoch_tmin, sfreq=sfreq,
              logged_accuracy=float(run["accuracy"]))

    r.reproduced_accuracy = float(np.mean(r.score()))
    if strict and abs(r.reproduced_accuracy - r.logged_accuracy) > 1e-6:
        raise AssertionError(
            f"reconstruction does not reproduce run {run.get('run_id')}: "
            f"logged {r.logged_accuracy:.10f}, rebuilt "
            f"{r.reproduced_accuracy:.10f}. Every gate re-runs this pipeline, "
            f"so auditing it would audit a different experiment.")
    return r

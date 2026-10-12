"""
S3 — subject-level distribution alignment.

WHY THIS EXISTS, AND WHY IT IS OVERDUE
--------------------------------------
This project's headline claim is a CROSS-SUBJECT NULL: word identity does not
decode from one person's EEG to another's, replicated on ds003626, KaraOne and
BCIC2020-3 and corroborated by the field's own 2026 benchmarks.

Until now that claim was made without ever running the standard method for
making cross-subject transfer work. `docs/RESCUE_PLAN_v2.md` §3.1 calls
Euclidean Alignment "the largest single omission" and expects 5-10 points
cross-subject where signal exists. Claiming a null while never applying the
technique designed to defeat it is not a defensible position, and it is the
first thing a reviewer would ask about.

WHAT ALIGNMENT DOES
-------------------
Every subject's EEG has its own gross spatial covariance -- different head
shape, skull thickness, cap placement, impedances. Pooling raw trials from N-1
subjects and testing on subject N asks the model to spend its capacity on that
nuisance structure before it can reach anything about the task.

Alignment removes it. For subject s with trials X_s^n in R^{C x T}:

    R_bar_s = (1/N_s) sum_n X_s^n (X_s^n)^T        # C x C mean spatial covariance
    X_tilde_s^n = R_bar_s^{-1/2} X_s^n

After this every subject's mean spatial covariance is the identity, so
inter-subject amplitude scaling and covariance differences are gone.
(He & Wu 2020, IEEE TBME 67(2):399-410.)

`RiemannianAlignment` is the same idea on the SPD manifold: re-centre at the
Riemannian geometric mean rather than the Euclidean one, which respects the
curvature of the space covariance matrices actually live in
(Zanini et al. 2018, IEEE TBME 65(5):1107-1116). Both classes end up producing
one whitening matrix W per subject and applying `X_tilde = W @ X`, so they are
interchangeable at the call site and differ only in which mean W comes from.

THE TWO RULES THAT MAKE THIS LEAKAGE-FREE
-----------------------------------------
1. **Fitted per subject, independently.** There is no shared or global reference
   matrix. Each training subject gets its own R_bar from its own trials; the
   test subject gets its own from its own trials. `align_by_subject` enforces
   this and `tests/test_alignment.py` asserts that aligning two subjects
   together equals aligning each alone.

2. **Label-free, always.** `fit` takes no `y` — the signature makes the
   violation impossible rather than merely discouraged. Using the TARGET
   subject's UNLABELLED trials is permitted by PROTOCOL.md invariant 3, but any
   run that does so must record `uses_target_unlabelled=True` in its JSON. That
   is the caller's job and `alignment_uses_target_unlabelled()` below returns
   the right value for each mode so it cannot be got wrong by hand.

TRANSDUCTIVE VS INDUCTIVE, AND WHY BOTH ARE REPORTED
-----------------------------------------------------
`transductive` computes R_bar from ALL of the target subject's trials. It is
label-free and therefore legitimate, but it needs the whole recording in advance
— which a clinic does not have.

`inductive` computes it from the FIRST K trials only (10/20/40), which is what
is actually deployable. A reviewer will ask which was used, and reporting only
the transductive number would overstate what the method delivers in practice.
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

__all__ = ["EuclideanAlignment", "RiemannianAlignment", "make_aligner",
           "align_by_subject", "ALIGNMENT_MODES",
           "alignment_uses_target_unlabelled"]

ALIGNMENT_MODES = ("none", "ea_transductive", "ea_inductive10",
                   "ea_inductive20", "ea_inductive40", "ra")


def _inv_sqrt(M: np.ndarray, reg: float) -> np.ndarray:
    """
    M^{-1/2} by eigendecomposition, with eigenvalues floored at `reg * max_eig`.

    Flooring rather than pseudo-inverting: a rank-deficient covariance (a
    duplicated or flat channel, which real recordings do produce) otherwise
    gives infinite gain on the null directions and turns the whole trial to NaN.
    """
    w, V = np.linalg.eigh((M + M.T) / 2.0)      # symmetrise against drift
    floor = reg * max(float(w.max()), np.finfo(float).tiny)
    w = np.maximum(w, floor)
    return (V * (w ** -0.5)) @ V.T


def _mean_cov(X: np.ndarray) -> np.ndarray:
    """Mean spatial covariance over trials. X is (n_trials, C, T)."""
    if X.ndim != 3:
        raise ValueError(f"expected (n_trials, n_channels, n_times), got {X.shape}")
    C = np.einsum("nit,njt->nij", X, X) / X.shape[2]
    return C.mean(0)


class _BaseAlignment:
    """Shared machinery: both variants reduce to one whitening matrix W."""

    def __init__(self, reg: float = 1e-6):
        self.reg = reg
        self.W_: Optional[np.ndarray] = None

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.W_ is None:
            raise RuntimeError("fit() must be called before transform()")
        out = np.einsum("ij,njt->nit", self.W_, X.astype(np.float64))
        if not np.isfinite(out).all():
            raise FloatingPointError("alignment produced non-finite output")
        return out.astype(X.dtype, copy=False)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class EuclideanAlignment(_BaseAlignment):
    """
    R_bar = (1/N) sum_n X_n X_n^T ;  X_tilde_n = R_bar^{-1/2} X_n

    He & Wu (2020), IEEE TBME 67(2):399-410.
    """

    def __init__(self, mode: str, n_ref_trials: Optional[int] = None,
                 reg: float = 1e-6):
        super().__init__(reg)
        if mode not in ("transductive", "inductive"):
            raise ValueError(f"mode must be 'transductive' or 'inductive', "
                             f"got {mode!r}")
        self.mode = mode
        self.n_ref_trials = n_ref_trials

    def fit(self, X: np.ndarray) -> "EuclideanAlignment":
        if self.mode == "inductive":
            if not self.n_ref_trials:
                raise ValueError("inductive mode needs n_ref_trials")
            # Fewer trials than requested is not an error — a short session is a
            # real deployment case — but the reference is then simply all of them.
            ref = X[: self.n_ref_trials]
        else:
            ref = X
        self.W_ = _inv_sqrt(_mean_cov(ref.astype(np.float64)), self.reg)
        return self


class RiemannianAlignment(_BaseAlignment):
    """
    C_tilde = M^{-1/2} C M^{-1/2}, M = Riemannian geometric mean of the
    per-trial covariances.

    Zanini et al. (2018), IEEE TBME 65(5):1107-1116. Applied to the TIME SERIES
    (`X_tilde = M^{-1/2} X`) rather than to covariance matrices directly, so the
    output stays a (n_trials, C, T) array that EEGNet, ShallowConvNet and the
    band-power decoder can all consume unchanged.
    """

    def fit(self, X: np.ndarray) -> "RiemannianAlignment":
        from pyriemann.utils.mean import mean_riemann

        Xd = X.astype(np.float64)
        C = np.einsum("nit,njt->nij", Xd, Xd) / Xd.shape[2]
        # Ledoit-style ridge so mean_riemann sees strictly positive-definite
        # input; without it a single rank-deficient trial aborts the mean.
        C = C + np.eye(C.shape[1]) * (self.reg * np.trace(C.mean(0)) / C.shape[1])
        self.W_ = _inv_sqrt(mean_riemann(C), self.reg)
        return self


def make_aligner(name: str):
    """Construct the aligner for a `--align` value. `none` returns None."""
    if name == "none":
        return None
    if name == "ra":
        return RiemannianAlignment()
    if name == "ea_transductive":
        return EuclideanAlignment(mode="transductive")
    if name.startswith("ea_inductive"):
        tail = name[len("ea_inductive"):]
        if not tail.isdigit():
            raise ValueError(f"unknown alignment mode {name!r}; "
                             f"expected one of {ALIGNMENT_MODES}")
        return EuclideanAlignment(mode="inductive", n_ref_trials=int(tail))
    raise ValueError(f"unknown alignment mode {name!r}; "
                     f"expected one of {ALIGNMENT_MODES}")


def alignment_uses_target_unlabelled(name: str) -> bool:
    """
    Does this mode read the target subject's own (unlabelled) trials?

    True for every mode except `none`. Returned by a function rather than left
    to each caller so the run JSON's `uses_target_unlabelled` flag — which is
    what PROTOCOL.md invariant 3 is audited on — cannot drift out of step with
    what was actually done.
    """
    return name != "none"


def align_by_subject(X: np.ndarray, subjects: Sequence[str],
                     mode: str) -> np.ndarray:
    """
    Align each subject's trials using only that subject's own data.

    `mode == "none"` returns the input array ITSELF, not a copy — so the
    unaligned path is byte-identical to what it was before this module existed
    and no historical run can shift by a rounding step.
    """
    if mode == "none":
        return X
    subs = np.asarray(subjects)
    if len(subs) != len(X):
        raise ValueError(f"{len(subs)} subject labels for {len(X)} trials")
    out = np.empty_like(X)
    for s in np.unique(subs):
        idx = np.flatnonzero(subs == s)
        out[idx] = make_aligner(mode).fit_transform(X[idx])
    return out
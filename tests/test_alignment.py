"""
S3 — Euclidean and Riemannian alignment.

The load-bearing test is `test_*_whitens_the_mean_covariance_to_identity`. That
is the property the whole method claims: after alignment each subject's mean
covariance is the identity, so between-subject differences in gross spatial
covariance — which is what a pooled cross-subject model otherwise spends its
capacity on — are removed. If that assertion does not hold, the transform is not
alignment whatever else it does, and any accuracy change it produces is
unexplained.

Two properties matter almost as much and are easy to get wrong:

  * alignment must be fitted PER SUBJECT from that subject's own trials, with no
    shared reference matrix. A global reference would leak one subject's
    statistics into another's representation and would not be deployable.
  * alignment must be LABEL-FREE. It may use the target subject's unlabelled
    trials (PROTOCOL.md invariant 3) but never their labels, so `fit` does not
    accept `y` at all — the API makes the violation impossible rather than
    merely discouraged.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.alignment import (
    EuclideanAlignment, RiemannianAlignment, align_by_subject, make_aligner,
)


def _subject(n=60, C=8, T=128, scale=1.0, seed=0):
    """Trials with a deliberately non-identity spatial covariance."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(C, C)) + np.eye(C) * 2.0
    return np.einsum("ij,njt->nit", mix, rng.normal(size=(n, C, T))) * scale


def _mean_cov(X):
    C = np.einsum("nit,njt->nij", X, X) / X.shape[2]
    return C.mean(0)


def test_euclidean_whitens_the_mean_covariance_to_identity():
    X = _subject(seed=1)
    ea = EuclideanAlignment(mode="transductive").fit(X)
    M = _mean_cov(ea.transform(X))
    err = np.linalg.norm(M - np.eye(M.shape[0]), ord="fro")
    assert err < 1e-3, f"mean covariance is {err:.2e} from identity"


def test_riemannian_whitens_the_riemannian_mean_to_identity():
    """
    RA re-centres at the GEOMETRIC mean, so the Riemannian mean of the aligned
    covariances is the identity — the Euclidean mean is not, and asserting the
    wrong one would be a silent misreading of what RA does.
    """
    from pyriemann.utils.mean import mean_riemann

    X = _subject(seed=2)
    ra = RiemannianAlignment().fit(X)
    Xa = ra.transform(X)
    C = np.einsum("nit,njt->nij", Xa, Xa) / Xa.shape[2]
    C += np.eye(C.shape[1]) * 1e-10 * np.trace(C.mean(0))
    M = mean_riemann(C)
    err = np.linalg.norm(M - np.eye(M.shape[0]), ord="fro")
    assert err < 1e-3, f"Riemannian mean is {err:.2e} from identity"


def test_alignment_removes_a_pure_scale_difference_between_subjects():
    """
    The clearest thing alignment should fix: two subjects identical but for a
    gain factor should become indistinguishable in covariance.
    """
    A = _subject(scale=1.0, seed=3)
    B = _subject(scale=25.0, seed=3)          # same generator, different gain
    before = np.linalg.norm(_mean_cov(A) - _mean_cov(B), ord="fro")
    a = EuclideanAlignment(mode="transductive").fit(A).transform(A)
    b = EuclideanAlignment(mode="transductive").fit(B).transform(B)
    after = np.linalg.norm(_mean_cov(a) - _mean_cov(b), ord="fro")
    assert after < before / 100


def test_inductive_uses_only_the_first_n_trials():
    """
    The deployable variant: the reference comes from the first K trials, so it
    must be computable before the rest of the session exists.
    """
    X = _subject(n=80, seed=4)
    ind = EuclideanAlignment(mode="inductive", n_ref_trials=20).fit(X)
    head = EuclideanAlignment(mode="transductive").fit(X[:20])
    assert np.allclose(ind.W_, head.W_, atol=1e-10)
    # ...and it differs from using everything, or the distinction is empty.
    full = EuclideanAlignment(mode="transductive").fit(X)
    assert not np.allclose(ind.W_, full.W_, atol=1e-6)


def test_inductive_requires_n_ref_trials():
    with pytest.raises(ValueError):
        EuclideanAlignment(mode="inductive").fit(_subject())


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        EuclideanAlignment(mode="sideways")


def test_fit_takes_no_labels():
    """Invariant 3: alignment is label-free. The API must make that impossible
    to violate, not merely document it."""
    import inspect
    for cls in (EuclideanAlignment, RiemannianAlignment):
        params = list(inspect.signature(cls.fit).parameters)
        assert params == ["self", "X"], f"{cls.__name__}.fit exposes {params}"


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        EuclideanAlignment(mode="transductive").transform(_subject())


def test_output_is_finite_for_a_rank_deficient_subject():
    """Eigenvalue flooring must survive a degenerate covariance."""
    X = _subject(C=8, seed=5)
    X[:, 3] = X[:, 2]                      # duplicate a channel -> singular
    out = EuclideanAlignment(mode="transductive").fit(X).transform(X)
    assert np.isfinite(out).all()


def test_align_by_subject_fits_each_subject_independently():
    """
    No shared reference matrix. Aligning two subjects together must give exactly
    what aligning each alone gives.
    """
    A, B = _subject(seed=6), _subject(scale=10.0, seed=7)
    X = np.concatenate([A, B])
    subs = np.array(["s1"] * len(A) + ["s2"] * len(B))
    out = align_by_subject(X, subs, "ea_transductive")
    exp_a = EuclideanAlignment(mode="transductive").fit(A).transform(A)
    exp_b = EuclideanAlignment(mode="transductive").fit(B).transform(B)
    assert np.allclose(out[: len(A)], exp_a, atol=1e-10)
    assert np.allclose(out[len(A):], exp_b, atol=1e-10)


def test_align_by_subject_none_is_a_byte_exact_no_op():
    """
    The no-op check that protects every historical run: `--align none` must not
    perturb the unaligned path at all.
    """
    X = _subject(seed=8)
    subs = np.array(["s1"] * len(X))
    out = align_by_subject(X, subs, "none")
    assert out is X


def test_make_aligner_covers_every_documented_mode():
    for name in ("ea_transductive", "ea_inductive10", "ea_inductive20",
                 "ea_inductive40", "ra"):
        assert make_aligner(name) is not None
    with pytest.raises(ValueError):
        make_aligner("ea_inductive_lots")


def test_alignment_preserves_shape_and_dtype_contract():
    X = _subject(n=13, C=8, T=64, seed=9).astype(np.float32)
    out = align_by_subject(X, np.array(["s"] * 13), "ea_transductive")
    assert out.shape == X.shape
    assert out.dtype == np.float32
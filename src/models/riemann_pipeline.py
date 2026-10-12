"""
S9 -- a Riemannian decoder that is actually a fair comparator.

WHY THE EXISTING ONE IS NOT
----------------------------
`scripts/train_riemann.py` runs `Covariances(oas) -> TangentSpace -> LR` on the
full montage over one wideband. On ds003626 that is a 128x128 covariance, so
the tangent vector has 128*129/2 = 8,256 dimensions, fitted from about a
thousand trials. RESCUE_PLAN_v2 3.3 calls this out: it is ill-posed, OAS
shrinkage does not rescue it, there is no per-subject re-centring, and a single
1-45 Hz band discards all frequency-specific spatial structure. Every
comparison drawn against it has been against a straw man.

WHY IT IS WORTH REBUILDING NOW, SPECIFICALLY
---------------------------------------------
Phase 1 found the class information is weak and DISTRIBUTED across many
channel x band features: removing any of them lost accuracy, and no reduction
helped. But every feature this project has ever computed is PER-CHANNEL power.
Band power has no cross-channel term at all -- it sees each electrode's
marginal and nothing about which electrodes co-vary. A spatial pattern observed
only through its marginals looks exactly like "weak and distributed", which is
what Phase 1 measured.

Covariance is the cross-channel term. That makes this the largest untested gap
in the representation, and MDM in particular is the right tool at these trial
counts: it is a nearest-centroid on the manifold, so it fits one SPD matrix per
class rather than a coefficient per feature. KaraOne has ~33 training rows per
fold; a tangent-space linear model there is hopeless where MDM is not.

THE ONE OPTIMISATION THAT MAKES THE GRID AFFORDABLE
----------------------------------------------------
Any linear spatial reduction is a congruence on the covariance:

    cov(W X) = W cov(X) W^T

So the full-channel covariance is computed ONCE per band, and every reduction
-- ROI selection, or PCA to k components -- becomes a small matrix product
rather than a re-projection of the time series and a fresh covariance. It also
means the PCA can be fitted from the mean TRAINING covariance's eigenvectors,
which is the same subspace spatial PCA would find, without ever touching a test
trial.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-12
# OAS on a 128x128 matrix from ~150 trials shrinks hard; this is
# applied at the REDUCED dimension instead, where the estimation
# problem actually lives.
DEFAULT_SHRINKAGE = 0.05

# Matches src.models.bandpower.FILTER_BANK, restated here so this
# module does not import the band-power path it is compared against.
FILTER_BANK_6 = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0),
                 (13.0, 20.0), (20.0, 30.0), (30.0, 45.0))


def covariances(X: np.ndarray, estimator: str = "scm") -> np.ndarray:
    """
    (n_trials, n_channels, n_channels). SAMPLE covariance by default, and the
    default matters.

    The congruence identity `cov(W X) = W cov(X) W^T` -- the optimisation this
    whole module is built on -- holds for the SAMPLE covariance and NOT for a
    shrunk one, because OAS picks its shrinkage coefficient from the dimension
    and eigenvalue spread of the matrix it is given. Reducing an OAS covariance
    by congruence yields something that is not the OAS covariance of the
    reduced signal, and a numerical check of the two disagrees outright.

    So the shrinkage moves AFTER the reduction, via `shrink()`, which is also
    where it belongs statistically: the ill-conditioning a shrinkage estimator
    exists to fix is a property of the dimension the classifier actually works
    in, not of the 128-channel matrix it was projected from.
    """
    from pyriemann.estimation import Covariances
    return Covariances(estimator=estimator).fit_transform(X)


def shrink(C: np.ndarray, alpha: float) -> np.ndarray:
    """
    (1-a) C + a * (tr C / k) I -- Ledoit-Wolf-style shrinkage toward a scaled
    identity, applied at the reduced dimension.
    """
    C = np.asarray(C, dtype=np.float64)
    if alpha <= 0.0:
        return C
    k = C.shape[-1]
    mu = np.trace(C, axis1=1, axis2=2)[:, None, None] / k
    return (1.0 - alpha) * C + alpha * mu * np.eye(k)


def roi_projection(roi_idx: Sequence[int], n_channels: int) -> np.ndarray:
    """Channel selection written as a projection, so every reduction is a W."""
    W = np.zeros((len(roi_idx), n_channels))
    for r, c in enumerate(roi_idx):
        W[r, c] = 1.0
    return W


def pca_projection(C_train: np.ndarray, k: int) -> np.ndarray:
    """
    Top-k spatial components from the mean TRAINING covariance.

    The eigenvectors of the mean covariance span the same subspace spatial PCA
    on the concatenated time series would find, so this is PCA -- computed from
    quantities already in hand, and provably free of test data because only
    training covariances enter the mean.
    """
    M = np.asarray(C_train, dtype=np.float64).mean(axis=0)
    M = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M)
    k = int(min(k, M.shape[0]))
    return vecs[:, ::-1][:, :k].T                      # (k, n_channels)


def reduce_cov(C: np.ndarray, W: Optional[np.ndarray],
               alpha: float = DEFAULT_SHRINKAGE) -> np.ndarray:
    """
    W C W^T for every trial, then shrinkage, then an SPD floor.

    Order matters: shrinking before the congruence would break the identity
    this module relies on (see `covariances`), and would also regularise the
    wrong dimension.
    """
    if W is None:
        out = np.asarray(C, dtype=np.float64)
    else:
        Wd = np.asarray(W, dtype=np.float64)
        # C is left in its stored dtype; einsum promotes the result to
        # float64 without copying the whole (n, ch, ch) array first.
        out = np.einsum("ij,njk,lk->nil", Wd, C, Wd)
    out = 0.5 * (out + np.transpose(out, (0, 2, 1)))
    out = shrink(out, alpha)
    tr = np.trace(out, axis1=1, axis2=2).mean() / out.shape[1]
    return out + np.eye(out.shape[1]) * max(tr * 1e-9, EPS)


def riemann_reference(C_train: np.ndarray) -> np.ndarray:
    """Riemannian geometric mean of the TRAINING covariances."""
    from pyriemann.utils.mean import mean_riemann
    return mean_riemann(np.asarray(C_train, dtype=np.float64))


def recenter(C: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    C_tilde = M^-1/2 C M^-1/2  (Zanini et al. 2018, IEEE TBME 65(5):1107-1116).

    Within-subject this is a whitening against that subject's own resting
    geometry rather than a cross-subject alignment, and the reference is
    estimated from training trials only either way.
    """
    from pyriemann.utils.base import invsqrtm
    P = invsqrtm(np.asarray(ref, dtype=np.float64))
    return np.einsum("ij,njk,kl->nil", P, np.asarray(C, dtype=np.float64), P)


def make_riemann_clf(kind: str, seed: int, C_reg: float = 0.1):
    """MDM / FgMDM / tangent-space logistic regression."""
    if kind == "mdm":
        from pyriemann.classification import MDM
        return MDM(metric="riemann")
    if kind == "fgmdm":
        from pyriemann.classification import FgMDM
        return FgMDM(metric="riemann")
    if kind == "ts_lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from pyriemann.tangentspace import TangentSpace
        return make_pipeline(
            TangentSpace(metric="riemann"), StandardScaler(),
            LogisticRegression(C=C_reg, max_iter=2000, random_state=seed))
    raise ValueError(f"unknown classifier {kind}")


def tangent_dim(k: int, n_bands: int = 1) -> int:
    """Feature count a tangent-space model would carry. S9 wants < n_train/5."""
    return n_bands * k * (k + 1) // 2


class RiemannConfig:
    """One rung of the S9 grid."""

    def __init__(self, name: str, clf: str, reduction: str,
                 n_comp: Optional[int] = None, bands: Optional[Sequence] = None,
                 recenter: bool = False, why: str = ""):
        self.name = name
        self.clf = clf
        self.reduction = reduction            # "none" | "roi" | "pca"
        self.n_comp = n_comp
        self.bands = bands                    # None -> the cache's own band
        self.recenter = recenter
        self.why = why

    @property
    def n_bands(self) -> int:
        return 1 if self.bands is None else len(self.bands)

    def n_reduced(self, n_channels: int, n_roi: Optional[int]) -> int:
        if self.reduction == "none":
            return n_channels
        if self.reduction == "roi":
            return n_roi or n_channels
        return min(self.n_comp or n_channels, n_channels)

    def dims(self, n_channels: int, n_roi: Optional[int],
             n_classes: int = 2) -> int:
        """
        Free parameters the classifier actually fits, which is the quantity
        S9's `< n_train/5` rule is about.

        These differ by a large factor and the distinction is the reason this
        stage exists. A tangent-space model fits one coefficient per feature,
        so its count is n_bands * k(k+1)/2. MDM fits one SPD matrix per CLASS
        -- n_classes * k(k+1)/2 -- which is why it stays well-posed at trial
        counts where the tangent-space model cannot. Counting MDM as k*k, as
        an earlier version did, was both wrong and flattering to it.
        """
        k = self.n_reduced(n_channels, n_roi)
        if self.clf == "ts_lr":
            return tangent_dim(k, self.n_bands)
        # FgMDM applies a geodesic filter (tangent-space LDA) before MDM, so it
        # carries both costs.
        per_class = n_classes * tangent_dim(k)
        return per_class + (tangent_dim(k) if self.clf == "fgmdm" else 0)

    def projection(self, C_train: np.ndarray, roi_idx, n_channels: int):
        if self.reduction == "none":
            return None
        if self.reduction == "roi":
            if roi_idx is None:
                raise ValueError(f"{self.name} needs an ROI, none available")
            return roi_projection(roi_idx, n_channels)
        return pca_projection(C_train, int(self.n_comp))

    def fit_predict(self, C_wide, X, sfreq, y, tr, te, roi_idx,
                    n_channels: int, seed: int,
                    alpha: float = DEFAULT_SHRINKAGE) -> np.ndarray:
        """
        Every fitted quantity -- projection, re-centring reference, classifier
        -- is estimated from `tr` rows only.

        `C_wide` is the full-channel covariance over the cache's own band,
        computed once by the caller. Single-band configs never touch `X`.

        Multi-band configs REDUCE FIRST and filter afterwards: the projection
        is fitted on the wideband training covariance, applied to the time
        series, and per-band covariances are taken on the k-channel result.
        The alternative -- a full-channel covariance per band, then a per-band
        projection -- would hold about 900 MB for ds003626 and buys only a
        per-band choice of subspace. The reduction stays train-only either way.
        """
        W = self.projection(C_wide[tr], roi_idx, n_channels)

        if self.bands is None:
            R = reduce_cov(C_wide, W, alpha)
            if self.recenter:
                R = recenter(R, riemann_reference(R[tr]))
            return make_riemann_clf(self.clf, seed).fit(
                R[tr], y[tr]).predict(R[te])

        if self.clf != "ts_lr":
            raise ValueError(f"{self.name}: {self.clf} is a centroid distance "
                             f"and has no natural way to combine bands")
        from src.models.bandpower import band_component
        Xr = X if W is None else np.einsum(
            "ij,njt->nit", np.asarray(W, dtype=np.float64), X)
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from pyriemann.tangentspace import TangentSpace
        f_tr, f_te = [], []
        for b in self.bands:
            R = reduce_cov(covariances(band_component(Xr, sfreq, b)), None,
                           alpha)
            if self.recenter:
                R = recenter(R, riemann_reference(R[tr]))
            ts = TangentSpace(metric="riemann").fit(R[tr])
            f_tr.append(ts.transform(R[tr]))
            f_te.append(ts.transform(R[te]))
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000, random_state=seed))
        return pipe.fit(np.concatenate(f_tr, axis=1),
                        y[tr]).predict(np.concatenate(f_te, axis=1))


# The grid. Q0 reproduces the mis-specified legacy pipeline so the rebuild is
# measured against what it replaces, not only against band power.
GRID: "Dict[str, RiemannConfig]" = {c.name: c for c in [
    RiemannConfig("Q0_legacy_ts_full", "ts_lr", "none", why=(
        "the existing scripts/train_riemann.py: full montage, one wideband, "
        "tangent space. 8,256 features from ~1,000 trials on ds003626")),
    RiemannConfig("Q1_mdm_full", "mdm", "none", why=(
        "same covariances, MDM instead of tangent space -- one SPD matrix per "
        "class rather than a coefficient per feature")),
    RiemannConfig("Q2_mdm_pca16", "mdm", "pca", n_comp=16, why=(
        "train-fitted spatial PCA to 16 components, then MDM")),
    RiemannConfig("Q3_mdm_pca16_rc", "mdm", "pca", n_comp=16, recenter=True,
                  why="adds per-subject Riemannian re-centring (Zanini 2018)"),
    RiemannConfig("Q4_fgmdm_pca16", "fgmdm", "pca", n_comp=16, why=(
        "FgMDM: a geodesic-filtered MDM, more capacity than MDM and far less "
        "than a full tangent-space model")),
    RiemannConfig("Q5_ts_pca16", "ts_lr", "pca", n_comp=16, why=(
        "tangent space at a defensible dimension -- 136 features, not 8,256")),
    RiemannConfig("Q6_mdm_roi", "mdm", "roi", why=(
        "anatomical reduction instead of a fitted one, so the comparison is "
        "location against variance")),
    RiemannConfig("Q7_ts_pca8_fb", "ts_lr", "pca", n_comp=8,
                  bands=FILTER_BANK_6, why=(
        "the filter bank RESCUE_PLAN_v2 3.3 asks for: a single 1-45 Hz "
        "covariance discards all frequency-specific spatial structure. 8 "
        "components x 6 bands = 216 tangent features")),
]}

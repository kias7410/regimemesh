"""Strictly Causal Wasserstein Gaussian HMM (Option C - Generative Model 2).

Inspired by:
  - Boukardagha (2026), Wasserstein HMM (arXiv:2603.04441):
    Strictly causal rolling Gaussian HMM with 2-Wasserstein (Bures-Wasserstein)
    template identity tracking across rolling windows.

Design highlights:
  - Pure NumPy/SciPy log-space Baum-Welch EM (no external hmmlearn dependency).
  - Supports diagonal ("diag", recommended for d=6..15) or ridge-regularized full
    ("full") covariance matrices (Sigma_k + cov_reg * I).
  - Sticky Dirichlet transition prior prevents erratic HMM regime chatter.
  - Strictly causal Forward-Only online filtering (zero Backward pass = zero lookahead).
  - Exact 2-Wasserstein (Bures-Wasserstein) Hungarian alignment across rolling windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from ..preprocess import CausalRobustScaler

CovType = Literal["diag", "full"]


@dataclass
class WassersteinHMMConfig:
    """Configuration for strictly causal Wasserstein Gaussian HMM."""

    n_regimes: int = 2
    covariance_type: CovType = "diag"
    cov_reg: float = 0.05          # Ridge regularization epsilon on covariance diagonal
    sticky_prior: float = 10.0     # Dirichlet self-transition pseudo-count (reduces chatter)
    max_iter: int = 40
    n_init: int = 4
    tol: float = 1e-4
    use_robust_scaler: bool = True
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99
    seed: Optional[int] = 42


@dataclass
class WassersteinHMMFitResult:
    """Output from fitting WassersteinHMM on a historical window."""

    means: np.ndarray              # shape (K, d) in scaled space
    covs: np.ndarray               # shape (K, d) for diag, or (K, d, d) for full
    means_raw: np.ndarray          # shape (K, d) in raw feature space
    covs_raw: np.ndarray           # shape (K, d) or (K, d, d) in raw feature space
    trans_mat: np.ndarray          # shape (K, K)
    init_probs: np.ndarray         # shape (K,)
    probs: np.ndarray              # shape (T, K) filtered/smoothed training posteriors
    labels: np.ndarray             # shape (T,)
    log_likelihood: float


def _sym_sqrtm(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Symmetric positive semi-definite matrix square root via eigendecomposition."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = eigh(sym)
    vals = np.maximum(vals, eps)
    return (vecs * np.sqrt(vals)) @ vecs.T


def bures_wasserstein_sq(
    mu1: np.ndarray,
    cov1: np.ndarray,
    mu2: np.ndarray,
    cov2: np.ndarray,
) -> float:
    """Exact squared 2-Wasserstein (Bures-Wasserstein) distance between N(mu1, cov1) and N(mu2, cov2).

    W_2^2 = ||mu1 - mu2||_2^2 + Tr(Sigma_1 + Sigma_2 - 2 * (Sigma_1^{1/2} Sigma_2 Sigma_1^{1/2})^{1/2})

    Accepts either 1D diagonal variance vectors (d,) or 2D full covariance matrices (d, d).
    """
    mean_term = float(np.sum((mu1 - mu2) ** 2))
    if cov1.ndim == 1 and cov2.ndim == 1:
        # Exact closed-form for diagonal covariances: sum_j (sigma1_j - sigma2_j)^2
        s1 = np.sqrt(np.maximum(cov1, 1e-12))
        s2 = np.sqrt(np.maximum(cov2, 1e-12))
        cov_term = float(np.sum((s1 - s2) ** 2))
        return max(mean_term + cov_term, 0.0)

    c1 = np.diag(cov1) if cov1.ndim == 1 else cov1
    c2 = np.diag(cov2) if cov2.ndim == 1 else cov2
    s1_half = _sym_sqrtm(c1)
    mid = s1_half @ c2 @ s1_half
    mid_half = _sym_sqrtm(mid)
    cov_term = float(np.trace(c1 + c2 - 2.0 * mid_half))
    return max(mean_term + max(cov_term, 0.0), 0.0)


def align_hmm_wasserstein(
    means: np.ndarray,
    covs: np.ndarray,
    ref_means: np.ndarray,
    ref_covs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align Gaussian HMM components (means, covs) to reference template via 2-Wasserstein Hungarian matching."""
    k = means.shape[0]
    cost = np.empty((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            cost[i, j] = np.sqrt(bures_wasserstein_sq(ref_means[i], ref_covs[i], means[j], covs[j]))
    _, perm = linear_sum_assignment(cost)
    return perm, means[perm], covs[perm]


def _log_gaussian_emission(
    x: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    cov_type: CovType,
) -> np.ndarray:
    """Compute log P(x_t | s_t = k) of shape (T, K)."""
    t_len, d = x.shape
    k = means.shape[0]
    log_2pi = d * np.log(2.0 * np.pi)
    log_b = np.empty((t_len, k), dtype=np.float64)

    if cov_type == "diag":
        for s in range(k):
            var = np.maximum(covs[s], 1e-8)
            diff = x - means[s]
            maha = np.sum((diff * diff) / var, axis=1)
            log_det = float(np.sum(np.log(var)))
            log_b[:, s] = -0.5 * (log_2pi + log_det + maha)
    else:
        for s in range(k):
            c = 0.5 * (covs[s] + covs[s].T)
            vals, vecs = eigh(c)
            vals = np.maximum(vals, 1e-8)
            log_det = float(np.sum(np.log(vals)))
            diff = x - means[s]
            proj = diff @ vecs
            maha = np.sum((proj * proj) / vals, axis=1)
            log_b[:, s] = -0.5 * (log_2pi + log_det + maha)

    return log_b


def _forward_log(
    log_b: np.ndarray,
    log_init: np.ndarray,
    log_trans: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Strictly causal log-space Forward algorithm: returns (log_alpha (T, K), total_log_lik)."""
    t_len, k = log_b.shape
    log_alpha = np.empty((t_len, k), dtype=np.float64)
    log_alpha[0] = log_init + log_b[0]
    for t in range(1, t_len):
        # log_alpha[t, j] = log_b[t, j] + logsumexp_i (log_alpha[t-1, i] + log_trans[i, j])
        log_alpha[t] = log_b[t] + logsumexp(log_alpha[t - 1][:, np.newaxis] + log_trans, axis=0)
    total_ll = float(logsumexp(log_alpha[-1]))
    return log_alpha, total_ll


def _backward_log(
    log_b: np.ndarray,
    log_trans: np.ndarray,
) -> np.ndarray:
    """Log-space Backward pass (used ONLY inside historical training window EM)."""
    t_len, k = log_b.shape
    log_beta = np.zeros((t_len, k), dtype=np.float64)
    for t in range(t_len - 2, -1, -1):
        log_beta[t] = logsumexp(log_trans + (log_b[t + 1] + log_beta[t + 1])[np.newaxis, :], axis=1)
    return log_beta


def _scaled_forward_backward(
    log_b: np.ndarray,
    init_probs: np.ndarray,
    trans: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fast numerically stable Rabiner-scaled Forward-Backward pass (zero logsumexp/3D tensors).

    Returns (gamma (T, K), xi_sum (K, K), last_alpha (K,), total_log_lik).
    """
    t_len, k = log_b.shape
    row_max = np.max(log_b, axis=1)
    b_scaled = np.exp(log_b - row_max[:, np.newaxis])

    alpha = np.empty((t_len, k), dtype=np.float64)
    c = np.empty(t_len, dtype=np.float64)

    a = init_probs * b_scaled[0]
    c0 = float(a.sum())
    if c0 <= 1e-300:
        alpha[0] = 1.0 / k
        c[0] = 1e-300
    else:
        alpha[0] = a / c0
        c[0] = c0

    for t in range(1, t_len):
        a = (alpha[t - 1] @ trans) * b_scaled[t]
        ct = float(a.sum())
        if ct <= 1e-300:
            alpha[t] = 1.0 / k
            c[t] = 1e-300
        else:
            alpha[t] = a / ct
            c[t] = ct

    total_ll = float(np.sum(np.log(c)) + np.sum(row_max))

    beta = np.empty((t_len, k), dtype=np.float64)
    b_beta = np.empty((t_len, k), dtype=np.float64)
    beta[t_len - 1] = 1.0
    b_beta[t_len - 1] = b_scaled[t_len - 1]
    for t in range(t_len - 2, -1, -1):
        bt = (trans @ b_beta[t + 1]) / c[t + 1]
        beta[t] = bt
        b_beta[t] = b_scaled[t] * bt

    gamma = alpha * beta
    gamma_sum = np.sum(gamma, axis=1, keepdims=True)
    gamma /= np.maximum(gamma_sum, 1e-300)

    if t_len > 1:
        xi_sum = trans * (alpha[:-1].T @ (b_beta[1:] / c[1:, np.newaxis]))
    else:
        xi_sum = np.zeros((k, k), dtype=np.float64)

    return gamma, xi_sum, alpha[-1], total_ll


class WassersteinHMM:
    """Strictly causal Gaussian HMM with 2-Wasserstein template tracking (Option C - Model 2)."""

    def __init__(self, config: Optional[WassersteinHMMConfig] = None) -> None:
        self.config = config or WassersteinHMMConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.scaler_: Optional[CausalRobustScaler] = None
        self.means_: Optional[np.ndarray] = None
        self.covs_: Optional[np.ndarray] = None
        self.means_raw_: Optional[np.ndarray] = None
        self.covs_raw_: Optional[np.ndarray] = None
        self.trans_mat_: Optional[np.ndarray] = None
        self.init_probs_: Optional[np.ndarray] = None
        self.last_state_dist_: Optional[np.ndarray] = None

    def _fit_em_single(
        self,
        x: np.ndarray,
        init_means: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        cfg = self.config
        t_len, d = x.shape
        k = cfg.n_regimes

        means = init_means.copy()
        if cfg.covariance_type == "diag":
            base_var = np.maximum(np.var(x, axis=0), cfg.cov_reg)
            covs = np.tile(base_var[np.newaxis, :], (k, 1))
        else:
            base_cov = np.cov(x, rowvar=False) + cfg.cov_reg * np.eye(d)
            covs = np.tile(base_cov[np.newaxis, :, :], (k, 1, 1))

        init_probs = np.full(k, 1.0 / k, dtype=np.float64)
        trans = np.full((k, k), 0.05 / max(k - 1, 1), dtype=np.float64)
        np.fill_diagonal(trans, 0.95 if k > 1 else 1.0)

        prev_ll = -np.inf
        gamma = np.full((t_len, k), 1.0 / k, dtype=np.float64)
        ll = -np.inf

        for _ in range(cfg.max_iter):
            log_b = _log_gaussian_emission(x, means, covs, cfg.covariance_type)
            gamma, xi_sum, _, ll = _scaled_forward_backward(log_b, init_probs, trans)

            # M-step with sticky Dirichlet prior on diagonal transitions
            init_probs = (gamma[0] + 1e-3) / float(np.sum(gamma[0] + 1e-3))
            prior_mat = np.full((k, k), 0.5, dtype=np.float64)
            np.fill_diagonal(prior_mat, max(cfg.sticky_prior, 0.5))
            trans_num = xi_sum + prior_mat
            trans = trans_num / np.sum(trans_num, axis=1, keepdims=True)

            nk = np.sum(gamma, axis=0)  # (K,)
            for s in range(k):
                if nk[s] > 1e-4:
                    means[s] = (gamma[:, s] @ x) / nk[s]
                    diff = x - means[s]
                    if cfg.covariance_type == "diag":
                        var_s = (gamma[:, s] @ (diff * diff)) / nk[s]
                        covs[s] = np.maximum(var_s, 0.0) + cfg.cov_reg
                    else:
                        w_diff = diff * gamma[:, s][:, np.newaxis]
                        cov_s = (w_diff.T @ diff) / nk[s]
                        covs[s] = 0.5 * (cov_s + cov_s.T) + cfg.cov_reg * np.eye(d)
                else:
                    # Repair empty component
                    idx = int(self.rng.integers(0, t_len))
                    means[s] = x[idx]

            if abs(ll - prev_ll) < cfg.tol * max(abs(prev_ll), 1.0):
                break
            prev_ll = ll

        return means, covs, trans, init_probs, gamma, float(ll)

    def fit(
        self,
        x_raw: np.ndarray,
        reference_means_raw: Optional[np.ndarray] = None,
        reference_covs_raw: Optional[np.ndarray] = None,
    ) -> WassersteinHMMFitResult:
        """Fit Gaussian HMM on historical window `x_raw` (T, d) with optional 2-Wasserstein alignment."""
        cfg = self.config
        arr = np.asarray(x_raw, dtype=np.float64)
        t_len, d = arr.shape
        k = cfg.n_regimes

        if cfg.use_robust_scaler:
            self.scaler_ = CausalRobustScaler(
                lower_quantile=cfg.lower_quantile,
                upper_quantile=cfg.upper_quantile,
            )
            x = self.scaler_.fit_transform(arr)
        else:
            self.scaler_ = None
            x = arr.copy()

        best_res = None
        best_ll = -np.inf

        for init_i in range(max(1, cfg.n_init)):
            if init_i == 0:
                # Temporal block medians
                block = max(5, t_len // max(k, 1))
                init_m = np.array(
                    [np.median(x[min(c * block, t_len - 1) : min((c + 1) * block, t_len)], axis=0) for c in range(k)],
                    dtype=np.float64,
                )
            else:
                idx = self.rng.choice(t_len, size=k, replace=(t_len < k))
                init_m = x[idx].copy()

            res = self._fit_em_single(x, init_m)
            if res[5] > best_ll:
                best_res = res
                best_ll = res[5]

        assert best_res is not None
        means, covs, trans, init_probs, gamma, ll = best_res

        # Optional 2-Wasserstein (Bures-Wasserstein) template alignment in current scaler's dimensionless frame
        if reference_means_raw is not None and reference_covs_raw is not None:
            if self.scaler_ is not None:
                assert self.scaler_.scales_ is not None
                ref_m_scaled = self.scaler_.transform_linear(reference_means_raw)
                inv_s = 1.0 / self.scaler_.scales_
                if cfg.covariance_type == "diag":
                    ref_c_scaled = reference_covs_raw * (inv_s[np.newaxis, :] ** 2)
                else:
                    scale_outer = np.outer(inv_s, inv_s)[np.newaxis, :, :]
                    ref_c_scaled = reference_covs_raw * scale_outer
            else:
                ref_m_scaled = reference_means_raw
                ref_c_scaled = reference_covs_raw

            perm, means, covs = align_hmm_wasserstein(means, covs, ref_m_scaled, ref_c_scaled)
            trans = trans[np.ix_(perm, perm)]
            init_probs = init_probs[perm]
            gamma = gamma[:, perm]

        # Compute raw-space means and covariances for next-window template tracking
        if self.scaler_ is not None:
            assert self.scaler_.scales_ is not None
            means_raw = self.scaler_.inverse_transform(means)
            if cfg.covariance_type == "diag":
                covs_raw = covs * (self.scaler_.scales_[np.newaxis, :] ** 2)
            else:
                scale_outer = np.outer(self.scaler_.scales_, self.scaler_.scales_)[np.newaxis, :, :]
                covs_raw = covs * scale_outer
        else:
            means_raw = means.copy()
            covs_raw = covs.copy()

        self.means_ = means.copy()
        self.covs_ = covs.copy()
        self.means_raw_ = means_raw.copy()
        self.covs_raw_ = covs_raw.copy()
        self.trans_mat_ = trans.copy()
        self.init_probs_ = init_probs.copy()

        # Strictly causal filtered state distribution at final training day t=T-1
        log_b = _log_gaussian_emission(x, means, covs, cfg.covariance_type)
        row_max = np.max(log_b, axis=1)
        b_scaled = np.exp(log_b - row_max[:, np.newaxis])
        alpha_cur = init_probs * b_scaled[0]
        s0 = float(alpha_cur.sum())
        alpha_cur = (alpha_cur / s0) if s0 > 1e-300 else np.full(k, 1.0 / k, dtype=np.float64)
        for t in range(1, t_len):
            alpha_cur = (alpha_cur @ trans) * b_scaled[t]
            st = float(alpha_cur.sum())
            alpha_cur = (alpha_cur / st) if st > 1e-300 else np.full(k, 1.0 / k, dtype=np.float64)
        self.last_state_dist_ = alpha_cur.copy()

        return WassersteinHMMFitResult(
            means=means,
            covs=covs,
            means_raw=means_raw,
            covs_raw=covs_raw,
            trans_mat=trans,
            init_probs=init_probs,
            probs=gamma,
            labels=np.argmax(gamma, axis=1),
            log_likelihood=ll,
        )

    def predict_causal(
        self,
        x_new_raw: np.ndarray,
        init_state_dist: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal Forward-Only online filtering (ZERO Backward pass, ZERO lookahead)."""
        if self.means_ is None or self.covs_ is None or self.trans_mat_ is None:
            raise RuntimeError("WassersteinHMM must be fitted before predict_causal().")

        cfg = self.config
        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]

        x = self.scaler_.transform(arr) if self.scaler_ is not None else arr
        log_b = _log_gaussian_emission(x, self.means_, self.covs_, cfg.covariance_type)
        row_max = np.max(log_b, axis=1)
        b_scaled = np.exp(log_b - row_max[:, np.newaxis])
        trans = self.trans_mat_

        t_len, k = log_b.shape
        probs = np.empty((t_len, k), dtype=np.float64)
        prev_dist = (
            init_state_dist.copy()
            if init_state_dist is not None
            else (self.last_state_dist_.copy() if self.last_state_dist_ is not None else np.full(k, 1.0 / k))
        )

        for t in range(t_len):
            # Predict step: P(s_t = j | x_{1:t-1}) = sum_i P(s_{t-1}=i | x_{1:t-1}) * A_{i,j}
            pred = prev_dist @ trans
            # Update step: P(s_t = j | x_{1:t}) \propto P(x_t | s_t=j) * P(s_t=j | x_{1:t-1})
            post = pred * b_scaled[t]
            st = float(post.sum())
            if st <= 1e-300:
                post = np.full(k, 1.0 / k, dtype=np.float64)
            else:
                post /= st
            probs[t] = post
            prev_dist = post

        self.last_state_dist_ = probs[-1].copy() if t_len > 0 else self.last_state_dist_
        return np.argmax(probs, axis=1), probs

    def fit_rolling_causal(
        self,
        x_raw: np.ndarray,
        window_size: int = 500,
        refit_step: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal walk-forward rolling Wasserstein HMM estimation."""
        arr = np.asarray(x_raw, dtype=np.float64)
        t_len = arr.shape[0]
        k = self.config.n_regimes
        if t_len <= window_size:
            raise ValueError(f"Series length {t_len} must exceed window_size {window_size}.")

        oos_labels = np.full(t_len, -1, dtype=np.int64)
        oos_probs = np.full((t_len, k), np.nan, dtype=np.float64)

        ref_m_raw: Optional[np.ndarray] = None
        ref_c_raw: Optional[np.ndarray] = None
        prev_dist: Optional[np.ndarray] = None

        for start in range(window_size, t_len, refit_step):
            end = min(start + refit_step, t_len)
            train_slice = arr[start - window_size : start]
            test_slice = arr[start:end]

            wm = WassersteinHMM(self.config)
            fit_res = wm.fit(train_slice, reference_means_raw=ref_m_raw, reference_covs_raw=ref_c_raw)
            ref_m_raw = fit_res.means_raw.copy()
            ref_c_raw = fit_res.covs_raw.copy()

            if prev_dist is None:
                prev_dist = wm.last_state_dist_

            blk_lbl, blk_prb = wm.predict_causal(test_slice, init_state_dist=prev_dist)
            oos_labels[start:end] = blk_lbl
            oos_probs[start:end] = blk_prb
            prev_dist = wm.last_state_dist_

            self.scaler_ = wm.scaler_
            self.means_ = wm.means_
            self.covs_ = wm.covs_
            self.means_raw_ = wm.means_raw_
            self.covs_raw_ = wm.covs_raw_
            self.trans_mat_ = wm.trans_mat_
            self.init_probs_ = wm.init_probs_
            self.last_state_dist_ = prev_dist

        return oos_labels, oos_probs

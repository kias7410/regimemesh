"""Sliced Wasserstein rolling empirical distribution view (Option B - View 2).

Inspired by:
  - Luan & Hamp (2023/2025), Sliced Wasserstein k-means (arXiv:2310.01285)
  - Shu, Yu, Mulvey (2024), Statistical Jump Model (arXiv:2402.05272)

Captures rolling W-day distributional geometry (skewness, fat tails, cross-feature
correlation shifts) via M unit random projections and exact 1D 2-Wasserstein
distances, combined with robust Huber/Tukey IRLS barycenters and temporal Jump DP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..losses import LossName, evaluate_loss_and_weights
from ..preprocess import CausalRobustScaler
from ..temporal import causal_online_step, fuzzy_jump_assign, viterbi_jump_assign


@dataclass
class SlicedWassersteinConfig:
    """Configuration for the rolling empirical distribution view (View 2)."""

    n_regimes: int = 2
    window_len: int = 15          # Rolling distribution window W (recommended 10..20 trading days)
    n_projections: int = 48       # Number of unit random directions M (recommended 32..64)
    jump_penalty: float = 2.0
    fuzziness: float = 1.5
    loss_name: LossName = "tukey"
    huber_delta: float = 1.5
    tukey_c: float = 4.685
    max_iter: int = 15
    n_init: int = 6
    tol: float = 1e-4
    use_robust_scaler: bool = True
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99
    seed: Optional[int] = 42


@dataclass
class SlicedWassersteinFitResult:
    """Output from fitting SlicedWassersteinJumpModel."""

    barycenters: np.ndarray        # shape (K, M, W) in scaled projected-sorted space
    directions: np.ndarray         # shape (d, M) unit projection vectors
    probs: np.ndarray              # shape (T, K)
    labels: np.ndarray             # shape (T,)
    loss_matrix: np.ndarray        # shape (T, K)
    objective: float


def sample_unit_directions(d: int, n_projections: int, rng: np.random.Generator) -> np.ndarray:
    """Sample M unit vectors uniformly on S^{d-1}, returned as shape (d, M)."""
    dirs = rng.normal(0.0, 1.0, size=(d, n_projections))
    norms = np.linalg.norm(dirs, axis=0, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return dirs / norms


def compute_rolling_sorted_projections(
    x: np.ndarray,
    directions: np.ndarray,
    window_len: int,
    history_prefix: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute strictly causal rolling W-day sorted 1D projections of shape (T, M, W).

    For each time step t in [0, T), uses ONLY the causal window ending at t:
      - If `history_prefix` (shape (W-1, d) or shorter) is provided, prepends it so
        online OOS steps seamlessly use the exact trailing W-1 training/prior rows.
      - For early warmup steps where fewer than W observations exist, pads by
        repeating the earliest available observation (strictly causal, zero lookahead).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    t_len, d = arr.shape
    m = directions.shape[1]
    w = max(int(window_len), 1)
    if t_len == 0:
        return np.empty((0, m, w), dtype=np.float64)

    if history_prefix is not None and len(history_prefix) > 0:
        prefix = np.asarray(history_prefix, dtype=np.float64)
        if prefix.ndim == 1:
            prefix = prefix[np.newaxis, :]
        prefix = prefix[-(w - 1) :] if w > 1 else np.empty((0, d), dtype=np.float64)
        combined = np.vstack([prefix, arr])
        offset = len(prefix)
    else:
        combined = arr
        offset = 0

    # Pad at the front if needed so every step t has exactly W causal rows
    pad_needed = max(0, (w - 1) - offset)
    if pad_needed > 0:
        pad = np.repeat(combined[0:1], pad_needed, axis=0)
        combined = np.vstack([pad, combined])
        offset += pad_needed

    # Project entire combined sequence once: (T_comb, M)
    proj = combined @ directions  # (T_comb, M)

    # Extract causal sliding windows of length W for each t in [0, t_len)
    # Using stride_tricks for zero-copy O(1) window view, then sort along window axis
    out = np.empty((t_len, m, w), dtype=np.float64)
    for t in range(t_len):
        end_idx = offset + t + 1
        win = proj[end_idx - w : end_idx].T  # (M, W)
        out[t] = np.sort(win, axis=1)
    return out


def sliced_wasserstein_cost_matrix(
    proj_sorted: np.ndarray,
    barycenters: np.ndarray,
    loss_name: LossName = "tukey",
    huber_delta: float = 1.5,
    tukey_c: float = 4.685,
) -> np.ndarray:
    """Compute (T, K) robust Sliced Wasserstein cost matrix between rolling windows and barycenters.

    Args:
        proj_sorted: shape (T, M, W)
        barycenters: shape (K, M, W)
    """
    t_len = proj_sorted.shape[0]
    k = barycenters.shape[0]
    # Flatten (M, W) -> F = M * W for fast vectorized distance computation
    p_flat = proj_sorted.reshape(t_len, -1)  # (T, F)
    b_flat = barycenters.reshape(k, -1)      # (K, F)

    # Exact squared 2-Wasserstein distance averaged over M projections and W quantiles:
    # SW_2^2(t, k) = mean_{m, w} (p[t, m, w] - b[k, m, w])^2
    p_sq = np.sum(p_flat * p_flat, axis=1, keepdims=True)         # (T, 1)
    b_sq = np.sum(b_flat * b_flat, axis=1, keepdims=True).T       # (1, K)
    sq_dist = np.maximum(p_sq + b_sq - 2.0 * (p_flat @ b_flat.T), 0.0) / max(p_flat.shape[1], 1)

    if loss_name == "l2":
        return 0.5 * sq_dist

    # Apply robust loss (Tukey / Huber) to the SW_2 distance r = sqrt(SW_2^2)
    sw_dist = np.sqrt(sq_dist)
    loss_vals, _ = evaluate_loss_and_weights(
        sw_dist, loss_name=loss_name, huber_delta=huber_delta, tukey_c=tukey_c
    )
    return loss_vals


def align_barycenters_hungarian(
    barycenters: np.ndarray,
    reference_barycenters: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align (K, M, W) projected-sorted barycenters to reference via Hungarian matching."""
    k = barycenters.shape[0]
    b_flat = barycenters.reshape(k, -1)
    r_flat = reference_barycenters.reshape(k, -1)
    diff = r_flat[:, np.newaxis, :] - b_flat[np.newaxis, :, :]
    cost = np.sqrt(np.mean(diff * diff, axis=2))
    _, perm = linear_sum_assignment(cost)
    return perm, barycenters[perm]


class SlicedWassersteinJumpModel:
    """Strictly causal Sliced Wasserstein Jump Model (Option B - View 2)."""

    def __init__(self, config: Optional[SlicedWassersteinConfig] = None) -> None:
        self.config = config or SlicedWassersteinConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.scaler_: Optional[CausalRobustScaler] = None
        self.directions_: Optional[np.ndarray] = None
        self.barycenters_: Optional[np.ndarray] = None
        self.barycenters_raw_proj_: Optional[np.ndarray] = None
        self.train_history_raw_: Optional[np.ndarray] = None
        self.last_dp_: Optional[np.ndarray] = None
        self.last_probs_: Optional[np.ndarray] = None
        self.loss_median_: Optional[float] = None
        self.loss_scale_: Optional[float] = None

    def _fit_single_init(
        self,
        proj_sorted: np.ndarray,
        init_bary: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        cfg = self.config
        t_len, m, w = proj_sorted.shape
        k = cfg.n_regimes
        bary = init_bary.copy()
        probs = np.full((t_len, k), 1.0 / k, dtype=np.float64)
        obj = np.inf

        p_flat = proj_sorted.reshape(t_len, -1)
        f_dim = p_flat.shape[1]

        for _ in range(cfg.max_iter):
            prev_bary = bary.copy()
            loss_mat = sliced_wasserstein_cost_matrix(
                proj_sorted,
                bary,
                loss_name=cfg.loss_name,
                huber_delta=cfg.huber_delta,
                tukey_c=cfg.tukey_c,
            )
            if cfg.fuzziness <= 1.0 + 1e-6:
                states, obj = viterbi_jump_assign(loss_mat, jump_penalty=cfg.jump_penalty)
                probs = np.zeros_like(loss_mat)
                probs[np.arange(t_len), states] = 1.0
            else:
                probs, obj = fuzzy_jump_assign(
                    loss_mat, jump_penalty=cfg.jump_penalty, fuzziness=cfg.fuzziness, n_iter=8
                )

            # Robust IRLS barycenter update in projected-sorted space
            b_flat = bary.reshape(k, -1)
            p_sq = np.sum(p_flat * p_flat, axis=1, keepdims=True)
            b_sq = np.sum(b_flat * b_flat, axis=1, keepdims=True).T
            sw_dist = np.sqrt(np.maximum(p_sq + b_sq - 2.0 * (p_flat @ b_flat.T), 0.0) / max(f_dim, 1))
            _, irls_w = evaluate_loss_and_weights(
                sw_dist, loss_name=cfg.loss_name, huber_delta=cfg.huber_delta, tukey_c=cfg.tukey_c
            )
            eff_w = probs * irls_w  # (T, K)
            denom = np.sum(eff_w, axis=0)  # (K,)
            for s in range(k):
                if denom[s] > 1e-9:
                    b_flat[s] = (eff_w[:, s] @ p_flat) / denom[s]
                else:
                    # Repair empty regime with farthest window
                    min_d = np.min(sw_dist, axis=1)
                    b_flat[s] = p_flat[int(np.argmax(min_d))]
            bary = b_flat.reshape(k, m, w)

            if float(np.max(np.abs(bary - prev_bary))) < cfg.tol:
                break

        loss_mat = sliced_wasserstein_cost_matrix(
            proj_sorted,
            bary,
            loss_name=cfg.loss_name,
            huber_delta=cfg.huber_delta,
            tukey_c=cfg.tukey_c,
        )
        if cfg.fuzziness <= 1.0 + 1e-6:
            states, obj = viterbi_jump_assign(loss_mat, jump_penalty=cfg.jump_penalty)
            probs = np.zeros_like(loss_mat)
            probs[np.arange(t_len), states] = 1.0
        else:
            probs, obj = fuzzy_jump_assign(
                loss_mat, jump_penalty=cfg.jump_penalty, fuzziness=cfg.fuzziness, n_iter=10
            )
        return bary, probs, loss_mat, float(obj)

    def fit(
        self,
        x_raw: np.ndarray,
        directions: Optional[np.ndarray] = None,
        reference_barycenters: Optional[np.ndarray] = None,
    ) -> SlicedWassersteinFitResult:
        """Fit Sliced Wasserstein Jump Model on historical window `x_raw` of shape (T, d)."""
        cfg = self.config
        arr = np.asarray(x_raw, dtype=np.float64)
        t_len, d = arr.shape

        if cfg.use_robust_scaler:
            self.scaler_ = CausalRobustScaler(
                lower_quantile=cfg.lower_quantile,
                upper_quantile=cfg.upper_quantile,
            )
            x = self.scaler_.fit_transform(arr)
        else:
            self.scaler_ = None
            x = arr.copy()

        # Keep fixed directions if supplied (crucial for cross-window Hungarian alignment)
        if directions is not None:
            self.directions_ = np.array(directions, dtype=np.float64, copy=True)
        else:
            dir_rng = np.random.default_rng(cfg.seed)
            self.directions_ = sample_unit_directions(d, cfg.n_projections, dir_rng)

        proj_sorted = compute_rolling_sorted_projections(x, self.directions_, cfg.window_len)
        k = cfg.n_regimes

        best_bary = None
        best_probs = None
        best_loss = None
        best_obj = np.inf

        # Multi-start with temporal-block + random window seeds
        for init_i in range(max(1, cfg.n_init)):
            if init_i == 0:
                idx = np.linspace(cfg.window_len // 2, max(t_len - 1, 0), k, dtype=int)
                init_b = proj_sorted[idx].copy()
            else:
                idx = self.rng.choice(t_len, size=k, replace=(t_len < k))
                init_b = proj_sorted[idx].copy()

            bary, probs, loss_mat, obj = self._fit_single_init(proj_sorted, init_b)
            if obj < best_obj:
                best_bary, best_probs, best_loss, best_obj = bary, probs, loss_mat, obj

        assert best_bary is not None and best_probs is not None and best_loss is not None

        if reference_barycenters is not None:
            perm, best_bary = align_barycenters_hungarian(best_bary, reference_barycenters)
            best_probs = best_probs[:, perm]
            best_loss = best_loss[:, perm]

        self.barycenters_ = best_bary.copy()
        self.train_history_raw_ = arr[-(cfg.window_len - 1) :].copy() if cfg.window_len > 1 else np.empty((0, d))
        self.last_probs_ = best_probs[-1].copy()

        # Store training loss scale for multi-view standardization (zero lookahead)
        flat_l = best_loss.ravel()
        self.loss_median_ = float(np.median(flat_l))
        q75, q25 = float(np.quantile(flat_l, 0.75)), float(np.quantile(flat_l, 0.25))
        iqr = q75 - q25
        std = float(np.std(flat_l))
        self.loss_scale_ = iqr / 1.349 if iqr > 1e-8 else (std if std > 1e-8 else 1.0)

        last_state = int(np.argmax(self.last_probs_))
        init_dp = np.full(k, cfg.jump_penalty, dtype=np.float64)
        init_dp[last_state] = 0.0
        self.last_dp_ = init_dp
        labels = np.argmax(best_probs, axis=1)

        return SlicedWassersteinFitResult(
            barycenters=best_bary,
            directions=self.directions_.copy(),
            probs=best_probs,
            labels=labels,
            loss_matrix=best_loss,
            objective=best_obj,
        )

    def compute_causal_loss(self, x_new_raw: np.ndarray) -> np.ndarray:
        """Compute strictly causal Sliced Wasserstein loss matrix (T_new, K) for new observations."""
        if self.barycenters_ is None or self.directions_ is None:
            raise RuntimeError("SlicedWassersteinJumpModel must be fitted before compute_causal_loss().")
        cfg = self.config
        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]

        x_new = self.scaler_.transform(arr) if self.scaler_ is not None else arr
        hist_scaled = (
            self.scaler_.transform(self.train_history_raw_)
            if (self.scaler_ is not None and self.train_history_raw_ is not None and len(self.train_history_raw_) > 0)
            else self.train_history_raw_
        )
        proj_sorted = compute_rolling_sorted_projections(
            x_new, self.directions_, cfg.window_len, history_prefix=hist_scaled
        )
        return sliced_wasserstein_cost_matrix(
            proj_sorted,
            self.barycenters_,
            loss_name=cfg.loss_name,
            huber_delta=cfg.huber_delta,
            tukey_c=cfg.tukey_c,
        )

    def predict_causal(
        self,
        x_new_raw: np.ndarray,
        init_dp: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal online regime inference for new observations (zero lookahead)."""
        cfg = self.config
        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]

        loss_mat = self.compute_causal_loss(arr)
        t_len, k = loss_mat.shape
        probs = np.empty((t_len, k), dtype=np.float64)
        dp = init_dp.copy() if init_dp is not None else (
            self.last_dp_.copy() if self.last_dp_ is not None else None
        )

        for t in range(t_len):
            p_t, dp = causal_online_step(
                loss_mat[t],
                prev_dp=dp,
                jump_penalty=cfg.jump_penalty,
                fuzziness=cfg.fuzziness,
            )
            probs[t] = p_t

        # Advance causal history buffer
        if cfg.window_len > 1 and t_len > 0:
            if self.train_history_raw_ is not None and len(self.train_history_raw_) > 0:
                combined_raw = np.vstack([self.train_history_raw_, arr])
            else:
                combined_raw = arr
            self.train_history_raw_ = combined_raw[-(cfg.window_len - 1) :].copy()

        self.last_dp_ = dp
        self.last_probs_ = probs[-1].copy() if t_len > 0 else self.last_probs_
        labels = np.argmax(probs, axis=1)
        return labels, probs

    def fit_rolling_causal(
        self,
        x_raw: np.ndarray,
        window_size: int = 500,
        refit_step: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal walk-forward rolling estimation for View 2."""
        arr = np.asarray(x_raw, dtype=np.float64)
        t_len, d = arr.shape
        k = self.config.n_regimes
        if t_len <= window_size:
            raise ValueError(f"Series length {t_len} must exceed window_size {window_size}.")

        oos_labels = np.full(t_len, -1, dtype=np.int64)
        oos_probs = np.full((t_len, k), np.nan, dtype=np.float64)

        dir_rng = np.random.default_rng(self.config.seed)
        fixed_dirs = sample_unit_directions(d, self.config.n_projections, dir_rng)
        template_bary: Optional[np.ndarray] = None
        prev_dp: Optional[np.ndarray] = None

        for start in range(window_size, t_len, refit_step):
            end = min(start + refit_step, t_len)
            train_slice = arr[start - window_size : start]
            test_slice = arr[start:end]

            wm = SlicedWassersteinJumpModel(self.config)
            fit_res = wm.fit(train_slice, directions=fixed_dirs, reference_barycenters=template_bary)
            template_bary = fit_res.barycenters.copy()

            if prev_dp is None:
                prev_dp = wm.last_dp_

            blk_labels, blk_probs = wm.predict_causal(test_slice, init_dp=prev_dp)
            oos_labels[start:end] = blk_labels
            oos_probs[start:end] = blk_probs
            prev_dp = wm.last_dp_

            self.scaler_ = wm.scaler_
            self.directions_ = wm.directions_
            self.barycenters_ = wm.barycenters_
            self.train_history_raw_ = wm.train_history_raw_
            self.last_probs_ = blk_probs[-1].copy()
            self.last_dp_ = prev_dp

        return oos_labels, oos_probs

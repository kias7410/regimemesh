"""Option B Multi-View Regime Composer: Feature-Weighted Jump Model x Sliced Wasserstein.

Combines:
  - View 1 (Point-feature view / Option A): RegimeMeshModel (L-SHADE x Tukey Fuzzy Jump)
  - View 2 (Rolling empirical distribution view): SlicedWassersteinJumpModel

View 2 regimes are aligned to View 1 via maximum-overlap Hungarian matching on the
training window (scale-free, zero lookahead), and fused via either:
  - `fusion_mode="joint_dp"` (default): standardized joint loss passed to a unified
    Viterbi/Fuzzy Jump + strictly causal forward DP.
  - `fusion_mode="prob_blend"`: convex combination P_t = alpha * P^(1)_t + (1 - alpha) * P^(2)_t.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..losses import compute_loss_matrix
from ..temporal import causal_online_step, fuzzy_jump_assign, viterbi_jump_assign
from ..views.sliced_wasserstein import (
    SlicedWassersteinConfig,
    SlicedWassersteinJumpModel,
    sample_unit_directions,
)
from .hybrid import RegimeMeshConfig, RegimeMeshModel

FusionMode = Literal["joint_dp", "prob_blend"]


@dataclass
class MultiViewConfig:
    """Configuration for Option B Multi-View RegimeMesh."""

    n_regimes: int = 2
    alpha: float = 0.6                    # Weight on View 1 (Point); (1 - alpha) on View 2 (SW distribution)
    fusion_mode: FusionMode = "joint_dp"  # "joint_dp" or "prob_blend"
    joint_jump_penalty: float = 2.0
    joint_fuzziness: float = 1.5
    view1: RegimeMeshConfig = field(default_factory=RegimeMeshConfig)
    view2: SlicedWassersteinConfig = field(default_factory=SlicedWassersteinConfig)
    seed: Optional[int] = 42

    def __post_init__(self) -> None:
        self.view1.n_regimes = self.n_regimes
        self.view2.n_regimes = self.n_regimes
        if self.seed is not None:
            if self.view1.seed is None:
                self.view1.seed = self.seed
            if self.view2.seed is None:
                self.view2.seed = self.seed


@dataclass
class MultiViewFitResult:
    """Output from fitting MultiViewRegimeModel."""

    probs: np.ndarray
    labels: np.ndarray
    view1_probs: np.ndarray
    view2_probs: np.ndarray
    view1_centroids_raw: np.ndarray
    view2_perm: np.ndarray
    agreement_rate: float
    objective: float


def _standardize_loss_fit(loss_mat: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Robustly standardize a training loss matrix (median/IQR) with zero lookahead."""
    flat = loss_mat.ravel()
    med = float(np.median(flat))
    q75, q25 = float(np.quantile(flat, 0.75)), float(np.quantile(flat, 0.25))
    iqr = q75 - q25
    std = float(np.std(flat))
    scale = iqr / 1.349 if iqr > 1e-8 else (std if std > 1e-8 else 1.0)
    # Shift non-negative so loss costs stay >= 0 for Jump DP
    z = (loss_mat - med) / scale
    shift = float(np.min(z))
    return z - shift, med + shift * scale, scale


def _align_view2_to_view1(probs1: np.ndarray, probs2: np.ndarray) -> np.ndarray:
    """Find permutation of View 2 states maximizing training-window overlap with View 1."""
    # Overlap matrix O[i, j] = sum_t P1[t, i] * P2[t, j]
    overlap = probs1.T @ probs2
    _, perm = linear_sum_assignment(-overlap)
    return perm


class MultiViewRegimeModel:
    """Option B Multi-View Hybrid Regime Model (Point Feature View x Sliced Wasserstein View)."""

    def __init__(self, config: Optional[MultiViewConfig] = None) -> None:
        self.config = config or MultiViewConfig()
        self.view1_model_: Optional[RegimeMeshModel] = None
        self.view2_model_: Optional[SlicedWassersteinJumpModel] = None
        self.view2_perm_: Optional[np.ndarray] = None
        self.v1_loc_: float = 0.0
        self.v1_scale_: float = 1.0
        self.v2_loc_: float = 0.0
        self.v2_scale_: float = 1.0
        self.last_dp_: Optional[np.ndarray] = None
        self.last_probs_: Optional[np.ndarray] = None

    def _view1_loss(self, x_raw: np.ndarray) -> np.ndarray:
        assert self.view1_model_ is not None
        vm = self.view1_model_
        assert vm.centroids_ is not None and vm.feature_weights_ is not None
        x = vm.scaler_.transform(x_raw) if vm.scaler_ is not None else x_raw
        return compute_loss_matrix(
            x,
            vm.centroids_,
            vm.feature_weights_,
            loss_name=vm.config.loss_name,
            huber_delta=vm.config.huber_delta,
            tukey_c=vm.config.tukey_c,
        )

    def fit(
        self,
        x_raw: np.ndarray,
        x_dist_raw: Optional[np.ndarray] = None,
        reference_centroids_raw: Optional[np.ndarray] = None,
        fixed_directions: Optional[np.ndarray] = None,
    ) -> MultiViewFitResult:
        """Fit both views on historical window `x_raw` (T, d1) and optional `x_dist_raw` (T, d2).

        When `x_dist_raw` is provided (asymmetric multi-view), View 1 operates on point/level
        features `x_raw` while View 2 (Sliced Wasserstein) operates directly on raw daily
        returns/changes `x_dist_raw` to avoid double-smoothing lag.
        """
        cfg = self.config
        arr = np.asarray(x_raw, dtype=np.float64)
        arr_dist = arr if x_dist_raw is None else np.asarray(x_dist_raw, dtype=np.float64)
        if arr_dist.shape[0] != arr.shape[0]:
            raise ValueError(
                f"x_raw length ({arr.shape[0]}) and x_dist_raw length ({arr_dist.shape[0]}) must match."
            )
        k = cfg.n_regimes

        # 1. Fit View 1 (Point Feature View / Option A)
        v1 = RegimeMeshModel(cfg.view1)
        res1 = v1.fit(
            arr,
            reference_centroids=reference_centroids_raw,
            reference_in_raw_space=(reference_centroids_raw is not None),
        )
        assert res1.centroids_raw is not None

        # 2. Fit View 2 (Rolling Empirical Distribution View / Sliced Wasserstein)
        v2 = SlicedWassersteinJumpModel(cfg.view2)
        res2 = v2.fit(arr_dist, directions=fixed_directions)

        # 3. Align View 2 states to View 1 via maximum training-window probability overlap
        perm = _align_view2_to_view1(res1.probs, res2.probs)
        v2_probs = res2.probs[:, perm]
        v2_loss_raw = res2.loss_matrix[:, perm]
        if v2.barycenters_ is not None:
            v2.barycenters_ = v2.barycenters_[perm]
        if v2.last_probs_ is not None:
            v2.last_probs_ = v2.last_probs_[perm]
        if v2.last_dp_ is not None:
            v2.last_dp_ = v2.last_dp_[perm]

        self.view1_model_ = v1
        self.view2_model_ = v2
        self.view2_perm_ = perm

        v1_loss_raw = self._view1_loss(arr)
        v1_loss_std, self.v1_loc_, self.v1_scale_ = _standardize_loss_fit(v1_loss_raw)
        v2_loss_std, self.v2_loc_, self.v2_scale_ = _standardize_loss_fit(v2_loss_raw)

        alpha = float(np.clip(cfg.alpha, 0.0, 1.0))
        if cfg.fusion_mode == "joint_dp":
            joint_loss = alpha * v1_loss_std + (1.0 - alpha) * v2_loss_std
            if cfg.joint_fuzziness <= 1.0 + 1e-6:
                states, obj = viterbi_jump_assign(joint_loss, jump_penalty=cfg.joint_jump_penalty)
                probs = np.zeros_like(joint_loss)
                probs[np.arange(arr.shape[0]), states] = 1.0
            else:
                probs, obj = fuzzy_jump_assign(
                    joint_loss,
                    jump_penalty=cfg.joint_jump_penalty,
                    fuzziness=cfg.joint_fuzziness,
                    n_iter=10,
                )
        elif cfg.fusion_mode == "prob_blend":
            probs = alpha * res1.probs + (1.0 - alpha) * v2_probs
            probs = probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
            obj = float(alpha * res1.objective + (1.0 - alpha) * res2.objective)
        else:
            raise ValueError(f"Unknown fusion_mode: {cfg.fusion_mode!r}")

        labels = np.argmax(probs, axis=1)
        agreement = float(np.mean(np.argmax(res1.probs, axis=1) == np.argmax(v2_probs, axis=1)))

        self.last_probs_ = probs[-1].copy()
        last_state = int(np.argmax(self.last_probs_))
        init_dp = np.full(k, cfg.joint_jump_penalty, dtype=np.float64)
        init_dp[last_state] = 0.0
        self.last_dp_ = init_dp

        return MultiViewFitResult(
            probs=probs,
            labels=labels,
            view1_probs=res1.probs,
            view2_probs=v2_probs,
            view1_centroids_raw=res1.centroids_raw.copy(),
            view2_perm=perm,
            agreement_rate=agreement,
            objective=float(obj),
        )

    def predict_causal(
        self,
        x_new_raw: np.ndarray,
        x_dist_new_raw: Optional[np.ndarray] = None,
        init_dp: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal online multi-view regime inference (zero lookahead)."""
        if self.view1_model_ is None or self.view2_model_ is None:
            raise RuntimeError("MultiViewRegimeModel must be fitted before predict_causal().")

        cfg = self.config
        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        arr_dist = arr if x_dist_new_raw is None else np.asarray(x_dist_new_raw, dtype=np.float64)
        if arr_dist.ndim == 1:
            arr_dist = arr_dist[np.newaxis, :]

        alpha = float(np.clip(cfg.alpha, 0.0, 1.0))

        if cfg.fusion_mode == "prob_blend":
            _, p1 = self.view1_model_.predict_causal(arr)
            _, p2 = self.view2_model_.predict_causal(arr_dist)
            probs = alpha * p1 + (1.0 - alpha) * p2
            probs = probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
            self.last_probs_ = probs[-1].copy() if len(probs) > 0 else self.last_probs_
            return np.argmax(probs, axis=1), probs

        # joint_dp mode: combine standardized causal losses from both views into unified forward DP
        l1_raw = self._view1_loss(arr)
        l2_raw = self.view2_model_.compute_causal_loss(arr_dist)

        l1_std = np.maximum((l1_raw - self.v1_loc_) / self.v1_scale_, 0.0)
        l2_std = np.maximum((l2_raw - self.v2_loc_) / self.v2_scale_, 0.0)
        joint_loss = alpha * l1_std + (1.0 - alpha) * l2_std

        t_len, k = joint_loss.shape
        probs = np.empty((t_len, k), dtype=np.float64)
        dp = init_dp.copy() if init_dp is not None else (
            self.last_dp_.copy() if self.last_dp_ is not None else None
        )

        for t in range(t_len):
            p_t, dp = causal_online_step(
                joint_loss[t],
                prev_dp=dp,
                jump_penalty=cfg.joint_jump_penalty,
                fuzziness=cfg.joint_fuzziness,
            )
            probs[t] = p_t

        # Advance View 2's causal rolling history buffer
        if cfg.view2.window_len > 1 and t_len > 0:
            hist = self.view2_model_.train_history_raw_
            combined_raw = np.vstack([hist, arr_dist]) if (hist is not None and len(hist) > 0) else arr_dist
            self.view2_model_.train_history_raw_ = combined_raw[-(cfg.view2.window_len - 1) :].copy()

        self.last_dp_ = dp
        self.last_probs_ = probs[-1].copy() if t_len > 0 else self.last_probs_
        return np.argmax(probs, axis=1), probs

    def fit_rolling_causal(
        self,
        x_raw: np.ndarray,
        x_dist_raw: Optional[np.ndarray] = None,
        window_size: int = 500,
        refit_step: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal walk-forward rolling estimation for Option B Multi-View."""
        arr = np.asarray(x_raw, dtype=np.float64)
        arr_dist = arr if x_dist_raw is None else np.asarray(x_dist_raw, dtype=np.float64)
        t_len = arr.shape[0]
        d_dist = arr_dist.shape[1]
        k = self.config.n_regimes
        if t_len <= window_size:
            raise ValueError(f"Series length {t_len} must exceed window_size {window_size}.")

        oos_labels = np.full(t_len, -1, dtype=np.int64)
        oos_probs = np.full((t_len, k), np.nan, dtype=np.float64)

        dir_rng = np.random.default_rng(self.config.seed)
        fixed_dirs = sample_unit_directions(d_dist, self.config.view2.n_projections, dir_rng)
        template_raw: Optional[np.ndarray] = None
        prev_dp: Optional[np.ndarray] = None

        for start in range(window_size, t_len, refit_step):
            end = min(start + refit_step, t_len)
            train_slice = arr[start - window_size : start]
            test_slice = arr[start:end]
            train_dist = arr_dist[start - window_size : start]
            test_dist = arr_dist[start:end]

            wm = MultiViewRegimeModel(self.config)
            fit_res = wm.fit(
                train_slice,
                x_dist_raw=train_dist,
                reference_centroids_raw=template_raw,
                fixed_directions=fixed_dirs,
            )
            template_raw = fit_res.view1_centroids_raw.copy()

            if prev_dp is None:
                prev_dp = wm.last_dp_

            blk_labels, blk_probs = wm.predict_causal(
                test_slice, x_dist_new_raw=test_dist, init_dp=prev_dp
            )
            oos_labels[start:end] = blk_labels
            oos_probs[start:end] = blk_probs
            prev_dp = wm.last_dp_

            self.view1_model_ = wm.view1_model_
            self.view2_model_ = wm.view2_model_
            self.view2_perm_ = wm.view2_perm_
            self.last_probs_ = blk_probs[-1].copy()
            self.last_dp_ = prev_dp

        return oos_labels, oos_probs

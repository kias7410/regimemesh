"""Pluggable RegimeMesh hybrid composer (Option A: L-SHADE x Robust Fuzzy Jump Model).

Combines:
  1. CausalRobustScaler (Winsorizing + median/IQR, zero lookahead)
  2. Robust losses (Tukey biweight / Huber / L2) + state-conditional feature weights
  3. Temporal Jump assignment (Viterbi hard or Fuzzy Jump soft membership)
  4. L-SHADE self-adaptive global search + IRLS/Viterbi memetic local refinement
  5. Strictly causal online inference + Hungarian template identity tracking across rolling windows
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..losses import LossName, compute_loss_matrix
from ..preprocess import CausalRobustScaler
from ..temporal import (
    align_regimes_hungarian,
    causal_online_step,
    fuzzy_jump_assign,
    viterbi_jump_assign,
)
from .irls_jump import IRLSJumpLocalSearch
from .lshade import LSHADEConfig, LSHADEEngine


@dataclass
class RegimeMeshConfig:
    """Unified configuration for RegimeMeshModel (pluggable Option A architecture)."""

    n_regimes: int = 3
    jump_penalty: float = 2.0
    fuzziness: float = 1.5  # <= 1.0 gives hard Viterbi Jump Model; > 1.0 gives Fuzzy Jump Model
    loss_name: LossName = "tukey"
    huber_delta: float = 1.5
    tukey_c: float = 4.685

    # State-conditional feature weighting (Cortese & Farcomeni, 2026)
    use_feature_weighting: bool = True
    weight_reg: float = 1.0

    # Global optimizer mode: "lshade" (Option A) or "multistart_irls" (local-only ablation)
    global_optimizer: str = "lshade"
    lshade: LSHADEConfig = field(default_factory=LSHADEConfig)
    irls_max_steps: int = 8

    # Preprocessing
    use_robust_scaler: bool = True
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99

    seed: Optional[int] = None


@dataclass
class RegimeFitResult:
    """Output from fitting RegimeMeshModel on a time series."""

    centroids: np.ndarray
    feature_weights: np.ndarray
    probs: np.ndarray
    labels: np.ndarray
    objective: float
    history: List[float] = field(default_factory=list)
    centroids_raw: Optional[np.ndarray] = None


def _kmeans_pp_seed(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n_samples, d = x.shape
    centroids = np.empty((k, d), dtype=np.float64)
    centroids[0] = x[int(rng.integers(0, n_samples))]
    sq_dists = np.sum((x - centroids[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(np.sum(sq_dists))
        if total <= 0.0 or not np.isfinite(total):
            idx = int(rng.integers(0, n_samples))
        else:
            idx = int(rng.choice(n_samples, p=sq_dists / total))
        centroids[c] = x[idx]
        sq_dists = np.minimum(sq_dists, np.sum((x - centroids[c]) ** 2, axis=1))
    return centroids


def _temporal_block_seed(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Seed centroids from medians of random contiguous temporal blocks (regime-aware seeding)."""
    t_len, d = x.shape
    block_len = max(5, t_len // max(k * 2, 1))
    centroids = np.empty((k, d), dtype=np.float64)
    for c in range(k):
        start = int(rng.integers(0, max(1, t_len - block_len + 1)))
        centroids[c] = np.median(x[start : start + block_len], axis=0)
    return centroids


class RegimeMeshModel:
    """Option A Hybrid Regime Clustering Model: L-SHADE x Robust Fuzzy Jump (IRLS + Viterbi)."""

    def __init__(self, config: Optional[RegimeMeshConfig] = None) -> None:
        self.config = config or RegimeMeshConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.scaler_: Optional[CausalRobustScaler] = None
        self.centroids_: Optional[np.ndarray] = None
        self.centroids_raw_: Optional[np.ndarray] = None
        self.feature_weights_: Optional[np.ndarray] = None
        self.last_probs_: Optional[np.ndarray] = None
        self.last_dp_: Optional[np.ndarray] = None

    def _build_local_search(self) -> IRLSJumpLocalSearch:
        cfg = self.config
        return IRLSJumpLocalSearch(
            jump_penalty=cfg.jump_penalty,
            fuzziness=cfg.fuzziness,
            loss_name=cfg.loss_name,
            huber_delta=cfg.huber_delta,
            tukey_c=cfg.tukey_c,
            use_feature_weighting=cfg.use_feature_weighting,
            weight_reg=cfg.weight_reg,
            max_steps=cfg.irls_max_steps,
        )

    def _evaluate_centroids(self, x: np.ndarray, centroids: np.ndarray, weights: np.ndarray) -> float:
        cfg = self.config
        loss_mat = compute_loss_matrix(
            x,
            centroids,
            weights,
            loss_name=cfg.loss_name,
            huber_delta=cfg.huber_delta,
            tukey_c=cfg.tukey_c,
        )
        if cfg.fuzziness <= 1.0 + 1e-6:
            _, obj = viterbi_jump_assign(loss_mat, jump_penalty=cfg.jump_penalty)
            return float(obj)
        _, obj = fuzzy_jump_assign(
            loss_mat, jump_penalty=cfg.jump_penalty, fuzziness=cfg.fuzziness, n_iter=6
        )
        return float(obj)

    def fit(
        self,
        x_raw: np.ndarray,
        reference_centroids: Optional[np.ndarray] = None,
        reference_in_raw_space: bool = False,
    ) -> RegimeFitResult:
        """Fit the hybrid model on historical window `x_raw` of shape (T, d).

        If `reference_centroids` is provided, aligns discovered regimes via Hungarian
        template tracking so regime IDs retain consistent economic meaning across windows.
        """
        cfg = self.config
        arr = np.asarray(x_raw, dtype=np.float64)
        if cfg.use_robust_scaler:
            self.scaler_ = CausalRobustScaler(
                lower_quantile=cfg.lower_quantile,
                upper_quantile=cfg.upper_quantile,
            )
            x = self.scaler_.fit_transform(arr)
        else:
            self.scaler_ = None
            x = arr.copy()

        k = cfg.n_regimes
        d = x.shape[1]
        uniform_w = np.full((k, d), 1.0 / d, dtype=np.float64)
        local_solver = self._build_local_search()

        low = np.min(x, axis=0)[np.newaxis, :] * np.ones((k, 1))
        high = np.max(x, axis=0)[np.newaxis, :] * np.ones((k, 1))

        # Diverse initial population: half K-means++, half temporal-block medians
        pop_size = cfg.lshade.init_pop_size
        init_pop: List[np.ndarray] = []
        for i in range(pop_size):
            if i % 2 == 0:
                init_pop.append(_kmeans_pp_seed(x, k, self.rng))
            else:
                init_pop.append(_temporal_block_seed(x, k, self.rng))

        # Keep L-SHADE objective strictly stationary (fixed uniform weights during global search);
        # state-conditional feature weights are refined in the final IRLS polish so selection
        # comparisons across L-SHADE generations remain apples-to-apples.
        fixed_w_local = IRLSJumpLocalSearch(
            jump_penalty=cfg.jump_penalty,
            fuzziness=cfg.fuzziness,
            loss_name=cfg.loss_name,
            huber_delta=cfg.huber_delta,
            tukey_c=cfg.tukey_c,
            use_feature_weighting=False,
            max_steps=max(3, cfg.irls_max_steps // 2),
        )

        def eval_fn(c: np.ndarray) -> float:
            return self._evaluate_centroids(x, c, uniform_w)

        def local_fn(c: np.ndarray) -> tuple[np.ndarray, float]:
            rc, _, _, robj = fixed_w_local.refine(x, c, uniform_w)
            return rc, robj

        if cfg.global_optimizer == "lshade":
            engine = LSHADEEngine(config=cfg.lshade, seed=cfg.seed)
            best_c, _, history = engine.optimize(
                init_population=init_pop,
                evaluate_fn=eval_fn,
                bounds=(low, high),
                local_search_fn=local_fn,
            )
            # Final IRLS + optional state-conditional feature-weight polish
            best_c, best_w, probs, best_obj = local_solver.refine(x, best_c, uniform_w)
        elif cfg.global_optimizer == "multistart_irls":
            best_c = init_pop[0]
            best_w = uniform_w.copy()
            probs = np.full((x.shape[0], k), 1.0 / k)
            best_obj = np.inf
            history = []
            for seed_c in init_pop[: max(5, pop_size // 2)]:
                rc, rw, rprobs, robj = local_solver.refine(x, seed_c, uniform_w)
                if robj < best_obj:
                    best_c, best_w, probs, best_obj = rc, rw, rprobs, robj
                history.append(best_obj)
        else:
            raise ValueError(f"Unknown global_optimizer: {cfg.global_optimizer!r}")

        # Optional template-based identity tracking (Hungarian alignment)
        if reference_centroids is not None:
            if reference_in_raw_space and self.scaler_ is not None:
                # Map previous raw-space template into current scaler's dimensionless frame
                # so window-to-window median/IQR shifts do not cause regime ID drift.
                ref_aligned_space = self.scaler_.transform_linear(reference_centroids)
            else:
                ref_aligned_space = reference_centroids
            perm, best_c, aligned_w = align_regimes_hungarian(best_c, ref_aligned_space, best_w)
            assert aligned_w is not None
            best_w = aligned_w
            probs = probs[:, perm]

        best_c_raw = self.scaler_.inverse_transform(best_c) if self.scaler_ is not None else best_c.copy()
        self.centroids_ = best_c.copy()
        self.centroids_raw_ = best_c_raw.copy()
        self.feature_weights_ = best_w.copy()
        self.last_probs_ = probs[-1].copy()
        # Initialize forward DP state from final training regime
        last_state = int(np.argmax(self.last_probs_))
        init_dp = np.full(k, cfg.jump_penalty, dtype=np.float64)
        init_dp[last_state] = 0.0
        self.last_dp_ = init_dp
        labels = np.argmax(probs, axis=1)

        return RegimeFitResult(
            centroids=best_c,
            feature_weights=best_w,
            probs=probs,
            labels=labels,
            objective=best_obj,
            history=history,
            centroids_raw=best_c_raw,
        )

    def predict_causal(
        self,
        x_new_raw: np.ndarray,
        init_dp: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal online regime inference for new observations (zero lookahead).

        Each step t depends ONLY on x_new_raw[t] and the causal forward DP state at t-1.
        """
        if self.centroids_ is None or self.feature_weights_ is None:
            raise RuntimeError("RegimeMeshModel must be fitted before predict_causal().")

        cfg = self.config
        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]

        x = self.scaler_.transform(arr) if self.scaler_ is not None else arr
        loss_mat = compute_loss_matrix(
            x,
            self.centroids_,
            self.feature_weights_,
            loss_name=cfg.loss_name,
            huber_delta=cfg.huber_delta,
            tukey_c=cfg.tukey_c,
        )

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

        self.last_dp_ = dp
        self.last_probs_ = probs[-1].copy() if t_len > 0 else self.last_probs_
        labels = np.argmax(probs, axis=1)
        return labels, probs

    def fit_rolling_causal(
        self,
        x_raw: np.ndarray,
        window_size: int = 250,
        refit_step: int = 20,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Walk-Forward strictly causal rolling regime estimation with Hungarian identity tracking.

        For each OOS block [start, end), fits ONLY on [start - window_size, start),
        aligns centroids to the previous window's template, and runs `predict_causal` on [start, end).
        Indices [0, window_size) are filled with -1 / NaN (warmup period).
        """
        arr = np.asarray(x_raw, dtype=np.float64)
        t_len = arr.shape[0]
        k = self.config.n_regimes
        if t_len <= window_size:
            raise ValueError(f"Series length {t_len} must exceed window_size {window_size}.")

        oos_labels = np.full(t_len, -1, dtype=np.int64)
        oos_probs = np.full((t_len, k), np.nan, dtype=np.float64)

        template_centroids_raw: Optional[np.ndarray] = None
        prev_dp: Optional[np.ndarray] = None

        for start in range(window_size, t_len, refit_step):
            end = min(start + refit_step, t_len)
            train_slice = arr[start - window_size : start]
            test_slice = arr[start:end]

            # Fresh model per window (strictly causal); align templates in raw space
            window_model = RegimeMeshModel(self.config)
            fit_res = window_model.fit(
                train_slice,
                reference_centroids=template_centroids_raw,
                reference_in_raw_space=True,
            )
            assert fit_res.centroids_raw is not None
            template_centroids_raw = fit_res.centroids_raw.copy()

            if prev_dp is None:
                prev_dp = window_model.last_dp_

            blk_labels, blk_probs = window_model.predict_causal(test_slice, init_dp=prev_dp)
            oos_labels[start:end] = blk_labels
            oos_probs[start:end] = blk_probs
            prev_dp = window_model.last_dp_

            # Keep latest fitted state on self
            self.scaler_ = window_model.scaler_
            self.centroids_ = window_model.centroids_
            self.centroids_raw_ = window_model.centroids_raw_
            self.feature_weights_ = window_model.feature_weights_
            self.last_probs_ = blk_probs[-1].copy()
            self.last_dp_ = prev_dp

        return oos_labels, oos_probs

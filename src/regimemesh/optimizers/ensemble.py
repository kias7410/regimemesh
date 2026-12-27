"""Option C Heterogeneous Paradigm Ensemble: Robust Fuzzy Jump Model x Wasserstein HMM.

Pairs two theoretically distinct paradigms:
  - Model 1 (Discriminative Robust Clustering / Option A): RegimeMeshModel
  - Model 2 (Generative Probabilistic Model): WassersteinHMM (strictly causal Forward filter)

Outputs:
  - Ensemble probabilities: P_ens = alpha * P_JM + (1 - alpha) * P_HMM
  - Cross-paradigm agreement: argmax(P_JM) == argmax(P_HMM)
  - Total Variation confidence score: conf_t = 1 - 0.5 * ||P_JM - P_HMM||_1 in [0, 1]
  - Safety confidence gate: scales down exposure when the two paradigms disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .hybrid import RegimeMeshConfig, RegimeMeshModel
from .wasserstein_hmm import WassersteinHMM, WassersteinHMMConfig


@dataclass
class EnsembleConfig:
    """Configuration for Option C Heterogeneous Paradigm Ensemble."""

    n_regimes: int = 2
    alpha: float = 0.5  # Weight on Model 1 (Robust Fuzzy Jump); (1 - alpha) on Model 2 (Wasserstein HMM)
    jm: RegimeMeshConfig = field(default_factory=RegimeMeshConfig)
    hmm: WassersteinHMMConfig = field(default_factory=WassersteinHMMConfig)
    seed: Optional[int] = 42

    def __post_init__(self) -> None:
        self.jm.n_regimes = self.n_regimes
        self.hmm.n_regimes = self.n_regimes
        if self.seed is not None:
            if self.jm.seed is None:
                self.jm.seed = self.seed
            if self.hmm.seed is None:
                self.hmm.seed = self.seed


@dataclass
class EnsembleFitResult:
    """Output from fitting HeterogeneousRegimeEnsemble on a training window."""

    probs: np.ndarray
    labels: np.ndarray
    jm_probs: np.ndarray
    hmm_probs: np.ndarray
    agreement: np.ndarray
    confidence: np.ndarray
    jm_centroids_raw: np.ndarray
    hmm_means_raw: np.ndarray
    hmm_covs_raw: np.ndarray
    hmm_perm: np.ndarray


@dataclass
class EnsemblePredictResult:
    """Output from strictly causal online / rolling ensemble prediction."""

    labels: np.ndarray
    probs: np.ndarray
    jm_probs: np.ndarray
    hmm_probs: np.ndarray
    agreement: np.ndarray
    confidence: np.ndarray


def compute_tv_confidence(probs_a: np.ndarray, probs_b: np.ndarray) -> np.ndarray:
    """Total Variation similarity confidence in [0, 1]: 1 - 0.5 * ||P_a - P_b||_1."""
    tv = 0.5 * np.sum(np.abs(probs_a - probs_b), axis=1)
    return np.clip(1.0 - tv, 0.0, 1.0)


def apply_confidence_gate(
    confidence: np.ndarray,
    high_thresh: float = 0.7,
    low_thresh: float = 0.4,
    high_scale: float = 1.0,
    mid_scale: float = 0.5,
    low_scale: float = 0.2,
) -> np.ndarray:
    """3-tier safety gate based on cross-paradigm confidence score (RESEARCH_AND_DESIGN_HANDOVER.md)."""
    c = np.asarray(confidence, dtype=np.float64)
    return np.where(c >= high_thresh, high_scale, np.where(c >= low_thresh, mid_scale, low_scale))


def _align_hmm_to_jm(probs_jm: np.ndarray, probs_hmm: np.ndarray) -> np.ndarray:
    """Find HMM state permutation maximizing training-window probability overlap with JM."""
    overlap = probs_jm.T @ probs_hmm
    _, perm = linear_sum_assignment(-overlap)
    return perm


class HeterogeneousRegimeEnsemble:
    """Option C Ensemble: Robust Fuzzy Jump Model (Option A) x Wasserstein HMM."""

    def __init__(self, config: Optional[EnsembleConfig] = None) -> None:
        self.config = config or EnsembleConfig()
        self.jm_model_: Optional[RegimeMeshModel] = None
        self.hmm_model_: Optional[WassersteinHMM] = None
        self.hmm_perm_: Optional[np.ndarray] = None

    def fit(
        self,
        x_raw: np.ndarray,
        reference_jm_centroids_raw: Optional[np.ndarray] = None,
        reference_hmm_means_raw: Optional[np.ndarray] = None,
        reference_hmm_covs_raw: Optional[np.ndarray] = None,
    ) -> EnsembleFitResult:
        """Fit both models on historical window `x_raw` (T, d) and align HMM to JM."""
        cfg = self.config
        arr = np.asarray(x_raw, dtype=np.float64)

        jm = RegimeMeshModel(cfg.jm)
        res_jm = jm.fit(
            arr,
            reference_centroids=reference_jm_centroids_raw,
            reference_in_raw_space=(reference_jm_centroids_raw is not None),
        )
        assert res_jm.centroids_raw is not None

        hmm = WassersteinHMM(cfg.hmm)
        res_hmm = hmm.fit(
            arr,
            reference_means_raw=reference_hmm_means_raw,
            reference_covs_raw=reference_hmm_covs_raw,
        )

        # Align HMM states to JM states on training window (zero lookahead)
        perm = _align_hmm_to_jm(res_jm.probs, res_hmm.probs)
        hmm_probs = res_hmm.probs[:, perm]

        # Reorder HMM internal parameters so predict_causal() outputs aligned probabilities directly
        assert hmm.means_ is not None and hmm.covs_ is not None
        assert hmm.means_raw_ is not None and hmm.covs_raw_ is not None
        assert hmm.trans_mat_ is not None and hmm.init_probs_ is not None
        hmm.means_ = hmm.means_[perm]
        hmm.covs_ = hmm.covs_[perm]
        hmm.means_raw_ = hmm.means_raw_[perm]
        hmm.covs_raw_ = hmm.covs_raw_[perm]
        hmm.trans_mat_ = hmm.trans_mat_[np.ix_(perm, perm)]
        hmm.init_probs_ = hmm.init_probs_[perm]
        if hmm.last_state_dist_ is not None:
            hmm.last_state_dist_ = hmm.last_state_dist_[perm]

        self.jm_model_ = jm
        self.hmm_model_ = hmm
        self.hmm_perm_ = perm

        alpha = float(np.clip(cfg.alpha, 0.0, 1.0))
        probs = alpha * res_jm.probs + (1.0 - alpha) * hmm_probs
        probs = probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
        labels = np.argmax(probs, axis=1)
        agreement = np.argmax(res_jm.probs, axis=1) == np.argmax(hmm_probs, axis=1)
        confidence = compute_tv_confidence(res_jm.probs, hmm_probs)

        return EnsembleFitResult(
            probs=probs,
            labels=labels,
            jm_probs=res_jm.probs,
            hmm_probs=hmm_probs,
            agreement=agreement,
            confidence=confidence,
            jm_centroids_raw=res_jm.centroids_raw.copy(),
            hmm_means_raw=hmm.means_raw_.copy(),
            hmm_covs_raw=hmm.covs_raw_.copy(),
            hmm_perm=perm,
        )

    def predict_causal(
        self,
        x_new_raw: np.ndarray,
        init_jm_dp: Optional[np.ndarray] = None,
        init_hmm_dist: Optional[np.ndarray] = None,
    ) -> EnsemblePredictResult:
        """Strictly causal online inference for both paradigms (zero lookahead)."""
        if self.jm_model_ is None or self.hmm_model_ is None:
            raise RuntimeError("HeterogeneousRegimeEnsemble must be fitted before predict_causal().")

        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]

        _, p_jm = self.jm_model_.predict_causal(arr, init_dp=init_jm_dp)
        _, p_hmm = self.hmm_model_.predict_causal(arr, init_state_dist=init_hmm_dist)

        alpha = float(np.clip(self.config.alpha, 0.0, 1.0))
        probs = alpha * p_jm + (1.0 - alpha) * p_hmm
        probs = probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
        labels = np.argmax(probs, axis=1)
        agreement = np.argmax(p_jm, axis=1) == np.argmax(p_hmm, axis=1)
        confidence = compute_tv_confidence(p_jm, p_hmm)

        return EnsemblePredictResult(
            labels=labels,
            probs=probs,
            jm_probs=p_jm,
            hmm_probs=p_hmm,
            agreement=agreement,
            confidence=confidence,
        )

    def fit_rolling_causal(
        self,
        x_raw: np.ndarray,
        window_size: int = 500,
        refit_step: int = 20,
    ) -> EnsemblePredictResult:
        """Strictly causal walk-forward rolling estimation for Option C Ensemble."""
        arr = np.asarray(x_raw, dtype=np.float64)
        t_len = arr.shape[0]
        k = self.config.n_regimes
        if t_len <= window_size:
            raise ValueError(f"Series length {t_len} must exceed window_size {window_size}.")

        oos_labels = np.full(t_len, -1, dtype=np.int64)
        oos_probs = np.full((t_len, k), np.nan, dtype=np.float64)
        oos_jm = np.full((t_len, k), np.nan, dtype=np.float64)
        oos_hmm = np.full((t_len, k), np.nan, dtype=np.float64)
        oos_agree = np.zeros(t_len, dtype=bool)
        oos_conf = np.full(t_len, np.nan, dtype=np.float64)

        ref_jm_raw: Optional[np.ndarray] = None
        ref_hmm_m: Optional[np.ndarray] = None
        ref_hmm_c: Optional[np.ndarray] = None
        prev_jm_dp: Optional[np.ndarray] = None
        prev_hmm_dist: Optional[np.ndarray] = None

        for start in range(window_size, t_len, refit_step):
            end = min(start + refit_step, t_len)
            train_slice = arr[start - window_size : start]
            test_slice = arr[start:end]

            wm = HeterogeneousRegimeEnsemble(self.config)
            fit_res = wm.fit(
                train_slice,
                reference_jm_centroids_raw=ref_jm_raw,
                reference_hmm_means_raw=ref_hmm_m,
                reference_hmm_covs_raw=ref_hmm_c,
            )
            ref_jm_raw = fit_res.jm_centroids_raw.copy()
            ref_hmm_m = fit_res.hmm_means_raw.copy()
            ref_hmm_c = fit_res.hmm_covs_raw.copy()

            assert wm.jm_model_ is not None and wm.hmm_model_ is not None
            if prev_jm_dp is None:
                prev_jm_dp = wm.jm_model_.last_dp_
            if prev_hmm_dist is None:
                prev_hmm_dist = wm.hmm_model_.last_state_dist_

            pred = wm.predict_causal(
                test_slice,
                init_jm_dp=prev_jm_dp,
                init_hmm_dist=prev_hmm_dist,
            )
            oos_labels[start:end] = pred.labels
            oos_probs[start:end] = pred.probs
            oos_jm[start:end] = pred.jm_probs
            oos_hmm[start:end] = pred.hmm_probs
            oos_agree[start:end] = pred.agreement
            oos_conf[start:end] = pred.confidence

            prev_jm_dp = wm.jm_model_.last_dp_
            prev_hmm_dist = wm.hmm_model_.last_state_dist_

            self.jm_model_ = wm.jm_model_
            self.hmm_model_ = wm.hmm_model_
            self.hmm_perm_ = wm.hmm_perm_

        return EnsemblePredictResult(
            labels=oos_labels,
            probs=oos_probs,
            jm_probs=oos_jm,
            hmm_probs=oos_hmm,
            agreement=oos_agree,
            confidence=oos_conf,
        )

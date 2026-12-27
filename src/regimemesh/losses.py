"""Pluggable robust loss functions and state-conditional feature weighting.

Implements L2, Huber, and Tukey's biweight losses plus IRLS weights and
state-conditional feature-weight updates inspired by:
  - Cortese & Farcomeni (2026), Robust State-Conditional Feature-Weighted Jump Models
"""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

LossName = Literal["l2", "huber", "tukey"]


def evaluate_loss_and_weights(
    residuals: np.ndarray,
    loss_name: LossName = "tukey",
    huber_delta: float = 1.5,
    tukey_c: float = 4.685,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute element-wise loss rho(r) and IRLS weight psi(r)/r for residuals r.

    Args:
        residuals: Array of residuals (any shape).
        loss_name: "l2", "huber", or "tukey".
        huber_delta: Transition threshold for Huber loss.
        tukey_c: Cutoff constant for Tukey's biweight loss (4.685 gives 95% Gaussian efficiency).

    Returns:
        (loss, irls_weights) arrays of the same shape as `residuals`.
    """
    r = np.asarray(residuals, dtype=np.float64)
    abs_r = np.abs(r)

    if loss_name == "l2":
        return 0.5 * (r * r), np.ones_like(r)

    if loss_name == "huber":
        quad = abs_r <= huber_delta
        loss = np.where(quad, 0.5 * (r * r), huber_delta * (abs_r - 0.5 * huber_delta))
        weights = np.where(quad, 1.0, huber_delta / np.maximum(abs_r, 1e-12))
        return loss, weights

    if loss_name == "tukey":
        inside = abs_r < tukey_c
        u = np.where(inside, r / tukey_c, 1.0)
        one_minus_u2 = np.where(inside, 1.0 - u * u, 0.0)
        loss = (tukey_c * tukey_c / 6.0) * (1.0 - one_minus_u2 ** 3)
        weights = np.where(inside, one_minus_u2 * one_minus_u2, 0.0)
        return loss, weights

    raise ValueError(f"Unsupported loss_name: {loss_name!r}")


def compute_loss_matrix(
    x: np.ndarray,
    centroids: np.ndarray,
    feature_weights: np.ndarray,
    loss_name: LossName = "tukey",
    huber_delta: float = 1.5,
    tukey_c: float = 4.685,
) -> np.ndarray:
    """Compute (T, K) weighted robust loss matrix L_{t,k} = sum_j w_{k,j} * rho(x_{t,j} - mu_{k,j}).

    Args:
        x: Scaled feature matrix of shape (T, d).
        centroids: Regime centroids of shape (K, d).
        feature_weights: State-conditional feature weights of shape (K, d), each row summing to 1.
    """
    # residuals: (T, K, d)
    residuals = x[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    elem_loss, _ = evaluate_loss_and_weights(
        residuals, loss_name=loss_name, huber_delta=huber_delta, tukey_c=tukey_c
    )
    # Weighted sum across features j -> (T, K)
    return np.einsum("tkd,kd->tk", elem_loss, feature_weights)


def update_state_feature_weights(
    x: np.ndarray,
    centroids: np.ndarray,
    membership: np.ndarray,
    loss_name: LossName = "tukey",
    huber_delta: float = 1.5,
    tukey_c: float = 4.685,
    weight_reg: float = 1.0,
    min_weight: float = 1e-3,
) -> np.ndarray:
    """Update state-conditional feature weights w_{k,j} via entropy-regularized minimization.

    Features with smaller within-state dispersion (robust loss) receive higher weight
    in state k, while `weight_reg` controls smoothness toward uniform weights 1/d.

    Args:
        x: Scaled features (T, d).
        centroids: Regime centroids (K, d).
        membership: Effective membership weights (T, K) (e.g. P^m or one-hot).
        weight_reg: Temperature / entropy regularization strength (>0). Larger = closer to uniform.
        min_weight: Floor to prevent feature collapse.

    Returns:
        Updated feature weights of shape (K, d), rows normalized to sum to 1.
    """
    k, d = centroids.shape
    residuals = x[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (T, K, d)
    elem_loss, _ = evaluate_loss_and_weights(
        residuals, loss_name=loss_name, huber_delta=huber_delta, tukey_c=tukey_c
    )

    weights = np.full((k, d), 1.0 / d, dtype=np.float64)
    reg = max(weight_reg, 1e-6)

    for s in range(k):
        state_mass = float(np.sum(membership[:, s]))
        if state_mass <= 1e-9:
            continue
        # Average robust loss per feature j inside state s
        feat_loss = np.sum(membership[:, s : s + 1] * elem_loss[:, s, :], axis=0) / state_mass
        # Softmin over feature losses (normalized by median/scale for stability)
        scale = max(float(np.std(feat_loss)), 1e-6)
        logits = -(feat_loss - float(np.min(feat_loss))) / (reg * scale)
        logits = np.clip(logits, -30.0, 0.0)
        w = np.exp(logits)
        w = np.maximum(w / float(np.sum(w)), min_weight)
        weights[s] = w / float(np.sum(w))

    return weights

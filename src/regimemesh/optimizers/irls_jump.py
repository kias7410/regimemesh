"""IRLS + Viterbi/Fuzzy Jump local refinement solver (memetic local search)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..losses import (
    LossName,
    compute_loss_matrix,
    evaluate_loss_and_weights,
    update_state_feature_weights,
)
from ..temporal import fuzzy_jump_assign, viterbi_jump_assign


def repair_empty_regimes(
    x: np.ndarray,
    centroids: np.ndarray,
    probs: np.ndarray,
    min_mass: float = 1e-3,
) -> np.ndarray:
    """Reassign any collapsed/empty regime centroid to the highest-distance data point."""
    k = centroids.shape[0]
    repaired = centroids.copy()
    state_mass = np.sum(probs, axis=0)
    empty = [s for s in range(k) if state_mass[s] < min_mass]
    if not empty:
        return repaired

    # Compute Euclidean distance to nearest non-empty centroid
    active = [s for s in range(k) if state_mass[s] >= min_mass]
    if not active:
        idx = np.linspace(0, x.shape[0] - 1, k, dtype=int)
        return x[idx].copy()

    diff = x[:, np.newaxis, :] - repaired[np.newaxis, active, :]
    min_dists = np.min(np.sqrt(np.sum(diff * diff, axis=2)), axis=1)
    farthest = np.argsort(-min_dists)
    for pos, s in enumerate(empty):
        repaired[s] = x[farthest[pos % len(farthest)]]
    return repaired


def irls_update_centroids(
    x: np.ndarray,
    centroids: np.ndarray,
    membership: np.ndarray,
    loss_name: LossName = "tukey",
    huber_delta: float = 1.5,
    tukey_c: float = 4.685,
) -> np.ndarray:
    """Single IRLS (Iteratively Reweighted Least Squares) step for robust regime centroids."""
    k, d = centroids.shape
    residuals = x[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (T, K, d)
    _, irls_w = evaluate_loss_and_weights(
        residuals, loss_name=loss_name, huber_delta=huber_delta, tukey_c=tukey_c
    )
    # Combined weight: membership_{t,k} * irls_w_{t,k,j}
    total_w = membership[:, :, np.newaxis] * irls_w  # (T, K, d)
    denom = np.sum(total_w, axis=0)  # (K, d)
    numer = np.sum(total_w * x[:, np.newaxis, :], axis=0)  # (K, d)

    updated = centroids.copy()
    valid = denom > 1e-9
    updated[valid] = numer[valid] / denom[valid]
    return updated


@dataclass
class IRLSJumpLocalSearch:
    """Coordinate-descent local optimizer alternating temporal assignment, IRLS centroids, and feature weights."""

    jump_penalty: float = 1.0
    fuzziness: float = 1.5
    loss_name: LossName = "tukey"
    huber_delta: float = 1.5
    tukey_c: float = 4.685
    use_feature_weighting: bool = True
    weight_reg: float = 1.0
    max_steps: int = 8
    tol: float = 1e-4

    def refine(
        self,
        x: np.ndarray,
        centroids: np.ndarray,
        feature_weights: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run coordinate-descent refinement starting from (centroids, feature_weights).

        Returns:
            (refined_centroids, refined_feature_weights, probs, objective)
        """
        c = centroids.copy()
        w = feature_weights.copy()
        probs = np.full((x.shape[0], c.shape[0]), 1.0 / c.shape[0], dtype=np.float64)
        obj = np.inf

        for _ in range(self.max_steps):
            prev_c = c.copy()
            loss_mat = compute_loss_matrix(
                x, c, w, loss_name=self.loss_name, huber_delta=self.huber_delta, tukey_c=self.tukey_c
            )
            if self.fuzziness <= 1.0 + 1e-6:
                states, obj = viterbi_jump_assign(loss_mat, jump_penalty=self.jump_penalty)
                probs = np.zeros_like(loss_mat)
                probs[np.arange(x.shape[0]), states] = 1.0
                eff_mem = probs
            else:
                probs, obj = fuzzy_jump_assign(
                    loss_mat, jump_penalty=self.jump_penalty, fuzziness=self.fuzziness, n_iter=8
                )
                eff_mem = probs

            c = irls_update_centroids(
                x, c, eff_mem, loss_name=self.loss_name, huber_delta=self.huber_delta, tukey_c=self.tukey_c
            )
            c = repair_empty_regimes(x, c, probs)

            if self.use_feature_weighting:
                w = update_state_feature_weights(
                    x,
                    c,
                    eff_mem,
                    loss_name=self.loss_name,
                    huber_delta=self.huber_delta,
                    tukey_c=self.tukey_c,
                    weight_reg=self.weight_reg,
                )

            if float(np.max(np.abs(c - prev_c))) < self.tol:
                break

        # Final objective evaluation
        loss_mat = compute_loss_matrix(
            x, c, w, loss_name=self.loss_name, huber_delta=self.huber_delta, tukey_c=self.tukey_c
        )
        if self.fuzziness <= 1.0 + 1e-6:
            states, obj = viterbi_jump_assign(loss_mat, jump_penalty=self.jump_penalty)
            probs = np.zeros_like(loss_mat)
            probs[np.arange(x.shape[0]), states] = 1.0
        else:
            probs, obj = fuzzy_jump_assign(
                loss_mat, jump_penalty=self.jump_penalty, fuzziness=self.fuzziness, n_iter=10
            )
        return c, w, probs, float(obj)

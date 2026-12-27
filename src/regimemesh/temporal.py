"""Temporal regime assignment (Viterbi Jump, Fuzzy Jump), causal online inference, and alignment.

Implements:
  - Exact Viterbi dynamic programming for Statistical Jump Models (Shu et al., 2024)
  - Soft membership Fuzzy Jump assignment (Cortese et al., 2025)
  - Strictly causal single-step online inference (zero lookahead)
  - Hungarian template-based regime identity tracking across rolling windows (Boukardagha, 2026)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def viterbi_jump_assign(
    loss_matrix: np.ndarray,
    jump_penalty: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Solve min_{s_1..s_T} sum_t L_{t, s_t} + jump_penalty * sum_{t>=2} I[s_t != s_{t-1}].

    Exact O(T * K^2) dynamic programming.
    """
    t_len, k = loss_matrix.shape
    if t_len == 0:
        return np.array([], dtype=np.int64), 0.0

    dp = np.empty((t_len, k), dtype=np.float64)
    backptr = np.zeros((t_len, k), dtype=np.int64)
    dp[0] = loss_matrix[0]

    # Transition penalty matrix: 0 on diagonal, jump_penalty off-diagonal
    trans = np.full((k, k), jump_penalty, dtype=np.float64)
    np.fill_diagonal(trans, 0.0)

    for t in range(1, t_len):
        # costs[prev, curr] = dp[t-1, prev] + trans[prev, curr]
        costs = dp[t - 1][:, np.newaxis] + trans
        best_prev = np.argmin(costs, axis=0)
        dp[t] = loss_matrix[t] + costs[best_prev, np.arange(k)]
        backptr[t] = best_prev

    states = np.empty(t_len, dtype=np.int64)
    states[-1] = int(np.argmin(dp[-1]))
    total_obj = float(dp[-1, states[-1]])
    for t in range(t_len - 2, -1, -1):
        states[t] = backptr[t + 1, states[t + 1]]

    return states, total_obj


def _project_simplex_soft(
    costs: np.ndarray,
    fuzziness: float,
    temperature: Optional[float] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Shift-invariant Gibbs/softmax membership for fuzzy regime assignment."""
    if fuzziness <= 1.0 + 1e-6:
        out = np.zeros_like(costs, dtype=np.float64)
        out[int(np.argmin(costs))] = 1.0
        return out

    tau = max(temperature if temperature is not None else (fuzziness - 1.0), eps)
    logits = -(costs - float(np.min(costs))) / tau
    exp_l = np.exp(np.clip(logits, -500.0, 0.0))
    total = float(np.sum(exp_l))
    if not np.isfinite(total) or total <= 0.0:
        return np.full_like(costs, 1.0 / len(costs), dtype=np.float64)
    return exp_l / total


def _project_simplex_soft_batch(
    costs: np.ndarray,
    fuzziness: float,
    temperature: Optional[float] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Vectorized shift-invariant Gibbs/softmax membership for shape (N, K)."""
    if fuzziness <= 1.0 + 1e-6:
        out = np.zeros_like(costs, dtype=np.float64)
        out[np.arange(costs.shape[0]), np.argmin(costs, axis=1)] = 1.0
        return out

    tau = max(temperature if temperature is not None else (fuzziness - 1.0), eps)
    logits = -(costs - np.min(costs, axis=1, keepdims=True)) / tau
    exp_l = np.exp(np.clip(logits, -500.0, 0.0))
    totals = np.sum(exp_l, axis=1, keepdims=True)
    safe_totals = np.where(np.isfinite(totals) & (totals > 0.0), totals, 1.0)
    out = exp_l / safe_totals
    bad = ~(np.isfinite(totals[:, 0]) & (totals[:, 0] > 0.0))
    if np.any(bad):
        out[bad] = 1.0 / costs.shape[1]
    return out


def compute_fuzzy_jump_objective(
    loss_matrix: np.ndarray,
    probs: np.ndarray,
    jump_penalty: float = 1.0,
    fuzziness: float = 1.5,
) -> float:
    """Evaluate entropy-regularized Fuzzy Jump objective:
    sum_t sum_k p_{t,k} L_{t,k} + tau * sum_t sum_k p_{t,k} log(p_{t,k}) + lambda * sum_{t>=2} 0.5*||p_t - p_{t-1}||_1.
    """
    data_term = float(np.sum(probs * loss_matrix))
    ent_term = 0.0
    if fuzziness > 1.0 + 1e-6:
        tau = (fuzziness - 1.0) * max(jump_penalty, 1.0) * 0.5
        p_safe = np.clip(probs, 1e-12, 1.0)
        ent_term = float(tau * np.sum(probs * np.log(p_safe)))
    if probs.shape[0] <= 1 or jump_penalty <= 0.0:
        return data_term + ent_term
    jump_term = float(jump_penalty * 0.5 * np.sum(np.abs(probs[1:] - probs[:-1])))
    return data_term + ent_term + jump_term


def fuzzy_jump_assign(
    loss_matrix: np.ndarray,
    jump_penalty: float = 1.0,
    fuzziness: float = 1.5,
    n_iter: int = 12,
    init_probs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Compute soft regime membership matrix P of shape (T, K) with temporal jump smoothing.

    Initializes from exact Viterbi hard path (for global temporal consistency) and refines
    soft probabilities via vectorized red-black (even/odd) Gauss-Seidel sweeps.
    """
    t_len, k = loss_matrix.shape
    if t_len == 0:
        return np.empty((0, k), dtype=np.float64), 0.0

    if fuzziness <= 1.0 + 1e-6:
        states, obj = viterbi_jump_assign(loss_matrix, jump_penalty=jump_penalty)
        probs = np.zeros((t_len, k), dtype=np.float64)
        probs[np.arange(t_len), states] = 1.0
        return probs, obj

    if init_probs is None:
        states, _ = viterbi_jump_assign(loss_matrix, jump_penalty=jump_penalty)
        probs = np.full((t_len, k), 0.05 / max(k - 1, 1), dtype=np.float64)
        probs[np.arange(t_len), states] = 0.95 if k > 1 else 1.0
    else:
        probs = np.array(init_probs, dtype=np.float64, copy=True)

    # Vectorized red-black Gauss-Seidel sweeps (exact for 1D chain!)
    tau = max((fuzziness - 1.0) * max(jump_penalty, 1.0) * 0.5, 1e-12)
    for _ in range(n_iter):
        prev_snapshot = probs.copy()
        for parity in (0, 1):
            idx = np.arange(parity, t_len, 2)
            if idx.size == 0:
                continue
            neighbor_pen = np.zeros((idx.size, k), dtype=np.float64)
            has_left = idx > 0
            if np.any(has_left):
                neighbor_pen[has_left] += jump_penalty * (1.0 - probs[idx[has_left] - 1])
            has_right = idx < t_len - 1
            if np.any(has_right):
                neighbor_pen[has_right] += jump_penalty * (1.0 - probs[idx[has_right] + 1])
            probs[idx] = _project_simplex_soft_batch(
                loss_matrix[idx] + neighbor_pen, fuzziness=fuzziness, temperature=tau
            )

        if float(np.max(np.abs(probs - prev_snapshot))) < 1e-4:
            break

    obj = compute_fuzzy_jump_objective(
        loss_matrix, probs, jump_penalty=jump_penalty, fuzziness=fuzziness
    )
    return probs, obj


def causal_online_step(
    loss_t: np.ndarray,
    prev_dp: Optional[np.ndarray],
    jump_penalty: float = 1.0,
    fuzziness: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal forward-DP online step at time t (zero lookahead).

    Maintains normalized forward Viterbi costs:
        dp_t[k] = loss_t[k] + min_j (prev_dp[j] + jump_penalty * I[j != k])
    so genuine regime shifts accumulate evidence over multiple consecutive days
    while single-day outlier spikes are filtered out.

    Returns:
        (probs_t, dp_t_normalized)
    """
    k = loss_t.shape[0]
    if prev_dp is None:
        dp_t = loss_t.astype(np.float64, copy=True)
    else:
        trans = np.full((k, k), jump_penalty, dtype=np.float64)
        np.fill_diagonal(trans, 0.0)
        dp_t = loss_t + np.min(prev_dp[:, np.newaxis] + trans, axis=0)

    dp_norm = dp_t - float(np.min(dp_t))
    if fuzziness <= 1.0 + 1e-6:
        probs_t = np.zeros(k, dtype=np.float64)
        probs_t[int(np.argmin(dp_norm))] = 1.0
    else:
        # Calibrated Gibbs/softmax over excess forward-DP cost so transitions produce
        # smooth continuous probabilities in (0, 1) while preserving argmax == argmin(dp_norm).
        tau = max((fuzziness - 1.0) * max(jump_penalty, 1.0) * 0.5, 1e-6)
        logits = -dp_norm / tau
        logits = logits - float(np.max(logits))
        exp_l = np.exp(logits)
        probs_t = exp_l / float(np.sum(exp_l))
    return probs_t, dp_norm


def align_regimes_hungarian(
    centroids: np.ndarray,
    reference_centroids: np.ndarray,
    feature_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Align centroids (and optional feature_weights) to `reference_centroids` via Hungarian matching.

    Returns:
        (perm, aligned_centroids, aligned_feature_weights)
    """
    diff = reference_centroids[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    cost = np.sqrt(np.sum(diff * diff, axis=2))
    _, perm = linear_sum_assignment(cost)
    aligned_c = centroids[perm]
    aligned_w = feature_weights[perm] if feature_weights is not None else None
    return perm, aligned_c, aligned_w

"""Uncertainty quantification and signal validity checks (Layer 5)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def compute_tv_confidence(probs_a: np.ndarray, probs_b: np.ndarray) -> np.ndarray:
    """Total Variation similarity confidence in [0, 1]: 1 - 0.5 * ||P_a - P_b||_1."""
    tv = 0.5 * np.sum(np.abs(probs_a - probs_b), axis=1)
    return np.clip(1.0 - tv, 0.0, 1.0)


def compute_normalized_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1] for each row of probability matrix (T, K)."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"Expected 2D probability array (T, K), got shape {p.shape}")
    k = p.shape[1]
    if k <= 1:
        return np.zeros(p.shape[0], dtype=np.float64)
    p_safe = np.clip(p, eps, 1.0)
    ent = -np.sum(np.where(p > 0.0, p * np.log(p_safe), 0.0), axis=1)
    return np.clip(ent / np.log(float(k)), 0.0, 1.0)


def check_signal_validity(
    probs: np.ndarray,
    confidence: Optional[np.ndarray] = None,
    sum_tol: float = 1e-3,
) -> np.ndarray:
    """Return boolean mask indicating finite, properly normalized probability rows."""
    p = np.asarray(probs, dtype=np.float64)
    finite_p = np.all(np.isfinite(p), axis=1)
    nonneg_p = np.all(p >= -sum_tol, axis=1)
    sum_ok = np.abs(np.sum(p, axis=1) - 1.0) <= sum_tol
    valid = finite_p & nonneg_p & sum_ok
    if confidence is not None:
        c = np.asarray(confidence, dtype=np.float64)
        valid = valid & np.isfinite(c)
    return valid

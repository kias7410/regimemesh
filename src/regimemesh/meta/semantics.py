"""Causal economic labeling / semantic ordering of regime IDs (Layer 5)."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def causal_stress_order(
    train_raw: np.ndarray,
    probs: np.ndarray,
    positive_idx: Sequence[int],
    negative_idx: Sequence[int],
    eps: float = 1e-8,
) -> Tuple[int, np.ndarray]:
    """Identify Stress state ID and ascending calm->stress ranking strictly from training window.

    Args:
        train_raw: Raw training window features (T, d).
        probs: Regime probability matrix on the same window (T, K).
        positive_idx: Feature indices that increase under stress (e.g. volatility, VIX).
        negative_idx: Feature indices that decrease under stress (e.g. momentum, drawdown).
        eps: Floor for IQR scaling stability.

    Returns:
        (stress_id, rank_map) where rank_map[raw_id] maps to 0 (Calm) .. K-1 (Stress).
    """
    arr = np.asarray(train_raw, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    mu = np.median(arr, axis=0)
    iqr = np.percentile(arr, 75, axis=0) - np.percentile(arr, 25, axis=0)
    scale = np.where(iqr > eps, iqr, 1.0)
    z = (arr - mu) / scale

    k = p.shape[1]
    scores = np.zeros(k, dtype=np.float64)
    for r in range(k):
        w = p[:, r]
        wsum = float(np.sum(w))
        if wsum <= eps:
            scores[r] = 0.0
            continue
        prof = (w @ z) / wsum
        pos_score = sum(float(prof[i]) for i in positive_idx)
        neg_score = sum(float(prof[i]) for i in negative_idx)
        scores[r] = pos_score - neg_score

    order = np.argsort(scores)  # ascending: calm -> ... -> stress
    stress_id = int(order[-1])
    rank_map = np.empty(k, dtype=np.int64)
    for econ_rank, raw_id in enumerate(order):
        rank_map[int(raw_id)] = econ_rank
    return stress_id, rank_map

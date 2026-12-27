"""Evaluation metrics and synthetic financial regime benchmark generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class RegimeEvalMetrics:
    """Regime identification accuracy and temporal stability metrics."""

    accuracy: float
    switches_pred: int
    switches_true: int
    switch_ratio: float
    mean_duration_pred: float


def count_switches(labels: np.ndarray) -> int:
    arr = np.asarray(labels)
    if arr.shape[0] <= 1:
        return 0
    return int(np.sum(arr[1:] != arr[:-1]))


def evaluate_regime_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> RegimeEvalMetrics:
    """Compute permutation-invariant regime accuracy and chatter/turnover stability metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    valid = yp >= 0
    yt, yp = yt[valid], yp[valid]
    if yt.shape[0] == 0:
        return RegimeEvalMetrics(0.0, 0, 0, 0.0, 0.0)

    true_u, true_inv = np.unique(yt, return_inverse=True)
    pred_u, pred_inv = np.unique(yp, return_inverse=True)
    n_cls = max(len(true_u), len(pred_u))
    conf = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(conf, (pred_inv, true_inv), 1)
    r_ind, c_ind = linear_sum_assignment(-conf)
    acc = float(conf[r_ind, c_ind].sum() / yt.shape[0])

    sw_pred = count_switches(yp)
    sw_true = count_switches(yt)
    sw_ratio = float(sw_pred / max(sw_true, 1))
    mean_dur = float(yt.shape[0] / (sw_pred + 1))

    return RegimeEvalMetrics(
        accuracy=acc,
        switches_pred=sw_pred,
        switches_true=sw_true,
        switch_ratio=sw_ratio,
        mean_duration_pred=mean_dur,
    )


def generate_synthetic_regime_series(
    n_steps: int = 750,
    n_noise_features: int = 6,
    outlier_rate: float = 0.04,
    outlier_scale: float = 12.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a realistic multidimensional financial market regime series with outliers.

    3 persistent regimes (Markov transition with ~0.975 persistence):
      - Regime 0 (Bull / Low-Vol): positive momentum, low volatility, tight vol-of-vol
      - Regime 1 (Range / Normal): near-zero trend, moderate volatility, mean-reverting RSI
      - Regime 2 (Crash / High-Vol): negative momentum, high volatility, volume spike

    Includes:
      - 6 informative technical-like features (ret_5d, ret_20d, vol_20d, dist_sma25, rsi_z, vol_ratio)
      - `n_noise_features` pure Gaussian noise dimensions (testing state-conditional feature weighting)
      - Random flash-crash / earnings-spike outliers (testing Tukey biweight robustness)
    """
    rng = np.random.default_rng(seed)

    # Persistent 3-state Markov chain
    trans = np.array(
        [
            [0.975, 0.020, 0.005],
            [0.015, 0.970, 0.015],
            [0.010, 0.025, 0.965],
        ],
        dtype=np.float64,
    )
    states = np.zeros(n_steps, dtype=np.int64)
    states[0] = 0
    for t in range(1, n_steps):
        states[t] = int(rng.choice(3, p=trans[states[t - 1]]))

    # Regime means and state-specific stds for 6 informative features
    means = np.array(
        [
            [+0.8, +1.2, -0.9, +1.0, +0.7, -0.3],  # Bull / Low-Vol
            [+0.0, +0.0, +0.0, +0.0, +0.0, +0.0],  # Range / Normal
            [-1.3, -1.5, +1.6, -1.4, -1.1, +1.3],  # Crash / High-Vol
        ],
        dtype=np.float64,
    )
    stds = np.array(
        [
            [0.45, 0.45, 0.30, 0.45, 0.55, 0.70],
            [0.55, 0.55, 0.45, 0.55, 0.50, 0.55],
            [0.85, 0.80, 0.50, 0.75, 0.65, 0.55],
        ],
        dtype=np.float64,
    )

    n_info = means.shape[1]
    x_info = np.empty((n_steps, n_info), dtype=np.float64)
    for t in range(n_steps):
        s = states[t]
        x_info[t] = rng.normal(means[s], stds[s])

    x_noise = rng.normal(0.0, 1.0, size=(n_steps, n_noise_features))
    x = np.hstack([x_info, x_noise])

    # Inject fat-tail / flash-crash outliers
    if outlier_rate > 0.0:
        n_outliers = int(round(n_steps * outlier_rate))
        out_rows = rng.choice(n_steps, size=n_outliers, replace=False)
        for row in out_rows:
            cols = rng.choice(x.shape[1], size=max(2, x.shape[1] // 3), replace=False)
            signs = rng.choice([-1.0, 1.0], size=len(cols))
            x[row, cols] += signs * outlier_scale

    return x, states

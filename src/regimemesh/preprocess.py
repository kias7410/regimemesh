"""Causal robust preprocessing for financial time-series regime features.

Fits statistics strictly on historical training windows (median, IQR, Winsorizing
quantiles) so online/Walk-Forward inference has zero lookahead leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CausalRobustScaler:
    """Winsorizing + Robust (median / IQR) scaler fitted strictly on past data."""

    lower_quantile: float = 0.01
    upper_quantile: float = 0.99
    clip_value: float = 6.0
    eps: float = 1e-8

    lower_bounds_: Optional[np.ndarray] = None
    upper_bounds_: Optional[np.ndarray] = None
    medians_: Optional[np.ndarray] = None
    scales_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "CausalRobustScaler":
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (T, d), got shape {arr.shape}")

        self.lower_bounds_ = np.quantile(arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.quantile(arr, self.upper_quantile, axis=0)
        clipped = np.clip(arr, self.lower_bounds_, self.upper_bounds_)

        self.medians_ = np.median(clipped, axis=0)
        q75 = np.quantile(clipped, 0.75, axis=0)
        q25 = np.quantile(clipped, 0.25, axis=0)
        iqr = q75 - q25
        std = np.std(clipped, axis=0)
        # Fallback to std or 1.0 when IQR is near zero (e.g. sparse binary/discrete features)
        scale = np.where(iqr > self.eps, iqr / 1.349, np.where(std > self.eps, std, 1.0))
        self.scales_ = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.medians_ is None or self.scales_ is None:
            raise RuntimeError("CausalRobustScaler must be fitted before calling transform().")
        arr = np.asarray(x, dtype=np.float64)
        is_1d = arr.ndim == 1
        if is_1d:
            arr = arr[np.newaxis, :]

        clipped = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        scaled = (clipped - self.medians_) / self.scales_
        scaled = np.clip(scaled, -self.clip_value, self.clip_value)
        return scaled[0] if is_1d else scaled

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        """Map scaled coordinates back to original feature units (linear inverse without unclipping)."""
        if self.medians_ is None or self.scales_ is None:
            raise RuntimeError("CausalRobustScaler must be fitted before calling inverse_transform().")
        arr = np.asarray(x_scaled, dtype=np.float64)
        return arr * self.scales_ + self.medians_

    def transform_linear(self, x_raw: np.ndarray) -> np.ndarray:
        """Map raw coordinates into this scaler's dimensionless space without Winsorizing/clipping."""
        if self.medians_ is None or self.scales_ is None:
            raise RuntimeError("CausalRobustScaler must be fitted before calling transform_linear().")
        arr = np.asarray(x_raw, dtype=np.float64)
        return (arr - self.medians_) / self.scales_

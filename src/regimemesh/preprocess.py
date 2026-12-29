"""Causal robust preprocessing for financial time-series regime features.

Fits statistics strictly on historical training windows (median, IQR, Winsorizing
quantiles) so online/Walk-Forward inference has zero lookahead leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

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


@dataclass
class PCAFitDiagnostics:
    """Diagnostics recorded at a single sequential PCA refit timestamp."""

    components: np.ndarray           # shape (n_components, n_features)
    explained_var_ratio: np.ndarray  # shape (n_components,)
    cosine_sim_prev: np.ndarray      # shape (n_components,) vs previous refit (NaN on first)
    cosine_sim_init: np.ndarray      # shape (n_components,) vs initial refit
    sign_flipped: np.ndarray         # bool (n_components,) indicating whether sign flip occurred


class CausalPCA:
    """Pure-NumPy windowed PCA with CausalRobustScaler and eigenvector sign-flip alignment."""

    def __init__(
        self,
        n_components: int = 4,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        seed: int = 42,
    ) -> None:
        self.n_components = n_components
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.seed = seed

        self.scaler_: Optional[CausalRobustScaler] = None
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.explained_var_ratio_: Optional[np.ndarray] = None

    def fit_transform(
        self,
        x_train_raw: np.ndarray,
        prev_components: Optional[np.ndarray] = None,
        init_components: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, PCAFitDiagnostics]:
        """Fit scaler + SVD PCA on training window only, aligning signs to `prev_components`."""
        arr = np.asarray(x_train_raw, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (T, d), got shape {arr.shape}")
        k = int(self.n_components)
        if k < 1 or k > min(arr.shape):
            raise ValueError(f"n_components={k} must be in [1, {min(arr.shape)}]")

        scaler = CausalRobustScaler(
            lower_quantile=self.lower_quantile,
            upper_quantile=self.upper_quantile,
        )
        x_scaled = scaler.fit_transform(arr)
        mean = np.mean(x_scaled, axis=0)
        x_centered = x_scaled - mean

        u, s, vt = np.linalg.svd(x_centered, full_matrices=False)
        # Deterministic SVD sign convention (largest-magnitude loading in U is positive)
        max_abs_rows = np.argmax(np.abs(u[:, :k]), axis=0)
        signs = np.sign(u[max_abs_rows, np.arange(k)])
        signs = np.where(signs == 0.0, 1.0, signs)
        comps = vt[:k] * signs[:, np.newaxis]
        z_train = x_centered @ comps.T

        total_sq = float(np.sum(s ** 2))
        if total_sq > 0.0:
            evr = (s[:k] ** 2) / total_sq
        else:
            evr = np.zeros(k, dtype=np.float64)

        sign_flipped = np.zeros(k, dtype=bool)
        if prev_components is not None:
            for j in range(k):
                if float(np.dot(comps[j], prev_components[j])) < 0.0:
                    comps[j] *= -1.0
                    z_train[:, j] *= -1.0
                    sign_flipped[j] = True

        cos_prev = np.full(k, np.nan, dtype=np.float64)
        if prev_components is not None:
            for j in range(k):
                cos_prev[j] = float(
                    np.dot(comps[j], prev_components[j])
                    / max(np.linalg.norm(comps[j]) * np.linalg.norm(prev_components[j]), 1e-12)
                )

        ref_init = init_components if init_components is not None else comps
        cos_init = np.array(
            [
                float(
                    np.dot(comps[j], ref_init[j])
                    / max(np.linalg.norm(comps[j]) * np.linalg.norm(ref_init[j]), 1e-12)
                )
                for j in range(k)
            ],
            dtype=np.float64,
        )

        self.scaler_ = scaler
        self.mean_ = mean
        self.components_ = comps.copy()
        self.explained_var_ratio_ = evr.copy()

        diag = PCAFitDiagnostics(
            components=comps.copy(),
            explained_var_ratio=self.explained_var_ratio_.copy(),
            cosine_sim_prev=cos_prev,
            cosine_sim_init=cos_init,
            sign_flipped=sign_flipped,
        )
        return z_train, diag

    def transform(self, x_new_raw: np.ndarray) -> np.ndarray:
        """Transform out-of-sample observations using ONLY the fitted scaler and PCA."""
        if self.scaler_ is None or self.mean_ is None or self.components_ is None:
            raise RuntimeError("CausalPCA must be fitted before transform().")
        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        x_scaled = self.scaler_.transform(arr)
        return (x_scaled - self.mean_) @ self.components_.T

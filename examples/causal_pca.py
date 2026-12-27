"""Strictly causal sequential PCA with sign-flip alignment.

Designed to prevent look-ahead bias and eigenvector sign-flip instability across
rolling or expanding windows:
  - Fit ONLY on training slice [start - window_size : start] (rolling) or [0 : start] (expanding)
  - Uses CausalRobustScaler inside each window before PCA
  - Aligns each component's sign so dot(current_vec, prev_vec) >= 0

Requires: scikit-learn (install via `pip install -e ".[examples]"`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from regimemesh import CausalRobustScaler


@dataclass
class PCAFitDiagnostics:
    """Diagnostics recorded at a single refit timestamp."""

    components: np.ndarray           # shape (n_components, n_features)
    explained_var_ratio: np.ndarray  # shape (n_components,)
    cosine_sim_prev: np.ndarray      # shape (n_components,) vs previous refit (NaN on first)
    cosine_sim_init: np.ndarray      # shape (n_components,) vs initial refit
    sign_flipped: np.ndarray         # bool (n_components,) indicating whether sign flip occurred


class CausalPCA:
    """Windowed PCA with CausalRobustScaler and eigenvector sign-flip alignment."""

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
        self.pca_: Optional[PCA] = None
        self.components_: Optional[np.ndarray] = None
        self.explained_var_ratio_: Optional[np.ndarray] = None

    def fit_transform(
        self,
        x_train_raw: np.ndarray,
        prev_components: Optional[np.ndarray] = None,
        init_components: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, PCAFitDiagnostics]:
        """Fit scaler + PCA on training window only, aligning signs to `prev_components`."""
        arr = np.asarray(x_train_raw, dtype=np.float64)
        scaler = CausalRobustScaler(
            lower_quantile=self.lower_quantile,
            upper_quantile=self.upper_quantile,
        )
        x_scaled = scaler.fit_transform(arr)

        pca = PCA(n_components=self.n_components, random_state=self.seed)
        z_train = pca.fit_transform(x_scaled)
        comps = pca.components_.copy()

        sign_flipped = np.zeros(self.n_components, dtype=bool)
        if prev_components is not None:
            for j in range(self.n_components):
                if float(np.dot(comps[j], prev_components[j])) < 0.0:
                    comps[j] *= -1.0
                    z_train[:, j] *= -1.0
                    sign_flipped[j] = True
            pca.components_ = comps.copy()

        cos_prev = np.full(self.n_components, np.nan, dtype=np.float64)
        if prev_components is not None:
            for j in range(self.n_components):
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
                for j in range(self.n_components)
            ],
            dtype=np.float64,
        )

        self.scaler_ = scaler
        self.pca_ = pca
        self.components_ = comps
        self.explained_var_ratio_ = pca.explained_variance_ratio_.copy()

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
        if self.scaler_ is None or self.pca_ is None:
            raise RuntimeError("CausalPCA must be fitted before transform().")
        arr = np.asarray(x_new_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        x_scaled = self.scaler_.transform(arr)
        return self.pca_.transform(x_scaled)

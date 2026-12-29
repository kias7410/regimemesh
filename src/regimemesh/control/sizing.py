"""Exposure sizing helpers transforming stress probability and gates into target weights (Layer 6)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def probs_to_exposure(
    p_stress: np.ndarray,
    min_exp: float = 0.5,
    max_exp: float = 1.0,
    gate_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert stress probability [0, 1] (and optional gate multiplier) into clipped exposure."""
    p = np.asarray(p_stress, dtype=np.float64)
    base = max_exp - (max_exp - min_exp) * p
    if gate_scale is not None:
        base = base * np.asarray(gate_scale, dtype=np.float64)
    return np.clip(base, min_exp, max_exp)


def apply_vol_target_overlay(
    exposure: np.ndarray,
    realized_vol: np.ndarray,
    target_vol: float = 0.15,
    min_scale: float = 0.25,
    max_scale: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Optional causal volatility-targeting multiplier applied to exposure.

    Caller must provide trailing `realized_vol` computed strictly from data available at time t.
    Non-finite volatility entries leave exposure unchanged (scale = 1.0).
    """
    x = np.asarray(exposure, dtype=np.float64)
    rv = np.asarray(realized_vol, dtype=np.float64)
    if x.shape != rv.shape:
        raise ValueError(f"Expected matching shapes, got {x.shape} and {rv.shape}")

    valid_rv = np.isfinite(rv) & (rv > eps)
    raw_scale = np.where(valid_rv, float(target_vol) / np.where(valid_rv, rv, 1.0), 1.0)
    scale = np.clip(raw_scale, float(min_scale), float(max_scale))
    return x * scale

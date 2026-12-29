"""Asymmetric hysteresis / recovery confirmation filter (Layer 6)."""

from __future__ import annotations

import numpy as np


def apply_asymmetric_hysteresis(
    exposure: np.ndarray,
    recovery_days: int = 5,
    exit_tol: float = 1e-6,
) -> np.ndarray:
    """Strictly causal asymmetric exposure filter.

    - Risk-off (exposure decreases): responds immediately with zero delay.
    - Risk-on  (exposure increases): requires `recovery_days` consecutive days
      above `current_state + exit_tol` before stepping up.
    """
    x = np.asarray(exposure, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"Expected 1D exposure array, got shape {x.shape}")
    if x.size == 0 or recovery_days <= 1:
        return x.copy()

    out = np.empty_like(x)
    state = float(x[0])
    out[0] = state
    streak = 0
    pending_min = np.inf

    for t in range(1, x.size):
        val = float(x[t])
        if not np.isfinite(val):
            out[t] = val
            streak = 0
            pending_min = np.inf
            continue
        if not np.isfinite(state):
            state = val
            out[t] = state
            streak = 0
            pending_min = np.inf
            continue

        if val <= state + exit_tol:
            # Immediate risk-off response (or flat)
            state = val
            streak = 0
            pending_min = np.inf
        else:
            # Risk-on candidate: require consecutive confirmation days
            streak += 1
            pending_min = min(pending_min, val)
            if streak >= recovery_days:
                state = pending_min
                streak = 0
                pending_min = np.inf

        out[t] = state

    return out

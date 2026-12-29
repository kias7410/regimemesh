"""Safe fallback / circuit breaker for invalid regime signals (Layer 6)."""

from __future__ import annotations

from typing import Literal

import numpy as np

FallbackMode = Literal["fixed", "hold_last"]


def apply_safe_fallback(
    exposure: np.ndarray,
    is_valid: np.ndarray,
    fallback_scale: float = 0.5,
    mode: FallbackMode = "fixed",
) -> np.ndarray:
    """Strictly causal fallback when `is_valid` is False or exposure is non-finite.

    Modes:
      - "fixed": substitute `fallback_scale`.
      - "hold_last": carry forward the last valid finite exposure (or `fallback_scale` if none yet).
    """
    x = np.asarray(exposure, dtype=np.float64)
    v = np.asarray(is_valid, dtype=bool)
    if x.shape != v.shape or x.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {x.shape} and {v.shape}")

    ok = v & np.isfinite(x)
    if mode == "fixed":
        return np.where(ok, x, float(fallback_scale))

    if mode != "hold_last":
        raise ValueError(f"Unsupported fallback mode: {mode!r}")

    out = np.empty_like(x)
    last = float(fallback_scale)
    for t in range(x.size):
        if ok[t]:
            last = float(x[t])
        out[t] = last
    return out

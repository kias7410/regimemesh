"""Confidence-based safety gates (Layer 6)."""

from __future__ import annotations

import numpy as np


def apply_confidence_gate(
    confidence: np.ndarray,
    high_thresh: float = 0.7,
    low_thresh: float = 0.4,
    high_scale: float = 1.0,
    mid_scale: float = 0.5,
    low_scale: float = 0.2,
) -> np.ndarray:
    """3-tier safety gate based on cross-paradigm confidence score."""
    c = np.asarray(confidence, dtype=np.float64)
    return np.where(c >= high_thresh, high_scale, np.where(c >= low_thresh, mid_scale, low_scale))


def apply_continuous_confidence_gate(
    confidence: np.ndarray,
    low_scale: float = 0.2,
    high_scale: float = 1.0,
) -> np.ndarray:
    """Continuous linear confidence scaling in [low_scale, high_scale]."""
    c = np.clip(np.asarray(confidence, dtype=np.float64), 0.0, 1.0)
    return low_scale + (high_scale - low_scale) * c

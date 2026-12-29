"""Unified output contract connecting Layer 4/5 inference to Layer 6 control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .uncertainty import check_signal_validity, compute_normalized_entropy


@dataclass(frozen=True)
class RegimeSignal:
    """Standardized output contract from single models (Layer 4) or ensembles (Layer 5).

    Layer 6 control modules consume only this contract and remain agnostic to
    the underlying model paradigm(s).
    """

    probs: np.ndarray
    labels: np.ndarray
    confidence: np.ndarray
    entropy: np.ndarray
    is_valid: np.ndarray
    p_stress: Optional[np.ndarray] = None
    agreement: Optional[np.ndarray] = None
    tail_score: Optional[np.ndarray] = None

    @classmethod
    def from_probs(
        cls,
        probs: np.ndarray,
        *,
        p_stress: Optional[np.ndarray] = None,
        confidence: Optional[np.ndarray] = None,
        agreement: Optional[np.ndarray] = None,
        tail_score: Optional[np.ndarray] = None,
    ) -> "RegimeSignal":
        """Build a RegimeSignal from a probability array (T, K)."""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim != 2:
            raise ValueError(f"Expected 2D probability array (T, K), got shape {p.shape}")
        labels = np.argmax(p, axis=1)
        entropy = compute_normalized_entropy(p)
        conf = np.asarray(confidence, dtype=np.float64) if confidence is not None else np.clip(1.0 - entropy, 0.0, 1.0)
        is_valid = check_signal_validity(p, confidence=conf)
        return cls(
            probs=p,
            labels=labels,
            confidence=conf,
            entropy=entropy,
            is_valid=is_valid,
            p_stress=None if p_stress is None else np.asarray(p_stress, dtype=np.float64),
            agreement=None if agreement is None else np.asarray(agreement, dtype=bool),
            tail_score=None if tail_score is None else np.asarray(tail_score, dtype=np.float64),
        )

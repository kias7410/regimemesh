"""Optional Layer 6: Decision gating and risk overlay utilities."""

from .fallback import FallbackMode, apply_safe_fallback
from .gates import apply_confidence_gate, apply_continuous_confidence_gate
from .hysteresis import apply_asymmetric_hysteresis
from .sizing import apply_vol_target_overlay, probs_to_exposure

__all__ = [
    "FallbackMode",
    "apply_asymmetric_hysteresis",
    "apply_confidence_gate",
    "apply_continuous_confidence_gate",
    "apply_safe_fallback",
    "apply_vol_target_overlay",
    "probs_to_exposure",
]

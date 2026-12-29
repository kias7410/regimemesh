"""Optional Layer 5: Ensemble fusion, semantic ordering, and uncertainty evaluation."""

from .fusion import (
    EnsembleConfig,
    EnsembleFitResult,
    EnsemblePredictResult,
    HeterogeneousRegimeEnsemble,
    MultiViewConfig,
    MultiViewFitResult,
    MultiViewRegimeModel,
)
from .semantics import causal_stress_order
from .signal import RegimeSignal
from .uncertainty import (
    check_signal_validity,
    compute_normalized_entropy,
    compute_tv_confidence,
)

__all__ = [
    "EnsembleConfig",
    "EnsembleFitResult",
    "EnsemblePredictResult",
    "HeterogeneousRegimeEnsemble",
    "MultiViewConfig",
    "MultiViewFitResult",
    "MultiViewRegimeModel",
    "RegimeSignal",
    "causal_stress_order",
    "check_signal_validity",
    "compute_normalized_entropy",
    "compute_tv_confidence",
]

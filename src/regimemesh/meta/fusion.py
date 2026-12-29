"""Fusion engines (Layer 5): re-exports existing ensemble and multi-view implementations."""

from ..optimizers.ensemble import (
    EnsembleConfig,
    EnsembleFitResult,
    EnsemblePredictResult,
    HeterogeneousRegimeEnsemble,
)
from ..optimizers.multiview import (
    MultiViewConfig,
    MultiViewFitResult,
    MultiViewRegimeModel,
)

__all__ = [
    "EnsembleConfig",
    "EnsembleFitResult",
    "EnsemblePredictResult",
    "HeterogeneousRegimeEnsemble",
    "MultiViewConfig",
    "MultiViewFitResult",
    "MultiViewRegimeModel",
]

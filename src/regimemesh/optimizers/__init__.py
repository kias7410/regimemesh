"""Pluggable optimizers for RegimeMesh."""

from .ensemble import (
    EnsembleConfig,
    EnsembleFitResult,
    EnsemblePredictResult,
    HeterogeneousRegimeEnsemble,
    apply_confidence_gate,
    compute_tv_confidence,
)
from .hybrid import RegimeFitResult, RegimeMeshConfig, RegimeMeshModel
from .irls_jump import IRLSJumpLocalSearch
from .lshade import LSHADEConfig, LSHADEEngine
from .multiview import MultiViewConfig, MultiViewFitResult, MultiViewRegimeModel
from .wasserstein_hmm import (
    WassersteinHMM,
    WassersteinHMMConfig,
    WassersteinHMMFitResult,
    align_hmm_wasserstein,
    bures_wasserstein_sq,
)

__all__ = [
    "EnsembleConfig",
    "EnsembleFitResult",
    "EnsemblePredictResult",
    "HeterogeneousRegimeEnsemble",
    "IRLSJumpLocalSearch",
    "LSHADEConfig",
    "LSHADEEngine",
    "MultiViewConfig",
    "MultiViewFitResult",
    "MultiViewRegimeModel",
    "RegimeFitResult",
    "RegimeMeshConfig",
    "RegimeMeshModel",
    "WassersteinHMM",
    "WassersteinHMMConfig",
    "WassersteinHMMFitResult",
    "align_hmm_wasserstein",
    "apply_confidence_gate",
    "bures_wasserstein_sq",
    "compute_tv_confidence",
]

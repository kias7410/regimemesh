"""Multi-view feature representations for RegimeMesh (e.g. Sliced Wasserstein distribution view)."""

from .sliced_wasserstein import (
    SlicedWassersteinConfig,
    SlicedWassersteinFitResult,
    SlicedWassersteinJumpModel,
    compute_rolling_sorted_projections,
    sliced_wasserstein_cost_matrix,
)

__all__ = [
    "SlicedWassersteinConfig",
    "SlicedWassersteinFitResult",
    "SlicedWassersteinJumpModel",
    "compute_rolling_sorted_projections",
    "sliced_wasserstein_cost_matrix",
]

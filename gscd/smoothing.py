"""Public optional spatial-regularization API."""

from .deconv import smooth_deconv, spatial_smooth

__all__ = ["smooth_deconv", "spatial_smooth"]

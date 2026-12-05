# Copyright © 2025 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.lille_130m.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.lille_130m.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

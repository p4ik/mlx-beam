# Copyright © 2024 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.afmoe.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.afmoe.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

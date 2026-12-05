# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.minicpm3.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.minicpm3.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

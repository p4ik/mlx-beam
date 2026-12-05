# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.phi.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.phi.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

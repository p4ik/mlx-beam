# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.phixtral.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.phixtral.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

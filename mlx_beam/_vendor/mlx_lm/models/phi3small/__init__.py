# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.phi3small.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.phi3small.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

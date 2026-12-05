# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.stablelm.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.stablelm.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

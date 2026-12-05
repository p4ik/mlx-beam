# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.ernie4_5_moe.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.ernie4_5_moe.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

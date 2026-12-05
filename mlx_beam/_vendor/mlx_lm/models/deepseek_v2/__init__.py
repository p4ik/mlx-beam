# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.deepseek_v2.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.deepseek_v2.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.hunyuan_v1_dense.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.hunyuan_v1_dense.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.llama.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.llama.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

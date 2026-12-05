# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.gpt2.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.gpt2.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

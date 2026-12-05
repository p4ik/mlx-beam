# Copyright © 2023 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.gpt_neox.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.gpt_neox.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

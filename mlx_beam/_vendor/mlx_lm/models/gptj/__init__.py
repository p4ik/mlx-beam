# Copyright © 2026 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.gptj.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.gptj.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

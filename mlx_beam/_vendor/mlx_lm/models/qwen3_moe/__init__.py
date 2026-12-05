# Copyright © 2026 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.qwen3_moe.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.qwen3_moe.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

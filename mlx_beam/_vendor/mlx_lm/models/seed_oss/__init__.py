# Copyright © 2025 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.seed_oss.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.seed_oss.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

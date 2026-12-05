# Copyright © 2025 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.longcat_flash.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.longcat_flash.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

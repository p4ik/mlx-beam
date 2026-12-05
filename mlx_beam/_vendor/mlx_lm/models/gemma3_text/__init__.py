# Copyright © 2025 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.gemma3_text.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.gemma3_text.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

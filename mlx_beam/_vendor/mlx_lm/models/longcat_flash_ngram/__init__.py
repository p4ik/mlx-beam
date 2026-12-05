# Copyright © 2026 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.longcat_flash_ngram.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.longcat_flash_ngram.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

# Copyright © 2025 Apple Inc.

from mlx_beam._vendor.mlx_lm.models.nemotron_nas.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.nemotron_nas.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

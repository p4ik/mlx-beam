# Copyright © 2023 Apple Inc.
# Vendored from ml-explore/mlx-lm (MIT); see ../../../VENDORED.md.

import os

# Upstream's last release tag before the vendored commit: the version comes
# from setuptools-scm there, so the tree carries no string of its own.
__version__ = "0.32.2"
UPSTREAM_COMMIT = "3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca"

os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

from .generate import batch_generate, generate, stream_generate
from .utils import load

__all__ = [
    "__version__",
    "UPSTREAM_COMMIT",
    "batch_generate",
    "generate",
    "stream_generate",
    "load",
]

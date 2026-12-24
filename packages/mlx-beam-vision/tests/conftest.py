"""Loaded before any test imports MLX, which can read the switch only once."""

import os

# Full float32 products on every GPU; tests/conftest.py of the core has the reason.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

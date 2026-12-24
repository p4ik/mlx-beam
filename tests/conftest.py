"""Loaded before any test imports MLX, which can read the switch only once."""

import os

# On a GPU with Neural Accelerators MLX shortens the factors of a float32 product, but
# not for one row: error 7.5e-4, without it 1.4e-7 (2026-12-24, M5 Ultra, mlx 0.33.0).
# A block then parts from its single steps. Products of bf16 values are the same either
# way; those of a float32 state are not: tests/test_float32_state.py.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

"""Loaded before any test imports MLX or huggingface_hub, which read these switches
only once."""

import os

import pytest

# On a GPU with Neural Accelerators MLX shortens the factors of a float32 product, but
# not for one row: error 7.5e-4, without it 1.4e-7 (2026-12-24, M5 Ultra, mlx 0.33.0).
# A block then parts from its single steps. Products of bf16 values are the same either
# way; those of a float32 state are not: tests/test_float32_state.py.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

# No test asks the Hub on the internet or takes the token of this machine: a test that
# needs a Hub serves one with `tests.hub`. Port 9 is closed.
os.environ["HF_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"


def pytest_collection_modifyitems(config, items):
    """TESTS_PART=2/3 runs the second of three parts, every third test. The names
    decide, not the order: each part collects in a process of its own."""
    if not (part := os.environ.get("TESTS_PART")):
        return
    number, parts = map(int, part.split("/"))
    if not 1 <= number <= parts:
        raise pytest.UsageError(f"TESTS_PART={part}: there is no such part")
    chosen = set(sorted(item.nodeid for item in items)[number - 1 :: parts])
    config.hook.pytest_deselected(items=[i for i in items if i.nodeid not in chosen])
    items[:] = [item for item in items if item.nodeid in chosen]

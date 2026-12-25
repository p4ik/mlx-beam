"""Qwen3.5 and Qwen3.8."""

from mlx_beam.families.recipe import Family, KVBits

QWEN3_5 = Family(
    model_types=("qwen3_5",),
    # With 32,768 tokens of context a step is 16 % slower than without, and 46 % with
    # four rows (27B at 5 bit, 2026-09-19, M4 Pro).
    kv_bits=KVBits(bits=8, released=False),
)

"""Blocks that keep a float32 state beside bf16 weights, with the float32
products that MLX takes by default: the suite turns them off (conftest.py).
Mamba-2 is checked from one token on, the linear attention in blocks of two
tokens and more: its step for one token adds a bf16 product to the state."""

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.layers.recurrent import ssm_update
from mlx_beam._vendor.mlx_lm.models.bailing_hybrid.layers import recurrent_gla

HEADS, WIDTH = 4, 32


def normal(*shape, dtype=mx.bfloat16):
    return mx.random.normal(shape).astype(dtype)


def ssm(length):
    """Mamba-2's scan and its inputs, the state last."""
    inputs = [
        normal(2, length, HEADS, 16),
        mx.log(mx.arange(1, HEADS + 1, dtype=mx.float32)),
        normal(2, length, 1, WIDTH),
        normal(2, length, 1, WIDTH),
        normal(HEADS),
        normal(2, length, HEADS),
        normal(HEADS, dtype=mx.float32) - 3,
        normal(2, HEADS, 16, WIDTH, dtype=mx.float32),
    ]
    return ssm_update, inputs


def linear_attention(length):
    """The linear attention of Bailing and its inputs, the state last."""

    def run(q, k, v, g, h):
        return recurrent_gla(q, k, v, g, scale=WIDTH**-0.5, h=h)

    inputs = [normal(2, HEADS, length, WIDTH) for _ in range(3)]
    inputs.append(-mx.array([0.9, 0.5, 0.1, 0.01]))
    inputs.append(normal(2, HEADS, WIDTH, WIDTH, dtype=mx.float32))
    return run, inputs


def gap(got, want):
    """The relative error, root mean square."""
    got, want = got.astype(mx.float32), want.astype(mx.float32)
    return mx.sqrt((got - want).square().mean() / want.square().mean()).item()


@pytest.mark.skipif(not hasattr(mx, "config"), reason="mlx 0.32.4 has no mx.config")
@pytest.mark.parametrize(
    "block,length",
    [(ssm, 1)] + [(b, n) for b in (ssm, linear_attention) for n in (2, 64, 300)],
)
def test_a_float32_state_holds_with_mlx_s_default_products(block, length):
    mx.random.seed(length)
    run, inputs = block(length)
    mx.eval(inputs)
    with mx.stream(mx.cpu):
        want = run(*[a.astype(mx.float32) for a in inputs])
        mx.eval(want)
    with mx.config.scoped_update(MLX_ENABLE_TF32=1):
        got = run(*inputs)
        mx.eval(got)
    output, state = (gap(g, w) for g, w in zip(got, want, strict=True))
    assert got[1].dtype == mx.float32
    # 40 seeds: at most 5.0e-4 and 3.3e-3 (2026-12-24, M5 Ultra). A state rounded to
    # bf16 is at least 1.6e-3 off. Full products: at most 2.5e-7.
    default_differs = mx.default_device() == mx.gpu and mx.metal.is_nax_available()
    assert state < (1e-3 if default_differs else 1e-5) and output < 5e-3

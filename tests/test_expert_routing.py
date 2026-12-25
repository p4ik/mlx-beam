"""The routing kernel of Flint and Muse Spark against its lines in plain operations."""

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.kernels.expert_routing import expert_routing

pytestmark = pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="the kernel runs on the GPU"
)
OF = {"top_k": 8, "multiplier": 1.5, "score_eps": 1e-6, "route_scale": 2.0}


def in_plain_operations(logits, bias):
    scores = mx.sigmoid(logits * OF["multiplier"])
    inds = mx.argsort(-(scores + bias), axis=-1)[..., : OF["top_k"]]
    picked = mx.take_along_axis(scores, inds, axis=-1)
    total = picked.sum(axis=-1, keepdims=True) + OF["score_eps"]
    return inds, picked / total * OF["route_scale"]


@pytest.mark.parametrize("experts", [16, 64, 100])
def test_the_kernel_picks_and_weighs_as_plain_operations_do(experts):
    key = mx.random.key(0)
    logits = mx.random.normal((5, experts), key=key)
    bias = mx.random.normal((experts,), key=mx.random.split(key)[0]) * 0.1
    inds, weights = expert_routing(logits, bias, **OF)
    want, weigh = in_plain_operations(logits, bias)
    assert mx.array_equal(inds, want)
    assert mx.allclose(weights, weigh, atol=1e-6)


@pytest.mark.parametrize("numbers", [0, 1, 3, 7])
def test_a_row_with_fewer_numbers_than_picks_names_experts_there_are(numbers):
    """Its weights are NaN: a pick of nothing with zero as its weight, or one expert
    picked again, would hide the fault from every layer behind."""
    logits = mx.random.normal((3, 64), key=mx.random.key(1))
    logits[1, numbers:] = mx.nan
    bias = mx.zeros((64,))
    inds, weights = expert_routing(logits, bias, **OF)
    assert inds.max().item() < 64
    assert mx.isnan(weights).all(axis=-1).tolist() == [False, True, False]
    alone = expert_routing(logits[2:], bias, **OF)
    assert mx.array_equal(inds[2:], alone[0]) and mx.array_equal(weights[2:], alone[1])

"""A gated delta net with one GPU call between its projections
(mlx_kernels/gated_delta_net.py): a block of tokens gives the bytes of its tokens one
by one where the projections do, padding moves nothing, a verify goes back to the
tokens it keeps, and thousands of steps drift no more than those of the steps. How
accurate a call is on each packing, type and shape is in test_accuracy.py."""

from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache
from mlx_beam._vendor.mlx_lm.models.qwen4_exp import layers
from mlx_beam.engine import Engine, GenerationRequest, KVPolicy
from mlx_beam.engine.speculative import rollback_check, rollback_recurrent
from mlx_beam.mlx_kernels import gated_delta_net
from tests.accuracy import less_accurate
from tests.building_blocks import (
    ANY_TOKENS,
    BLOCKS,
    NO_TOKENS,
    Case,
    as_loaded,
    linear_attention,
    text_args,
)
from tests.test_model_classes import collect
from tests.test_qwen4_moe import MOE, PROMPT, packed, packing, tiny
from tests.test_qwen4_mtp import ple_run

ON_GPU = mx.default_device() == mx.gpu and mx.metal.is_available()
METAL = pytest.mark.skipif(not ON_GPU, reason="Metal kernels only")
WIDTH = Case().width


def on_the_kernel(test):
    """What the kernel computes, for calls of any length."""
    return METAL(pytest.mark.usefixtures("any_length")(test))


@pytest.fixture
def any_length(monkeypatch):
    monkeypatch.setattr(gated_delta_net, "MAX_TOKENS", ANY_TOKENS)


def packed_net(**kwargs) -> layers.GatedDeltaNet:
    return BLOCKS["linear attention"].build(Case(**kwargs))


class TokenByToken(nn.Module):
    """A layer whose bytes for a token do not depend on the tokens beside it, which
    MLX's products do not promise."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def __call__(self, x: mx.array) -> mx.array:
        rows = [
            mx.concatenate(
                [self.layer(t) for t in mx.split(row, x.shape[1], axis=1)], 1
            )
            for row in mx.split(x, x.shape[0])
        ]
        return mx.concatenate(rows)


def net_by_token() -> layers.GatedDeltaNet:
    """What is left to depend on other tokens is the kernel."""
    net = packed_net()
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
        setattr(net, name, TokenByToken(net[name]))
    return net


def tokens(*shape: int) -> mx.array:
    x = np.random.default_rng(0).standard_normal((*shape, WIDTH))
    return mx.array(x.astype(np.float32)).astype(mx.bfloat16)


def run(net, x, cache=None, mask=None) -> tuple[mx.array, ArraysCache]:
    cache = ArraysCache(2) if cache is None else cache
    out = net(x, mask, cache)
    mx.eval(out, cache.cache)
    return out, cache


def assert_same_cache(got: ArraysCache, want: ArraysCache, rows=slice(None)) -> None:
    for name, g, w in zip(("history", "state"), got.cache, want.cache, strict=True):
        assert g.dtype == w.dtype, name
        assert mx.array_equal(g[rows], w), name


@pytest.fixture
def calls(monkeypatch) -> list[tuple[int, ...]]:
    """The shapes of the calls that the kernels take."""
    seen = []
    kernels = gated_delta_net.gated_delta_net

    def watched(net, x, **kwargs):
        seen.append(x.shape)
        return kernels(net, x, **kwargs)

    monkeypatch.setattr(gated_delta_net, "gated_delta_net", watched)
    return seen


@on_the_kernel
@pytest.mark.parametrize("shape", [(1, 2), (1, 5), (3, 4)], ids=str)
def test_a_block_gives_the_bytes_of_its_tokens_one_by_one(shape, calls):
    net, x = net_by_token(), tokens(*shape)
    _, before = run(net, tokens(shape[0], 3))
    whole, after = run(net, x, same_arrays(before))
    singles = []
    cache = same_arrays(before)
    for t in range(shape[1]):
        out, cache = run(net, x[:, t : t + 1], cache)
        singles.append(out)
    assert mx.array_equal(whole, mx.concatenate(singles, axis=1))
    assert_same_cache(after, cache)
    assert len(calls) == 2 + shape[1]


def same_arrays(cache: ArraysCache) -> ArraysCache:
    """Another cache with the same arrays."""
    other = ArraysCache(2)
    other.cache = list(cache.cache)
    return other


@on_the_kernel
def test_a_sequence_gives_the_bytes_that_it_gives_alone(calls):
    net, x = net_by_token(), tokens(3, 4)
    x[1, 2] = mx.nan
    out, cache = run(net, x)
    for row in (0, 2):
        alone, own = run(net, x[row : row + 1])
        assert mx.array_equal(out[row : row + 1], alone)
        assert_same_cache(cache, own, slice(row, row + 1))
    assert mx.isnan(out[1, 2:]).all()
    assert not mx.isnan(out[1, :2]).any()
    assert len(calls) == 3


@on_the_kernel
def test_padding_on_the_left_moves_nothing(calls):
    net, x = net_by_token(), tokens(2, 6)
    mask = mx.arange(6) >= mx.array([[2], [0]])
    out, cache = run(net, x, mask=mask)
    alone, own = run(net, x[:1, 2:])
    assert mx.array_equal(out[:1, 2:], alone)
    assert_same_cache(cache, own, slice(0, 1))
    assert len(calls) == 2


@on_the_kernel
def test_padding_on_the_right_moves_nothing(calls):
    net, x = net_by_token(), tokens(2, 5)
    cache = ArraysCache(2)
    cache.prepare(lengths=[2, 5])
    out, cache = run(net, x, cache, cache.make_mask(5))
    for row, length in enumerate((2, 5)):
        alone, own = run(net, x[row : row + 1, :length])
        assert mx.array_equal(out[row : row + 1, :length], alone)
        assert_same_cache(cache, own, slice(row, row + 1))
    assert len(calls) == 3


def verified(net, x, cache, mask=None) -> ArraysCache:
    """The cache after a speculative verify, which can go back on the kernel."""
    cache.stash = {}
    _, cache = run(net, x, cache, mask)
    assert cache.stash["kind"] == "replay"
    return cache


def assert_moved_by(net, x, before, cache, spans) -> None:
    """Each row of `cache` is what a call with only its tokens [start, end) leaves
    behind; a row without tokens keeps `before`."""
    for row, (start, end) in enumerate(spans):
        own = ArraysCache(2)
        own.cache = [c[row : row + 1] for c in before.cache]
        if start < end:
            _, own = run(net, x[row : row + 1, start:end], own)
        assert_same_cache(cache, own, slice(row, row + 1))


@on_the_kernel
def test_a_row_without_tokens_keeps_what_it_has(calls):
    """Rows of one batch end apart: some have no token left in the last call, one has
    more than the call takes."""
    net, x = net_by_token(), tokens(4, 4)
    _, before = run(net, tokens(4, 3))
    cache = same_arrays(before)
    cache.prepare(lengths=[1, 0, -7, 9])
    _, cache = run(net, x, cache, cache.make_mask(4))
    assert_moved_by(net, x, before, cache, [(0, 1), (0, 0), (0, 0), (0, 4)])
    assert len(calls) == 4


@on_the_kernel
def test_padding_longer_than_the_call_moves_nothing(calls):
    """A short prompt beside a long one: its row begins calls later."""
    net, x = net_by_token(), tokens(3, 4)
    cache = ArraysCache(2, left_padding=[6, 0, 4])
    _, cache = run(net, x, cache, cache.make_mask(4))
    assert not any(mx.any(c[mx.array([0, 2])]) for c in cache.cache)
    out, cache = run(net, x, cache, cache.make_mask(4))
    alone, own = run(net, x[:1, 2:])
    assert mx.array_equal(out[:1, 2:], alone)
    assert_same_cache(cache, own, slice(0, 1))
    assert len(calls) == 3


@on_the_kernel
@pytest.mark.parametrize("keep", [3, [4, 1, 2]], ids=str)
def test_a_verify_goes_back_over_padding(keep):
    net, x = net_by_token(), tokens(3, 4)
    _, before = run(net, x)
    before.cache = [mx.zeros_like(c) for c in before.cache]
    cache = ArraysCache(2, left_padding=[2, 3, 0])
    cache = verified(net, x, cache, cache.make_mask(4))
    rollback_recurrent(cache, keep, total=4)
    kept = [keep] * 3 if isinstance(keep, int) else keep
    # A kept count below its padding leaves no token of the row.
    spans = list(zip((2, 3, 0), kept, strict=True))
    assert_moved_by(net, x, before, cache, spans)


@on_the_kernel
@pytest.mark.parametrize("keep", [1, 3, [2, 4, 1]], ids=str)
def test_a_verify_goes_back_to_the_tokens_it_keeps(keep):
    """The cache is the one of a call with only the kept tokens, bit for bit."""
    net, x = net_by_token(), tokens(3, 4)
    _, before = run(net, tokens(3, 2))
    cache = verified(net, x, same_arrays(before))
    rollback_recurrent(cache, keep, total=4)
    kept = [keep] * 3 if isinstance(keep, int) else keep
    assert_moved_by(net, x, before, cache, [(0, count) for count in kept])


def test_a_replay_keeps_no_more_tokens_than_the_call_had(monkeypatch):
    """As the lengths of the call itself: the kernel reads by these counts."""
    counts = []

    def kernel(*, inputs, output_shapes, output_dtypes, **_):
        counts.append(inputs[7])
        return [mx.zeros(*of) for of in zip(output_shapes, output_dtypes, strict=True)]

    monkeypatch.setattr(gated_delta_net, "_kernel", kernel)
    nothing = dict.fromkeys(("history", "state", "valid", "lengths"))
    net, x = packed_net(), tokens(3, 4)
    step = gated_delta_net.gated_delta_net(net._parts(), x, **nothing)
    step.replay(mx.array([9, -2, 2]))
    assert [c.tolist() for c in counts] == [[4, 4, 4], [4, 0, 2]]
    assert {c.dtype for c in counts} == {mx.int32}


@on_the_kernel
def test_a_layer_with_an_n_gram_embedding_goes_back_in_all_its_slots(calls):
    """Its cache holds the net's two slots and two of the embedding, whose own
    windows go back beside the replay of the net."""
    layer = packed(tiny(MOE), class_predicate=packing).model.layers[1]
    keep = [1, 3, 4, 2]
    forward, cache, _ = ple_run(layer, len(keep), mx.float32)
    assert cache.stash["kind"] == "replay"
    rollback_recurrent(cache, keep, total=4)
    for row, count in enumerate(keep):
        own = ArraysCache(4)
        mx.eval(forward(own, 0, 5, row))
        mx.eval(forward(own, 5, 5 + count, row))
        for slot, (got, want) in enumerate(zip(cache.cache, own.cache, strict=True)):
            # The other products of the layer round a row by the rows beside it.
            assert mx.allclose(got[row : row + 1], want, atol=1e-5, rtol=1e-4), slot
    assert calls.count((len(keep), 4, WIDTH)) == 1  # the verify


@METAL
def test_many_steps_drift_no_more_than_the_steps():
    """1,024 tokens, one in a call: the state carries its rounding all the way."""
    block, net = BLOCKS["linear attention"], packed_net()
    case = Case(tokens=1024, rows=1024)
    assert not less_accurate(
        linear_attention(ANY_TOKENS, one_by_one=True)(net),
        linear_attention(NO_TOKENS, one_by_one=True)(net),
        block.exact(net),
        block.calls(net, case),
    )


@METAL
def test_a_call_of_few_tokens_takes_the_kernels_and_a_longer_one_the_steps(calls):
    net, most = packed_net(), gated_delta_net.MAX_TOKENS
    for shape in ((1, 1), (1, most), (2, most // 2), (1, most + 1), (2, most)):
        run(net, tokens(*shape))
    assert [shape[:2] for shape in calls] == [(1, 1), (1, most), (2, most // 2)]


def net_with_narrow_heads() -> layers.GatedDeltaNet:
    args = replace(text_args(Case()), linear_value_head_dim=48)
    return as_loaded(layers.GatedDeltaNet(args), Case(bits=None))


def net_of(**sizes) -> layers.GatedDeltaNet:
    return layers.GatedDeltaNet(replace(text_args(Case()), **sizes))


@pytest.mark.parametrize("key_heads", [0, 3, 8])
def test_key_heads_that_do_not_share_the_heads_are_a_gap(key_heads):
    """The kernel would read a key head that is not there."""
    net = net_of(linear_num_key_heads=key_heads)
    assert net.net_gap == f"4 heads, not a multiple of {key_heads} key heads"


def test_heads_of_more_threads_than_a_group_takes_are_a_gap():
    net = net_of(linear_value_head_dim=1056)
    assert net.net_gap == "heads of 1056 values, more than 1024"


@pytest.mark.parametrize("name", ["norm", "A_log", "dt_bias"])
def test_a_weight_of_another_length_is_a_gap(name):
    net = net_of()
    if name == "norm":
        net.norm.weight = net.norm.weight[:-1]
    else:
        net[name] = net[name][:-1]
    assert net.net_gap == f"{name.lower()} of another length"


@pytest.mark.parametrize("width", ["dk", "dv"])
def test_heads_without_a_width_are_a_gap(width):
    net = net_of()
    setattr(net, width, 0)
    assert net.net_gap == f"heads of {net.dv} x {net.dk}"


def test_a_convolution_that_mixes_channels_is_a_gap():
    net = net_of()
    net.conv1d.weight = mx.zeros((1024, 4, 2))
    assert net.net_gap == "a convolution of shape (1024, 4, 2)"


@pytest.mark.parametrize(
    ("layer", "gap"),
    [
        ("in_proj_qkv", "qkv: 8 values, not 1024"),
        ("in_proj_z", "gate: 8 values, not 512"),
        ("in_proj_b", "beta: 8 values, not 4"),
        ("in_proj_a", "decay: 8 values, not 4"),
    ],
)
def test_a_projection_of_another_width_is_a_gap(layer, gap):
    net = net_of()
    net[layer] = nn.Linear(WIDTH, 8, bias=False)
    assert net.net_gap == gap


def test_a_convolution_that_keeps_nothing_is_a_gap():
    net = net_of(linear_conv_kernel_dim=1)
    assert net.net_gap == "a convolution that reads no earlier token"


def test_a_net_says_why_the_kernel_cannot_run_it():
    assert net_with_narrow_heads().net_gap == "heads of 48 x 128"
    assert packed_net().net_gap is None
    assert packed_net(bits=None).net_gap is None


def test_a_net_that_the_kernel_cannot_run_takes_the_steps(calls):
    net, x = net_with_narrow_heads(), tokens(1, 2)
    out, cache = run(net, x)
    assert calls == []
    zeros = (mx.zeros_like(c) for c in cache.cache)
    assert mx.array_equal(out, linear_attention(NO_TOKENS)(net)(x, *zeros)["out"])


def test_health_says_which_nets_run_in_the_kernels():
    def told(model):
        return Engine(model).health()["kernels"]["gated_delta_net"]

    most = gated_delta_net.MAX_TOKENS
    everywhere = {"blocks": 3, "in_kernels": 3, "max_tokens": most, "in_steps": {}}
    nowhere = everywhere | {"in_kernels": 0}
    without_gpu = nowhere | {"in_steps": {"no Metal GPU": 3}}
    of_checkpoint = packed(tiny(MOE), class_predicate=packing)
    assert told(of_checkpoint) == (everywhere if ON_GPU else without_gpu)
    assert told(tiny(MOE)) == (everywhere if ON_GPU else without_gpu)


@METAL
def test_the_steps_of_a_fresh_answer_take_the_kernels(calls):
    """Its caches come from a merge of empty ones."""
    model = packed(tiny(MOE), class_predicate=packing)
    with Engine(model) as engine:
        calls.clear()  # the warm-up's
        out = collect(engine.submit(GenerationRequest(PROMPT, max_tokens=4)))
    assert len(out) == 4
    # Three steps after the token of the prompt, three nets each.
    assert calls.count((1, 1, WIDTH)) >= 9


@METAL
def test_a_prompt_in_steps_can_leave_a_history_in_float32(calls):
    """Scales in float32 beside a net in bfloat16 give such a history."""
    model = tiny(MOE)
    model.set_dtype(mx.bfloat16)
    model = packed(model, class_predicate=packing)
    nets = [m for m in model.modules() if isinstance(m, layers.GatedDeltaNet)]
    for net in nets:
        for name in ("scales", "biases"):
            net.in_proj_qkv[name] = net.in_proj_qkv[name].astype(mx.float32)
    prompt = PROMPT * 3
    assert len(prompt) > gated_delta_net.MAX_TOKENS + 1
    with Engine(model) as engine:
        calls.clear()  # the warm-up's
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=4)))
    assert len(out) == 4
    assert calls.count((1, 1, WIDTH)) >= 9


@on_the_kernel
@pytest.mark.parametrize("rows", [1, 2])
def test_the_engine_can_take_drafts_back_from_the_kernels(rows, calls):
    """What the engine checks before it speculates, on both ways to its caches."""
    model = packed(tiny(MOE), class_predicate=packing)
    rollback_check(model, KVPolicy(), PROMPT, width=4, rows=rows)
    assert (rows, 4, WIDTH) in calls


@METAL
@pytest.mark.parametrize("before", [None, mx.bfloat16, mx.float32], ids=str)
def test_the_kernel_gives_the_types_that_the_steps_give(before, monkeypatch):
    """With a projection in float32 beside a net in bfloat16, after no call, one that
    left the history in bfloat16, and one that left it in float32."""
    net, x = packed_net(), tokens(1, 2)
    for name in ("scales", "biases"):
        net.in_proj_qkv[name] = net.in_proj_qkv[name].astype(mx.float32)

    def types():
        cache = ArraysCache(2)
        if before is not None:
            _, cache = run(net, x)
            cache[0] = cache[0].astype(before)
        out, cache = run(net, x, cache)
        return [a.dtype for a in (out, *cache.cache)]

    of_kernel = types()
    monkeypatch.setattr(gated_delta_net, "MAX_TOKENS", 0)
    assert of_kernel == types() == [mx.float32] * 3

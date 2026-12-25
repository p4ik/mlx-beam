"""Gated hyper-connections in two GPU calls (mlx_kernels/residual_streams.py): a
read sees what is written, a token's bytes do not depend on the tokens beside it,
what the kernels cannot read runs step by step, and /health says which. How accurate
they are on each packing, type and shape is in test_accuracy.py."""

import copy

import mlx.core as mx
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm.layers.attention import create_attention_mask
from mlx_beam._vendor.mlx_lm.models.qwen4_exp import layers
from mlx_beam.engine import Engine, GenerationRequest
from mlx_beam.mlx_kernels import residual_streams
from mlx_beam.mlx_kernels.residual_streams import Strengths
from tests.building_blocks import BLOCKS, Case
from tests.test_model_classes import collect
from tests.test_qwen4_moe import MOE, PROMPT, packed, packing, tiny

ON_GPU = mx.default_device() == mx.gpu and mx.metal.is_available()
METAL = pytest.mark.skipif(not ON_GPU, reason="Metal kernels only")
STREAMS, WIDTH = 4, Case().width


def packed_block(**kwargs) -> layers.GatedResidual:
    return BLOCKS["streams"].build(Case(**kwargs))


def inputs(*shape: int) -> list:
    """Streams, the output of a block and its strengths, as the kernels give them."""
    rng = np.random.default_rng(0)
    streams, branch = (
        mx.array(rng.standard_normal((*shape, n)).astype(np.float32))
        for n in (STREAMS * WIDTH, WIDTH)
    )
    inject = mx.array(rng.uniform(0, 2, (*shape, STREAMS)).astype(np.float32))
    streams, branch = streams.astype(mx.bfloat16), branch.astype(mx.bfloat16)
    return [streams, branch, Strengths(inject, mx.bfloat16)]


@pytest.fixture
def calls(monkeypatch) -> list[tuple[int, ...]]:
    """The shapes of the calls that the kernels take."""
    seen = []
    kernels = residual_streams.read_streams

    def watched(streams, *args, **kwargs):
        seen.append(streams.shape)
        return kernels(streams, *args, **kwargs)

    monkeypatch.setattr(residual_streams, "read_streams", watched)
    return seen


@METAL
def test_a_read_sees_the_streams_as_they_are_written():
    block, given = packed_block(), inputs(1, 5)
    assert residual_streams.takes(given[0])
    mixed, written, inject = block.write_and_read(*given)
    assert written.dtype == mixed.dtype == mx.bfloat16
    again = block.write_and_read(written)
    assert mx.array_equal(again[0], mixed)
    assert again[1] is written
    assert mx.array_equal(again[2].values, inject.values)


@METAL
@pytest.mark.parametrize("shape", [(1, 2), (1, 16), (4, 1), (2, 5), (3, 7)], ids=str)
def test_a_token_gives_the_bytes_that_it_gives_alone(shape):
    block, given = packed_block(), inputs(*shape)
    kernels = dict(
        norm=block.hc_norm.weight,
        eps=block.hc_norm.eps,
        down=block.input_mix_weight_down,
        up=block.input_mix_weight_up,
        count=STREAMS,
    )
    streams, branch, strengths = given

    def bytes_of(at):
        write = branch[at], strengths._replace(values=strengths.values[at])
        read = residual_streams.read_streams(streams[at], write, **kernels)
        return (*read[:2], read[2].values)

    together = bytes_of(...)
    for b in range(shape[0]):
        for t in range(shape[1]):
            one = (slice(b, b + 1), slice(t, t + 1))
            for whole, single in zip(together, bytes_of(one), strict=True):
                assert mx.array_equal(whole[one], single), (b, t)


@METAL
@pytest.mark.parametrize("value", [mx.nan, 0.0], ids=["nan", "padding"])
def test_a_token_leaves_the_tokens_beside_it_alone(value):
    """Tokens of NaN, and a row with padding on its left."""
    block, given = packed_block(), inputs(2, 4)
    assert residual_streams.takes(given[0])

    def written_and_read():
        mixed, streams, strengths = block.write_and_read(*given)
        return mixed, streams, strengths.values

    own = written_and_read()
    for x in given[:2]:
        x[0, :2] = value
    beside = written_and_read()
    for found, before in zip(beside, own, strict=True):
        assert mx.array_equal(found[0, 2:], before[0, 2:])
        assert mx.array_equal(found[1], before[1])
    for found in beside[:2]:
        filled = mx.full(found[0, :2].shape, value, mx.bfloat16)
        assert mx.array_equal(found[0, :2], filled, equal_nan=True)


@METAL
def test_the_last_mixer_reads_without_strengths():
    block, (streams, _, _) = packed_block(), inputs(1, 3)
    mixer = copy.deepcopy(block)
    mixer.use_combine = False
    down = mixer.input_mix_weight_down
    for name in ("weight", "scales", "biases"):
        down[name] = mx.contiguous(down[name][: mixer.lowrank])
    mixed, _ = block(streams)
    assert mx.array_equal(mixer(streams), mixed)
    assert mixer.write_and_read(streams)[2] is None


@METAL
def test_a_call_of_few_tokens_takes_the_kernels_and_a_longer_one_the_steps(calls):
    block = packed_block()
    for shape in ((1, 1), (1, 8), (4, 2), (1, 9), (4, 3)):
        mx.eval(block.write_and_read(*inputs(*shape))[0])
    assert [shape[:2] for shape in calls] == [(1, 1), (1, 8), (4, 2)]


def _with_a_bias(block):
    block.input_mix_weight_up["bias"] = mx.zeros((STREAMS * WIDTH,))


def _with_rows_left_over(block):
    layer = block.input_mix_weight_down
    for name in ("weight", "scales", "biases"):
        layer[name] = layer[name][:-1]


def _with_too_many_streams(block):
    block.hc = 36


def _with_a_short_norm(block):
    block.hc_norm.weight = block.hc_norm.weight[:100]


def test_streams_that_a_lane_cannot_share_out_are_a_gap():
    """4 x 136 values are packed in groups of 32, but no stream ends with a lane's 16
    values: the last ones would be written beside the streams."""
    block = packed_block(width=136, group_size=32)
    assert block.streams_gap == "streams of 136 values, not a multiple of 16"


def test_projections_that_do_not_fit_the_streams_are_a_gap():
    block = packed_block()
    block.input_mix_weight_up = packed_block(width=64).input_mix_weight_up
    assert block.streams_gap == "projections to 68 and 256 values, streams of 512"


def _with_three_streams(block):
    block.hc = 3


@pytest.mark.parametrize(
    ("bits", "change", "gap"),
    [
        (None, None, "down: the weights are not packed"),
        (8, _with_a_bias, "up: a bias is added"),
        (8, _with_rows_left_over, "down: 67 rows, not a multiple of 4"),
        (8, _with_three_streams, "3 streams, not a multiple of 4"),
        (8, _with_too_many_streams, "36 streams, more than 32"),
        (8, _with_a_short_norm, "a norm of 100 values, streams of 512"),
        (8, None, None),
    ],
    ids=["dense", "bias", "rows", "streams", "threads", "norm", "checkpoint"],
)
def test_the_connections_say_why_the_kernels_cannot_run_them(bits, change, gap):
    block = packed_block(bits=bits)
    if change is not None:
        change(block)
    assert block.streams_gap == gap


def test_connections_that_the_kernels_cannot_run_take_the_steps(calls):
    block, (streams, branch, strengths) = packed_block(bits=None), inputs(1, 1)
    of_steps = strengths._replace(values=strengths.values.astype(mx.bfloat16))
    found = block.write_and_read(streams, branch, of_steps)
    assert calls == []
    steps = BLOCKS["streams"].plain(block)(streams, branch, of_steps.values)
    for value, name in zip(found[:2], ("mixed", "streams"), strict=True):
        assert mx.array_equal(value, steps[name]), name
    assert mx.array_equal(found[2].values, steps["inject"])


def test_float32_strengths_leave_the_type_of_the_streams():
    assert layers._write(*inputs(1, 2)).dtype == mx.bfloat16


def with_a_norm_in_float32() -> layers.GatedResidual:
    block = packed_block()
    block.hc_norm.weight = block.hc_norm.weight.astype(mx.float32)
    return block


def test_the_steps_keep_what_a_norm_in_float32_gives(monkeypatch):
    """Streams in bfloat16 become float32 with the first write."""
    monkeypatch.setattr(residual_streams, "MAX_TOKENS", 0)
    streams, branch, _ = inputs(1, 2)
    _, _, strengths = with_a_norm_in_float32().write_and_read(streams)
    written = layers._write(streams, branch, strengths)
    added = branch[..., None, :] * strengths.values[..., None]
    assert written.dtype == mx.float32
    assert mx.array_equal(written, streams + added.reshape(streams.shape))


@METAL
def test_the_kernels_give_the_types_that_the_steps_give(monkeypatch):
    block, (streams, branch, _) = with_a_norm_in_float32(), inputs(1, 2)

    def types():
        first = block.write_and_read(streams)
        second = block.write_and_read(streams, branch, first[2])
        found = (first[0], first[2], second[0], second[1], second[2])
        return [x.dtype for x in found]

    of_kernels = types()
    monkeypatch.setattr(residual_streams, "MAX_TOKENS", 0)
    assert of_kernels == types() == [mx.float32] * 5


@METAL
def test_the_connections_give_strengths_in_the_type_of_the_steps():
    """To a caller that adds the output of its block by itself."""
    block, (streams, _, _) = packed_block(), inputs(1, 2)
    assert residual_streams.takes(streams)
    mixed, inject = block(streams)
    assert mixed.dtype == inject.dtype == mx.bfloat16


@pytest.fixture
def writes(monkeypatch) -> list[bool]:
    """For each read whether it takes the write of the block before along."""
    seen = []
    read = layers.GatedResidual.write_and_read

    def watched(self, hyper, branch=None, inject=None):
        seen.append(branch is not None)
        return read(self, hyper, branch, inject)

    monkeypatch.setattr(layers.GatedResidual, "write_and_read", watched)
    return seen


def test_a_write_left_open_between_layers_gives_the_streams_of_closed_ones(
    writes, monkeypatch
):
    """The n-gram embedding of the second layer reads the streams with the write in."""
    monkeypatch.setattr(residual_streams, "MAX_TOKENS", 0)
    inner, ids = tiny(MOE).model, mx.array([PROMPT])
    assert [layer.ple is not None for layer in inner.layers] == [False, True] + 2 * [
        False
    ]
    streams = inner(ids, streams=True)
    attention, experts = writes[::2], writes[1::2]
    assert (attention, experts) == ([False, False, True, True], [True] * 4)

    h = inner.embed_tokens(ids)
    mask = create_attention_mask(h, cache=None)
    h = mx.tile(h, (1, 1, STREAMS))
    for layer in inner.layers:
        h = layer(h, mask=mask, conv_mask=None, cache=None, ids=ids)
    assert mx.array_equal(streams, h)


def test_health_says_which_connections_run_in_the_kernels():
    def told(model):
        return Engine(model).health()["kernels"]["residual_streams"]

    # Two in each of four layers and the last mixer.
    everywhere = {"blocks": 9, "in_kernels": 9, "max_tokens": 8, "in_steps": {}}
    nowhere = everywhere | {"in_kernels": 0}
    without_gpu = nowhere | {"in_steps": {"no Metal GPU": 9}}
    dense = nowhere | {"in_steps": {"down: the weights are not packed": 9}}
    of_checkpoint = packed(tiny(MOE), class_predicate=packing)
    assert told(of_checkpoint) == (everywhere if ON_GPU else without_gpu)
    assert told(tiny(MOE)) == (dense if ON_GPU else without_gpu)


@METAL
def test_the_steps_of_the_engine_take_the_kernels(calls):
    model = packed(tiny(MOE), class_predicate=packing)
    with Engine(model) as engine:
        calls.clear()  # the warm-up's
        out = collect(engine.submit(GenerationRequest(PROMPT, max_tokens=4)))
    assert len(out) == 4
    # Three steps after the token of the prompt, nine reads each.
    assert calls.count((1, 1, 512)) >= 27

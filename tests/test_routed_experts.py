"""The experts of a mixture in two GPU calls (mlx_kernels/routed_experts.py): a
token's bytes do not depend on the tokens beside it, what the kernels cannot read
runs step by step, and /health says which. How accurate they are on each packing,
type and shape is in test_accuracy.py."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm.models.qwen4_exp import layers
from mlx_beam.engine import Engine, GenerationRequest, exact
from mlx_beam.engine.lookup import ChainedProposer, LookupProposer
from mlx_beam.engine.proposer import BundledHeadProposer
from mlx_beam.mlx_kernels import routed_experts
from tests.accuracy import less_accurate
from tests.building_blocks import BLOCKS, Case
from tests.test_engine import tiny_llama
from tests.test_model_classes import collect
from tests.test_qwen4_moe import MOE, PROMPT, packed, packing, tiny
from tests.test_qwen4_mtp import new_head

ON_GPU = mx.default_device() == mx.gpu and mx.metal.is_available()
METAL = pytest.mark.skipif(not ON_GPU, reason="Metal kernels only")
WIDTH = Case().width


def dense_block(width: int = WIDTH) -> layers.SparseMoeBlock:
    return BLOCKS["experts"].build(Case(bits=None, width=width))


def packed_block(width: int = WIDTH) -> layers.SparseMoeBlock:
    """Packed as the converted checkpoints are: the experts at 4 bit, the shared
    one at 8 bit in larger groups, its scale at 8 bit, the router not at all."""

    def of_checkpoint(path, module):
        if path == "gate" or not hasattr(module, "to_quantized"):
            return False
        return packing(f".{path}" if "." in path else path, module)

    block = dense_block(width)
    nn.quantize(block, class_predicate=of_checkpoint)
    mx.eval(block.parameters())
    return block


def tokens(*shape: int, width: int = WIDTH) -> mx.array:
    x = np.random.default_rng(0).standard_normal((*shape, width))
    return mx.array(x.astype(np.float32)).astype(mx.bfloat16)


def choice(block: layers.SparseMoeBlock, x: mx.array) -> tuple[mx.array, mx.array]:
    """Experts and weights as the block hands them to the kernels, a slice."""
    x = mx.nan_to_num(x)
    logits = block.gate(x.astype(mx.float32))
    chosen = mx.argpartition(-logits, block.top_k - 1, axis=-1)[..., : block.top_k]
    weights = mx.softmax(mx.take_along_axis(logits, chosen, axis=-1), axis=-1)
    return chosen, weights


def in_kernels(block, x, chosen, weights) -> mx.array:
    return routed_experts.routed_experts(
        x,
        chosen,
        weights,
        experts=block.switch_mlp,
        shared=block.shared_expert,
        scale=block.shared_expert_gate,
    )


@pytest.fixture
def calls(monkeypatch) -> list[tuple[int, ...]]:
    """The shapes of the calls that the kernels take."""
    seen = []
    kernels = routed_experts.routed_experts

    def watched(x, *args, **kwargs):
        seen.append(x.shape)
        return kernels(x, *args, **kwargs)

    monkeypatch.setattr(routed_experts, "routed_experts", watched)
    return seen


@METAL
def test_the_packing_of_a_checkpoint_is_as_accurate_as_the_steps():
    block, module = BLOCKS["experts"], packed_block()
    assert module.experts_gap is None
    found = less_accurate(
        block.kernels["two GPU calls"].form(module),
        block.plain(module),
        block.exact(module),
        block.calls(module, Case(tokens=4)),
    )
    assert not found


@METAL
@pytest.mark.parametrize("shape", [(1, 2), (1, 16), (4, 1), (2, 5), (3, 7)], ids=str)
def test_a_token_gives_the_bytes_that_it_gives_alone(shape):
    block, x = packed_block(), tokens(*shape)
    chosen, weights = choice(block, x)
    together = in_kernels(block, x, chosen, weights)
    for b in range(shape[0]):
        for t in range(shape[1]):
            one = (slice(b, b + 1), slice(t, t + 1))
            alone = in_kernels(block, x[one], chosen[one], weights[one])
            assert mx.array_equal(together[one], alone), (b, t)


@METAL
@pytest.mark.parametrize("value", [mx.nan, 0.0], ids=["nan", "padding"])
def test_a_token_leaves_the_tokens_beside_it_alone(value):
    """One token of NaN, and a row with padding on its left."""
    block, x = packed_block(), tokens(2, 6)
    chosen, weights = choice(block, x)
    own = in_kernels(block, x, chosen, weights)
    x[0, :3] = value
    beside = in_kernels(block, x, chosen, weights)
    assert mx.array_equal(beside[0, 3:], own[0, 3:])
    assert mx.array_equal(beside[1], own[1])
    filled = mx.full((3, WIDTH), value, mx.bfloat16)
    assert mx.array_equal(beside[0, :3], filled, equal_nan=True)


@METAL
def test_a_call_of_few_tokens_takes_the_kernels_and_a_longer_one_the_steps(calls):
    block = packed_block()
    for shape in ((1, 1), (1, 16), (4, 4), (1, 17), (4, 5)):
        mx.eval(block(tokens(*shape)))
    assert [shape[:2] for shape in calls] == [(1, 1), (1, 16), (4, 4)]


def _in_groups_of_eight(block):
    """MLX packs in groups of 32, 64 and 128; a later one may know others."""
    block.switch_mlp.gate_proj.group_size = 8


def _with_a_bias(block):
    block.switch_mlp.up_proj["bias"] = mx.zeros((64, WIDTH))


def _in_another_packing(block):
    block.shared_expert.down_proj.mode = "mxfp4"


def _with_rows_left_over(block):
    layer = block.switch_mlp.gate_proj
    for name in ("weight", "scales", "biases"):
        layer[name] = layer[name][:, :126]


@pytest.mark.parametrize(
    ("build", "change", "gap"),
    [
        (dense_block, None, "gate: the weights are not packed"),
        (
            packed_block,
            _in_groups_of_eight,
            "gate: groups of 8, not a multiple of 16",
        ),
        (packed_block, _with_a_bias, "up: a bias is added"),
        (packed_block, _in_another_packing, "shared_down: the packing is mxfp4"),
        (packed_block, _with_rows_left_over, "gate: 126 rows, not a multiple of 4"),
        (packed_block, None, None),
    ],
    ids=["dense", "small groups", "bias", "mxfp4", "rows", "checkpoint"],
)
def test_a_block_says_why_the_kernels_cannot_read_it(build, change, gap):
    block = build()
    if change is not None:
        change(block)
    assert block.experts_gap == gap


@pytest.mark.parametrize("is_packed", [False, True], ids=["dense", "bias"])
def test_a_block_that_the_kernels_cannot_read_runs_the_steps(is_packed, calls):
    block = packed_block() if is_packed else dense_block()
    if is_packed:
        _with_a_bias(block)
    else:
        block.set_dtype(mx.float32)  # all that MLX's CPU build multiplies here
    x = tokens(1, 1)
    found = block(x)
    assert calls == []
    assert mx.array_equal(found, BLOCKS["experts"].plain(block)(x)["out"])


def test_scales_and_biases_of_two_types_are_a_gap():
    """The kernels read both through one type of pointer."""
    block = packed_block()
    biases = block.switch_mlp.up_proj["biases"]
    block.switch_mlp.up_proj["biases"] = biases.astype(mx.float32)
    assert block.experts_gap == "up: scales in bfloat16, biases in float32"


def _signed(layer) -> None:
    layer["weight"] = layer["weight"].view(mx.int32)


def _called_4_bit(layer) -> None:
    layer.bits = 4


def _without_its_last_rows(layer) -> None:
    for name in ("weight", "scales", "biases"):
        layer[name] = layer[name][..., :-4, :]


def _called_9_bit(layer) -> None:
    layer.bits = 9


def _without_biases(layer) -> None:
    layer["biases"] = None


def _with_scales_of_fewer_rows(layer) -> None:
    layer["scales"] = layer["scales"][:-1]


@pytest.mark.parametrize(
    ("change", "gap"),
    [
        (_signed, "shared_up: words in int32, not uint32"),
        (_called_4_bit, "shared_up: 32 words in a row, not 16"),
        (_called_9_bit, "shared_up: 9 bits, not 2 to 8"),
        (_without_biases, "shared_up: no biases"),
        (_with_scales_of_fewer_rows, "shared_up: scales and biases for other rows"),
        (_without_its_last_rows, "shared_up: a shape of (124, 128), not (128, 128)"),
    ],
    ids=["type", "words", "bits", "biases", "scales", "rows"],
)
def test_weights_that_the_kernels_would_read_wrongly_are_a_gap(change, gap):
    """A strict load gives none of them; the kernels would read beside the weights."""
    block = packed_block()
    change(block.shared_expert.up_proj)
    assert block.experts_gap == gap


def test_the_kernels_are_not_for_the_cpu(monkeypatch):
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not routed_experts.takes(tokens(1, 1))


def test_health_says_which_blocks_run_in_the_kernels():
    def told(model):
        return Engine(model).health()["kernels"]["routed_experts"]

    everywhere = {"blocks": 4, "in_kernels": 4, "max_tokens": 16, "in_steps": {}}
    nowhere = everywhere | {"in_kernels": 0}
    without_gpu = nowhere | {"in_steps": {"no Metal GPU": 4}}
    dense = nowhere | {"in_steps": {"gate: the weights are not packed": 4}}
    of_checkpoint = packed(tiny(MOE), class_predicate=packing)
    assert told(of_checkpoint) == (everywhere if ON_GPU else without_gpu)
    assert told(tiny(MOE)) == (dense if ON_GPU else without_gpu)
    assert told(tiny_llama()) is None


def behind_a_lookup(proposer) -> ChainedProposer:
    return ChainedProposer(LookupProposer(), proposer)


@pytest.mark.parametrize(
    "wrap", [lambda p: p, behind_a_lookup], ids=["alone", "behind a lookup"]
)
def test_health_counts_the_block_of_the_draft_head(wrap):
    """Here one that the kernels cannot read, beside four that they can."""
    model = packed(tiny(MOE), class_predicate=packing)
    drafts = wrap(BundledHeadProposer(model, new_head(model), 3, {}))
    found = Engine(model, proposer=drafts).health()["kernels"]["routed_experts"]
    assert found["blocks"] == 5
    if ON_GPU:
        assert found["in_steps"] == {"gate: the weights are not packed": 1}


def test_health_counts_the_head_that_the_engine_starts_with():
    model = packed(tiny(MOE), class_predicate=packing)
    drafts = BundledHeadProposer(model, new_head(model), 3, {})
    for first, then, blocks in (
        (drafts, LookupProposer(), 4),
        (LookupProposer(), drafts, 5),
    ):
        engine = Engine(model, proposer=first)
        engine.speculator.proposer = then
        with engine:
            assert engine.health()["kernels"]["routed_experts"]["blocks"] == blocks


@METAL
@pytest.mark.exactness
@pytest.mark.parametrize("count", [2, 4, 8, 12, 17, 33])
def test_an_exact_block_gives_the_bytes_of_its_tokens_one_by_one(count, calls):
    """The router is not packed, and a block longer than the kernels take runs in them
    too: each alone would round in another way. In float32, where every rounding
    shows, and wide enough that MLX adds up a row in more than one way."""
    width = 1024
    block, x = packed_block(width), tokens(1, count, width=width).astype(mx.float32)
    singles = mx.concatenate([block(t) for t in mx.split(x, count, axis=1)], axis=1)
    mx.eval(singles)
    exact.install(block)
    with exact.exact_forward():
        whole = block(x)
    assert mx.array_equal(whole, singles)
    assert calls == [(1, 1, width)] * count + [x.shape]


@METAL
def test_a_batch_wider_than_the_kernels_take_runs_in_steps_in_an_exact_block(calls):
    """As its steps of one token do."""
    block, rows = packed_block(), routed_experts.MAX_TOKENS + 1
    exact.install(block)
    with exact.exact_forward():
        mx.eval(block(tokens(rows, 2)))
    mx.eval(block(tokens(rows, 1)))
    assert calls == []


@METAL
def test_the_output_has_the_type_that_the_steps_give(monkeypatch):
    block, x = packed_block(), tokens(1, 1)
    for wide in (block.switch_mlp.down_proj, block.shared_expert.up_proj):
        for name in ("scales", "biases"):
            wide[name] = wide[name].astype(mx.float32)
        kernels = block(x)
        with monkeypatch.context() as steps:
            steps.setattr(routed_experts, "MAX_TOKENS", 0)
            assert block(x).dtype == kernels.dtype
    assert kernels.dtype == mx.float32


@METAL
def test_the_steps_of_the_engine_take_the_kernels(calls):
    model = packed(tiny(MOE), class_predicate=packing)
    with Engine(model) as engine:
        calls.clear()  # the warm-up's
        out = collect(engine.submit(GenerationRequest(PROMPT, max_tokens=4)))
    assert len(out) == 4
    # Three steps after the token of the prompt, four layers each.
    assert calls.count((1, 1, 128)) >= 12

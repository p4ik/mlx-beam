"""The bench that a kernel has to pass before it replaces a step (accuracy.py),
the exact forms it measures with, and how accurate the building blocks are."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm.layers.recurrent import gated_delta_ops
from mlx_beam._vendor.mlx_lm.models.qwen4_exp import layers
from tests import building_blocks as blocks
from tests.accuracy import (
    FULL_PRODUCTS,
    NEGLIGIBLE,
    Errors,
    less_accurate,
    measure,
    row_errors,
    shortfalls,
    to_float64,
)
from tests.building_blocks import BLOCKS, Case

METAL = pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="Metal kernels only",
)

# Each dimension is varied on its own from the first case: one row, as decode
# has it, up to the rows of a verify window and one more, and several sequences.
CASES = [
    Case(),
    Case(width=256),
    Case(bits=2),
    Case(bits=3),
    Case(bits=4, group_size=32),
    Case(bits=5),
    Case(bits=6),
    Case(bits=None),
    Case(width=256, is_uneven=True),
    Case(dtype=mx.float16),
    Case(tokens=2),
    Case(tokens=7),
    Case(tokens=16),
    Case(tokens=17),
    Case(batch=3),
    Case(batch=2, tokens=5),
    Case(batch=3, tokens=5, is_padded=True),
    Case(tokens=2, gate="silu"),
    Case(values="small"),
    Case(values="large"),
    Case(values="uneven"),
    Case(values="zero", rows=16),
    Case(values="nan", batch=2, tokens=5),
]
# Wider than the 512 values that the lanes of a SIMD group take at a time.
WIDE = Case(width=640)
# The distance from one value of a type to the next, relative to the value.
SPACING = {mx.bfloat16: 2.0**-7, mx.float16: 2.0**-10}


def cases_of(name: str) -> list[Case]:
    """The cases that differ for this block: some read no weights, and only the linear
    attention takes padding and has an output gate."""
    cases = CASES
    if name != "linear attention":
        cases = [c for c in CASES if not c.is_padded and c.gate == Case.gate]
    if name in ("experts", "streams"):
        return [*cases, WIDE]
    if name not in ("choice of experts", "recurrence"):
        return cases
    packing = (Case.bits, Case.group_size, Case.is_uneven)
    return [c for c in cases if (c.bits, c.group_size, c.is_uneven) == packing]


def on_block(name: str, case: Case) -> tuple[blocks.Block, nn.Module, list]:
    is_dense = name == "experts" and case.bits is None and case.dtype != mx.float32
    if is_dense and mx.default_device() == mx.cpu:
        pytest.skip("MLX multiplies dense experts on the CPU in float32 only")
    block = BLOCKS[name]
    module = block.build(case)
    return block, module, block.calls(module, case)


# The numbers


def test_equal_rows_have_no_error():
    x = np.random.default_rng(0).standard_normal((5, 8))
    assert Errors.of(row_errors(x, x)) == (0, 0, 0)


def test_one_wrong_element_of_a_long_row_shows_in_the_worst():
    exact = np.random.default_rng(0).standard_normal((200, 2048))
    got = exact.copy()
    got[7, -1] += 0.1
    found = Errors.of(row_errors(got, exact))
    assert found.median == found.p99 == 0
    assert found.worst == pytest.approx(0.1, rel=0.1)


def test_a_few_wrong_rows_show_in_the_99th_percentile():
    exact = np.random.default_rng(0).standard_normal((200, 64))
    got = exact.copy()
    got[:4] = exact[4:8]
    found = Errors.of(row_errors(got, exact))
    assert found.median == 0
    assert found.p99 > 1


@pytest.mark.parametrize(
    ("got", "exact"),
    [
        ([1.0, np.nan], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, np.nan]),
        ([0.0, 1e-9], [0.0, 0.0]),
        ([1.0, np.inf], [1.0, np.nan]),
        ([1.0, -np.inf], [1.0, np.inf]),
    ],
    ids=[
        "a NaN too many",
        "a NaN that is lost",
        "a value where zeros are",
        "an infinity for a NaN",
        "an infinity of the other sign",
    ],
)
def test_an_error_without_a_size_is_infinite(got, exact):
    found = row_errors(np.array([got]), np.array([exact]))
    assert np.isinf(found.l2).all() and np.isinf(found.peak).all()
    assert found.broken.sum() == 1


def test_rows_that_are_zero_or_nan_in_both_have_no_error():
    x = np.array([[0.0, 0.0], [np.nan, np.nan], [np.nan, 3.0], [np.inf, -np.inf]])
    assert Errors.of(row_errors(x, x)) == (0, 0, 0)


def test_values_with_swapped_axes_are_not_the_same():
    x = np.zeros((2, 3, 4))
    with pytest.raises(ValueError, match="values against"):
        row_errors(x.reshape(3, 2, 4), x)


@pytest.mark.parametrize("place", [(1, 0), (0, 1)], ids=["another row", "the same row"])
def test_a_nan_that_the_step_does_not_have_does_not_pass(place):
    """The step loses a value of its own in one of five rows, so its worst error is
    infinite as well."""
    x = mx.random.normal((5, 4))

    def with_nan(*places):
        lost = mx.array(x)
        for at in places:
            lost[at] = mx.nan
        return lambda _: {"out": lost}

    def exact(x):
        return {"out": x}

    step = with_nan((0, 0))
    assert less_accurate(with_nan((0, 0), place), step, exact, [(x,)])
    assert not less_accurate(step, step, exact, [(x,)])


def test_an_error_far_below_a_bfloat16_rounding_does_not_count():
    plain = Errors(1e-8, 1e-8, 1e-8)
    assert not shortfalls(Errors(*[NEGLIGIBLE] * 3), plain)
    assert len(shortfalls(Errors(*[2 * NEGLIGIBLE] * 3), plain)) == 3


# The exact forms


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_a_packed_weight_is_read_as_mlx_reads_it(bits, group_size):
    dense = nn.Linear(256, 6, bias=False)
    packed = nn.QuantizedLinear.from_linear(dense, group_size, bits)
    parts = (packed.weight, packed.scales, packed.biases, group_size, bits)
    np.testing.assert_allclose(
        blocks.matrix(packed), np.array(mx.dequantize(*parts)), atol=1e-7
    )


REFERENCE_MODULES = {
    "streams": "Qwen4MoeTextGatedResidual",
    "experts": "Qwen4MoeTextSparseMoeBlock",
    "linear attention": "Qwen4MoeTextGatedDeltaNet",
}


def reference_weights(name: str, module: nn.Module) -> dict[str, np.ndarray]:
    """The weights of `module` under the names of the reference."""
    if name == "streams":
        w = blocks.stream_weights(module)
        return {
            "hc_norm.weight": w["norm"] - 1,
            "input_mix_weight_down.weight": w["down"],
            "input_mix_weight_up.weight": w["up"],
            "block_inject_weight.weight": w["inject"],
        }
    if name == "linear attention":
        w = blocks.linear_attention_weights(module)
        return {
            **{f"in_proj_{n}.weight": w[n] for n in ("qkv", "z", "b", "a")},
            "out_proj.weight": w["out"],
            "conv1d.weight": w["conv"][:, None],
            "A_log": w["a_log"],
            "dt_bias": w["dt_bias"],
            "norm.weight": w["norm"],
        }
    parts = ("gate_proj", "up_proj", "down_proj")
    gate, up, down = (blocks.matrix(module.switch_mlp[n]) for n in parts)
    return {
        "gate.weight": blocks.matrix(module.gate),
        "experts.gate_up_proj": np.concatenate([gate, up], axis=1),
        "experts.down_proj": down,
        "shared_expert_gate.weight": blocks.matrix(module.shared_expert_gate),
        **{
            f"shared_expert.{n}.weight": blocks.matrix(module.shared_expert[n])
            for n in parts
        },
    }


@pytest.mark.parametrize("name", REFERENCE_MODULES)
def test_the_exact_forms_compute_what_the_reference_computes(name):
    torch = pytest.importorskip("torch")
    reference = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    case = Case(batch=2, tokens=9, rows=18, bits=None, dtype=mx.float32)
    block, module, [inputs] = on_block(name, case)
    inputs = [to_float64(x) for x in inputs]
    # The reference starts with an empty history and state.
    inputs[1:] = [x * (name == "streams") for x in inputs[1:]]
    exact = block.exact(module)(*inputs)

    fields = vars(blocks.text_args(case)) | {"norm_topk_prob": True}
    config = reference.Qwen4MoeTextConfig(
        **{k: fields[k] for k in fields if k not in ("layer_types", "rope_parameters")}
    )
    index = {"layer_idx": 0} if name == "linear attention" else {}
    other = getattr(reference, REFERENCE_MODULES[name])(config, **index).double()
    weights = reference_weights(name, module)
    other.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
    with torch.no_grad():
        if name == "streams":
            mixed, streams, inject = other(torch.tensor(exact["streams"]))
            got = {"mixed": mixed, "streams": streams, "inject": inject}
        else:
            got = {"out": other(torch.tensor(inputs[0]))}
    for key, value in got.items():
        # The reference computes its norms and its recurrence in float32: at most 2.1e-6
        # (2026-12-25, torch on a CPU).
        errors = Errors.of(row_errors(value.numpy(), exact[key]))
        assert errors.worst < 1e-5, (key, errors)


def test_the_exact_linear_attention_goes_on_from_its_state():
    case = Case(batch=2, tokens=9, rows=18)
    block, module, [inputs] = on_block("linear attention", case)
    x, history, state = (to_float64(a) for a in inputs)
    form = block.exact(module)
    whole = form(x, history, state)
    first = form(x[:, :2], history, state)
    second = form(x[:, 2:], first["history"], first["state"].reshape(state.shape))
    np.testing.assert_allclose(
        np.concatenate([first["out"], second["out"]], axis=1), whole["out"], rtol=1e-9
    )
    for key in ("history", "state"):
        np.testing.assert_allclose(second[key], whole[key], rtol=1e-9)


# The steps that run today


@pytest.mark.parametrize("name", BLOCKS)
def test_a_step_in_float32_computes_the_exact_form(name):
    """Not only close to it: a wrong epsilon, order or scale stays visible."""
    case = Case(batch=2, tokens=5, rows=200, bits=None, dtype=mx.float32)
    block, module, calls = on_block(name, case)
    found = measure(block.plain(module), block.exact(module), calls, FULL_PRODUCTS)
    # Over 20 draws at most 2.7e-6 and 1.4e-5 (2026-12-25, M5 Ultra, CPU).
    for key, errors in found.items():
        assert errors.p99 < 5e-6 and errors.worst < 3e-5, (key, errors)


@pytest.mark.parametrize(
    ("name", "case"), [(n, c) for n in BLOCKS for c in cases_of(n)], ids=str
)
def test_a_step_loses_no_more_than_the_roundings_of_its_type(name, case):
    """With a router in bfloat16, for example, the experts would not pass."""
    block, module, calls = on_block(name, case)
    found = measure(block.plain(module), block.exact(module), calls)
    # Medians are at most 0.78 of a spacing, the 99th percentiles 1.42 (2026-12-25,
    # M5 Ultra, CPU).
    rare = 4 * SPACING[case.dtype]
    if (name, case.values) == ("linear attention", "large"):
        # exp(-g) makes a large error of the bfloat16 rounding of a large g: 9.5
        # spacings at most over 10 draws (2026-12-25, M5 Ultra, CPU).
        rare *= 4
    for key, errors in found.items():
        assert errors.median < SPACING[case.dtype], (key, errors)
        assert errors.p99 < rare, (key, errors)


# The kernels


def test_a_call_that_does_not_queue_its_kernel_is_seen():
    owner = SimpleNamespace(double=lambda x: 2 * x)
    kernel = blocks.Kernel(lambda module: owner.double, ((owner, "double"),))
    assert kernel.queued_by(lambda x: owner.double(x), (1,)) == ["double"]
    assert kernel.queued_by(lambda x: x + x, (1,)) == []


@METAL
@pytest.mark.parametrize(
    ("name", "kernel", "case"),
    [(n, k, c) for n in BLOCKS for k in BLOCKS[n].kernels for c in cases_of(n)],
    ids=str,
)
def test_a_kernel_is_as_accurate_as_the_step_it_replaces(name, kernel, case):
    block, module, calls = on_block(name, case)
    if block.gap is not None and (gap := getattr(module, block.gap)):
        assert case.bits is None, gap
        pytest.skip(gap)
    new = block.kernels[kernel]
    form, step = new.form(module), (new.replaces or block.plain)(module)
    # Else a call that goes another way would be held to itself.
    assert new.queued_by(form, calls[0]) == [name for _, name in new.queues]
    assert new.queued_by(step, calls[0]) == []
    assert not less_accurate(form, step, block.exact(module), calls)


# What the bench lets pass, and what it does not


@pytest.mark.parametrize("name", REFERENCE_MODULES)
def test_a_form_that_rounds_once_passes(name):
    """What a kernel does: float32 inside, one rounding at the end."""
    case = Case()
    block, module, calls = on_block(name, case)
    wide = block.build(case)
    wide.set_dtype(mx.float32)
    step = block.plain(wide)

    def form(*inputs):
        outputs = step(*(x.astype(mx.float32) for x in inputs))
        types = {"state": mx.float32}
        return {k: v.astype(types.get(k, case.dtype)) for k, v in outputs.items()}

    assert not less_accurate(form, block.plain(module), block.exact(module), calls)


def _router_in_the_model_s_type(module: layers.SparseMoeBlock) -> blocks.Form:
    def form(x):
        return {"out": _expert_sum(module, x, module.gate(x).astype(mx.float32))}

    return form


def _sum_in_the_model_s_type(module: layers.SparseMoeBlock) -> blocks.Form:
    def form(x):
        logits = module.gate(x.astype(mx.float32))
        return {"out": _expert_sum(module, x, logits, sum_dtype=x.dtype)}

    return form


def _expert_sum(module, x, logits, sum_dtype=mx.float32):
    chosen, shares = blocks.top_k_softmax_ops(logits, module.top_k)
    each = module.switch_mlp(x, chosen)
    out = mx.zeros(x.shape, sum_dtype)
    for k in range(module.top_k):
        out = out + each[..., k, :] * shares[..., k, None].astype(sum_dtype)
    shared = mx.sigmoid(module.shared_expert_gate(x)) * module.shared_expert(x)
    return out.astype(x.dtype) + shared


def _epsilon_beside_the_sum(module: layers.GatedResidual) -> blocks.Form:
    other = BLOCKS["streams"].build(Case())
    other.hc_norm.eps = module.hc_norm.eps / module.d
    return BLOCKS["streams"].plain(other)


def _without_the_last_value(module: layers.GatedResidual) -> blocks.Form:
    step = BLOCKS["streams"].plain(module)

    def form(*inputs):
        out = step(*inputs)
        rest = out["mixed"][..., :-1]
        return out | {"mixed": mx.concatenate([rest, 0 * rest[..., :1]], axis=-1)}

    return form


def _one_rounding_more(module: layers.GatedDeltaNet) -> blocks.Form:
    step = BLOCKS["linear attention"].plain(module)

    def form(*inputs):
        out = step(*inputs)
        return out | {"out": out["out"] * 1.1 * (1 / 1.1)}

    return form


def _state_in_the_model_s_type(module: nn.Module) -> blocks.Form:
    def step(q, k, v, decay, beta, state):
        outs = []
        for t in range(q.shape[1]):
            now = (x[:, t : t + 1] for x in (q, k, v, decay, beta))
            out, state = gated_delta_ops(*now, state)
            state = state.astype(v.dtype).astype(state.dtype)
            outs.append(out)
        return mx.concatenate(outs, axis=1), state

    return blocks._recurrence(step)(module)


def _an_expert_twice(logits: mx.array, top_k: int) -> tuple[mx.array, mx.array]:
    chosen, shares = blocks.top_k_softmax_ops(logits, top_k)
    return mx.concatenate([chosen[..., :-1], chosen[..., :1]], axis=-1), shares


INACCURATE = {
    "router in bfloat16": ("experts", _router_in_the_model_s_type, Case()),
    "sum in bfloat16": ("experts", _sum_in_the_model_s_type, Case()),
    "epsilon beside the sum": (
        "streams",
        _epsilon_beside_the_sum,
        Case(values="small"),
    ),
    "last value left out": ("streams", _without_the_last_value, Case()),
    "one rounding more": ("linear attention", _one_rounding_more, Case()),
    "state in bfloat16": ("recurrence", _state_in_the_model_s_type, Case(tokens=16)),
    "an expert twice": (
        "choice of experts",
        blocks.choice(_an_expert_twice),
        Case(),
    ),
}


@pytest.mark.parametrize("fault", INACCURATE)
def test_a_form_that_is_less_accurate_does_not_pass(fault):
    name, inaccurate, case = INACCURATE[fault]
    block, module, calls = on_block(name, case)
    form = inaccurate(module)
    found = less_accurate(form, block.plain(module), block.exact(module), calls)
    assert found

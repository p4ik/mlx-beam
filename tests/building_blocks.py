"""The building blocks that kernels replace, each as an exact form in float64
and as the step without that kernel (`plain`), which stays when a kernel comes.

A new kernel goes into `Block.kernels` under the name of what it does.
test_accuracy.py then holds it to the exact form and sees that it runs. A block of
another model is one more `Block`; the exact forms take what differs as arguments.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import cycle
from types import ModuleType
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_beam._vendor.mlx_lm.kernels import gated_delta
from mlx_beam._vendor.mlx_lm.layers.recurrent import gated_delta_ops
from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache
from mlx_beam._vendor.mlx_lm.models.qwen4_exp import layers
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.config import TextArgs
from mlx_beam.mlx_kernels import gated_delta_net, residual_streams, routed_experts
from tests.accuracy import Arrays, Exact, to_float64
from tests.test_layout import QWEN4_EXP

Form = Callable[..., Arrays]
Weights = dict[str, np.ndarray]
# Bits and group size of the layers of an uneven block, in turn.
PACKINGS = [(4, 64), (8, 32), (5, 64), (4, 32), (8, 64), (5, 32)]
# The longest call that the fused kernels take: the steps alone, the kernels alone.
NO_TOKENS, ANY_TOKENS = 0, 1 << 20


def codes(packed: np.ndarray, bits: int) -> np.ndarray:
    """The integers of a packed affine weight: one stream of bits per row."""
    octets = packed.view(np.uint8)
    if 8 % bits == 0:  # whole integers in a byte, much faster
        shifts = np.arange(0, 8, bits, dtype=np.uint8)
        whole = (octets[..., None] >> shifts) & (2**bits - 1)
        return whole.reshape(*octets.shape[:-1], -1)
    stream = np.unpackbits(octets, axis=-1, bitorder="little")
    parts = stream.reshape(*stream.shape[:-1], -1, bits)
    return parts @ (1 << np.arange(bits))


def matrix(layer: nn.Module, expert: int | None = None) -> np.ndarray:
    """The weight of a linear layer, or of one expert, in float64. Not
    `mx.dequantize`, which rounds to the type of the scales."""
    names = ("weight", "scales", "biases") if "scales" in layer else ("weight",)
    parts = [layer[n] if expert is None else layer[n][expert] for n in names]
    if len(parts) == 1:
        return to_float64(parts[0])
    if layer.mode != "affine":
        raise ValueError(f"no exact form for {layer.mode} weights")
    q = codes(np.array(parts[0]), layer.bits)
    scales, biases = (to_float64(p)[..., None] for p in parts[1:])
    groups = q.reshape(*scales.shape[:-1], layer.group_size)
    return (groups * scales + biases).reshape(q.shape)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -x))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def rms_norm(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps)


# Exact forms


def exact_shares(logits: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """The top-k experts, the largest logit first, and their softmax: the
    softmax over all experts, renormalized over the chosen ones."""
    chosen = np.argsort(-logits, axis=-1, kind="stable")[..., :top_k]
    picked = np.take_along_axis(logits, chosen, -1)
    share = np.exp(picked - picked.max(-1, keepdims=True))
    return chosen, share / share.sum(-1, keepdims=True)


def exact_gated_mlp(x: np.ndarray, gate, up, down) -> np.ndarray:
    return (silu(x @ gate.T) * (x @ up.T)) @ down.T


def exact_experts(
    x: np.ndarray,
    chosen: np.ndarray,
    shares: np.ndarray,
    expert: Callable[[int], tuple[np.ndarray, ...]],
) -> np.ndarray:
    """The weighted sum of the chosen experts; `expert` gives the gate, up and
    down weights of one, so a large model needs no more than one at a time."""
    out = np.zeros_like(x)
    for e in np.unique(chosen):
        *row, place = np.nonzero(chosen == e)
        weight = shares[(*row, place)][:, None]
        out[tuple(row)] += weight * exact_gated_mlp(x[tuple(row)], *expert(e))
    return out


def exact_stream_write(streams, branch, inject) -> np.ndarray:
    """Hyper-connections: a layer's output added to every stream."""
    added = branch[..., None, :] * inject[..., None]
    return streams + added.reshape(streams.shape)


def exact_stream_read(streams: np.ndarray, w: Weights, *, eps: float) -> Exact:
    """Hyper-connections: the input of a layer, mixed from the streams, and
    how strongly its output goes into each."""
    count = w["inject"].shape[0]
    split = streams.reshape(*streams.shape[:-1], count, -1)
    normed = rms_norm(split, eps).reshape(streams.shape) * w["norm"]
    low = silu(normed @ w["down"].T / count)
    gated = sigmoid(low @ w["up"].T) * normed
    return {
        "mixed": gated.reshape(split.shape).mean(-2),
        "inject": 2 * sigmoid(normed @ w["inject"].T / count),
    }


def exact_recurrence(
    q, k, v, decay, beta, state, valid=None
) -> tuple[np.ndarray, np.ndarray]:
    """The gated delta rule token by token: q, k [B, T, Hk, Dk], v [B, T, Hv,
    Dv], decay and beta [B, T, Hv], state [B, Hv, Dv, Dk]. A token that is not
    `valid`, [B, T], leaves the state as it is."""
    q, k = (np.repeat(x, v.shape[2] // x.shape[2], axis=2) for x in (q, k))
    out = np.empty_like(v)
    for t in range(v.shape[1]):
        moved = state * decay[:, t, :, None, None]
        known = np.einsum("bhvk,bhk->bhv", moved, k[:, t])
        change = (v[:, t] - known) * beta[:, t, :, None]
        moved = moved + change[..., None] * k[:, t, :, None, :]
        if valid is not None:
            moved = np.where(valid[:, t, None, None, None], moved, state)
        state = moved
        out[:, t] = np.einsum("bhvk,bhk->bhv", state, q[:, t])
    return out, state


def by_head(state):
    """A recurrent state with one row per head: a row of a head that is close
    to zero would make its rounding look like a large error."""
    return state.reshape(*state.shape[:2], -1)


def exact_linear_attention(
    x: np.ndarray,
    history: np.ndarray,
    state: np.ndarray,
    w: Weights,
    valid: np.ndarray | None = None,
    *,
    key_heads: int,
    eps: float,
    gate: Callable[[np.ndarray], np.ndarray],
) -> Exact:
    """A gated delta net: projections, causal convolution over `history` and
    the tokens, recurrence, gated norm. `gate` is the output gate, sigmoid or
    silu. `valid`, [batch, tokens], is zero for padding, whose output is zeros here."""
    batch, tokens, _ = x.shape
    value_heads, dv, dk = state.shape[1:]
    valid = np.ones((batch, tokens)) if valid is None else valid
    mixed = x @ w["qkv"].T * valid[..., None]
    inputs = np.concatenate([history, mixed], axis=1)
    taps = w["conv"].shape[1]
    windows = np.stack([inputs[:, i : i + tokens] for i in range(taps)], -1)
    active = silu((windows * w["conv"]).sum(-1))
    q, k, v = np.split(active, [key_heads * dk, 2 * key_heads * dk], -1)
    q, k = (y.reshape(batch, tokens, key_heads, dk) for y in (q, k))
    # The reference's l2norm adds its 1e-6 to the sum of the squares.
    q, k = (y / np.sqrt((y**2).sum(-1, keepdims=True) + 1e-6) for y in (q, k))
    decay = np.exp(-np.exp(w["a_log"]) * np.logaddexp(0, x @ w["a"].T + w["dt_bias"]))
    out, state = exact_recurrence(
        q * dk**-0.5,
        k,
        v.reshape(batch, tokens, value_heads, dv),
        decay,
        sigmoid(x @ w["b"].T),
        state,
        valid > 0,
    )
    z = (x @ w["z"].T).reshape(out.shape)
    out = rms_norm(out, eps) * w["norm"] * gate(z)
    return {
        "out": out.reshape(batch, tokens, -1) @ w["out"].T * valid[..., None],
        "history": inputs[:, tokens:],
        "state": by_head(state),
    }


# The blocks


@dataclass(frozen=True)
class Case:
    """What a comparison runs on: calls of `batch` sequences of `tokens`
    tokens, about `rows` rows in all, and weights of one width, type and
    packing. In an uneven block the parts differ in width and the layers in
    packing: a kernel that takes one for another shows."""

    width: int = 128
    dtype: mx.Dtype = mx.bfloat16
    bits: int | None = 8
    group_size: int = 64
    is_uneven: bool = False
    batch: int = 1
    tokens: int = 1
    values: str = "usual"
    # Each sequence begins with padding of a length of its own.
    is_padded: bool = False
    # The output gate of the linear attention.
    gate: str = "sigmoid"
    rows: int = 512

    @property
    def calls(self) -> int:
        return max(1, self.rows // (self.batch * self.tokens))

    def __str__(self) -> str:
        weights = "dense" if self.bits is None else f"{self.bits}bit{self.group_size}"
        weights = "uneven" if self.is_uneven else weights
        kind = str(self.dtype).rsplit(".", 1)[-1]
        rows = f"{self.batch}x{self.tokens}" + "padded" * self.is_padded
        rows += "-silu" * (self.gate == "silu")
        return f"{self.width}-{kind}-{weights}-{rows}-{self.values}"

    def draw(self, rng: np.random.Generator, *shape: int) -> mx.array:
        """Activations of this kind, [batch, tokens, *shape], normally
        distributed."""
        x = rng.standard_normal((self.batch, self.tokens, *shape))
        # At 1e-3 the epsilon of a norm counts.
        x *= {"small": 1e-3, "large": 100, "zero": 0}.get(self.values, 1)
        if self.values == "uneven":  # one value outweighs the rest of its row
            x[..., 0] *= 100
        if self.values == "nan":  # in one token of every second sequence
            x[::2, self.tokens // 2, ..., 0] = np.nan
        return as_dtype(x, self.dtype)


def as_dtype(x: np.ndarray, dtype: mx.Dtype) -> mx.array:
    return mx.array(x.astype(np.float32)).astype(dtype)


@dataclass(frozen=True)
class Kernel:
    # Takes the module and gives a form with the inputs and outputs of `Block.plain`.
    form: Callable[[nn.Module], Form]
    # The kernels that a call of the form queues, each as (its module, its name).
    queues: tuple[tuple[ModuleType, str], ...]
    # What it takes the place of; None: `Block.plain`.
    replaces: Callable[[nn.Module], Form] | None = None

    def queued_by(self, form: Form, inputs: tuple[mx.array, ...]) -> list[str]:
        """Those of its kernels that one call of a form queues."""
        found = []
        for owner, name in self.queues:
            with patch.object(owner, name, wraps=getattr(owner, name)) as kernel:
                form(*inputs)
            found += [name] * bool(kernel.call_count)
        return found


@dataclass(frozen=True)
class Block:
    build: Callable[[Case], nn.Module]
    # The inputs of a call; every one has the batch as its first axis.
    inputs: Callable[[nn.Module, Case, np.random.Generator], tuple[mx.array, ...]]
    exact: Callable[[nn.Module], Callable[..., Exact]]
    plain: Callable[[nn.Module], Form]
    kernels: dict[str, Kernel] = field(default_factory=dict)
    # The module's property that says why the kernels cannot run it.
    gap: str | None = None

    def calls(
        self, module: nn.Module, case: Case, seed: int = 0
    ) -> list[tuple[mx.array, ...]]:
        """The inputs of all calls, drawn as one batch for speed."""
        whole = replace(case, batch=case.batch * case.calls)
        drawn = self.inputs(module, whole, np.random.default_rng(seed))
        split = [mx.split(x, case.calls) for x in drawn]
        mx.eval(split)
        return list(zip(*split, strict=True))


def text_args(case: Case) -> TextArgs:
    expert = shared = case.width
    # The shape that the fast kernels of the recurrence take.
    key_head = value_head = 128
    if case.is_uneven:
        expert, shared = case.width // 2, case.width // 4
        key_head, value_head = 160, 96
    return TextArgs.from_dict(
        QWEN4_EXP["text_config"]
        | dict(
            hidden_size=case.width,
            output_gate_type=case.gate,
            num_experts=64,
            num_experts_per_tok=8,
            moe_intermediate_size=expert,
            shared_expert_intermediate_size=shared,
            hc_lowrank=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=key_head,
            linear_value_head_dim=value_head,
        )
    )


def as_loaded(module: nn.Module, case: Case) -> nn.Module:
    """The module as the loader leaves it: in its type, the weights packed."""
    module.set_dtype(case.dtype)
    if case.bits is not None:
        packings = cycle(PACKINGS if case.is_uneven else [(case.bits, case.group_size)])

        def packing(path: str, layer: nn.Module) -> dict[str, int] | bool:
            # The router is not packed in the checkpoints either.
            if path == "gate" or not hasattr(layer, "to_quantized"):
                return False
            return dict(zip(("bits", "group_size"), next(packings), strict=True))

        nn.quantize(module, class_predicate=packing)
    mx.eval(module.parameters())
    return module.eval()


# Hyper-connections: a write into the streams and the read after it


def _build_streams(case: Case) -> nn.Module:
    mx.random.seed(0)
    module = layers.GatedResidual(text_args(case))
    module.hc_norm.weight = 1 + 0.3 * mx.random.normal(module.hc_norm.weight.shape)
    return as_loaded(module, case)


def _stream_inputs(module, case, rng):
    inject = rng.uniform(0, 2, (case.batch, case.tokens, module.hc))
    return (
        case.draw(rng, module.hc * module.d),
        case.draw(rng, module.d),
        as_dtype(inject, case.dtype),
    )


def stream_weights(module: layers.GatedResidual) -> Weights:
    down = matrix(module.input_mix_weight_down)
    return {
        "norm": to_float64(module.hc_norm.weight),
        "down": down[: module.lowrank],
        "inject": down[module.lowrank :],
        "up": matrix(module.input_mix_weight_up),
    }


def _exact_streams(module: layers.GatedResidual) -> Callable[..., Exact]:
    w = stream_weights(module)

    def form(streams, branch, inject):
        written = exact_stream_write(streams, branch, inject)
        return {
            "streams": written,
            **exact_stream_read(written, w, eps=module.hc_norm.eps),
        }

    return form


def _streams(most_tokens: int, *, at_once: bool) -> Callable[[nn.Module], Form]:
    """A write and the read after it, with the kernels for calls of up to so many
    tokens, in two steps or at once."""

    def make(module: layers.GatedResidual) -> Form:
        def form(streams, branch, inject):
            with patch.object(residual_streams, "MAX_TOKENS", most_tokens):
                if at_once:
                    strengths = residual_streams.Strengths(inject, inject.dtype)
                    found = module.write_and_read(streams, branch, strengths)
                else:
                    written = layers._inject(streams, branch, inject)
                    found = module.write_and_read(written)
            mixed, streams, strengths = found
            return {"mixed": mixed, "streams": streams, "inject": strengths.values}

        return form

    return make


# Router, experts and the shared expert


def _build_experts(case: Case) -> nn.Module:
    mx.random.seed(0)
    module = layers.SparseMoeBlock(text_args(case))
    # Logits of a few units, where bfloat16 has steps of 1/64 and more: with
    # smaller ones a router in bfloat16 would seldom pick another expert.
    module.gate.weight = mx.random.normal(module.gate.weight.shape) * (
        4 / case.width**0.5
    )
    return as_loaded(module, case)


def _exact_expert_block(module: layers.SparseMoeBlock) -> Callable[..., Exact]:
    def of(mlp, expert=None):
        return [matrix(mlp[n], expert) for n in ("gate_proj", "up_proj", "down_proj")]

    router, shared_gate = matrix(module.gate), matrix(module.shared_expert_gate)
    shared = of(module.shared_expert)
    # A small block keeps all of its experts; those of a large one are read again.
    expert = lru_cache(maxsize=64)(lambda e: of(module.switch_mlp, e))

    def form(x):
        chosen, shares = exact_shares(x @ router.T, module.top_k)
        routed = exact_experts(x, chosen, shares, expert)
        share = sigmoid(x @ shared_gate.T)
        return {"out": routed + share * exact_gated_mlp(x, *shared)}

    return form


def _expert_block(most_tokens: int) -> Callable[[nn.Module], Form]:
    """The block as the model runs it, with the kernels for calls of up to so
    many tokens: 0 leaves the steps."""

    def make(module: layers.SparseMoeBlock) -> Form:
        def form(x):
            with patch.object(routed_experts, "MAX_TOKENS", most_tokens):
                return {"out": module(x)}

        return form

    return make


# The choice of the experts alone: `width` is their number


TOP_K = 8


def _choice_inputs(module, case, rng):
    # The logits are float32 in a model of any type.
    return (4 * replace(case, dtype=mx.float32).draw(rng, case.width),)


def _ranked(logits, chosen, shares) -> Arrays:
    """Which experts, in an order of our own and by their logits, so that any
    choice between equal ones is right, and how many different ones."""
    picked = mx.take_along_axis(logits, chosen, axis=-1)
    order = mx.argsort(-picked, axis=-1)
    marks = mx.put_along_axis(mx.zeros(logits.shape), chosen, mx.array(1.0), axis=-1)
    return {
        "logits": mx.take_along_axis(picked, order, axis=-1),
        "shares": mx.take_along_axis(shares, order, axis=-1),
        "different": marks.sum(axis=-1, keepdims=True),
    }


def _exact_choice(module: nn.Module) -> Callable[..., Exact]:
    def form(logits):
        chosen, shares = exact_shares(logits, TOP_K)
        return {
            "logits": np.take_along_axis(logits, chosen, -1),
            "shares": shares,
            "different": np.full((*logits.shape[:-1], 1), float(TOP_K)),
        }

    return form


def top_k_softmax_ops(logits: mx.array, top_k: int) -> tuple[mx.array, mx.array]:
    chosen = mx.argpartition(-logits, top_k - 1, axis=-1)[..., :top_k]
    return chosen, mx.softmax(mx.take_along_axis(logits, chosen, axis=-1), axis=-1)


def choice(step: Callable[..., tuple[mx.array, mx.array]]) -> Callable[..., Form]:
    """The form of a function that gives the chosen experts and their shares."""
    return lambda module: lambda logits: _ranked(logits, *step(logits, TOP_K))


# Linear attention


def _build_linear_attention(case: Case) -> nn.Module:
    mx.random.seed(0)
    module = layers.GatedDeltaNet(text_args(case))
    # Decays from 0.2 to 1: a state that remembers.
    module.A_log = mx.random.uniform(-3, 0.5, module.A_log.shape)
    return as_loaded(module, case)


def _linear_attention_inputs(module, case, rng):
    before = replace(case, tokens=module.conv_kernel_size - 1)
    state = rng.standard_normal((case.batch, module.n_v, module.dv, module.dk))
    inputs = (
        case.draw(rng, case.width),
        before.draw(rng, module.conv_dim),
        as_dtype(state * 0.1, mx.float32),
    )
    if not case.is_padded:
        return inputs
    # Up to no token at all.
    starts = rng.integers(0, case.tokens + 1, (case.batch, 1))
    return (*inputs, mx.array(np.arange(case.tokens) >= starts))


def linear_attention_weights(module: layers.GatedDeltaNet) -> Weights:
    return {
        **{n: matrix(module[f"in_proj_{n}"]) for n in ("qkv", "z", "b", "a")},
        "out": matrix(module.out_proj),
        "conv": to_float64(module.conv1d.weight)[..., 0],
        "a_log": to_float64(module.A_log),
        "dt_bias": to_float64(module.dt_bias),
        "norm": to_float64(module.norm.weight),
    }


def _exact_linear_attention(module: layers.GatedDeltaNet) -> Callable[..., Exact]:
    w = linear_attention_weights(module)
    gate = sigmoid if module.norm.activation == "sigmoid" else silu

    def form(*inputs):
        x, history, state, *valid = inputs
        return exact_linear_attention(
            x,
            history,
            state,
            w,
            *valid,
            key_heads=module.n_k,
            eps=module.norm.eps,
            gate=gate,
        )

    return form


def linear_attention(
    most_tokens: int, *, one_by_one: bool = False
) -> Callable[[nn.Module], Form]:
    """The net with the kernel for calls of up to so many tokens, all tokens in a call
    or one after the other, as an answer is written. Longer calls run as the model runs
    them: on a GPU with the kernel of the recurrence."""

    def make(module: layers.GatedDeltaNet) -> Form:
        def form(x, history, state, mask=None):
            cache = ArraysCache(2)
            cache[0], cache[1] = history, state
            step, outs = 1 if one_by_one else x.shape[1], []
            with patch.object(gated_delta_net, "MAX_TOKENS", most_tokens):
                for t in range(0, x.shape[1], step):
                    valid = None if mask is None else mask[:, t : t + step]
                    outs.append(module(x[:, t : t + step], valid, cache))
            out = mx.concatenate(outs, axis=1)
            if mask is not None:  # nobody reads the output of padding
                out = mx.where(mask[..., None], out, 0)
            return {"out": out, "history": cache[0], "state": by_head(cache[1])}

        return form

    return make


# The recurrence of the linear attention alone, which has a kernel


def _recurrence_inputs(module, case, rng):
    """`case.width` is that of a value head; the packed kernel takes keys of 128."""
    heads = (case.batch, case.tokens, 4)
    state = (case.batch, 4, case.width, 128)
    q, k = (mx.fast.rms_norm(case.draw(rng, 2, 128), None, 1e-6) for _ in range(2))
    return (
        q / 128,
        k / 128**0.5,
        case.draw(rng, 4, case.width),
        as_dtype(rng.uniform(0.2, 1, heads), mx.float32),
        as_dtype(rng.uniform(0, 1, heads), case.dtype),
        mx.array(rng.standard_normal(state, dtype=np.float32) * 0.1),
    )


def _recurrence(step: Callable) -> Callable[[nn.Module], Callable]:
    """The form of a function that gives the outputs and the last state."""

    def form(*inputs):
        out, state = step(*inputs)
        return {"out": out, "state": by_head(state)}

    return lambda module: form


BLOCKS = {
    "streams": Block(
        _build_streams,
        _stream_inputs,
        _exact_streams,
        _streams(NO_TOKENS, at_once=False),
        {
            "read": Kernel(
                _streams(ANY_TOKENS, at_once=False),
                ((residual_streams, "_read_kernel"), (residual_streams, "_mix_kernel")),
            ),
            "write and read": Kernel(
                _streams(ANY_TOKENS, at_once=True),
                (
                    (residual_streams, "_write_and_read_kernel"),
                    (residual_streams, "_mix_kernel"),
                ),
            ),
        },
        gap="streams_gap",
    ),
    "experts": Block(
        _build_experts,
        lambda module, case, rng: (case.draw(rng, case.width),),
        _exact_expert_block,
        _expert_block(NO_TOKENS),
        {
            "two GPU calls": Kernel(
                _expert_block(ANY_TOKENS),
                ((routed_experts, "_hidden_kernel"), (routed_experts, "_sum_kernel")),
            )
        },
        gap="experts_gap",
    ),
    "choice of experts": Block(
        lambda case: nn.Module(),
        _choice_inputs,
        _exact_choice,
        choice(top_k_softmax_ops),
    ),
    "linear attention": Block(
        _build_linear_attention,
        _linear_attention_inputs,
        _exact_linear_attention,
        linear_attention(NO_TOKENS),
        {
            "one GPU call": Kernel(
                linear_attention(ANY_TOKENS), ((gated_delta_net, "_kernel"),)
            )
        },
        gap="net_gap",
    ),
    "recurrence": Block(
        lambda case: nn.Module(),
        _recurrence_inputs,
        _recurrence(exact_recurrence),
        _recurrence(gated_delta_ops),
        {
            "a SIMD group for a row": Kernel(
                _recurrence(gated_delta.gated_delta_kernel_unpacked),
                ((gated_delta, "_gated_delta_kernel"),),
            ),
            "packed rows": Kernel(
                _recurrence(gated_delta.gated_delta_kernel),
                ((gated_delta, "_gated_delta_kernel_packed"),),
                replaces=_recurrence(gated_delta.gated_delta_kernel_unpacked),
            ),
        },
    ),
}

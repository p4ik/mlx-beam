"""The experts of a mixture, weighted and summed, in two GPU calls.

For blocks whose experts are gated MLPs, down(silu(gate(x)) * up(x)), with a shared
expert of the same form that a sigmoid of the input scales. Step by step these are
some twenty small calls, and a decode step waits for the CPU to queue them. The
first kernel computes the hidden values of the chosen experts and of the shared one,
the second projects them down and adds them up.

Everything is float32; the sum is rounded once, to the type that the steps give. Each
token has SIMD groups of its own, so its values do not depend on the tokens beside it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_beam.mlx_kernels.packed_rows import (
    HEADER,
    LANES,
    ROWS_TOGETHER,
    THREADS_PER_GROUP,
    arrays_of,
    input_width,
    packing_gap,
)

# Above it the steps, which sort the tokens by expert, are faster: a call of 16 tokens
# takes 26.7 ms and in steps 27.3, one of 32 takes 36.2 and 34.9, one of 8 rows with
# 4 tokens 41.7 and 38.7 (2026-12-25, M5 Ultra, 35B-A3B at 4 bit).
MAX_TOKENS = 16

_HIDDEN_SOURCE = """
    // A token's SIMD groups: the routed experts, the shared one, its scale.
    constexpr int ROUTED = TOP_K * HIDDEN / ROWS;
    constexpr int GROUPS = ROUTED + SHARED_HIDDEN / ROWS + 1;
    int lane = thread_index_in_simdgroup;
    size_t token = thread_position_in_grid.x / LANES / GROUPS;
    int group = int(thread_position_in_grid.x / LANES) % GROUPS;
    auto input = x + token * WIDTH;

    float4 gate = 0.0f;
    float4 up = 0.0f;
    if (group < ROUTED) {
        int place = group / (HIDDEN / ROWS);
        size_t row = size_t(chosen[token * TOP_K + place]) * HIDDEN +
            group % (HIDDEN / ROWS) * ROWS;
        for (int piece = lane; piece < WIDTH / 16; piece += LANES) {
            InputPiece v = read_piece(input, piece);
            for (int r = 0; r < ROWS; r++) {
                gate[r] += row_part<GATE_BITS, GATE_GROUP, WIDTH>(
                    gate_w, gate_s, gate_b, row + r, piece, v);
                up[r] += row_part<UP_BITS, UP_GROUP, WIDTH>(
                    up_w, up_s, up_b, row + r, piece, v);
            }
        }
    } else if (group < GROUPS - 1) {
        size_t row = (group - ROUTED) * ROWS;
        for (int piece = lane; piece < WIDTH / 16; piece += LANES) {
            InputPiece v = read_piece(input, piece);
            for (int r = 0; r < ROWS; r++) {
                gate[r] += row_part<SHARED_GATE_BITS, SHARED_GATE_GROUP, WIDTH>(
                    shared_gate_w, shared_gate_s, shared_gate_b, row + r, piece, v);
                up[r] += row_part<SHARED_UP_BITS, SHARED_UP_GROUP, WIDTH>(
                    shared_up_w, shared_up_s, shared_up_b, row + r, piece, v);
            }
        }
    } else {
        for (int piece = lane; piece < WIDTH / 16; piece += LANES) {
            InputPiece v = read_piece(input, piece);
            gate[0] += row_part<SCALE_BITS, SCALE_GROUP, WIDTH>(
                scale_w, scale_s, scale_b, 0, piece, v);
        }
    }
    gate = simd_sum(gate);
    up = simd_sum(up);
    if (lane != 0) {
        return;
    }
    auto out = hidden + token * (GROUPS * ROWS) + group * ROWS;
    float4 open = 1.0f / (1.0f + metal::precise::exp(-gate));
    float4 values = group < GROUPS - 1 ? gate * open * up : open;
    for (int r = 0; r < ROWS; r++) {
        out[r] = values[r];
    }
"""

_SUM_SOURCE = """
    constexpr int LINE = TOP_K * HIDDEN + SHARED_HIDDEN + ROWS;
    int lane = thread_index_in_simdgroup;
    size_t group = thread_position_in_grid.x / LANES;
    size_t token = group / (WIDTH / ROWS);
    size_t first = group % (WIDTH / ROWS) * ROWS;
    auto line = hidden + token * LINE;

    float4 total = 0.0f;
    for (int k = 0; k < TOP_K; k++) {
        size_t row = size_t(chosen[token * TOP_K + k]) * WIDTH + first;
        float4 expert = 0.0f;
        for (int piece = lane; piece < HIDDEN / 16; piece += LANES) {
            InputPiece v = read_piece(line + k * HIDDEN, piece);
            for (int r = 0; r < ROWS; r++) {
                expert[r] += row_part<DOWN_BITS, DOWN_GROUP, HIDDEN>(
                    down_w, down_s, down_b, row + r, piece, v);
            }
        }
        total += weights[token * TOP_K + k] * expert;
    }
    float4 shared = 0.0f;
    for (int piece = lane; piece < SHARED_HIDDEN / 16; piece += LANES) {
        InputPiece v = read_piece(line + TOP_K * HIDDEN, piece);
        for (int r = 0; r < ROWS; r++) {
            shared[r] += row_part<SHARED_DOWN_BITS, SHARED_DOWN_GROUP, SHARED_HIDDEN>(
                shared_down_w, shared_down_s, shared_down_b, first + r, piece, v);
        }
    }
    total = simd_sum(total + line[LINE - ROWS] * shared);
    if (lane == 0) {
        for (int r = 0; r < ROWS; r++) {
            out[token * WIDTH + first + r] = T(total[r]);
        }
    }
"""

_IN_HIDDEN = ("gate", "up", "shared_gate", "shared_up", "scale")
_IN_SUM = ("down", "shared_down")
_NAMES = _IN_HIDDEN + _IN_SUM
_SHARED = ("shared_gate", "shared_up", "shared_down", "scale")


def _inputs_of(names: tuple[str, ...]) -> list[str]:
    return [f"{name}_{part}" for name in names for part in "wsb"]


_hidden_kernel = mx.fast.metal_kernel(
    name="routed_experts_hidden",
    input_names=["x", "chosen", *_inputs_of(_IN_HIDDEN)],
    output_names=["hidden"],
    source=_HIDDEN_SOURCE,
    header=HEADER,
)
_sum_kernel = mx.fast.metal_kernel(
    name="routed_experts_sum",
    input_names=["hidden", "chosen", "weights", *_inputs_of(_IN_SUM)],
    output_names=["out"],
    source=_SUM_SOURCE,
    header=HEADER,
)


def _layers(
    experts: nn.Module, shared: nn.Module, scale: nn.Module
) -> dict[str, nn.Module]:
    return {
        "gate": experts["gate_proj"],
        "up": experts["up_proj"],
        "shared_gate": shared["gate_proj"],
        "shared_up": shared["up_proj"],
        "scale": scale,
        "down": experts["down_proj"],
        "shared_down": shared["down_proj"],
    }


def gap(experts: nn.Module, shared: nn.Module, scale: nn.Module) -> str | None:
    """Why the kernels cannot compute these experts; None: they can."""
    layers = _layers(experts, shared, scale)
    for name, layer in layers.items():
        if reason := packing_gap(layer):
            return f"{name}: {reason}"
        rows = layer["weight"].shape[-2]
        if name != "scale" and rows % ROWS_TOGETHER:
            return f"{name}: {rows} rows, not a multiple of {ROWS_TOGETHER}"
    shapes = {
        name: (*layer["weight"].shape[:-1], input_width(layer))
        for name, layer in layers.items()
    }
    count, hidden, width = shapes["gate"]
    shared_hidden = shapes["shared_gate"][0]
    wanted = {
        "up": (count, hidden, width),
        "down": (count, width, hidden),
        "shared_gate": (shared_hidden, width),
        "shared_up": (shared_hidden, width),
        "shared_down": (width, shared_hidden),
        "scale": (1, width),
    }
    for name, shape in wanted.items():
        if shapes[name] != shape:
            return f"{name}: a shape of {shapes[name]}, not {shape}"
    return None


def _has_gpu() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def takes(x: mx.array) -> bool:
    """Whether this call is one for the kernels: on a GPU, and few tokens."""
    return x.size <= MAX_TOKENS * x.shape[-1] and _has_gpu()


def describe(parts: Iterable[nn.Module]) -> dict[str, Any] | None:
    """For /health: how many blocks of all `parts` run in the kernels, up to how
    many tokens in a call, and why the others do not. None: they have no such
    block. A block tells its `experts_gap`."""
    modules = (m for part in parts for _, m in part.named_modules())
    blocks = [m for m in modules if hasattr(type(m), "experts_gap")]
    if not blocks:
        return None
    reasons = [b.experts_gap if _has_gpu() else "no Metal GPU" for b in blocks]
    return {
        "blocks": len(blocks),
        "in_kernels": reasons.count(None),
        "max_tokens": MAX_TOKENS,
        "in_steps": dict(Counter(r for r in reasons if r is not None)),
    }


@lru_cache
def _templates(
    dtype: mx.Dtype, sizes: tuple[int, ...], packings: tuple[tuple[int, int], ...]
) -> tuple[list, list]:
    """The constants of the two kernels. Kept: a step asks for them in each layer."""
    names = ("LANES", "ROWS", "WIDTH", "HIDDEN", "SHARED_HIDDEN", "TOP_K")
    shape = list(zip(names, (LANES, ROWS_TOGETHER, *sizes), strict=True))
    packing = {}
    for name, (bits, group_size) in zip(_NAMES, packings, strict=True):
        upper = name.upper()
        packing[name] = [(f"{upper}_BITS", bits), (f"{upper}_GROUP", group_size)]
    hidden = [*shape, *(entry for n in _IN_HIDDEN for entry in packing[n])]
    summed = [*shape, *(entry for n in _IN_SUM for entry in packing[n])]
    return hidden, [("T", dtype), *summed]


def routed_experts(
    x: mx.array,
    chosen: mx.array,
    weights: mx.array,
    *,
    experts: nn.Module,
    shared: nn.Module,
    scale: nn.Module,
) -> mx.array:
    """The sum over the `chosen` experts, [..., top_k], by their float32 `weights`,
    plus the shared expert times the sigmoid of `scale(x)`. For layers without a
    `gap`."""
    layers = _layers(experts, shared, scale)
    # A slice of a sort: each kernel would copy it for itself.
    chosen = mx.contiguous(chosen)
    width, top_k = x.shape[-1], chosen.shape[-1]
    hidden = layers["gate"]["weight"].shape[-2]
    shared_hidden = layers["shared_gate"]["weight"].shape[-2]
    line = top_k * hidden + shared_hidden + ROWS_TOGETHER
    tokens = x.size // width
    # As the steps: the routed sum has the type of the input, the shared part the widest
    # of its products.
    dtype = mx.result_type(x, *(layers[n]["scales"] for n in _SHARED))
    of_hidden, of_sum = _templates(
        dtype,
        (width, hidden, shared_hidden, top_k),
        tuple((layers[n].bits, layers[n].group_size) for n in _NAMES),
    )
    (values,) = _hidden_kernel(
        inputs=[x, chosen, *(a for n in _IN_HIDDEN for a in arrays_of(layers[n]))],
        template=of_hidden,
        grid=(tokens * (line // ROWS_TOGETHER) * LANES, 1, 1),
        threadgroup=(THREADS_PER_GROUP, 1, 1),
        output_shapes=[(tokens, line)],
        output_dtypes=[mx.float32],
    )
    arrays = (a for n in _IN_SUM for a in arrays_of(layers[n]))
    (out,) = _sum_kernel(
        inputs=[values, chosen, weights, *arrays],
        template=of_sum,
        grid=(tokens * (width // ROWS_TOGETHER) * LANES, 1, 1),
        threadgroup=(THREADS_PER_GROUP, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[dtype],
    )
    return out

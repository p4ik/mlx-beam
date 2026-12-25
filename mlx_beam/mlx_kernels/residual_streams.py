"""Gated hyper-connections in two GPU calls: the write of a block's output into the
residual streams and the read of the next block's input.

A model with hyper-connections carries several residual streams. A block reads one
mix of them: each stream is RMS-normed and weighted, a low-rank gate over all of
them weighs every value, and the mean is the input. Its output goes into each stream
by a strength of its own. Step by step these are fifteen small calls, twice in a
layer, and a decode step waits for the CPU to queue them. The first kernel writes,
norms and projects down, the second projects up and mixes.

The streams are rounded to their type as they are written, and the read sees what is
written; the rest is float32, the input is rounded once. Each token has SIMD groups
of its own, so its values do not depend on the tokens beside it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn

from mlx_beam.mlx_kernels import fused
from mlx_beam.mlx_kernels.packed_rows import (
    HEADER,
    LANES,
    ROWS_TOGETHER,
    THREADS_PER_GROUP,
    VALUES_TOGETHER,
    arrays_of,
    input_width,
    packing_gap,
)

# Above it the steps are faster: a call of 8 tokens takes 21.5 ms and in steps 23.7,
# one of 16 takes 27.6 and 27.3 (2026-12-25, M5 Ultra, 35B-A3B at 4 bit).
MAX_TOKENS = 8

# STREAM_VALUE(s, i): value i of stream s as the read sees it.
_READ_ONLY = """
#define WRITES 0
#define STREAM_VALUE(s, i) float(values[(s) * WIDTH + (i)])
"""
_WRITE_FIRST = """
#define WRITES 1
#define STREAM_VALUE(s, i) \\
    float(T(float(values[(s) * WIDTH + (i)]) + float(added[i]) * float(share[s])))
"""

_DOWN_SOURCE = """
    // A threadgroup has a SIMD group for each stream. The first ones of a token write
    // the streams, each of the others projects them to four output rows.
    constexpr int VALUES = STREAMS * WIDTH;
    constexpr int PER_UNIT = STREAMS * LANES;
    constexpr int WRITE_UNITS = WRITES ? (VALUES / 16 + PER_UNIT - 1) / PER_UNIT : 0;
    constexpr int UNITS = WRITE_UNITS + DOWN_ROWS / ROWS;
    int lane = thread_index_in_simdgroup;
    int s = simdgroup_index_in_threadgroup;
    size_t token = threadgroup_position_in_grid.x / UNITS;
    int unit = int(threadgroup_position_in_grid.x) % UNITS;
    auto values = streams + token * VALUES;
    threadgroup float4 parts[STREAMS];
    threadgroup float scales[STREAMS];
#if WRITES
    auto added = branch + token * WIDTH;
    auto share = inject + token * STREAMS;
    if (unit < WRITE_UNITS) {
        int piece = (unit * STREAMS + s) * LANES + lane;
        if (piece < VALUES / 16) {
            int to = piece / (WIDTH / 16);
            int first = piece % (WIDTH / 16) * 16;
            for (int i = first; i < first + 16; i++) {
                written[token * VALUES + to * WIDTH + i] = T(STREAM_VALUE(to, i));
            }
        }
        return;
    }
#endif
    int row = (unit - WRITE_UNITS) * ROWS;

    // The part of stream s. It reads the whole stream, so it finds its RMS by itself.
    float4 down = 0.0f;
    float squares = 0.0f;
    for (int piece = lane; piece < WIDTH / 16; piece += LANES) {
        InputPiece v;
        float4 sum = 0.0f;
        for (int j = 0; j < 4; j++) {
            int i = piece * 16 + j * 4;
            float4 x = float4(
                STREAM_VALUE(s, i), STREAM_VALUE(s, i + 1),
                STREAM_VALUE(s, i + 2), STREAM_VALUE(s, i + 3));
            squares += metal::dot(x, x);
            v.values[j] = x * read_four(norm, s * WIDTH + i);
            sum += v.values[j];
        }
        v.sum = sum.x + sum.y + sum.z + sum.w;
        for (int r = 0; r < ROWS; r++) {
            down[r] += row_part<DOWN_BITS, DOWN_GROUP, VALUES>(
                down_w, down_s, down_b, row + r, s * (WIDTH / 16) + piece, v);
        }
    }
    float scale = metal::precise::rsqrt(simd_sum(squares) / WIDTH + eps);
    down = scale * simd_sum(down);
    if (lane == 0) {
        parts[s] = down;
        scales[s] = scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s != 0 || lane != 0) {
        return;
    }
    float4 total = 0.0f;
    for (int n = 0; n < STREAMS; n++) {
        total += parts[n];
    }
    total /= float(STREAMS);
    float4 open = 1.0f / (1.0f + metal::precise::exp(-total));
    auto line = low + token * (LOW_RANK + STREAMS);
    for (int r = 0; r < ROWS; r++) {
        if (row < LOW_RANK) {
            line[row + r] = total[r] * open[r];
        } else {
            strength[token * STREAMS + row - LOW_RANK + r] = 2.0f * open[r];
        }
    }
    if (row == 0) {
        for (int n = 0; n < STREAMS; n++) {
            line[LOW_RANK + n] = scales[n];
        }
    }
"""

_UP_SOURCE = """
    int lane = thread_index_in_simdgroup;
    size_t group = thread_position_in_grid.x / LANES;
    size_t token = group / (WIDTH / ROWS);
    size_t first = group % (WIDTH / ROWS) * ROWS;
    auto line = low + token * (LOW_RANK + STREAMS);
    auto values = streams + token * (STREAMS * WIDTH);

    float4 up[STREAMS];
    for (int s = 0; s < STREAMS; s++) {
        up[s] = 0.0f;
    }
    for (int piece = lane; piece < LOW_RANK / 16; piece += LANES) {
        InputPiece v = read_piece(line, piece);
        for (int s = 0; s < STREAMS; s++) {
            for (int r = 0; r < ROWS; r++) {
                up[s][r] += row_part<UP_BITS, UP_GROUP, LOW_RANK>(
                    up_w, up_s, up_b, s * WIDTH + first + r, piece, v);
            }
        }
    }
    float4 mixed = 0.0f;
    for (int s = 0; s < STREAMS; s++) {
        float4 open = 1.0f / (1.0f + metal::precise::exp(-simd_sum(up[s])));
        size_t at = s * WIDTH + first;
        mixed += open * line[LOW_RANK + s] * read_four(values, at) *
            read_four(norm, at);
    }
    if (lane == 0) {
        for (int r = 0; r < ROWS; r++) {
            out[token * WIDTH + first + r] = T(mixed[r] / float(STREAMS));
        }
    }
"""

_DOWN_INPUTS = ["norm", "eps", "down_w", "down_s", "down_b"]
_read_kernel = mx.fast.metal_kernel(
    name="residual_streams_read",
    input_names=["streams", *_DOWN_INPUTS],
    output_names=["low", "strength"],
    source=_DOWN_SOURCE,
    header=HEADER + _READ_ONLY,
)
_write_and_read_kernel = mx.fast.metal_kernel(
    name="residual_streams_write_and_read",
    input_names=["streams", "branch", "inject", *_DOWN_INPUTS],
    output_names=["low", "strength", "written"],
    source=_DOWN_SOURCE,
    header=HEADER + _WRITE_FIRST,
)
_mix_kernel = mx.fast.metal_kernel(
    name="residual_streams_mix",
    input_names=["streams", "low", "norm", "up_w", "up_s", "up_b"],
    output_names=["out"],
    source=_UP_SOURCE,
    header=HEADER,
)


class Strengths(NamedTuple):
    """How strongly the output of a block goes into each stream."""

    values: mx.array
    # The type that the steps give them; the kernels give float32.
    dtype: mx.Dtype


def gap(norm: mx.array, down: nn.Module, up: nn.Module, streams: int) -> str | None:
    """Why the kernels cannot run the connections with these layers; None: they
    can. `down` projects all streams to the low rank and, in its last rows, to the
    strengths; `up` projects back."""
    for name, layer in (("down", down), ("up", up)):
        if reason := packing_gap(layer):
            return f"{name}: {reason}"
        rows = layer["weight"].shape[-2]
        if rows % ROWS_TOGETHER:
            return f"{name}: {rows} rows, not a multiple of {ROWS_TOGETHER}"
    if streams % ROWS_TOGETHER:
        return f"{streams} streams, not a multiple of {ROWS_TOGETHER}"
    if streams * LANES > fused.MOST_THREADS:
        return f"{streams} streams, more than {fused.MOST_THREADS // LANES}"
    values, low_rank = input_width(down), input_width(up)
    # A group can lie across two streams; the 16 values of a lane cannot.
    if values % (streams * VALUES_TOGETHER):
        width = values / streams
        return f"streams of {width:g} values, not a multiple of {VALUES_TOGETHER}"
    rows = down["weight"].shape[-2], up["weight"].shape[-2]
    if rows not in ((low_rank, values), (low_rank + streams, values)):
        return f"projections to {rows[0]} and {rows[1]} values, streams of {values}"
    if norm.shape != (values,):
        return f"a norm of {norm.size} values, streams of {values}"
    return None


def takes(streams: mx.array) -> bool:
    """Whether this call is one for the kernels: on a GPU, and few tokens."""
    return fused.takes(streams, MAX_TOKENS)


@lru_cache
def _constants(
    dtypes: tuple[mx.Dtype, mx.Dtype], sizes: tuple[int, ...], packings: tuple[int, ...]
) -> tuple[list, list]:
    """The constants of the two kernels. Kept: a step asks for them twice in each
    layer."""
    names = ("LANES", "ROWS", "STREAMS", "WIDTH", "LOW_RANK", "DOWN_ROWS")
    shape = list(zip(names, (LANES, ROWS_TOGETHER, *sizes), strict=True))
    down_bits, down_group, up_bits, up_group = packings
    down = [*shape, ("DOWN_BITS", down_bits), ("DOWN_GROUP", down_group)]
    up = [*shape, ("UP_BITS", up_bits), ("UP_GROUP", up_group)]
    return [("T", dtypes[0]), *down], [("T", dtypes[1]), *up]


@lru_cache
def _scalar(value: float) -> mx.array:
    return mx.array(value, dtype=mx.float32)


def read_streams(
    streams: mx.array,
    write: tuple[mx.array, Strengths] | None = None,
    *,
    norm: mx.array,
    eps: float,
    down: nn.Module,
    up: nn.Module,
    count: int,
) -> tuple[mx.array, mx.array, Strengths | None]:
    """The input of a block from `count` streams, [batch, tokens, count * width]:
    (the input, the streams, the strengths of its output; None where `down` has no
    rows for them). `write` is an output and its strengths that go into the streams
    first. For layers without a `gap`."""
    *lead, values = streams.shape
    width, tokens = values // count, streams.size // values
    down_rows = down["weight"].shape[-2]
    low_rank = input_width(up)
    # The types that the steps give: of the streams, the strengths and the input.
    of_streams = streams.dtype
    if write is not None:
        of_streams = mx.result_type(streams, write[0], write[1].dtype)
    of_strengths = mx.result_type(of_streams, norm, down["scales"])
    of_input = mx.result_type(of_strengths, up["scales"])
    of_down, of_up = _constants(
        (of_streams, of_input),
        (count, width, low_rank, down_rows),
        (down.bits, down.group_size, up.bits, up.group_size),
    )
    # A threadgroup for each four rows, a SIMD group in it for each stream: the
    # streams are read side by side.
    unit, units = count * LANES, down_rows // ROWS_TOGETHER
    shapes = [(tokens, low_rank + count), (*lead, count)]
    types = [mx.float32, mx.float32]
    inputs = [norm, _scalar(eps), *arrays_of(down)]
    if write is None:
        kernel, inputs = _read_kernel, [streams, *inputs]
    else:
        branch, strengths = write
        kernel = _write_and_read_kernel
        inputs = [streams, branch, strengths.values, *inputs]
        # One thread for 16 values of the written streams.
        units += (values // 16 + unit - 1) // unit
        shapes.append(streams.shape)
        types.append(of_streams)
    low, strength, *written = kernel(
        inputs=inputs,
        template=of_down,
        grid=(tokens * units * unit, 1, 1),
        threadgroup=(unit, 1, 1),
        output_shapes=shapes,
        output_dtypes=types,
    )
    if written:
        (streams,) = written
    (out,) = _mix_kernel(
        inputs=[streams, low, norm, *arrays_of(up)],
        template=of_up,
        grid=(tokens * (width // ROWS_TOGETHER) * LANES, 1, 1),
        threadgroup=(THREADS_PER_GROUP, 1, 1),
        output_shapes=[(*lead, width)],
        output_dtypes=[of_input],
    )
    has_strengths = down_rows > low_rank
    return out, streams, Strengths(strength, of_strengths) if has_strengths else None

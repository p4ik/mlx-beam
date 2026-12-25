"""What a gated delta net, the linear attention with a short convolution, does between
its projections, in one GPU call.

The net reads a token as queries, keys and values, runs a causal convolution over the
last few of them, normalizes queries and keys, moves the state of each head by the
gated delta rule, and gates the normed output. Step by step these are sixteen calls,
most of which wait for the one before.

Inside everything is float32, and what the heads give is rounded once, for the
projection back. What stays for the next call is as the steps leave it: the last inputs
of the convolution in the type they have, the state in float32. A block of tokens gives
the bytes of its tokens one by one where the projections do, and what a token gives does
not depend on the other sequences. Decay and change of the state are one multiply-add:
over thousands of tokens it rounds once a token, not twice.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn

from mlx_beam.mlx_kernels import fused
from mlx_beam.mlx_kernels.packed_rows import HEADER, LANES

# Above it the steps are faster: a call of 8 tokens takes 18.5 ms and in steps 19.3,
# one of 16 takes 27.4 and 26.6 (2026-12-25, M5 Ultra, 35B-A3B at 4 bit).
MAX_TOKENS = 8
# The reference adds it to the sum of the squares of a query or a key.
_KEY_EPS = 1e-6

_FUNCTIONS = """
template <typename Value>
inline Value sigmoid_of(Value x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

// Channel `channel` of the causal convolution at token t. `before` are the inputs of
// the tokens ahead of the call; a later token reads those of the call as they will be
// kept, in type Kept. A token that is not valid has none.
template <typename Kept, int TAPS, typename Before, typename Now, typename Taps,
          typename Valid>
inline float convolved(
    Before before, Now now, Taps taps, Valid valid, int channel, int t, int channels) {
    float sum = 0.0f;
    for (int i = 0; i < TAPS; i++) {
        int at = t - (TAPS - 1) + i;
        float value = 0.0f;
        if (at < 0) {
            value = float(before[(at + TAPS - 1) * channels + channel]);
        } else if (at == t) {
            value = float(now[at * channels + channel]);
        } else if (valid[at]) {
            value = float(Kept(now[at * channels + channel]));
        }
        sum += float(taps[channel * TAPS + i]) * value;
    }
    return sum;
}
"""
_SOURCE = """
    constexpr int KEYS = KEY_HEADS * KEY_WIDTH;
    constexpr int VALUES = HEADS * VALUE_WIDTH;
    constexpr int CHANNELS = 2 * KEYS + VALUES;

    // A threadgroup for each head of a sequence, a thread for each row of its state.
    constexpr int SIMDS = VALUE_WIDTH / LANES;
    int head = threadgroup_position_in_grid.x % HEADS;
    size_t sequence = threadgroup_position_in_grid.x / HEADS;
    int key_head = head / (HEADS / KEY_HEADS);
    int j = thread_position_in_threadgroup.x;
    int simd = simdgroup_index_in_threadgroup;
    bool is_first_lane = thread_index_in_simdgroup == 0;
    int tokens = valid_shape[1];

    auto now = inputs + sequence * tokens * CHANNELS;
    auto before = history + sequence * (TAPS - 1) * CHANNELS;
    auto is_valid = valid + sequence * tokens;
    size_t state_row =
        ((sequence * HEADS + head) * VALUE_WIDTH + j) * KEY_WIDTH;
    const device float* old_row = state + state_row;
    device float* new_row = next_state + state_row;

    threadgroup float query[KEY_WIDTH];
    threadgroup float key[KEY_WIDTH];
    threadgroup float2 key_squares[SIMDS];
    threadgroup float value_squares[SIMDS];
    float decay_rate = metal::precise::exp(float(a_log[head]));
    bool has_moved = false;

    for (int t = 0; t < tokens; t++) {
        size_t token = sequence * tokens + t;
        auto out = values + token * VALUES + head * VALUE_WIDTH;
        if (!is_valid[t]) {
            out[j] = T(0);
            continue;
        }
        // The queries and keys of the head, shared by its threads.
        float2 squares = 0.0f;
        for (int c = j; c < KEY_WIDTH; c += VALUE_WIDTH) {
            int channel = key_head * KEY_WIDTH + c;
            float2 pair = float2(
                convolved<Kept, TAPS>(
                    before, now, taps, is_valid, channel, t, CHANNELS),
                convolved<Kept, TAPS>(
                    before, now, taps, is_valid, KEYS + channel, t, CHANNELS));
            pair *= sigmoid_of(pair);
            query[c] = pair.x;
            key[c] = pair.y;
            squares += pair * pair;
        }
        squares = simd_sum(squares);
        if (is_first_lane) {
            key_squares[simd] = squares;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        squares = 0.0f;
        for (int s = 0; s < SIMDS; s++) {
            squares += key_squares[s];
        }
        float2 scale = metal::precise::rsqrt(squares + key_eps);
        scale.x *= metal::precise::rsqrt(float(KEY_WIDTH));

        float value = convolved<Kept, TAPS>(
            before, now, taps, is_valid, 2 * KEYS + head * VALUE_WIDTH + j, t,
            CHANNELS);
        value *= sigmoid_of(value);
        float beta = sigmoid_of(float(betas[token * HEADS + head]));
        float rate = float(decays[token * HEADS + head]) + float(dt_bias[head]);
        float softplus = metal::max(rate, 0.0f) +
            log1p(metal::precise::exp(-metal::abs(rate)));
        float decay = metal::precise::exp(-decay_rate * softplus);

        // The row of the state: what it knows of the value, then its change.
        const device float* row = has_moved ? (const device float*)new_row : old_row;
        float4 sum = 0.0f;
        for (int i = 0; i < KEY_WIDTH; i += 4) {
            sum += read_four(row, i) * read_four(key, i);
        }
        float known = decay * scale.y * (sum.x + sum.y + sum.z + sum.w);
        float change = (value - known) * beta * scale.y;
        sum = 0.0f;
        for (int i = 0; i < KEY_WIDTH; i += 4) {
            float4 next = fma(
                read_four(row, i), float4(decay), change * read_four(key, i));
            for (int n = 0; n < 4; n++) {
                new_row[i + n] = next[n];
            }
            sum += next * read_four(query, i);
        }
        has_moved = true;
        float read = scale.x * (sum.x + sum.y + sum.z + sum.w);

        float square = simd_sum(read * read);
        if (is_first_lane) {
            value_squares[simd] = square;
        }
        // Every thread is done with this token's queries and keys here.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        square = 0.0f;
        for (int s = 0; s < SIMDS; s++) {
            square += value_squares[s];
        }
        float rms = metal::precise::rsqrt(square / VALUE_WIDTH + norm_eps);
        float opening = float(openings[token * VALUES + head * VALUE_WIDTH + j]);
        opening = GATE_IS_SILU ? opening * sigmoid_of(opening) : sigmoid_of(opening);
        out[j] = T(read * rms * float(norm[j]) * opening);
    }
    if (!has_moved) {
        for (int i = 0; i < KEY_WIDTH; i++) {
            new_row[i] = old_row[i];
        }
    }

    // The inputs that the convolution of the next call reads. Heads that share a key
    // head leave its channels to the first of them.
    auto kept = next_history + sequence * (TAPS - 1) * CHANNELS;
    int own = 2 * KEYS + head * VALUE_WIDTH + j;
    bool has_keys = head % (HEADS / KEY_HEADS) == 0;
    for (int i = 0; i < TAPS - 1; i++) {
        int at = counts[sequence] + i;
        int in_call = at - (TAPS - 1);
        for (int c = j - VALUE_WIDTH; c < (has_keys ? 2 * KEY_WIDTH : 0);
             c += VALUE_WIDTH) {
            // First the thread's value, then its queries and keys.
            int channel = c < 0 ? own
                : c < KEY_WIDTH ? key_head * KEY_WIDTH + c
                : KEYS + key_head * KEY_WIDTH + c - KEY_WIDTH;
            Kept input = Kept(0);
            if (in_call < 0) {
                input = Kept(before[at * CHANNELS + channel]);
            } else if (is_valid[in_call]) {
                input = Kept(now[in_call * CHANNELS + channel]);
            }
            kept[i * CHANNELS + channel] = input;
        }
    }
"""

_kernel = mx.fast.metal_kernel(
    name="gated_delta_net",
    input_names=[
        "inputs",
        "openings",
        "betas",
        "decays",
        "history",
        "state",
        "valid",
        "counts",
        "taps",
        "a_log",
        "dt_bias",
        "norm",
        "key_eps",
        "norm_eps",
    ],
    output_names=["values", "next_history", "next_state"],
    source=_SOURCE,
    header=HEADER + _FUNCTIONS,
)


class Net(NamedTuple):
    """The parts of a gated delta net. The projections give the inputs of the
    convolution, queries, keys and values in this order, the output gate and, for each
    head, beta and the decay; `back` projects the heads' outputs."""

    qkv: nn.Module
    gate: nn.Module
    beta: nn.Module
    decay: nn.Module
    back: nn.Module
    taps: mx.array  # [channels, taps, 1]
    a_log: mx.array
    dt_bias: mx.array
    norm: mx.array
    norm_eps: float
    is_gate_silu: bool
    key_heads: int
    key_width: int
    heads: int
    value_width: int


class Step(NamedTuple):
    """What a call gives: the output, the last inputs of the convolution and the
    state for the next one, and `replay`: both of them after only so many tokens of
    each sequence, [batch] counts."""

    out: mx.array
    history: mx.array
    state: mx.array
    replay: Callable[[mx.array], tuple[mx.array, mx.array]]


def gap(net: Net) -> str | None:
    """Why the kernel cannot run a net; None: it can."""
    widths = net.value_width, net.key_width
    if min(widths) < 1 or widths[0] % LANES or widths[1] % 4:
        return "heads of {} x {}".format(*widths)
    if net.value_width > fused.MOST_THREADS:
        return f"heads of {net.value_width} values, more than {fused.MOST_THREADS}"
    # Each key head serves the same number of heads.
    if min(net.heads, net.key_heads) < 1 or net.heads % net.key_heads:
        return f"{net.heads} heads, not a multiple of {net.key_heads} key heads"
    if net.taps.ndim != 3 or net.taps.shape[2] != 1:
        return f"a convolution of shape {net.taps.shape}"
    channels, taps, _ = net.taps.shape
    wanted = 2 * net.key_heads * net.key_width + net.heads * net.value_width
    if channels != wanted:
        return f"a convolution of {channels} channels, not {wanted}"
    if taps < 2:
        return "a convolution that reads no earlier token"
    lengths = {
        "norm": (net.norm, net.value_width),
        "a_log": (net.a_log, net.heads),
        "dt_bias": (net.dt_bias, net.heads),
    }
    for name, (weight, length) in lengths.items():
        if weight.shape != (length,):
            return f"{name} of another length"
    outputs = {
        "qkv": channels,
        "gate": net.heads * net.value_width,
        "beta": net.heads,
        "decay": net.heads,
    }
    for name, width in outputs.items():
        weight = getattr(net, name).get("weight")
        # A layer around another one has no weight of its own.
        if weight is not None and weight.shape[-2] != width:
            return f"{name}: {weight.shape[-2]} values, not {width}"
    return None


def takes(x: mx.array) -> bool:
    """Whether this call is one for the kernel: on a GPU, and few tokens."""
    return fused.takes(x, MAX_TOKENS)


@lru_cache
def _scalar(value: float) -> mx.array:
    return mx.array(value, dtype=mx.float32)


def gated_delta_net(
    net: Net,
    x: mx.array,
    *,
    history: mx.array | None,
    state: mx.array | None,
    valid: mx.array | None,
    lengths: mx.array | None,
) -> Step:
    """Runs `net` over x, [batch, tokens, width], from the caches of the call before,
    None for a first one. `valid`, [batch, tokens]: False for padding, which moves
    nothing. `lengths`: the tokens of each row where padding stands on its right. For
    nets without a `gap`."""
    batch, tokens, _ = x.shape
    channels, taps = net.taps.shape[:2]
    projected = [net.qkv(x), net.gate(x), net.beta(x), net.decay(x)]
    # The types that the steps give: of the inputs that are kept and of the output.
    kept = projected[0].dtype
    if history is not None:
        kept = mx.result_type(history, kept)
    dtype = mx.result_type(kept, net.taps)
    if history is None:
        history = mx.zeros((batch, taps - 1, channels), kept)
    if state is None:
        shape = (batch, net.heads, net.value_width, net.key_width)
        state = mx.zeros(shape, mx.float32)
    if valid is None:
        valid = mx.ones((batch, tokens), mx.bool_)

    def recur(is_run: mx.array, counts: mx.array) -> list[mx.array]:
        return _kernel(
            inputs=[
                *projected,
                history,
                state,
                is_run,
                counts,
                net.taps,
                net.a_log,
                net.dt_bias,
                net.norm,
                _scalar(_KEY_EPS),
                _scalar(net.norm_eps),
            ],
            template=[
                ("T", dtype),
                ("Kept", kept),
                ("LANES", LANES),
                ("KEY_HEADS", net.key_heads),
                ("KEY_WIDTH", net.key_width),
                ("HEADS", net.heads),
                ("VALUE_WIDTH", net.value_width),
                ("TAPS", taps),
                ("GATE_IS_SILU", net.is_gate_silu),
            ],
            grid=(batch * net.heads * net.value_width, 1, 1),
            threadgroup=(net.value_width, 1, 1),
            output_shapes=[projected[1].shape, history.shape, state.shape],
            output_dtypes=[dtype, kept, mx.float32],
        )

    def within(counts: mx.array) -> mx.array:
        return mx.clip(counts, 0, tokens).astype(mx.int32)

    def replay(counts: mx.array) -> tuple[mx.array, mx.array]:
        counts = within(counts)
        is_kept = mx.arange(tokens) < counts[:, None]
        _, kept_history, kept_state = recur(valid & is_kept, counts)
        return kept_history, kept_state

    whole = mx.full((batch,), tokens, mx.int32)
    counts = whole if lengths is None else within(lengths)
    values, next_history, next_state = recur(valid, counts)
    return Step(net.back(values), next_history, next_state, replay)

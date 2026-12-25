"""Rows of packed (affine-quantized) matrices in Metal kernels of our own.

A kernel computes a few output rows in one SIMD group. Each of the 32 lanes takes
16 values of the input at a time and all output rows read them, so the input is
converted once. All arithmetic is float32.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

LANES = 32
# The output rows of one SIMD group; the kernels write them as one float4.
ROWS_TOGETHER = 4
# Two SIMD groups, as in MLX's own quantized vector product (placeholder).
THREADS_PER_GROUP = 64

# The input values of a lane, which share a scale and a bias.
VALUES_TOGETHER = 16
_FLOATS = (mx.bfloat16, mx.float16, mx.float32)

HEADER = """
// The 16 input values of a lane, and their sum for the biases.
struct InputPiece {
    float4 values[4];
    float sum;
};

template <typename Input>
inline float4 read_four(Input x, size_t i) {
    return float4(float(x[i]), float(x[i + 1]), float(x[i + 2]), float(x[i + 3]));
}

template <typename Input>
inline InputPiece read_piece(Input x, int piece) {
    InputPiece out;
    float4 sum = 0.0f;
    for (int j = 0; j < 4; j++) {
        out.values[j] = read_four(x, piece * 16 + j * 4);
        sum += out.values[j];
    }
    out.sum = sum.x + sum.y + sum.z + sum.w;
    return out;
}

// Four integers of a packed row, a stream of bits that starts at the lowest bit
// of its first word.
template <int BITS, typename Words>
inline float4 unpack_four(Words row, int first) {
    constexpr uint MASK = (1u << BITS) - 1u;
    int bit = first * BITS;
    if (8 % BITS == 0) {  // the four lie in one word
        uint word = row[bit / 32] >> uint(bit % 32);
        return float4((uint4(word) >> (uint4(0, 1, 2, 3) * uint(BITS))) & MASK);
    }
    float4 out;
    for (int i = 0; i < 4; i++, bit += BITS) {
        uint shift = uint(bit % 32);
        uint value = row[bit / 32] >> shift;
        if (shift + uint(BITS) > 32u) {
            value |= row[bit / 32 + 1] << (32u - shift);
        }
        out[i] = float(value & MASK);
    }
    return out;
}

// The part of one output row that comes from a lane's 16 input values.
template <int BITS, int GROUP_SIZE, int WIDTH, typename Words, typename Scales>
inline float row_part(
    Words weight, Scales scales, Scales biases, size_t row, int piece,
    thread const InputPiece& x) {
    auto words = weight + row * (WIDTH * BITS / 32);
    float4 sum = 0.0f;
    for (int j = 0; j < 4; j++) {
        sum += unpack_four<BITS>(words, piece * 16 + j * 4) * x.values[j];
    }
    size_t group = row * (WIDTH / GROUP_SIZE) + piece * 16 / GROUP_SIZE;
    return float(scales[group]) * (sum.x + sum.y + sum.z + sum.w) +
        float(biases[group]) * x.sum;
}
"""


def arrays_of(layer: nn.Module) -> list[mx.array]:
    return [layer["weight"], layer["scales"], layer["biases"]]


def input_width(layer: nn.Module) -> int:
    """How many values a packed layer reads."""
    return layer["scales"].shape[-1] * layer.group_size


def packing_gap(layer: nn.Module) -> str | None:
    """Why `row_part` cannot read the weights of a layer; None: it can."""
    if "scales" not in layer:
        return "the weights are not packed"
    if layer.mode != "affine":
        return f"the packing is {layer.mode}"
    if layer.group_size % VALUES_TOGETHER:
        return f"groups of {layer.group_size}, not a multiple of {VALUES_TOGETHER}"
    if not 2 <= layer.bits <= 8:
        return f"{layer.bits} bits, not 2 to 8"
    if "bias" in layer:
        return "a bias is added"
    if layer.get("biases") is None:
        return "no biases"
    kinds = [str(layer[n].dtype).rsplit(".", 1)[-1] for n in ("scales", "biases")]
    if layer["scales"].dtype not in _FLOATS:
        return f"scales in {kinds[0]}"
    if kinds[0] != kinds[1]:
        return "scales in {}, biases in {}".format(*kinds)
    # The kernels find the words of a row and its groups by these sizes.
    weight, words = layer["weight"], input_width(layer) * layer.bits / 32
    if weight.dtype != mx.uint32:
        return f"words in {str(weight.dtype).rsplit('.', 1)[-1]}, not uint32"
    if weight.shape[-1] != words:
        return f"{weight.shape[-1]} words in a row, not {words:g}"
    groups = (*weight.shape[:-1], layer["scales"].shape[-1])
    if not layer["scales"].shape == layer["biases"].shape == groups:
        return "scales and biases for other rows"
    return None

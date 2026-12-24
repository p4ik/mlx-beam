"""A checkpoint that another tool quantized: the load takes the packed weights
over as they are where MLX has the format, and packs AWQ and GPTQ anew."""

import json

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from mlx_beam._vendor.mlx_lm.models import llama
from mlx_beam._vendor.mlx_lm.utils import load_model
from tests.test_quantized_kv import TINY_LLAMA

NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
MXFP4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
MXFP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
COMPRESSED = {"quant_method": "compressed-tensors"}


@pytest.mark.parametrize(
    "stated, mlx",
    [
        ({**COMPRESSED, "format": "nvfp4-pack-quantized"}, NVFP4),
        ({**COMPRESSED, "format": "mxfp4-pack-quantized"}, MXFP4),
        ({"quant_method": "mxfp4"}, MXFP4),
        ({"quant_method": "mxfp8"}, MXFP8),
        (
            {
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [32, 32],
            },
            MXFP8,
        ),
        ({"quant_method": "modelopt", "quant_algo": "NVFP4"}, NVFP4),
        (
            {"quant_method": "modelopt", "quantization": {"quant_algo": "NVFP4"}},
            NVFP4,
        ),
    ],
)
@pytest.mark.parametrize("place", ["config", "text_config", "file"])
def test_the_packed_weights_are_the_model_s(tmp_path, stated, mlx, place):
    model = llama.Model(llama.ModelArgs.from_dict(TINY_LLAMA))
    nn.quantize(model, **mlx)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = dict(TINY_LLAMA)
    if place == "config":
        config["quantization_config"] = stated
    elif place == "text_config":
        config["text_config"] = {"quantization_config": stated}
    else:
        (tmp_path / "hf_quant_config.json").write_text(json.dumps(stated))
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded, config = load_model(tmp_path)
    assert config["quantization"] == mlx
    others = dict(tree_flatten(loaded.parameters()))
    assert weights.keys() == others.keys()
    assert all(mx.array_equal(w, others[k]).item() for k, w in weights.items())


# The place of each of eight codes in a word of AutoAWQ, in fours of bits. The load
# reads what calls itself GPTQ the same way.
PLACES = mx.array([0, 4, 1, 5, 2, 6, 3, 7], mx.uint32) * 4
POWERS = mx.array([1 / 16, 1 / 32, 1 / 64, 1 / 128])


def words(codes):
    """The codes (rows, columns) as AutoAWQ packs them, eight to a word."""
    eights = codes.astype(mx.uint32).reshape(codes.shape[0], -1, 8)
    return (eights << PLACES).sum(axis=-1).astype(mx.uint32)


@pytest.mark.parametrize(
    "method, group_size, with_zeros",
    [("awq", None, True), ("gptq", 64, False)],
)
def test_awq_and_gptq_weights_keep_their_values(
    tmp_path, method, group_size, with_zeros
):
    """A value is `(code - zero) * scale`; without zeros the zero is 8, and without
    a group size the group is 128."""
    config = {**TINY_LLAMA, "hidden_size": 128, "intermediate_size": 256}
    model = llama.Model(llama.ModelArgs.from_dict(config))
    group = group_size or 128
    mx.random.seed(0)
    weights, values = {}, {}
    for name, weight in tree_flatten(model.parameters()):
        path = name.removesuffix(".weight")
        if not isinstance(dict(model.named_modules())[path], nn.Linear):
            weights[name] = weight.astype(mx.float16)
            continue
        width, length = weight.shape
        codes = mx.random.randint(0, 16, (length, width))
        zeros = mx.random.randint(0, 16, (length // group, width))
        # Powers of two: every product is exact. From a table, because not every GPU
        # raises to a power exactly.
        scales = POWERS[mx.random.randint(0, 4, zeros.shape)]
        weights[f"{path}.qweight"] = words(codes)
        weights[f"{path}.scales"] = scales.astype(mx.float16)
        if with_zeros:
            weights[f"{path}.qzeros"] = words(zeros)
        else:
            zeros = mx.full(zeros.shape, 8)
        spread = [mx.repeat(a, group, axis=0) for a in (zeros, scales)]
        values[path] = ((codes - spread[0]) * spread[1]).T
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    stated = {"quant_method": method, "bits": 4}
    if group_size:
        stated["group_size"] = group_size
    config["quantization_config"] = stated
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded, config = load_model(tmp_path)
    assert config["quantization"] == {"group_size": group, "bits": 4}
    layers = dict(loaded.named_modules())
    assert len(values) == 7 * TINY_LLAMA["num_hidden_layers"]
    for path, expected in values.items():
        layer = layers[path]
        read = mx.dequantize(
            layer.weight, layer.scales, layer.biases, layer.group_size, layer.bits
        )
        assert mx.array_equal(read.astype(mx.float32), expected).item(), path


def test_a_packed_tensor_without_its_scales_is_named(tmp_path):
    name = "model.layers.0.mlp.up_proj"
    weights = {f"{name}.qweight": mx.zeros((8, 8), mx.uint32)}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    stated = {"quantization_config": {"quant_method": "awq", "bits": 4}}
    (tmp_path / "config.json").write_text(json.dumps({**TINY_LLAMA, **stated}))
    with pytest.raises(ValueError, match=f"{name}.qweight has no {name}.scales"):
        load_model(tmp_path)

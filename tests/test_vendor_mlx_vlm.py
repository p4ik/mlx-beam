"""The vendored mlx-vlm kernels: the pin the tree names, what the engine
reaches of the verifier, and the block kernel against single-row calls."""

import ast
import tomllib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_beam._vendor import mlx_vlm as vendored
from mlx_beam._vendor.mlx_vlm import quantized_verifier
from mlx_beam.engine import exact

ROOT = Path(__file__).resolve().parent.parent
TREE = Path(vendored.__file__).parent


def test_the_package_names_the_version_the_vendor_tool_compares_with():
    parts = tomllib.loads((ROOT / "tools" / "vendor.toml").read_text())["parts"]
    kernels, towers = parts["mlx-vlm"], parts["mlx-vlm-vision"]
    assert vendored.UPSTREAM_VERSION == kernels["version"] == towers["version"]
    # One upstream, two parts: they move together.
    assert (kernels["repo"], kernels["commit"]) == (towers["repo"], towers["commit"])


def functions_that_import_outside(file: Path) -> dict[str, list[str]]:
    """Module-level functions of `file` that import a sibling the tree
    does not carry, with the sibling's name."""
    out = {}
    for func in ast.parse(file.read_text()).body:
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if not (file.parent / f"{node.module}.py").is_file():
                    out.setdefault(func.name, []).append(node.module)
    return out


def reached_from(file: Path, names: set[str]) -> set[str]:
    """`names` and every module-level function of `file` they call, directly
    or through another."""
    bodies = {
        f.name: {n.id for n in ast.walk(f) if isinstance(n, ast.Name)}
        for f in ast.parse(file.read_text()).body
        if isinstance(f, ast.FunctionDef)
    }
    seen, todo = set(), set(names)
    while todo:
        name = todo.pop()
        seen.add(name)
        todo |= (bodies.get(name, set()) & set(bodies)) - seen
    return seen


def test_the_engine_reaches_no_function_that_needs_a_file_the_tree_lacks():
    """Upstream's `exact_quantized_linear` loads `quantized.py` when it gets
    a block; that file is not vendored. What the engine calls must not lead
    there, and a new such import must show up here."""
    verifier = TREE / "quantized_verifier.py"
    outside = functions_that_import_outside(verifier)
    assert outside == {"exact_quantized_linear": ["quantized"]}
    used = {
        alias.name
        for node in ast.walk(ast.parse(Path(exact.__file__).read_text()))
        if isinstance(node, ast.ImportFrom)
        and node.module == "mlx_beam._vendor.mlx_vlm.quantized_verifier"
        for alias in node.names
    }
    assert used == {
        "_exact_time_batch",
        "optimized_affine_linear",
        "supports_quantization",
    }
    assert reached_from(verifier, used) & set(outside) == set()


def packed_linear(dtype, bits: int, group: int, wide: int = 512, rows: int = 64):
    """A QuantizedLinear the block kernel serves: scales and biases in a
    16-bit float type, the input a multiple of 512 wide, the rows of 8."""
    mx.random.seed(bits * 100 + group)
    plain = nn.Linear(wide, rows, bias=False)
    plain.set_dtype(dtype)
    packed = nn.QuantizedLinear.from_linear(plain, group_size=group, bits=bits)
    mx.eval(packed.parameters())
    return packed


def block_input(dtype, width: int, seed: int, scale: float, wide: int = 512):
    x = np.random.RandomState(1000 * width + seed).randn(1, width, wide) * scale
    return mx.array(x.astype(np.float32)).astype(dtype)


@pytest.mark.exactness
@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="the Metal kernels")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["f16", "bf16"])
@pytest.mark.parametrize("bits", [4, 5, 8])
def test_the_block_kernel_gives_the_bytes_of_single_row_calls(dtype, bits):
    """What the `kernels` verify rests on, at the kernel itself: a block of
    T rows through `optimized_affine_linear` against T calls of the layer.
    Widths 2 to 12 take the kernel's three forms (plain; from 6 rows on at
    4 bit one row per group, from 9 on tiled)."""
    differing = []
    for group in (32, 64):
        layer = packed_linear(dtype, bits, group)
        for width in (2, 3, 5, 6, 8, 9, 12):
            for seed, scale in enumerate((0.05, 1.0, 30.0)):
                x = block_input(dtype, width, seed, scale)
                block = quantized_verifier.optimized_affine_linear(layer, x)
                assert block is not None
                rows = mx.concatenate(
                    [layer(mx.contiguous(x[:, t : t + 1])) for t in range(width)],
                    axis=1,
                )
                if not mx.array_equal(block, rows).item():
                    differing.append((group, width, scale))
    assert differing == []


@pytest.mark.exactness
@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="the Metal kernels")
@pytest.mark.parametrize("batch", [1, 3], ids=["one-row", "three-rows"])
def test_an_exact_forward_projects_a_block_through_the_kernel_bit_equal(
    batch, monkeypatch
):
    """The engine's subclass inside `exact_forward()`: the block takes the
    kernel and equals the single rows, for one row and for a batch. The
    per-position fallback gives the same rows by construction, so the test
    watches which path ran."""
    layer = packed_linear(mx.bfloat16, 4, 64)
    layer.__class__ = exact.ExactQuantizedLinear
    x = mx.concatenate(
        [block_input(mx.bfloat16, 4, seed, 1.0) for seed in range(batch)], axis=0
    )
    rows = mx.concatenate(
        [
            mx.concatenate([layer(x[b : b + 1, t : t + 1]) for t in range(4)], axis=1)
            for b in range(batch)
        ],
        axis=0,
    )
    kernel, fallback = [], []
    real_kernel, real_fallback = exact.optimized_affine_linear, exact._exact_time_batch

    def through_kernel(linear, block):
        kernel.append(real_kernel(linear, block))
        return kernel[-1]

    def per_position(linear, block):
        fallback.append(block.shape)
        return real_fallback(linear, block)

    monkeypatch.setattr(exact, "optimized_affine_linear", through_kernel)
    monkeypatch.setattr(exact, "_exact_time_batch", per_position)
    with exact.exact_forward():
        block = layer(x)
    assert fallback == []
    assert len(kernel) == 1 and kernel[0] is block
    assert mx.array_equal(block, rows).item()

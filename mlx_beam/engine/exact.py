"""The exact verify: a block of T rows through the model gives the bytes T
single-row forwards would give.

On Metal the quantized matmul sums in a different order from two rows on,
so the block verify of the speculative path can differ from plain decoding
by a rounding - enough to flip a bf16 tie (measured 2026-09-25). Three ways
around it, all switched on per forward with `exact_forward()`:

* every module of the model that multiplies by weights of its own gets a
  subclass from here swapped in (the instance keeps its weights; the class is
  ours, not a patch of mlx's). Inside an exact forward a `QuantizedLinear`
  projects through the vendored mlx-vlm kernel that keeps single-row
  arithmetic for a block; where that kernel does not apply (shape, dtype, no
  Metal), and for all others - weights that are not packed, routers, blocks
  of experts, embeddings that are the output projection too - each token
  takes the native call of a step, which is exact by construction;
* the vendored attention takes one query at a time over the keys that its
  step has (the hook in `layers/attention.py`): the sum depends on the
  number of keys, and with quantized KV on the width too;
* a block takes our fused kernels where its tokens one by one do, however
  long it is (`mlx_kernels/fused.py`).

The engine does not measure at start whether the result is bit-equal to
single forwards on this machine; the tests hold the kernels to it. A model
whose attention has a sparse path that the switch does not reach, or a
latent that all heads share, is refused (`kernels_gap`), and so is one with
weights that no class from here covers (`modules_gap`) or with states that a
block takes in another way than its tokens one by one (`states_gap`).
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_beam._vendor.mlx_lm.layers.moe import SwitchGLU, SwitchMLP
from mlx_beam._vendor.mlx_lm.models.cache import (
    CacheList,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_beam._vendor.mlx_vlm.quantized_verifier import optimized_affine_linear
from mlx_beam.engine.layout import text_model
from mlx_beam.mlx_kernels import (
    fused,
    gated_delta_net,
    residual_streams,
    routed_experts,
)
from mlx_beam.mlx_kernels.fused import AS_SINGLE_TOKENS


@contextmanager
def exact_forward() -> Iterator[None]:
    """Every projection, attention and fused kernel inside runs in its exact form, in
    this thread alone."""
    token = AS_SINGLE_TOKENS.set(True)
    try:
        yield
    finally:
        AS_SINGLE_TOKENS.reset(token)


def _token_axis(x: mx.array) -> int | None:
    """The axis of a block's tokens where a call in an exact forward has several:
    [1, tokens, ...], or the tokens as rows. None: the stock call is the one of a
    step."""
    if not AS_SINGLE_TOKENS.get() or not mx.issubdtype(x.dtype, mx.floating):
        return None
    if x.ndim < 2:
        return None
    axis = 0 if x.ndim < 3 else 1
    return axis if x.shape[axis] > 1 else None


def _token_by_token(call: Callable, axis: int, *blocks: mx.array) -> Any:
    """What `call` gives for each token alone, side by side: an array, or a tuple or
    list of them."""
    steps = zip(
        *([mx.contiguous(t) for t in mx.split(b, b.shape[axis], axis)] for b in blocks),
        strict=True,
    )
    parts = [call(*step) for step in steps]
    if isinstance(parts[0], (tuple, list)):
        groups = zip(*parts, strict=True)
        return type(parts[0])(mx.concatenate(list(g), axis) for g in groups)
    return mx.concatenate(parts, axis)


def _exact_by_token(stock: type, method: str = "__call__") -> type:
    """A subclass of `stock` whose `method` takes the tokens of a block one at a time
    inside `exact_forward()`, which is exact by construction."""
    of_stock = getattr(stock, method)

    def one_by_one(self: nn.Module, *blocks: mx.array) -> Any:
        axis = _token_axis(blocks[0])
        if axis is None:
            return of_stock(self, *blocks)
        return _token_by_token(partial(of_stock, self), axis, *blocks)

    return type(f"Exact{stock.__name__}", (stock,), {method: one_by_one})


class ExactQuantizedLinear(nn.QuantizedLinear):
    """A QuantizedLinear that, inside `exact_forward()`, projects a block of
    T > 1 rows the way T single rows would be projected."""

    def __call__(self, x: mx.array) -> mx.array:
        axis = _token_axis(x)
        if axis is None:
            return super().__call__(x)
        # The mlx-vlm kernel: single-row qmv arithmetic for a whole block
        # (affine 4/5/8 bit, K % 512, N % 8, on Metal). None where it does
        # not apply - then one native call per position.
        out = optimized_affine_linear(self, x)
        return _token_by_token(super().__call__, axis, x) if out is None else out


# The class of each module that an exact forward needs, by its own class. The experts
# are taken whole: from 64 picks on they sort the tokens of a call.
_EXACT: dict[type, type] = {
    nn.QuantizedLinear: ExactQuantizedLinear,
    nn.Linear: _exact_by_token(nn.Linear),
    SwitchGLU: _exact_by_token(SwitchGLU),
    SwitchMLP: _exact_by_token(SwitchMLP),
}
_EXPERTS = (SwitchGLU, SwitchMLP)


def _matrices(module: nn.Module) -> list[str]:
    """The names of the module's own weights with two axes and more. As in mlx, a name
    with a leading underscore is no weight: a layer can keep an input there."""
    return [
        k
        for k, v in module.items()
        if isinstance(v, mx.array) and v.ndim > 1 and not k.startswith("_")
    ]


def _exact_class(module: nn.Module) -> type | None:
    """The exact class of a module that multiplies by weights of its own, token by
    token: a projection, a router, an embedding whose weights are the output
    projection too. None: it does not, or has it already."""
    stock = type(module)
    if stock in _EXACT or stock in _EXACT.values():
        return _EXACT.get(stock)
    matrices = set(_matrices(module))
    is_product = "weight" in matrices and matrices <= {"weight", "scales", "biases"}
    is_projection = is_product and module["weight"].ndim == 2 and not module.children()
    if not is_projection and not isinstance(module, _EXPERTS):
        return None
    method = "as_linear" if hasattr(stock, "as_linear") else "__call__"
    # A class is callable itself, so `hasattr` would find a `__call__` in each.
    if not any(method in vars(base) for base in stock.__mro__):
        return None
    return _EXACT.setdefault(stock, _exact_by_token(stock, method))


# The models an engine serves under `on`, by id: the engine that swapped
# the classes takes them back at its end, so a second engine would lose them.
_CLAIMED: dict[int, weakref.ref] = {}


def claim(model) -> None:
    """Mark the model as served under `on`; refuse a second engine on
    the same object (a wrapper and its text model are two)."""
    held = _CLAIMED.get(id(model))
    if held is not None and held() is model:
        raise RuntimeError(
            "--exact-verify on: another engine serves this model with it; "
            "stop it first"
        )
    _CLAIMED[id(model)] = weakref.ref(model)


def release(model) -> None:
    """End the claim of the engine that served the model."""
    _CLAIMED.pop(id(model), None)


def install(model) -> list:
    """Swap the model's projections for the exact subclasses.
    Returns the modules it swapped; one swapped before is not among them."""
    swapped = []
    for _, module in model.named_modules():
        if exact := _exact_class(module):
            module.__class__ = exact
            swapped.append(module)
    return swapped


def stock_projections(model) -> int:
    """How many of the model's projections are not exact classes."""
    return sum(_exact_class(m) is not None for _, m in model.named_modules())


def counts(model) -> dict:
    """How many of the model's projections, blocks of experts and embeddings are exact
    classes now, for /health."""
    exact = [m for _, m in model.named_modules() if type(m) in _EXACT.values()]
    experts = sum(isinstance(m, _EXPERTS) for m in exact)
    embeddings = sum(hasattr(m, "as_linear") for m in exact)
    return {
        "linear": len(exact) - experts - embeddings,
        "switch": experts,
        "embedding": embeddings,
    }


# What only the configuration of a sparse attention has: the flags that turn it on
# (1 in config.json does too), and the sizes of one that picks keys by blocks.
SPARSE_FLAGS = (
    "sparse_prefill",
    "sparse_attention",
    "index_block_size",
    "candidate_topk_blocks",
)


def kernels_gap(args) -> str | None:
    """Why the exact kernels do not cover a model built from these
    configuration args (a wrapper's text args under `.text`), or None."""
    args = getattr(args, "text", args)
    for flag in SPARSE_FLAGS:
        # `sparse_by_token` is of the class: its sparse path reads the switch.
        if getattr(args, flag, None) and not getattr(args, "sparse_by_token", False):
            return (
                f"its attention takes a sparse path ({flag}) from a context "
                "length on, which the exact kernels do not reach"
            )
    if getattr(args, "attn_logit_softcapping", None):
        return (
            "its attention caps its scores in a computation of its own, which the "
            "exact kernels do not reach"
        )
    # `caches_latent` is of the class: only one that expands the latent for each
    # head before the cache says that it does not hold it.
    if getattr(args, "kv_lora_rank", None) and getattr(args, "caches_latent", True):
        return (
            "all heads of its attention read one latent (MLA), a block in another "
            "way than one token, which the exact kernels do not reach"
        )
    return None


def modules_gap(model: nn.Module) -> str | None:
    """The first module of the model that multiplies by weights of its own and has no
    exact class, with the reason, or None."""
    blocks = [m for _, m in model.named_modules() if isinstance(m, _EXPERTS)]
    in_experts = {id(m) for block in blocks for _, m in block.named_modules()}
    for name, module in model.named_modules():
        # A convolution runs over the tokens; the tests hold it to single steps.
        if id(module) in in_experts or isinstance(module, nn.Conv1d):
            continue
        is_exact = type(module) in _EXACT.values() or _exact_class(module)
        if _matrices(module) and not is_exact:
            return (
                f"{name} ({type(module).__name__}) multiplies by its weights in a way "
                "that the exact forward does not reach"
            )
    return None


def _has_window(cache: Any) -> bool:
    if isinstance(cache, CacheList):
        return any(map(_has_window, cache.caches))
    return isinstance(cache, RotatingKVCache)


def states_gap(model: nn.Module) -> str | None:
    """Why a block takes the states of this model in another way than its tokens one by
    one, or None."""
    for name, module in model.named_modules():
        # The weights of a state-space layer; a gated delta net has no `D`.
        if "A_log" in module and "D" in module:
            return (
                f"{name} ({type(module).__name__}) computes a block in closed form and "
                "a single token in a kernel"
            )
    if any(map(_has_window, make_prompt_cache(model))):
        return (
            "its attention has a sliding window, which gives a block its keys in "
            "another order than single tokens"
        )
    return None


def coverage_gap(model: nn.Module) -> str | None:
    """Why an exact forward cannot give the bytes of single steps for this model, or
    None. `kernels_gap` tells a part of it before the load."""
    owner, inner, args = text_model(model)
    parts = [p for p in (inner, owner.get("lm_head")) if isinstance(p, nn.Module)]
    gaps = [kernels_gap(args), *map(modules_gap, parts), states_gap(model)]
    return next(filter(None, gaps), None)


def fused_blocks(parts: list[nn.Module]) -> dict[str, dict | None]:
    """Which blocks of `parts` can run in fused kernels of ours, by kind; None: they
    have no such block."""
    return {
        kind: fused.describe(parts, gap, module.MAX_TOKENS)
        for kind, gap, module in (
            ("routed_experts", "experts_gap", routed_experts),
            ("residual_streams", "streams_gap", residual_streams),
            ("gated_delta_net", "net_gap", gated_delta_net),
        )
    }


def uninstall(swapped: list) -> None:
    """Swap back the modules one `install` swapped."""
    # A model is a dict: iterated, it gives names and swaps nothing back.
    if not isinstance(swapped, list):
        raise TypeError("exact.uninstall takes the list that exact.install returned")
    stock = {exact: own for own, exact in _EXACT.items()}
    for module in swapped:
        module.__class__ = stock.get(type(module), type(module))

"""The exact verify: a block of T rows through the model gives the bytes T
single-row forwards would give.

On Metal the quantized matmul sums in a different order from two rows on,
so the block verify of the speculative path can differ from plain decoding
by a rounding - enough to flip a bf16 tie (measured 2026-09-25). Two ways
around it, both switched on per forward with `exact_forward()`:

* every `QuantizedLinear` of the model gets this module's subclass swapped
  in (the instance keeps its weights; the class is ours, not a patch of
  mlx's); inside an exact forward it projects through the vendored
  mlx-vlm kernel that keeps single-row arithmetic for a block, and where
  that kernel does not apply (shape, dtype, no Metal) through one native
  call per position, which is exact by construction;
* the vendored attention takes one query at a time (the hook in
  `layers/attention.py`), the quantized KV path being width-dependent
  too.

The engine does not measure at start whether the result is bit-equal to
single forwards on this machine; the tests hold the kernels to it. A model
whose attention has a sparse path, or a latent that all heads share, is
refused: the switch does not reach it (`kernels_gap`).
"""

from __future__ import annotations

import contextvars
import weakref
from contextlib import contextmanager

import mlx.core as mx
import mlx.nn as nn

from mlx_beam._vendor.mlx_lm.layers import attention
from mlx_beam._vendor.mlx_lm.layers.moe import QuantizedSwitchLinear
from mlx_beam._vendor.mlx_vlm.quantized_verifier import (
    _exact_time_batch,
    optimized_affine_linear,
    supports_quantization,
)
from mlx_beam.mlx_kernels import (
    fused,
    gated_delta_net,
    residual_streams,
    routed_experts,
)

_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "exact_forward", default=False
)


@contextmanager
def exact_forward():
    """Every projection and attention inside runs in its exact form. The
    module flag the vendored attention reads is restored to what it was,
    so a nested or a concurrent use does not switch it off underneath."""
    token = _ACTIVE.set(True)
    before = attention.EXACT_PER_QUERY
    attention.EXACT_PER_QUERY = True
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        attention.EXACT_PER_QUERY = before


class ExactQuantizedLinear(nn.QuantizedLinear):
    """A QuantizedLinear that, inside `exact_forward()`, projects a block of
    T > 1 rows the way T single rows would be projected."""

    def __call__(self, x: mx.array) -> mx.array:
        if not _ACTIVE.get() or x.ndim != 3 or x.shape[1] <= 1:
            return super().__call__(x)
        # The mlx-vlm kernel: single-row qmv arithmetic for a whole block
        # (affine 4/5/8 bit, K % 512, N % 8, on Metal). None where it does
        # not apply - then one native call per position.
        out = optimized_affine_linear(self, x)
        if out is not None:
            return out
        if (
            supports_quantization(self)
            and x.shape[-1] == self.scales.shape[-1] * self.group_size
        ):
            return _exact_time_batch(self, x)
        return super().__call__(x)


class ExactQuantizedSwitchLinear(QuantizedSwitchLinear):
    """The MoE expert projection: one hidden vector through its selected
    experts exactly, per position."""

    def __call__(self, x, indices, sorted_indices=False):
        if not _ACTIVE.get() or x.ndim != 5 or x.shape[1] <= 1:
            return super().__call__(x, indices, sorted_indices)
        # (B, T, 1, 1, K) rows, (B, T, E) indices - per position through the
        # stock call, which is a single-row call for each.
        outs = [
            super().__call__(x[:, t : t + 1], indices[:, t : t + 1], sorted_indices)
            for t in range(x.shape[1])
        ]
        return mx.concatenate(outs, axis=1)


# The models an engine serves under `kernels`, by id: the engine that swapped
# the classes takes them back at its end, so a second engine would lose them.
_CLAIMED: dict[int, weakref.ref] = {}


def claim(model) -> None:
    """Mark the model as served under `kernels`; refuse a second engine on
    the same object (a wrapper and its text model are two)."""
    held = _CLAIMED.get(id(model))
    if held is not None and held() is model:
        raise RuntimeError(
            "--exact-verify kernels: another engine serves this model under "
            "kernels; stop it first"
        )
    _CLAIMED[id(model)] = weakref.ref(model)


def release(model) -> None:
    """End the claim of the engine that served the model."""
    _CLAIMED.pop(id(model), None)


def install(model) -> list:
    """Swap the model's quantized projections for the exact subclasses.
    Returns the modules it swapped; one swapped before is not among them."""
    swapped = []
    for _, module in model.named_modules():
        if type(module) is nn.QuantizedLinear:
            module.__class__ = ExactQuantizedLinear
            swapped.append(module)
        elif type(module) is QuantizedSwitchLinear:
            module.__class__ = ExactQuantizedSwitchLinear
            swapped.append(module)
    return swapped


def stock_projections(model) -> int:
    """How many of the model's quantized projections are not exact classes."""
    stock = (nn.QuantizedLinear, QuantizedSwitchLinear)
    return sum(type(m) in stock for _, m in model.named_modules())


def counts(model) -> dict:
    """How many of the model's projections are exact classes now, for /health."""
    kinds = [type(m) for _, m in model.named_modules()]
    return {
        "linear": kinds.count(ExactQuantizedLinear),
        "switch": kinds.count(ExactQuantizedSwitchLinear),
    }


# The flags by which mlx-lm's attention classes turn on a sparse path that
# does not call `scaled_dot_product_attention` (DSA, QSA); the attention
# reads them by truth value, so 1 in config.json turns the path on too.
SPARSE_FLAGS = ("sparse_prefill", "sparse_attention")


def kernels_gap(args) -> str | None:
    """Why the exact kernels do not cover a model built from these
    configuration args (a wrapper's text args under `.text`), or None."""
    args = getattr(args, "text", args)
    for flag in SPARSE_FLAGS:
        if getattr(args, flag, None):
            return (
                f"its attention takes a sparse path ({flag}) from a context "
                "length on, which the exact kernels do not reach"
            )
    # `caches_latent` is of the class: only one that expands the latent for each
    # head before the cache says that it does not hold it.
    if getattr(args, "kv_lora_rank", None) and getattr(args, "caches_latent", True):
        return (
            "all heads of its attention read one latent (MLA), a block in another "
            "way than one token, which the exact kernels do not reach"
        )
    return None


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


def fused_gap(model: nn.Module) -> str | None:
    """Why a verify of this model can round in another way than its tokens one by one,
    although every projection is exact; None: no block runs in fused kernels."""
    in_kernels = [
        f"{kind} of {found['max_tokens']} tokens and fewer"
        for kind, found in fused_blocks([model]).items()
        if found is not None and found["in_kernels"]
    ]
    if not in_kernels:
        return None
    blocks = ", ".join(in_kernels)
    return f"it computes {blocks} in fused kernels, longer calls in steps"


def uninstall(swapped: list) -> None:
    """Swap back the modules one `install` swapped."""
    # A model is a dict: iterated, it gives names and swaps nothing back.
    if not isinstance(swapped, list):
        raise TypeError("exact.uninstall takes the list that exact.install returned")
    for module in swapped:
        if type(module) is ExactQuantizedLinear:
            module.__class__ = nn.QuantizedLinear
        elif type(module) is ExactQuantizedSwitchLinear:
            module.__class__ = QuantizedSwitchLinear

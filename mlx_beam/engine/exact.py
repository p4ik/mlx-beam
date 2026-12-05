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

Whether the result is bit-equal to single forwards on this machine is not
assumed: the engine measures it at warm-up (`speculative.width_check`) and
falls back to the block verify when it is not, saying so in /health. It
falls back too for a model whose attention has a sparse path the switch
does not reach (`outside_the_switch`): the probe is too short to take it.
"""

from __future__ import annotations

import contextvars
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


def install(model) -> dict:
    """Swap the model's quantized projections for the exact subclasses.
    Returns what was swapped, for /health."""
    counts = {"linear": 0, "switch": 0}
    for _, module in model.named_modules():
        if type(module) is nn.QuantizedLinear:
            module.__class__ = ExactQuantizedLinear
            counts["linear"] += 1
        elif type(module) is QuantizedSwitchLinear:
            module.__class__ = ExactQuantizedSwitchLinear
            counts["switch"] += 1
    return counts


# The flags by which mlx-lm's attention classes turn on a sparse path that
# does not call `scaled_dot_product_attention` (DSA, QSA).
SPARSE_FLAGS = ("sparse_prefill", "sparse_attention")


def outside_the_switch(model) -> str | None:
    """Why a block of this model can attend outside the exact switch, or
    None. A sparse path starts at a context length the warm-up probe never
    has, so the probe cannot stand for it."""
    for _, module in model.named_modules():
        for flag in SPARSE_FLAGS:
            if getattr(module, flag, None) is True:
                return (
                    f"{type(module).__name__} takes a sparse attention path "
                    f"({flag}) from a context length on, which the exact "
                    "kernels do not reach"
                )
    return None


def uninstall(model) -> None:
    for _, module in model.named_modules():
        if type(module) is ExactQuantizedLinear:
            module.__class__ = nn.QuantizedLinear
        elif type(module) is ExactQuantizedSwitchLinear:
            module.__class__ = QuantizedSwitchLinear

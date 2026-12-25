"""What the fused kernels share: which calls they take, and what /health says.

A block that can run in one has a property that says why it does not, its gap:
None where it does."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

# The threads that a kernel's pipeline takes in a threadgroup (2026-12-25, M5 Ultra).
MOST_THREADS = 1024


def _has_gpu() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def takes(x: mx.array, max_tokens: int) -> bool:
    """Whether a call is one for the kernels: on a GPU, and few tokens."""
    return x.size <= max_tokens * x.shape[-1] and _has_gpu()


def describe(
    parts: Iterable[nn.Module], gap: str, max_tokens: int
) -> dict[str, Any] | None:
    """For /health: how many blocks of all `parts` run in the kernels, up to how
    many tokens in a call, and why the others do not. `gap` is the name of the
    property; None: they have no such block."""
    modules = (m for part in parts for _, m in part.named_modules())
    blocks = [m for m in modules if hasattr(type(m), gap)]
    if not blocks:
        return None
    reasons = [getattr(b, gap) if _has_gpu() else "no Metal GPU" for b in blocks]
    return {
        "blocks": len(blocks),
        "in_kernels": reasons.count(None),
        "max_tokens": max_tokens,
        "in_steps": dict(Counter(r for r in reasons if r is not None)),
    }

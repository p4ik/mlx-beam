"""What a model's own code does with its caches, before its weights are there.
MLX traces a forward for the shapes and computes none of it: a forward that asks
for a value which hangs on the tokens ends the trace."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.generate import _merge_caches
from mlx_beam.engine.kv import VALID_GROUP_SIZES, KVPolicy, make_request_cache
from mlx_beam.engine.proposer import trunk
from mlx_beam.engine.speculative import arm, take_back

logger = logging.getLogger(__name__)

# Tokens of the traced prompt and of the block behind it (placeholder).
TOKENS = 4
# How MLX begins its refusal of a value in a trace.
VALUE_NEEDED = ("[eval]", "[async_eval]")
NO_BITS = "leave the KV bits out (--kv-bits or --kv-config)"


def check_caches(model: Any, policy: KVPolicy, *, drafts: bool) -> None:
    """ValueError for what the engine's warm-up would stop at: a cache without
    a batch form, keys or values the policy's groups do not divide, an attention
    that cannot read them quantized and, with `drafts`, a trunk or a layer the
    speculative path cannot use. What stands behind a value that a forward asks
    for is left to the warm-up."""
    if drafts:
        trunk(model)  # Its own refusal, whether or not the forward can be traced.
    # Exact, so that the groups are held to the widths here and not by a kernel.
    policy = replace(policy, prefill="exact")
    caches = make_request_cache(model, policy)
    try:
        _merge_caches([caches])
    except ValueError as e:
        raise ValueError(f"beam decodes in batches, and this model cannot: {e}") from e

    def prompt(tokens: mx.array) -> list[Any]:
        caches[:] = _merge_caches([make_request_cache(model, policy)])
        model(tokens, cache=caches)
        return caches

    def decode(tokens: mx.array) -> None:
        model(tokens[:, :1], cache=_as_decoded(prompt(tokens)))

    def draft(tokens: mx.array) -> None:
        inner, head, _ = trunk(model)
        head(inner(tokens))
        served = _as_decoded(prompt(tokens))
        _, windows = arm(served)
        model(tokens, cache=served)
        take_back(served, windows, [1], TOKENS)

    traced = _trace(prompt, "the forward of this model fails")
    # Also of a trace that ended early: the first layers have run by then.
    pending = [c for c in caches if hasattr(c, "pending_bits") and c.keys is not None]
    _check_groups(pending, policy)
    if traced and pending:
        refusal = f"this model cannot read a quantized KV cache, {NO_BITS}"
        traced = _trace(decode, refusal)
    if traced and drafts:
        _trace(draft, "this model cannot take drafts")


def _as_decoded(caches: list[Any]) -> list[Any]:
    return [c.quantized() if hasattr(c, "quantized") else c for c in caches]


def _trace(forward: Callable[[mx.array], Any], refusal: str) -> bool:
    """Whether the trace came to the end. ValueError for any error but the need
    of a value: the forward would meet it with weights too."""

    def traced(tokens: mx.array) -> mx.array:
        forward(tokens)
        return tokens

    try:
        mx.compile(traced)(mx.zeros((1, TOKENS), mx.int32))
    except Exception as e:  # noqa: BLE001 - a model's code may raise anything
        if str(e).startswith(VALUE_NEEDED):
            logger.info("caches: checked at the warm-up only, a value is needed: %s", e)
            return False
        raise ValueError(f"{refusal}: {e!r}") from e
    return True


def _check_groups(caches: list[Any], policy: KVPolicy) -> None:
    widths = {a.shape[-1] for c in caches for a in (c.keys, c.values)}
    undivided = sorted(w for w in widths if w % policy.group_size)
    if not undivided:
        return
    fits = [g for g in VALID_GROUP_SIZES if all(w % g == 0 for w in widths)]
    way = f"use --kv-group-size {fits[-1]}" if fits else NO_BITS
    raise ValueError(
        f"kv group size {policy.group_size} does not divide the {undivided[0]} "
        f"values a head of this model caches per token; {way}"
    )

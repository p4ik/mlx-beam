"""What a model's own code does with its caches, before its weights are there.
MLX traces a forward for the shapes and computes none of it: a forward that asks
for a value which hangs on the tokens ends the trace."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.generate import _merge_caches
from mlx_beam.engine.kv import GroupSizeError, KVPolicy, leaves, make_request_cache
from mlx_beam.engine.proposer import trunk
from mlx_beam.engine.speculative import arm, take_back

# Tokens of the traced prompt and of the block behind it (placeholder).
TOKENS = 4
# How MLX begins its refusal of a value in a trace.
VALUE_NEEDED = ("[eval]", "[async_eval]")


def check_caches(model: Any, policy: KVPolicy, *, drafts: bool) -> bool:
    """ValueError for what the engine's warm-up would stop at: a cache without
    a batch form, keys or values the policy's groups do not divide, an attention
    that cannot read them quantized and, with `drafts`, a trunk or a layer the
    speculative path cannot use. False when that is not all known: what stands
    behind a value that a forward asks for is left to `check_loaded` and to the
    warm-up."""
    return _check(model, policy, drafts, _trace)


def check_loaded(model: Any, policy: KVPolicy) -> None:
    """The same of a model whose weights are there, by computing the few tokens: for
    one that builds with code of its own or whose trace ended early. Its caches do
    not tell all, an attention can read no quantized one. Only ValueError, whatever
    the model's code raises."""
    try:
        _check(model, policy, False, _run)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - a model's code may raise anything
        raise ValueError(f"the caches of this model fail: {e!r}") from e


def _check(
    model: Any, policy: KVPolicy, drafts: bool, attempt: Callable[..., bool]
) -> bool:
    if drafts:
        trunk(model)  # Its own refusal, whether or not the forward can be traced.
    asked = policy
    # Exact first, so that the groups are held to the widths here and not by a kernel.
    policy = replace(policy, prefill="exact")
    caches = make_request_cache(model, policy)
    try:
        _merge_caches([caches])
    except ValueError as e:
        raise ValueError(f"beam decodes in batches, and this model cannot: {e}") from e

    def prompt(tokens: mx.array) -> Any:
        caches[:] = _merge_caches([make_request_cache(model, policy)])
        return model(tokens, cache=caches)

    def plain(tokens: mx.array) -> Any:
        # The step of `decode` too: where that fails, nothing of it is computed, and
        # the engine takes the same step without bits.
        return prompt(tokens), model(tokens[:, :1], cache=caches)

    def decode(tokens: mx.array) -> Any:
        prompt(tokens)
        return model(tokens[:, :1], cache=_as_decoded(caches))

    def written(tokens: mx.array) -> Any:
        # As a quantized prefill does it: many tokens at a time, where a step has one.
        return model(tokens, cache=_merge_caches([make_request_cache(model, asked)]))

    def draft(tokens: mx.array) -> None:
        inner, head, _ = trunk(model)
        head(inner(tokens))
        prompt(tokens)
        served = _as_decoded(caches)
        _, windows = arm(served)
        model(tokens, cache=served)
        take_back(served, windows, [1], TOKENS)

    first = plain if policy.quantizes else prompt
    done = attempt(first, "the forward of this model fails")
    # Also of a trace that ended early: the first layers have run by then.
    exact = (c for c in leaves(caches) if hasattr(c, "pending_bits"))
    pending = [c for c in exact if c.keys is not None]
    _check_groups(pending, policy)
    if done and pending:
        done = attempt(decode, "this model cannot read a quantized KV cache")
    if done and pending and asked.prefill == "quantized":
        done = attempt(written, "this model takes no quantized prefill, only exact")
    if done and drafts:
        done = attempt(draft, "this model cannot take drafts")
    return done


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
            return False
        raise ValueError(f"{refusal}: {e!r}") from e
    return True


def _run(forward: Callable[[mx.array], Any], refusal: str) -> bool:
    try:
        # Computed, not only built: a table that the model's code keeps outside the
        # model would stay lazy on this thread's stream, which the engine's has not.
        mx.eval(forward(mx.zeros((1, TOKENS), mx.int32)))
    except Exception as e:  # noqa: BLE001 - a model's code may raise anything
        raise ValueError(f"{refusal}: {e!r}") from e
    return True


def _check_groups(caches: list[Any], policy: KVPolicy) -> None:
    widths = {a.shape[-1] for c in caches for a in (c.keys, c.values)}
    if any(w % policy.group_size for w in widths):
        raise GroupSizeError(policy.group_size, widths)

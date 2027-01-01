"""The verify path: a generation batch that decodes several tokens per model
call when a proposer drafts them.

One cycle, per row of the batch: the proposer drafts up to k tokens after the
token the target just sampled (a lookup copies up to its own cap, whatever
k); the target runs one forward over a block of k + 1 tokens for every row;
the longest prefix of a row's drafts the target's own argmax reproduces is
committed, plus the target's token after it; everything the forward wrote
past that point is rolled back, per row -
attention caches trim (and roll, where rows keep different counts), recurrent
layers redo their recurrence over the accepted prefix from what the layer
stashed. Every committed token is the target's own: its argmax over the
verify forward for a greedy row, its own draw for a sampled one. A sampled
row draws by Gumbel-max under a key per position (`SeededSampler`); the
proposer drafts under the same keys, and a draft is accepted when it equals
the target's draw - no residual distribution, no draft probabilities: the
noise does not depend on the logits, so the committed token at every
position has exactly the target's distribution whatever was drafted
(measured against Leviathan/Chen under the production sampler: within
0.005, 2026-09-19).
Against plain decoding, one token per forward, the block verify agrees up
to the rounding of kernels that run at a different width (on Metal the
quantized matmul from two rows on, the multi-query attention; the warm-up
width check in /health says whether this machine rounds the same). The two
exact modes close that gap: `positions` runs one forward per token and is
exact by construction, `kernels` runs the block through per-row kernels
(exact.py) and refuses a model whose attention they do not reach.

The rows of a batch speculate together: one block, the drafts of each row
padded to the longest, acceptance, limits and rollback per row. The
regulator measures the plain step and the cycle per batch width, takes the
faster one and parks a width that keeps losing. `positions` verifies one row at
a time: a batch decodes plainly under it. `kernels` takes no second row, a plain
step over several has kernels of its own. No block runs wider than `max_width`. Logits
processors run per row and verify
position over the context that position would have seen in a plain step; a
thinking budget only while its state cannot change within the cycle, up to a
token that can open a block, which ends it (`ThinkingBudget.stable_for`,
`may_open`) - such a row gets no drafts and commits its one
token inside the block.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.generate import (
    GenerationBatch,
    _cache_arrays,
    _merge_caches,
)
from mlx_beam._vendor.mlx_lm.layers.recurrent import gated_delta_update, ssm_update
from mlx_beam._vendor.mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
)
from mlx_beam.engine.exact import (
    coverage_gap,
    exact_forward,
    stock_projections,
)
from mlx_beam.engine.proposer import Proposer, begin_takes, trunk
from mlx_beam.engine.regulator import MEASURED, PROBE_EVERY, Regulator


class RollbackUnsupported(RuntimeError):
    """A cache layer the verify path cannot take back."""


class Speculator:
    """What the engine hands the batch: the proposer, the cap, who may
    speculate, and the counters `/health` reports."""

    def __init__(
        self,
        proposer: Proposer,
        cap: int,
        eligible: Callable[[int, int], bool],
        coupling: Callable[[int], Any] = lambda uid: None,
        ends_run: Callable[[int, int], bool] = lambda uid, token: False,
    ):
        # The regulator picks each cycle's depth for the draft head up to it.
        self._draft_cap = cap
        self.regulator: Regulator | None = None
        # The most drafts the warm-up's checks covered; set, the proposer
        # they were run for stays.
        self.checked_width: int | None = None
        self.proposer = proposer
        # eligible(uid, tokens_this_cycle): no logits processor whose state
        # could change within the cycle.
        self.eligible = eligible
        # ends_run(uid, token): the token changes the state of a processor, so
        # no draft behind it is accepted in this cycle.
        self.ends_run = ends_run
        # coupling(uid): the row's SeededSampler when it samples - the verify
        # draws every position through it and the proposer drafts through
        # it - or None for a greedy row (argmax on both sides).
        self.coupling = coupling
        # "block": one forward over the k+1 tokens (the fast path);
        # "kernels": the same block through the exact projections and
        # per-query attention (mlx_beam.engine.exact);
        # "positions": one forward per token, stopping at the first
        # rejected draft - exact by construction, plain decoding's cost, the
        # reference the other two are measured against.
        self.mode = "block"
        # The setting the mode came from: `auto` picks the block verify.
        self.exact_verify = "off"
        # uid -> the tokens that the row had read before its first fast verify.
        self.fast_from: dict[int, int] = {}
        # The warm-up's width check of the block verify: the block forward
        # against single forwards from the same state, logits compared bit
        # for bit; `rows` holds it per row count (1, and 2 where a batch can
        # form). Under `kernels` only the path, nothing measured.
        self.exact: dict | None = None
        self.cycles = 0
        self.plain_steps = 0
        self.drafted = 0
        self.accepted = 0
        # Rows over all cycles: a cycle of B rows commits B tokens before
        # any draft holds.
        self.row_cycles = 0
        # Of the part that drafts as deep as asked: the longest draft so far, and
        # whether one was shorter than it was asked for.
        self.deepest = 0
        self.fell_short = False
        # Batch width -> the same counters for steps of that width.
        self.by_width: dict[int, dict] = {}

    @property
    def proposer(self) -> Proposer:
        return self._proposer

    @proposer.setter
    def proposer(self, proposer: Proposer) -> None:
        """What follows from the proposer, read again when it changes -
        before the start: the warm-up's checks, widths and prices are the
        evidence for the proposer it ran. A refused proposer changes nothing."""
        if self.checked_width is not None:
            raise ValueError(
                "the proposer is set before the engine starts; the warm-up "
                "checked the one it found"
            )
        kind = getattr(proposer, "kind", None)
        # The part whose depth the regulator picks: a chain's head, none for
        # a lookup alone, else the proposer itself.
        applies_to = getattr(proposer, "regulated", kind)
        # A part that drafts on its own depth (a lookup) is asked where the
        # regulator picks depth 0 without a measured plain step.
        free = bool(getattr(proposer, "free_depth", False))
        if applies_to is None and not free:
            raise ValueError(
                f"proposer {type(proposer).__name__} has no kind for the "
                "regulator to pick a depth for and does not draft on its own "
                "depth (free_depth): no cycle would ask it"
            )
        own = getattr(proposer, "depth", None) if free else 0
        is_depth = isinstance(own, int) and not isinstance(own, bool) and own >= 1
        if free and not is_depth:
            raise ValueError(
                f"proposer {type(proposer).__name__} drafts on its own depth "
                f"(free_depth), and its depth is {own!r} ({type(own).__name__}): "
                "that depth must be an int of 1 or more, not a bool, as it sizes "
                "the widest block the warm-up checks"
            )
        # The regulated part's cap; without one the draft cap sizes nothing.
        cap = self._draft_cap if applies_to is not None else None
        regulator = self.regulator
        if regulator is None or regulator.cap != cap:
            regulator = Regulator(cap)
        # The widest block, which the warm-up checks under the block verify:
        # the regulated part is asked for the cap at most, a part on its own
        # depth drafts up to that.
        max_width = max(cap or 0, own)
        # The part that drafts as deep as the regulator asks: a chain's head,
        # or a proposer itself unless it drafts on its own depth.
        capped = applies_to if applies_to != kind or not free else None
        # A chain can leave a cycle to the regulated part alone.
        isolates = hasattr(proposer, "regulated_only")
        begin_takes_tokens = begin_takes(proposer, "tokens")
        begin_takes_covered = begin_takes(proposer, "covered")
        regulator.applies_to = applies_to
        self._proposer = proposer
        self.regulator = regulator
        self.free = free
        self.cap = cap
        self.max_width = max_width
        self._capped = capped
        self.isolates = isolates
        self.begin_takes_tokens = begin_takes_tokens
        self.begin_takes_covered = begin_takes_covered

    def source(self, uid: int) -> str | None:
        """The kind that drafted the row's last proposal."""
        of = getattr(self._proposer, "source_of", None)
        return of(uid) if of is not None else getattr(self._proposer, "kind", None)

    def held_back(self, rows: int) -> str | None:
        """Why a batch of `rows` rows decodes plainly under this mode, or
        None when it may cycle."""
        if rows < 2:
            return None
        if self.mode == "positions":
            return "exact-verify positions verifies one row at a time"
        return None

    def _width(self, width: int) -> dict:
        return self.by_width.setdefault(
            width, {"cycles": 0, "plain_steps": 0, "drafted": 0, "accepted": 0}
        )

    def count_plain(self, width: int) -> None:
        self.plain_steps += 1
        self._width(width)["plain_steps"] += 1

    def count_cycle(self, width: int, drafted: int, accepted: int) -> None:
        self.cycles += 1
        self.row_cycles += width
        self.drafted += drafted
        self.accepted += accepted
        counters = self._width(width)
        counters["cycles"] += 1
        counters["drafted"] += drafted
        counters["accepted"] += accepted

    def describe(self) -> dict:
        reg = self.regulator.describe()
        reasons = {w: why for w, why in reg["reason"].items() if why}
        proposer = self.proposer.describe()
        # A part that drafts as deep as asked goes to the cap, whatever depth it
        # was built with, unless it once handed out less than it was asked for. A
        # part on its own depth keeps its own.
        for part in (proposer, *proposer.get("proposers", ())):
            if self._capped and part.get("kind") == self._capped and "depth" in part:
                part["depth"] = self.deepest if self.fell_short else self.cap
        return {
            "active": True,
            "proposer": proposer,
            # The regulator's last choice: a chosen cycle that did not run,
            # or a batch the mode holds back, leaves it.
            "depth": reg["depth_last"],
            # The widest block, a lookup's copies included; the head's cap,
            # None without a head.
            "max_depth": self.max_width,
            "cap": reg["cap"],
            "exact_verify": self.exact_verify,
            "mode": self.mode,
            "exact": self.exact,
            "cycles": self.cycles,
            "plain_steps": self.plain_steps,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "acceptance": (
                round(self.accepted / self.drafted, 3) if self.drafted else None
            ),
            # Per row of a cycle.
            "tokens_per_cycle": (
                round(1 + self.accepted / self.row_cycles, 2)
                if self.row_cycles
                else None
            ),
            "by_width": {
                w: {
                    **counters,
                    "parked": reg["parked"].get(w, False),
                    "cooldown_left": reg["cooldown_left"].get(w, 0),
                    "reason": reg["reason"].get(w) or self.held_back(w),
                }
                for w, counters in sorted(dict(self.by_width).items())
            },
            # True while any width is parked; by_width says which.
            "parked": any(reg["parked"].values()),
            # Why the last step of a width was a plain one; by_width also names
            # one that only measures its price.
            "reason": (
                "; ".join(
                    f"batch width {w}: {why}"
                    for w, why in reasons.items()
                    if why != MEASURED
                )
                or None
            ),
            "regulator": reg,
        }


def rollback_window(cache, before: tuple, keep: int | list[int], total: int) -> None:
    """Put a sliding-window layer back to `keep` of the `total` tokens the
    verify wrote; a list keeps a count per row. The verify goes through the
    concat path, which leaves the buffer in temporal order with the cycle's
    tokens last: the kept ones are sliced out, the state before the cycle is
    restored, and they are written again - the same buffers a plain decode
    of just those tokens would have built. Rows that keep fewer than the
    longest are written right-padded, the way a prefill of unequal prompts
    is. A rotated ring cannot simply trim: its stale tail would stay."""
    n = cache.keys.shape[2]
    top = keep if isinstance(keep, int) else max(keep)
    kept_keys = cache.keys[..., n - total : n - total + top, :]
    kept_values = cache.values[..., n - total : n - total + top, :]
    cache.state = before
    if not top:  # a cycle always keeps y; a direct caller may keep nothing
        return
    if not isinstance(keep, int):
        cache.prepare(lengths=keep, right_padding=[top - e for e in keep])
    cache.update_and_fetch(mx.contiguous(kept_keys), mx.contiguous(kept_values))
    if not isinstance(keep, int):
        cache.finalize()


def _replay_gated_delta(stash: dict, keep: int | list[int]):
    """The delta-rule state after `keep` tokens of the stashed forward. Per
    row, the recurrence runs once over the whole block with the positions
    past a row's count masked out: one call for all rows, bit-equal to a
    call per group of equal counts (measured on a 27B at 4 and 5 bit, 72
    cases at 2 to 4 rows, M4 Pro 64 GB, 2026-12-06)."""
    mask = stash["mask"]
    if isinstance(keep, int):
        upto = keep
        mask = None if mask is None else mask[:, :keep]
    else:
        upto = stash["q"].shape[1]
        kept = mx.arange(upto)[None, :] < mx.array(keep)[:, None]
        mask = kept if mask is None else mask & kept
    _, state = gated_delta_update(
        stash["q"][:, :upto],
        stash["k"][:, :upto],
        stash["v"][:, :upto],
        stash["a"][:, :upto],
        stash["b"][:, :upto],
        stash["A_log"],
        stash["dt_bias"],
        stash["state"],
        mask,
        use_kernel=stash["use_kernel"],
    )
    return state


def _replay_mamba2(stash: dict, keep: int, rows: mx.array | None = None):
    """The selective-scan state after `keep` tokens of the stashed forward,
    for all rows or for `rows` of them."""

    def cut(name):
        value = stash[name]
        if value is None:
            return None
        value = value if rows is None else value[rows]
        return value if name == "state" else value[:, :keep]

    _, state = ssm_update(
        cut("hidden"),
        stash["A_log"],
        cut("B"),
        cut("C"),
        stash["D"],
        cut("dt"),
        stash["dt_bias"],
        cut("state"),
        stash["time_step_limit"],
        cut("mask"),
        None,
    )
    return state


def _rollback_windows(cache: ArraysCache, windows: dict, keep, total: int) -> None:
    """Slots that hold the last few inputs of a layer (Qwen4's n-gram
    context and short conv), put back to `keep` of the `total` tokens: a
    slice of the input the forward stashed, the slot's state before it
    followed by the block, as the slot keeps the last of them."""
    for slot, window in windows.items():
        n = window.shape[1] - total
        if isinstance(keep, int):
            cache[slot] = mx.contiguous(window[:, keep : keep + n])
            continue
        positions = mx.array(keep)[:, None] + mx.arange(n)
        if window.ndim == 3:
            positions = positions[..., None]
        cache[slot] = mx.take_along_axis(window, positions, axis=1)


def rollback_recurrent(cache: ArraysCache, keep: int | list[int], total: int) -> None:
    """Put a recurrent layer back to the state after `keep` of the `total`
    tokens the last forward ran, from what the layer stashed; a list keeps a
    count per row. The conv window is a slice of the conv input, the state
    is the recurrence over the kept prefix, any further window slot the
    layer stashed (`windows`) a slice of its input too. Exact with respect
    to that forward: the kernel advances one token at a time, so the state
    equals the forward's own state after `keep` tokens (bit for bit, measured
    2026-09-24). A separate forward of just those tokens can differ by its
    projections' rounding at another width; see the module docstring. A row
    that keeps all `total` tokens keeps the forward's own state."""
    stash = cache.stash
    if not stash:
        raise RollbackUnsupported(
            f"{type(cache).__name__} recorded nothing to roll back from; the "
            "model's recurrent layer does not support the speculative verify"
        )
    kind = stash.get("kind", "gated_delta")
    if kind == "replay":
        # A fused kernel holds what it needs and gives both slots.
        _rollback_windows(cache, stash.get("windows", {}), keep, total)
        rows = cache[1].shape[0]
        counts = mx.array([keep] * rows if isinstance(keep, int) else keep)
        cache[0], cache[1] = stash["replay"](counts)
        cache.advance(-(total - (keep if isinstance(keep, int) else counts)))
        return
    n_keep = stash["n_keep"]
    if kind not in ("gated_delta", "mamba2"):
        raise RollbackUnsupported(f"recurrent stash of kind {kind!r} has no replay")
    if kind == "mamba2" and stash["lengths"] is not None:
        raise RollbackUnsupported(
            "the forward ran with per-row lengths; the Mamba-2 replay "
            "over a kept prefix has no value for them"
        )
    _rollback_windows(cache, stash.get("windows", {}), keep, total)
    if isinstance(keep, int):
        cache[0] = mx.contiguous(stash["conv_input"][:, keep : keep + n_keep, :])
        replay = _replay_gated_delta if kind == "gated_delta" else _replay_mamba2
        cache[1] = replay(stash, keep)
        cache.advance(-(total - keep))
        return
    counts = mx.array(keep)
    positions = (counts[:, None] + mx.arange(n_keep))[..., None]
    cache[0] = mx.take_along_axis(stash["conv_input"], positions, axis=1)
    state = cache[1]
    if kind == "gated_delta":
        whole = (counts == total).reshape(-1, *([1] * (state.ndim - 1)))
        state = mx.where(whole, state, _replay_gated_delta(stash, keep))
    else:
        # Mamba-2 picks its kernel by the length: one call per group of
        # rows with the same count, as a row alone would get.
        for e in sorted(set(keep) - {total}):
            rows = mx.array([i for i, n in enumerate(keep) if n == e])
            state[rows] = _replay_mamba2(stash, e, rows)
    cache[1] = state
    cache.advance(-(total - counts))


def arm(caches: list) -> tuple[list[ArraysCache], dict]:
    """Prepare every cache for a possible rollback: recurrent layers stash
    what the forward computes, sliding windows keep the state they had
    before the cycle (a rotated ring cannot trim - its stale tail would
    stay in the buffer), the rest must trim. The recurrent layers, and the
    window states by layer."""
    recurrent, windows = [], {}
    for i, c in enumerate(caches):
        if isinstance(c, ArraysCache):
            c.stash = {}
            recurrent.append(c)
        elif isinstance(c, BatchRotatingKVCache):
            # Views, not references: an in-place write copies first.
            windows[i] = tuple(v[:] if isinstance(v, mx.array) else v for v in c.state)
        elif not (hasattr(c, "is_trimmable") and c.is_trimmable()):
            raise RollbackUnsupported(
                f"{type(c).__name__} cannot trim; the speculative verify "
                "cannot take a rejected draft back from it"
            )
    return recurrent, windows


def take_back(caches: list, windows: dict, keep: list[int], total: int) -> None:
    """Take back what the block wrote past each row's `keep` of its `total`
    tokens."""
    top = max(keep)
    if min(keep) == total:
        return
    ragged = min(keep) < top
    shared = None
    for i, c in enumerate(caches):
        if isinstance(c, ArraysCache):
            rollback_recurrent(c, keep if ragged else top, total)
        elif c.empty():
            continue  # Nothing was written, and there is no padding to read.
        elif i in windows:
            rollback_window(c, windows[i], keep if ragged else top, total)
        else:
            # Trim to the longest row, then move the shorter rows right
            # so every row ends at the write position: the cache grows
            # by the longest count, not by the block.
            c.trim(total - top)
            if ragged:
                c.prepare(right_padding=[top - e for e in keep])
                c.finalize()
                # Per layer, not all at once: the roll rebuilds the buffer
                # (1.36 GB over active at once, 0.27 GB a layer; 4 rows,
                # 32768 tokens, 27B at 5 bit, M4 Pro 64 GB, 2026-12-06).
                mx.eval(*_cache_arrays([c]))
                # Padding that every row has by now comes off, a growth step
                # at a time: each time copies the buffer (10 ms; 16 layers, 4
                # rows, 8192 tokens, M5 Ultra, 2026-12-24). It is the same in
                # every layer.
                if shared is None:
                    parts = [p for p in getattr(c, "caches", (c,)) if not p.empty()]
                    shared = min(min(p.left_padding.tolist()) for p in parts)
                if shared >= BatchKVCache.step:
                    c.filter(list(range(len(keep))))
                    mx.eval(*_cache_arrays([c]))


def rollback_check(
    model, policy, prompt: list[int], width: int, exact: bool = False, rows: int = 1
) -> None:
    """Take a rejected draft back the way a cycle does, whatever a proposer
    drafts: a block of `width` tokens over the prompt, on caches built the
    way the engine builds them, then all of it but the first token taken
    back - at two rows, on both ways a batch comes to its caches, the first
    token of one row and two of the other. `RollbackUnsupported` where a
    layer cannot."""
    probe = (prompt * width)[-width:]
    keep = [1 + i % 2 for i in range(rows)]
    for way in ("packed", "masked") if rows > 1 else ("masked",):
        caches = probe_caches(model, policy, prompt, rows, way)
        recurrent, windows = arm(caches)
        try:
            with exact_forward() if exact else nullcontext():
                mx.eval(model(mx.array([probe] * rows), cache=caches))
            take_back(caches, windows, keep, width)
            mx.eval(*_cache_arrays(caches))
        finally:
            for c in recurrent:
                c.stash = None


def probe_caches(model, policy, prompt: list[int], rows: int, path: str) -> list:
    """The caches of a batch of `rows` rows after the prompt, built the way
    the engine builds them: "packed" merges caches that were filled row by
    row (a prefix hit, a row that joins), "masked" merges empty caches and
    prefills the rows together (a fresh request)."""
    from mlx_beam.engine.kv import make_request_cache

    caches = [make_request_cache(model, policy) for _ in range(rows)]
    if path == "packed":
        for c in caches:
            mx.eval(model(mx.array([prompt]), cache=c))
        merged = _merge_caches(caches)
    else:
        merged = _merge_caches(caches)
        mx.eval(model(mx.array([prompt] * rows), cache=merged))
    return [c.quantized() if hasattr(c, "quantized") else c for c in merged]


def _compare(block: mx.array, singles: mx.array) -> dict:
    mx.eval(block, singles)
    diff = mx.abs(block.astype(mx.float32) - singles.astype(mx.float32)).max()
    return {
        "block_equals_positions": bool(mx.array_equal(block, singles).item()),
        "max_abs_logit_diff": float(diff.item()),
        "argmax_equal": bool(
            mx.array_equal(
                mx.argmax(block, axis=-1), mx.argmax(singles, axis=-1)
            ).item()
        ),
    }


def width_check(
    model, policy, prompt: list[int], width: int, exact: bool = False, rows: int = 1
) -> dict:
    """Does a forward over `width` tokens give the same logits as `width`
    forwards of one token from the same state? On Metal the answer is no
    for the quantized matmul from two rows on (measured 2026-09-25); this
    is the evidence /health carries for the block verify, and what the
    kernel path (`exact=True`) is held to. Fresh caches under the policy,
    the warm-up prompt prefilled, then the last `width` tokens of it again
    as the probe. The block is (rows, width), held to `width` steps of
    (rows, 1) - the plain step of that batch - on both ways a batch comes
    to its caches (`probe_caches`), one row included; the result holds one
    comparison per way and their conjunction."""
    import copy

    probe = (prompt * width)[-width:]

    def compare(cache_block, n):
        cache_single = copy.deepcopy(cache_block)
        inputs = mx.array([probe] * n)
        if exact:
            with exact_forward():
                block = model(inputs, cache=cache_block)
        else:
            block = model(inputs, cache=cache_block)
        singles = mx.concatenate(
            [model(inputs[:, j : j + 1], cache=cache_single) for j in range(width)],
            axis=1,
        )
        return _compare(block, singles)

    out = {"width": width, "path": "kernels" if exact else "block"}
    ways = {
        way: compare(probe_caches(model, policy, prompt, rows, way), rows)
        for way in ("packed", "masked")
    }
    return {
        **out,
        "rows": rows,
        **ways,
        "block_equals_positions": all(
            w["block_equals_positions"] for w in ways.values()
        ),
        "max_abs_logit_diff": max(w["max_abs_logit_diff"] for w in ways.values()),
        "argmax_equal": all(w["argmax_equal"] for w in ways.values()),
    }


class SpeculativeGenerationBatch(GenerationBatch):
    """GenerationBatch with the verify cycle. `speculator` is bound per
    engine on a subclass (see `bound`); None decodes plainly everywhere."""

    speculator: Speculator | None = None
    # The row's rope delta (GenerationRequest.rope_delta), 0 for text; the
    # decode's positions continue where a prompt with images left them.
    delta_of = staticmethod(lambda uid: 0)

    @classmethod
    def bound(cls, speculator: Speculator | None, delta_of=lambda uid: 0) -> type:
        return type(
            "BoundSpeculativeGenerationBatch",
            (cls,),
            {"speculator": speculator, "delta_of": staticmethod(delta_of)},
        )

    def _hold_one_row(self, rows: int) -> None:
        """The engine runs one request at a time under `on`; so does a batch that is
        bound outside of it."""
        is_exact = self.speculator is not None and self.speculator.mode == "kernels"
        if is_exact and rows > 1:
            raise RuntimeError("--exact-verify on: a batch of one row at most")

    def __init__(self, model, uids, *args, **kwargs):
        self._hold_one_row(len(uids))
        self._inner, self._lm_head, _ = trunk(model)
        # A batch bound outside the engine meets the start's check too.
        if self.speculator is not None and self.speculator.mode == "kernels":
            if (gap := coverage_gap(model)) is not None:
                raise RuntimeError(f"--exact-verify on: {gap}")
            if stock_projections(model):
                raise RuntimeError(
                    "--exact-verify on: the model's projections "
                    "are not the exact classes; exact.install puts them in"
                )
        # The post-norm hidden state of every row at the position that
        # produced `_next_tokens`; what the proposer drafts from.
        self._hidden_slot: mx.array | None = None
        # The plain steps since the last cycle; there was none yet.
        self._plain_run = math.inf
        super().__init__(model, uids, *args, **kwargs)

    # -- the plain step, with the hidden state kept ---------------------------

    def _forward(self, inputs: mx.array):
        """(post-norm hidden, logits): the model's two halves called one after
        the other, the head with the model's own logit post-processing
        (`trunk`, held to the model's forward at warm-up by `check_head`)."""
        kwargs = {}
        deltas = [self.delta_of(uid) for uid in self.uids]
        if any(deltas):
            kwargs["rope_offset"] = mx.array(deltas, dtype=mx.int32)
        hidden = self._inner(inputs, cache=self.prompt_cache, **kwargs)
        return hidden, self._lm_head(hidden)

    def _step(self):
        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        inputs = self._current_tokens
        hidden, logits = self._forward(inputs[:, None])
        logits = logits[:, -1, :]
        token_context = []
        if any(self.logits_processors):
            processed_logits = []
            for e in range(len(self.uids)):
                sample_logits = logits[e : e + 1]
                processors = self.logits_processors[e] or ()
                if processors:
                    context = self._token_context[e].update_and_fetch(inputs[e : e + 1])
                    token_context.append(context)
                    for processor in processors:
                        sample_logits = processor(context, sample_logits)
                processed_logits.append(sample_logits)
            logits = mx.concatenate(processed_logits, axis=0)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        samplers = [
            self.fallback_sampler if s is None else s
            for s in (self.samplers or [None] * len(self.uids))
        ]
        if not samplers or all(s is samplers[0] for s in samplers):
            sampled = (samplers[0] if samplers else self.fallback_sampler)(logprobs)
        else:
            sampled = mx.concatenate(
                [s(logprobs[e : e + 1]) for e, s in enumerate(samplers)], axis=0
            )
        self._next_tokens = sampled
        self._next_logprobs = list(logprobs)
        before = self._hidden_slot
        self._hidden_slot = hidden[:, -1:, :]
        # The state of the cache goes along, never left lazy (VENDORED.md,
        # cache eval).
        mx.async_eval(
            self._next_tokens,
            self._next_logprobs,
            self._hidden_slot,
            token_context,
            _cache_arrays(self.prompt_cache),
        )
        if self.late_rows is not None:
            self.late_rows.fed()
        mx.eval(inputs, self._current_logprobs)
        inputs = inputs.tolist()
        for sti, ti in zip(self.tokens, inputs, strict=True):
            sti.append(ti)
        if self.speculator is not None and before is not None:
            # The pair this step went through, so the proposer's
            # history stays in step: the state before it, the token fed. A
            # slice of the batch's tokens would wait for the step sent off.
            for e, uid in enumerate(self.uids):
                self.speculator.proposer.follow(
                    uid, before[e : e + 1], mx.array(inputs[e : e + 1])
                )
        return inputs, self._current_logprobs

    # -- batch bookkeeping -----------------------------------------------------

    def extend(self, batch):
        mine, theirs = self._hidden_slot, getattr(batch, "_hidden_slot", None)
        had_rows = bool(self.uids)
        self._hold_one_row(len(self.uids) + len(batch.uids))
        super().extend(batch)
        if not had_rows:
            self._hidden_slot = theirs
        elif mine is not None and theirs is not None:
            self._hidden_slot = mx.concatenate([mine, theirs])
        else:
            self._hidden_slot = None  # the next plain step fills it again

    def filter(self, keep):
        if self.speculator is not None and self._hidden_slot is not None:
            # A row that leaves has fed its last token; the hidden state
            # after it is the open end of its history, for the store.
            for e, uid in enumerate(self.uids):
                if e not in keep and self.tokens[e]:
                    self.speculator.proposer.prime(
                        uid,
                        self._hidden_slot[e : e + 1],
                        [self.tokens[e][-1]],
                        len(self.tokens[e]) - 1,
                    )
        super().filter(keep)
        if self._hidden_slot is not None:
            self._hidden_slot = self._hidden_slot[keep] if keep else None

    # -- the cycle -------------------------------------------------------------

    def _may_cycle(self) -> bool:
        spec = self.speculator
        return (
            spec is not None
            and not self.is_plain
            and bool(self.uids)
            and self._hidden_slot is not None
            and spec.held_back(len(self.uids)) is None
        )

    def rebuilt_bytes(self):
        # `rollback_window` writes a sliding window again in every cycle. A plain
        # step does not. Cycles go on every PROBE_EVERY steps, so more plain steps
        # than that in a row mean that none run, as in a park; fewer are a pause.
        return 0 if self._plain_run > PROBE_EVERY else self.window_bytes()

    @property
    def widest_step(self):
        return 1 if self.speculator is None else 1 + self.speculator.max_width

    @property
    def cycles(self):
        return 0 if self.speculator is None else self.speculator.cycles

    def paused(self, is_idle=True):
        if self.speculator is not None:
            self.speculator.regulator.paused(is_idle)

    def _plain(self, width: int, tic: float | None = None):
        """One plain step; its wall time is the regulator's depth 0 at this
        width. `tic`: when the cycle began that came to nothing before it, since
        the search for drafts waits for the step before."""
        self._plain_run += 1
        self.speculator.count_plain(width)
        tic = time.perf_counter() if tic is None else tic
        out = super().next()
        self.speculator.regulator.observe_plain(width, time.perf_counter() - tic)
        return out

    def next(self):
        if not self._may_cycle():
            self._plain_run += 1
            if self.speculator is not None:
                self.speculator.count_plain(len(self.uids))
                self.speculator.regulator.unmeasured_plain(len(self.uids))
            return super().next()
        spec = self.speculator
        width = len(self.uids)
        k, plain = spec.regulator.choose(width)
        if plain or (k == 0 and not spec.free):
            return self._plain(width)
        # A row whose processors could change state within the cycle is not
        # asked; it commits its one token inside the block. At depth 0 only
        # a part on its own depth drafts, one token at least.
        asked = [spec.eligible(uid, max(k, 1) + 1) for uid in self.uids]
        if not any(asked):
            if k:
                spec.regulator.skipped(width)
            return self._plain(width)
        # Rows copy beside the head at this width and its own price at k is
        # due: the lookup sits this cycle out, every row is the head's.
        alone = k > 0 and spec.isolates and spec.regulator.price_due(width, k)
        if alone:
            spec.proposer.regulated_only = True
        tic = time.perf_counter()
        try:
            cycle = self._cycle(k, asked)
        finally:
            if alone:
                spec.proposer.regulated_only = False
        if cycle is None:
            if alone:
                spec.regulator.price_missed(width, k)
            if k:
                spec.regulator.skipped(width)
            return self._plain(width, tic)
        # Position by position a cycle is so many plain steps.
        self._plain_run = self._plain_run + 1 if spec.mode == "positions" else 0
        responses, lengths, accepted, rejected, sources = cycle
        # Booked at the depth that was chosen, also where the part handed out
        # less; with a draft in it that nobody asked for at the block that ran.
        is_chosen = spec._capped is not None and set(sources) <= {None, spec._capped}
        spec.regulator.observe_cycle(
            width,
            k if is_chosen else max(lengths),
            accepted,
            time.perf_counter() - tic,
            rejected,
            sources,
            lengths,
            is_chosen,
        )
        if k == 0:
            # No plain step was taken, the park counts down all the same.
            spec.regulator.tick(width)
        return responses

    def _arm(self) -> list[ArraysCache]:
        recurrent, self._window_states = arm(self.prompt_cache)
        return recurrent

    def _processed(self, i: int, logits: mx.array, fed: mx.array) -> mx.array:
        """Row i's logits processors over the cycle's positions, each with
        the context a plain step would have handed it: the tokens before
        the cycle plus `fed` up to and including the token that produced
        the position. Normalised to logprobs. The processors are stateless
        here - a budget in a state that could change is kept out of the
        cycle by `eligible`, a bias or penalty reads only the context."""
        processors = self.logits_processors[i] if self.logits_processors else ()
        if processors:
            base = self._token_context[i].tokens
            fed = fed.astype(mx.int32)
            rows = []
            n = logits.shape[1]
            for j in range(n):
                # The positions are the last n of `fed`: the block verify
                # hands all of them, the per-position one the latest only.
                upto = len(fed) - n + j + 1
                context = mx.concatenate([base, fed[:upto]])
                row = logits[:, j, :]
                for processor in processors:
                    row = processor(context, row)
                rows.append(row)
            logits = mx.stack(rows, axis=1)
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def _choose(self, uid: int, logprobs: mx.array, offset: int) -> mx.array:
        """The target's token at verify position `offset` from these (1, V)
        logprobs: argmax for a greedy row, the row's own draw at the
        position it will be for a sampled one."""
        coupling = self.speculator.coupling(uid)
        if coupling is None:
            return mx.argmax(logprobs, axis=-1)
        return coupling.draw(logprobs, coupling.position + offset)

    def _chooser(self, uid: int):
        """What the proposer drafts with: None (argmax) for a greedy row, the
        row's draw under the key of the position each draft is for."""
        coupling = self.speculator.coupling(uid)
        if coupling is None:
            return None

        def choose(logits: mx.array, i: int) -> mx.array:
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            return coupling.draw(logprobs, coupling.position + i)

        return choose

    def _cycle_by_position(self, y: int, lp_y, drafts: list[int]):
        """The verify one token at a time, for a row alone: feed y, read the
        model's token; feed the draft only while it is that token. Nothing
        rejected ever enters a cache, so nothing rolls back - the same
        forwards plain decoding runs, and the same bytes (the check mode).
        The row's limits are checked on each token before the next is fed: a
        token past the stop or the length limit never enters the caches
        either, so the entry the store gets is exactly what was emitted."""
        uid, k = self.uids[0], len(drafts)
        tokens = [y, *drafts]
        dtype = self._next_tokens.dtype
        hiddens, logprob_rows, chosen, responses = [], [], [], []
        m, finish, compared = 0, None, True
        for j, token in enumerate(tokens):
            hidden, logits = self._forward(mx.array([[token]], dtype=dtype))
            fed = mx.array(tokens[: j + 1])
            logprobs = self._processed(0, logits[:, -1:, :], fed)
            nxt = self._choose(uid, logprobs[:, -1, :], j)
            hiddens.append(hidden)
            logprob_rows.append(logprobs[0, -1])
            chosen.append(nxt)
            finish = self._limit(0, token)
            responses.append((token, lp_y if j == 0 else logprob_rows[j - 1], finish))
            if finish is not None or self.speculator.ends_run(uid, token):
                # Ended by the row's limit or an opener: draft j was never
                # compared.
                compared = j >= k
                break
            if j < k and int(nxt.item()) == drafts[j]:
                m += 1
            else:
                compared = j < k
                break
        self.speculator.count_cycle(1, k, m)
        out = self._finish_cycle(
            [responses],
            [finish],
            [mx.concatenate(chosen)],
            [logprob_rows],
            mx.concatenate(hiddens, axis=1),  # (1, m + 1, H)
            [m],
            [drafts],
        )
        return out, [k], [m], [compared]

    def _limit(self, i: int, token: int) -> str | None:
        """One emitted token against row i's limits: the count and the stop
        matcher advance, the finish reason comes back if it ends here."""
        finish = None
        self._num_tokens[i] += 1
        if self._num_tokens[i] >= self.max_tokens[i]:
            finish = "length"
        if self._matchers[i].advance(token):
            finish = "stop"
        return finish

    def _emit(self, i: int, emitted):
        """Cut the cycle's tokens short at row i's own limits."""
        responses, finish = [], None
        for token, lp in emitted:
            finish = self._limit(i, token)
            responses.append((token, lp, finish))
            if finish is not None:
                break
        return responses, finish

    def _cycle(self, k: int, asked: list[bool]):
        """One verify cycle over every row: (responses, and per row the
        drafts verified, accepted, refused and the drafting kind), or None
        when nobody drafted - then no proposer saw its row's pair, and a
        plain step delivers it."""
        spec = self.speculator
        uids = self.uids
        rows = range(len(uids))
        y = self._next_tokens  # (B,), sampled, not yet in the caches
        lp_y = self._next_logprobs
        h = self._hidden_slot
        proposals = [
            (
                spec.proposer.propose(
                    uid, h[i : i + 1], y[i : i + 1], self._chooser(uid), k
                )
                if asked[i]
                else None
            )
            for i, uid in enumerate(uids)
        ]
        # The GPU drafts while the verify is built: no step up to it asks what the
        # drafts are, only how many.
        mx.async_eval(y, *[d for d in proposals if d is not None])
        none = mx.zeros((0,), y.dtype)
        drafts = [d if d is not None and d.ndim else none for d in proposals]
        cleared = [
            self._cleared(uid, d, max(k, 1))
            for uid, d in zip(uids, drafts, strict=True)
        ]
        # A proposer that counts and judges its drafts is told what runs.
        cut = getattr(spec.proposer, "cut", None)
        if cut is not None:
            for uid, d, c in zip(uids, drafts, cleared, strict=True):
                if len(c) < len(d):
                    cut(uid, len(c))
        drafts = cleared
        sources = [
            spec.source(uid) if len(d) else None
            for uid, d in zip(uids, drafts, strict=True)
        ]
        # A proposer may draft fewer than asked, or on its own depth: the block
        # is as deep as the longest draft.
        depth = max(len(d) for d in drafts)
        if depth == 0:
            return None
        for d, kind in zip(drafts, sources, strict=True):
            if kind == spec._capped:
                spec.deepest = max(spec.deepest, len(d))
                spec.fell_short |= len(d) < k
        if spec.mode == "positions":
            (first,), (alone,) = y.tolist(), (d.tolist() for d in drafts)
            return (*self._cycle_by_position(first, lp_y[0], alone), sources)
        # A short row is padded with its own y: a valid id that is never
        # committed, the row accepts at most its own drafts.
        inputs = mx.stack(
            [
                mx.concatenate(
                    [
                        y[i : i + 1],
                        drafts[i].astype(y.dtype),
                        mx.broadcast_to(y[i : i + 1], (depth - len(drafts[i]),)),
                    ]
                )
                for i in rows
            ]
        )
        total = 1 + depth
        if spec.mode == "block":
            for uid, read in zip(uids, self.tokens, strict=True):
                spec.fast_from.setdefault(uid, len(read))
        recurrent = self._arm()
        try:
            if spec.mode == "kernels":
                with exact_forward():
                    hidden, logits = self._forward(inputs)
            else:
                hidden, logits = self._forward(inputs)
            # Processors and draws over a row's own positions, not the padding.
            owns = [1 + len(d) for d in drafts]
            logprobs = [
                self._processed(i, logits[i : i + 1, :n], inputs[i, :n])
                for i, n in enumerate(owns)
            ]
            sampled = [
                mx.concatenate(
                    [
                        self._choose(uids[i], logprobs[i][:, j, :], j)
                        for j in range(1 + len(drafts[i]))
                    ]
                )
                for i in rows
            ]
            mx.eval(*sampled)
            y_l = y.tolist()
            drafts = [d.tolist() for d in drafts]
            for i, uid in enumerate(uids):
                if not drafts[i]:
                    # An empty draft did not consume the pair (hidden, y). Not before:
                    # a proposer that reads y waits for the drafts of the others.
                    spec.proposer.follow(uid, h[i : i + 1], y[i : i + 1])
            accepted, rejected, responses, finishes = [], [], [], []
            for i in rows:
                sampled_l = sampled[i].tolist()
                m, is_open = 0, not spec.ends_run(uids[i], y_l[i])
                while is_open and m < len(drafts[i]) and sampled_l[m] == drafts[i][m]:
                    is_open = not spec.ends_run(uids[i], drafts[i][m])
                    m += 1
                # Tokens the caller sees this cycle: y and the accepted
                # drafts, in order, each cut short by the row's own limits.
                emitted: list[tuple[int, mx.array]] = [(y_l[i], lp_y[i])]
                emitted += [(drafts[i][j], logprobs[i][0, j]) for j in range(m)]
                out, finish = self._emit(i, emitted)
                responses.append(out)
                finishes.append(finish)
                # A row its limit ended counts the drafts it committed; the
                # draft after its last token is no refusal, the row never
                # got there.
                accepted.append(len(out) - 1)
                rejected.append(finish is None and is_open and m < len(drafts[i]))
            spec.count_cycle(len(uids), sum(map(len, drafts)), sum(accepted))
            self._rollback([len(r) for r in responses], total)
        finally:
            for c in recurrent:
                c.stash = None
            self._window_states = {}
        out = self._finish_cycle(
            responses, finishes, sampled, logprobs, hidden, accepted, drafts
        )
        return out, [len(d) for d in drafts], accepted, rejected, sources

    def _cleared(self, uid: int, drafts: mx.array, cleared: int) -> mx.array:
        """A row's drafts as far as they may run: no more than the `cleared`
        it was asked for where the regulator picks the depth, which it could
        not measure otherwise. Those of a part on its own depth: under an exact
        mode no wider than `max_width` (the block verify takes them whole),
        and past `cleared` only while the row's processors hold still - never
        cut below them, the proposer has taken the row's token."""
        spec = self.speculator
        if spec._capped is not None and spec.source(uid) == spec._capped:
            return drafts[:cleared]
        n = len(drafts) if spec.mode == "block" else min(len(drafts), spec.max_width)
        while n > cleared and not spec.eligible(uid, 1 + n):
            n -= 1
        return drafts[:n]

    def _rollback(self, keep: list[int], total: int) -> None:
        take_back(self.prompt_cache, self._window_states, keep, total)

    def _finish_cycle(
        self, responses, finishes, sampled, logprobs, hidden, accepted, drafts
    ):
        """Book the cycle, per row: committed tokens into the row, the token
        after the accepted prefix as the next cycle's start, the proposer
        told what held. `sampled[i][j]` and `logprobs[i]` at position j, j
        in 0..m, are row i's; `logprobs[i]` is a list of rows or (1, n, V)."""
        spec = self.speculator
        if self.late_rows is not None:
            self.late_rows.check()
        uids = list(self.uids)
        next_tokens, next_logprobs, slots, keep = [], [], [], []
        for i, uid in enumerate(uids):
            m = accepted[i]
            committed = [t for t, _, _ in responses[i]]
            self.tokens[i].extend(committed)
            coupling = spec.coupling(uid)
            if coupling is not None:
                # Positions 0..m were drawn: the accepted drafts' successors
                # and the token after them, the next cycle's start.
                coupling.advance(m + 1)
            if self.logits_processors and self.logits_processors[i]:
                # An inert budget still watches the context for its opener.
                self._token_context[i].update_and_fetch(
                    mx.array(committed, dtype=mx.int32)
                )
            if finishes[i] is None:
                # The target's token after the accepted prefix is the next
                # cycle's start; the hidden state that produced it drafts from.
                keep.append(i)
                at = m
            else:
                # The row ends here: its history closes on the drafts that
                # were committed (the cut may have dropped some), the engine
                # takes the snapshot for the store before it drops the row.
                at = len(committed) - 1
            if drafts[i]:
                # A row without drafts was followed behind the forward.
                spec.proposer.commit(uid, hidden[i : i + 1, :at, :], drafts[i][:at])
            row = logprobs[i]
            next_tokens.append(sampled[i][at : at + 1])
            next_logprobs.append(row[at] if isinstance(row, list) else row[0, at])
            slots.append(hidden[i : i + 1, at : at + 1, :])
        self._next_tokens = mx.concatenate(next_tokens)
        self._next_logprobs = next_logprobs
        self._hidden_slot = mx.concatenate(slots)
        mx.async_eval(
            self._next_tokens,
            self._next_logprobs,
            self._hidden_slot,
            _cache_arrays(self.prompt_cache),
        )
        out = []
        for i, uid in enumerate(uids):
            for token, lp, fin in responses[i]:
                out.append(
                    self.Response(
                        uid=uid,
                        token=token,
                        logprobs=lp,
                        finish_reason=fin,
                        prompt_cache=self.extract_cache(i) if fin else None,
                        all_tokens=self.tokens[i] if fin else None,
                    )
                )
        if len(keep) < len(uids):
            self.filter(keep)
        return out

"""Which KV cache each layer of a request gets."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.models.cache import (
    BatchKVCache,
    CacheList,
    KVCache,
    make_prompt_cache,
)
from mlx_beam.engine.kv_batch import (
    BatchQuantizedKVCache,
    MergeableQuantizedKVCache,
)
from mlx_beam.engine.layout import text_model
from mlx_beam.foreign_text import shown

VALID_BITS = (4, 8)
VALID_GROUP_SIZES = (32, 64, 128)
PREFILL_MODES = ("exact", "quantized")


class GroupSizeError(ValueError):
    """Groups that do not divide what the heads of a model cache. `fits`: the largest
    size that does, None where none does."""

    def __init__(self, size: int, widths: Collection[int]):
        fitting = [g for g in VALID_GROUP_SIZES if all(w % g == 0 for w in widths)]
        self.fits = fitting[-1] if fitting else None
        width = min(w for w in widths if w % size)
        super().__init__(
            f"kv group size {size} does not divide the {width} values a head of this "
            f"model caches per token, {self.fits or 'and no other'} does"
        )


def read_prefill(mode: object) -> str:
    """The mode, or ValueError for what is none."""
    if mode not in PREFILL_MODES:
        raise ValueError(
            f"kv prefill must be one of {PREFILL_MODES}, not {shown(mode)}"
        )
    return mode


@dataclass(frozen=True)
class KVPolicy:
    """Bits per full-attention layer; ``None`` keeps a layer at model precision.
    ``source`` says who chose them, ``profile`` the file they are from, ``digest``
    the SHA-256 of what was read there.

    ``bits`` applies to every full-attention layer, ``layers`` overrides single
    layers (mixed precision, set at conversion time and carried in the
    package). Recurrent state, sliding-window and chunked caches are never
    quantized here: their size is bounded and the batch path has no quantized
    form for them. Of a ``CacheList`` only the keys and values of the attention
    are quantized; the keys of an indexer stay, they say what is read.

    ``prefill`` says when a layer's cache becomes quantized. ``exact`` keeps
    the prompt's keys and values at model precision while it is prefilled
    and quantizes them once, when the request moves to decoding: the
    prefill never reads quantized data. That is what mlx-lm's
    ``generate_step`` computes with ``quantized_kv_start`` at the prompt's
    end (its default, 5000, leaves shorter prompts unquantized altogether,
    and a start of 0 quantizes after every prefill chunk). ``quantized``
    writes each token quantized as the prefill goes, so the prefill itself
    attends over quantized data: it saves the prompt's full-precision
    transient (a 64k prompt on a 27B is ~2 GB), and on some models it costs
    accuracy (Gemma 4, 8 bit: KL 0.022 against 0.0005 the exact way,
    measured 2026-09-18). A package may carry ``quantized`` for a profile
    it was measured with. Under either, the part of a prompt that comes from
    the prompt cache was quantized when it was stored; ``exact`` computes the
    rest from those values.
    """

    bits: int | None = None
    group_size: int = 64
    layers: dict[int, int] = field(default_factory=dict)
    prefill: str = "exact"
    # Where ``prefill`` came from: "default", "profile" (the KV profile itself
    # says so), "manifest" (the package's manifest, measured for the profile it
    # names) or "flag" (the operator's word).
    prefill_source: str = "default"
    source: str = "default"
    profile: str | None = None
    digest: str | None = None

    def __post_init__(self):
        # `type`: 8.0 equals 8, and mx.quantize takes no float.
        for b in (self.bits, *self.layers.values()):
            if b is not None and (type(b) is not int or b not in VALID_BITS):
                raise ValueError(f"kv bits must be one of {VALID_BITS}, got {b!r}")
        if type(self.group_size) is not int or self.group_size not in VALID_GROUP_SIZES:
            raise ValueError(
                f"kv group size must be one of {VALID_GROUP_SIZES}, got {self.group_size!r}"
            )
        read_prefill(self.prefill)

    @property
    def quantizes(self) -> bool:
        return bool(self.bits or any(self.layers.values()))

    @property
    def names_layers(self) -> bool:
        """Whether a model can refuse it: also for a layer that it does not have."""
        return self.quantizes or bool(self.layers)

    def bits_for(self, layer: int) -> int | None:
        return self.layers.get(layer, self.bits)

    def describe(self) -> dict:
        return {
            "bits": self.bits,
            "group_size": self.group_size,
            "layers": dict(sorted(self.layers.items())),
            "source": self.source,
            "profile": self.profile,
            "prefill": self.prefill,
            "prefill_source": self.prefill_source,
        }


def _write_packed(dst, src, row: int, start: int):
    """Copy packed (codes, scales, biases) of ``src`` into row ``row`` of
    ``dst`` from token ``start`` on."""
    n = src[0].shape[2]
    for d, s_ in zip(dst, src, strict=True):
        d[row : row + 1, :, start : start + n] = s_


def leaves(caches: Iterable[Any]) -> Iterator[Any]:
    """The caches of a list, of a CacheList its parts."""
    for c in caches:
        yield from c.caches if isinstance(c, CacheList) else (c,)


def _each(caches: list[Any], change: Callable[[Any], Any]) -> list[Any]:
    """The list with `change` of each cache, in a CacheList of each part."""
    return [
        CacheList(*map(change, c.caches)) if isinstance(c, CacheList) else change(c)
        for c in caches
    ]


def _packed_bytes(prefixes: Iterable[Any]) -> int:
    """The bytes of the codes kept for restored prefixes, None for none."""
    return sum(a.nbytes for p in prefixes if p for part in p for a in part)


class DeferredQuantizedKVCache(KVCache):
    """A plain cache for the prefill that knows it will be quantized.

    Attribute names avoid ``bits``: that name is what routes attention to
    the quantized kernels, and during the prefill this cache is exact.

    A prefix restored from the store keeps its original codes: they are
    written back at the handover instead of re-quantizing values that were
    dequantized from them (a round trip is not exact, and it would drift
    a little with every turn).
    """

    def __init__(self, bits: int, group_size: int):
        super().__init__()
        self.pending_bits = bits
        self.pending_group_size = group_size
        # (packed keys, packed values) of the restored prefix, or None
        self.packed_prefix = None

    @property
    def nbytes(self) -> int:
        return super().nbytes + _packed_bytes([self.packed_prefix])

    @classmethod
    def merge(cls, caches):
        batch = BatchKVCache.merge(caches)
        batch.__class__ = DeferredBatchKVCache
        spec = {(c.pending_bits, c.pending_group_size) for c in caches}
        if len(spec) > 1:
            raise ValueError(
                f"cannot merge caches quantized differently: {sorted(spec)}"
            )
        batch.pending_bits, batch.pending_group_size = spec.pop()
        batch.packed_prefixes = [c.packed_prefix for c in caches]
        return batch

    def to_quantized(self, group_size: int | None = None, bits: int | None = None):
        cache = MergeableQuantizedKVCache(
            group_size=group_size or self.pending_group_size,
            bits=bits or self.pending_bits,
        )
        cache.offset = self.offset
        if self.keys is not None:
            cache.keys = mx.quantize(
                self.keys, group_size=cache.group_size, bits=cache.bits
            )
            cache.values = mx.quantize(
                self.values, group_size=cache.group_size, bits=cache.bits
            )
            if self.packed_prefix is not None:
                _write_packed(cache.keys, self.packed_prefix[0], 0, 0)
                _write_packed(cache.values, self.packed_prefix[1], 0, 0)
        return cache


class DeferredBatchKVCache(BatchKVCache):
    """The prompt batch of deferred caches; ``quantized()`` is the handover."""

    pending_bits = 8
    pending_group_size = 64
    packed_prefixes: list = []

    @property
    def nbytes(self) -> int:
        return super().nbytes + _packed_bytes(self.packed_prefixes)

    def filter(self, batch_indices):
        super().filter(batch_indices)
        self.packed_prefixes = [self.packed_prefixes[i] for i in batch_indices]

    def extend(self, other):
        super().extend(other)
        self.packed_prefixes = self.packed_prefixes + list(other.packed_prefixes)

    def extract(self, idx):
        plain = super().extract(idx)
        cache = DeferredQuantizedKVCache(self.pending_bits, self.pending_group_size)
        cache.keys, cache.values, cache.offset = plain.keys, plain.values, plain.offset
        cache.packed_prefix = self.packed_prefixes[idx]
        return cache

    def quantized(self) -> BatchQuantizedKVCache:
        """The same rows, keys and values quantized: what decoding reads."""
        q = BatchQuantizedKVCache(
            [0], group_size=self.pending_group_size, bits=self.pending_bits
        )
        q.left_padding, q.offset, q._idx = self.left_padding, self.offset, self._idx
        if self.keys is not None:
            q.keys = mx.quantize(self.keys, group_size=q.group_size, bits=q.bits)
            q.values = mx.quantize(self.values, group_size=q.group_size, bits=q.bits)
            mx.eval(self.left_padding)
            for row, (prefix, pad) in enumerate(
                zip(self.packed_prefixes, self.left_padding.tolist(), strict=True)
            ):
                if prefix is not None:
                    _write_packed(q.keys, prefix[0], row, pad)
                    _write_packed(q.values, prefix[1], row, pad)
        return q


def dequantized(cache: MergeableQuantizedKVCache) -> DeferredQuantizedKVCache:
    """A stored, quantized layer back at model precision for an exact prefill;
    its codes come back unchanged when the request is stored."""
    out = DeferredQuantizedKVCache(cache.bits, cache.group_size)
    if cache.keys is not None:
        n = cache.offset
        packed = tuple(
            tuple(mx.contiguous(a[..., :n, :]) for a in part)
            for part in (cache.keys, cache.values)
        )
        out.keys = mx.dequantize(
            *packed[0], group_size=cache.group_size, bits=cache.bits
        )
        out.values = mx.dequantize(
            *packed[1], group_size=cache.group_size, bits=cache.bits
        )
        out.offset = n
        out.packed_prefix = packed
    return out


def for_prefill(caches: list[Any], policy: KVPolicy) -> list[Any]:
    """A restored cache list as this policy's prefill wants it."""
    if policy.prefill != "exact":
        return caches
    return _each(
        caches,
        lambda c: dequantized(c) if isinstance(c, MergeableQuantizedKVCache) else c,
    )


def keeps_codes(caches: list[Any]) -> bool:
    """Whether a row of a prompt batch holds the codes of a restored prefix
    beside that prefix at model precision."""
    prefixes = (getattr(c, "packed_prefixes", ()) for c in leaves(caches))
    return any(p is not None for row in prefixes for p in row)


def for_store(caches: list[Any]) -> list[Any]:
    """A cache list as the store keeps it: every deferred layer quantized."""
    return _each(
        caches,
        lambda c: c.to_quantized() if isinstance(c, DeferredQuantizedKVCache) else c,
    )


def _attention_modules(layer: Any) -> list[Any]:
    """The attention module(s) of a decoder layer, found by what they hold
    rather than by name: models call the attribute self_attn, attention or
    attn, and a wrapper may nest one more level."""
    found = []
    for _, module in layer.named_modules():
        if hasattr(module, "sinks") or hasattr(module, "kv_a_proj_with_mqa"):
            found.append(module)
        elif hasattr(module, "k_proj") and hasattr(module, "q_proj"):
            found.append(module)
    return found


def _kv_part(attentions: list[Any]) -> int | None:
    """Which part of a layer's CacheList has the keys and values, where the
    attention says so with `kv_part`: it reads that part packed too."""
    parts = (getattr(a, "kv_part", None) for a in attentions)
    return next((part for part in parts if part is not None), None)


# Cache classes that hold no keys and values, by what the layer has instead.
NOT_KV = {"ArraysCache": "recurrent state", "UnusedCache": "no attention"}


def kv_exceptions(model: Any, caches: list[Any] | None = None) -> list[dict]:
    """The cache layers the KV policy must leave alone, each with the reason:
    a sliding-window or recurrent cache has no quantized batch form; a layer
    without attention has nothing to quantize; an attention with sinks has no
    quantized SDPA (``layers/attention.py`` raises on it); an MLA attention
    keeps the latent projection in its cache and reads it back as an array,
    which a quantized cache does not return. Decided by what the module holds,
    not by the cache type - both of the last two use a plain ``KVCache``. A
    CacheList needs an attention that says which part is quantized (``_kv_part``)."""
    caches = make_prompt_cache(model) if caches is None else caches
    layers = list(getattr(model, "layers", []))
    out = []
    for i, c in enumerate(caches):
        if type(c) is CacheList and i < len(layers):
            attentions = _attention_modules(layers[i])
            if any(hasattr(a, "kv_a_proj_with_mqa") for a in attentions):
                out.append({"layer": i, "reason": "MLA latent cache"})
                continue
            part = _kv_part(attentions)
            c = c if part is None else c[part]
        if type(c) is not KVCache:
            kind = type(c).__name__
            reason = NOT_KV.get(kind) or (
                "sliding window" if "Rotating" in kind else f"{kind} cache"
            )
            out.append({"layer": i, "reason": reason})
            continue
        if i >= len(layers):
            continue
        for attention in _attention_modules(layers[i]):
            if getattr(attention, "sinks", None) is not None:
                out.append({"layer": i, "reason": "attention sinks"})
                break
            if hasattr(attention, "kv_a_proj_with_mqa"):
                out.append({"layer": i, "reason": "MLA latent cache"})
                break
    return out


# What the models call the list that says, for each layer, whose cache it reads.
CACHE_OF_A_LAYER = ("previous_kvs", "layer_idx_to_cache_idx")


def _shared_exceptions(
    model: Any, policy: KVPolicy, caches: list[Any], excepted: dict[int, str]
) -> dict[int, str]:
    """The layers the policy names that read a cache of `excepted`, with its reason.
    ValueError where it names one with other bits than the cache has that it reads."""
    shared = sorted(i for i in policy.layers if i >= len(caches))
    if not shared:
        return {}
    modules = [module for _, module in model.named_modules()]
    lists = (getattr(m, name, None) for m in modules for name in CACHE_OF_A_LAYER)
    of = next((found for found in lists if found is not None), None)
    if of is None:
        raise ValueError(
            f"kv policy names layer {shared[0]}, which has no cache of its own"
        )
    for i in shared:
        asked, used = policy.bits_for(i), policy.bits_for(of[i])
        if of[i] not in excepted and asked != used:
            raise ValueError(
                f"kv policy asks for {asked or 'no'} bits on layer {i}, which has no "
                f"cache of its own: it reads that of layer {of[i]}, which gets "
                f"{used or 'no'} bits"
            )
    return {i: excepted[of[i]] for i in shared if of[i] in excepted}


def _excepted(model: Any, policy: KVPolicy, caches: list[Any]) -> dict[int, str]:
    """The reason of each layer that the policy cannot quantize, also of one that it
    names and that reads the cache of such a layer."""
    excepted = {e["layer"]: e["reason"] for e in kv_exceptions(model, caches)}
    return excepted | _shared_exceptions(model, policy, caches, excepted)


def _stops_the_start(reason: str) -> bool:
    """Whether a layer that is named with bits is refused for this reason: it has nothing
    to quantize. MLA and attention sinks in a plain cache stop the start in any case. For
    any other reason the layer keeps full precision, with a notice: the bits can be right,
    and beam lacks the form for them."""
    return reason in NOT_KV.values()


def _refusal(policy: KVPolicy, refused: dict[int, str]) -> str:
    """Each layer with the bits that are asked for and the reason against them."""
    alike: dict[tuple[int | None, str], list[int]] = {}
    for i, reason in sorted(refused.items()):
        alike.setdefault((policy.bits_for(i), reason), []).append(i)
    told = (
        f"{bits} bits on {len(layers)} layer(s) the model cannot serve quantized "
        f"({reason}; layers {layers[:8]}{'...' if len(layers) > 8 else ''})"
        for (bits, reason), layers in alike.items()
    )
    return f"kv policy asks for {', and for '.join(told)}"


def kept_notice(model: Any, policy: KVPolicy) -> str | None:
    """What an operator has to know of the layers that the policy names and that keep
    full precision all the same; None where there are none."""
    named = [i for i, bits in policy.layers.items() if bits]
    if not named:
        return None
    excepted = _excepted(model, policy, make_prompt_cache(model))
    kept = {i: excepted[i] for i in named if i in excepted}
    kept = {i: reason for i, reason in kept.items() if not _stops_the_start(reason)}
    if not kept:
        return None
    reasons = ", ".join(sorted(set(kept.values())))
    return (
        f"{len(kept)} of the {len(named)} layers that the KV profile names keep "
        f"full precision ({reasons}): beam has no quantized form for them, so the KV "
        "cache takes more memory than the profile says"
    )


def make_request_cache(model: Any, policy: KVPolicy) -> list[Any]:
    """A fresh per-request cache list, quantized where the policy says so.

    Starts from what the model asks for (hybrids bring their own layout via
    ``make_cache``) and swaps only plain ``KVCache`` entries, alone or as a part
    of a ``CacheList``, that the model can serve quantized (``kv_exceptions``).
    Bits for all layers leave out those that cannot take them. A layer that is
    named with bits and can have none (``_stops_the_start``) is an error here, at
    start, not a dead worker at the first decode step, and so are bits that no
    layer of the model takes or for a layer it does not have.
    """
    caches = make_prompt_cache(model)
    if not policy.names_layers:
        return caches
    # A layer that reads another one's cache has none of its own.
    layers = max(len(caches), len(getattr(model, "layers", [])))
    unknown = sorted(i for i in policy.layers if not 0 <= i < layers)
    if unknown:
        raise ValueError(
            f"kv policy names layer {unknown[0]}, and the model has the layers 0 to "
            f"{layers - 1}"
        )
    excepted = _excepted(model, policy, caches)
    quantized = [
        i
        for i, c in enumerate(caches)
        if policy.bits_for(i) is not None
        and (type(c) is KVCache or type(c) is CacheList and i not in excepted)
    ]
    named = (i for i, bits in policy.layers.items() if bits and i in excepted)
    refused = {i for i in named if _stops_the_start(excepted[i])}
    refused |= {i for i in quantized if i in excepted}
    if not quantized:
        # No layer takes the bits: the policy would hold in name only.
        refused = {i for i in excepted if policy.bits_for(i) is not None}
    if refused:
        raise ValueError(_refusal(policy, {i: excepted[i] for i in refused}))
    if quantized:
        # mx.quantize wants the head dim divisible by the group; say so in
        # terms of the policy instead of a kernel error at warm-up.
        args = text_model(model).args
        for name in ("head_dim", "global_head_dim"):
            dim = getattr(args, name, None)
            if isinstance(dim, int) and dim % policy.group_size:
                raise GroupSizeError(policy.group_size, {dim})
    for idx in quantized:
        if policy.prefill == "exact":
            cache = DeferredQuantizedKVCache(policy.bits_for(idx), policy.group_size)
        else:
            cache = MergeableQuantizedKVCache(
                group_size=policy.group_size, bits=policy.bits_for(idx)
            )
        if type(caches[idx]) is CacheList:
            parts = list(caches[idx].caches)
            parts[_kv_part(_attention_modules(model.layers[idx]))] = cache
            cache = CacheList(*parts)
        caches[idx] = cache
    return caches


def describe_caches(caches: list[Any]) -> list[dict]:
    """What a cache list actually is, layer by layer - the evidence for /health."""
    out = []
    for c in caches:
        entry = {"type": type(c).__name__}
        if hasattr(c, "bits"):
            entry["bits"] = c.bits
            entry["group_size"] = c.group_size
            entry["prefill"] = "quantized"
        elif isinstance(c, DeferredQuantizedKVCache):
            entry["bits"] = c.pending_bits
            entry["group_size"] = c.pending_group_size
            entry["prefill"] = "exact"
        elif isinstance(c, CacheList):
            parts = describe_caches(c.caches)
            packed = next((p for p in parts if "bits" in p), {})
            if packed:
                entry = packed | entry | {"parts": [p["type"] for p in parts]}
        out.append(entry)
    return out

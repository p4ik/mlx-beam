"""The prefix store: one entry per conversation, checkpoints at its boundaries.

A stored entry holds the caches of a finished request (KV for every token
plus the recurrent state at the end) and, for the recurrent and the
sliding-window layers of a model, snapshots taken at the segment boundaries
of its prompt (system end, each user end). A new request that shares a
prefix restores the entry, cuts it back to the last boundary at or before
the shared length - full-attention layers trim to any position, recurrent
layers only to a checkpoint, and a sliding-window layer that has rotated
past the boundary (its ring buffer overwrote the tokens a trim would need)
only to a checkpoint as well - and prefills the rest. Plain-attention
models need no checkpoints; every position is a boundary for them. With
a directory the store is written on a clean stop and read back after the
start, entries bit for bit (`persist`).
"""

from __future__ import annotations

import copy
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.generate import _cache_arrays
from mlx_beam._vendor.mlx_lm.models.cache import (
    ArraysCache,
    BatchRotatingKVCache,
    CacheList,
    PromptTrie,
    RotatingKVCache,
)

logger = logging.getLogger(__name__)

# Bytes of a recurrent snapshot are counted like cache bytes.
# Eviction order: assistant entries (one per finished turn) go before the
# system entries (one per conversation, kept under their own cap).
_ORDER = ("assistant", "system")


def recurrent_layers(cache: list[Any]) -> list[int]:
    return [i for i, c in enumerate(cache) if isinstance(c, ArraysCache)]


def window_layers(cache: list[Any]) -> list[int]:
    return [
        i
        for i, c in enumerate(cache)
        if isinstance(c, (RotatingKVCache, BatchRotatingKVCache))
    ]


def snapshot_window(c: RotatingKVCache) -> list:
    """A sliding-window layer's state as a checkpoint holds it: the ring
    buffers (views; a later in-place write copies first) and the scalars
    that place them - the same tuple ``state`` reads and writes."""
    keys = None if c.keys is None else c.keys[:]
    values = None if c.values is None else c.values[:]
    return [keys, values, c.offset, c.keep, c.max_size, c._idx]


def restore_window(c: RotatingKVCache, snap: list) -> None:
    keys, values, offset, keep, max_size, idx = snap
    c.state = (
        None if keys is None else keys[:],
        None if values is None else values[:],
        offset,
        keep,
        max_size,
        idx,
    )


def checkpoint_layers(cache: list[Any]) -> list[int]:
    """Layers a boundary checkpoint must capture: recurrent state and
    sliding windows. Full-attention layers trim to any position."""
    return sorted(set(recurrent_layers(cache)) | set(window_layers(cache)))


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):  # noqa: B905 - lengths differ on purpose
        if x != y:
            break
        n += 1
    return n


def compact_kv(cache: list[Any]) -> None:
    """Cut every attention cache's buffers to its offset and own the bytes.
    trim() only moves the offset, and deepcopy shares buffers: an entry cut
    from a longer one would otherwise pin the whole longer buffer."""
    from mlx.utils import tree_map

    for c in cache:
        if isinstance(c, CacheList):
            # A layer with several caches: each is cut at its own offset.
            compact_kv(list(c.caches))
            continue
        keys = getattr(c, "keys", None)
        if keys is None or isinstance(c, ArraysCache):
            continue
        n = c.offset
        c.keys = tree_map(lambda a, n=n: mx.contiguous(a[..., :n, :]), keys)
        c.values = tree_map(lambda a, n=n: mx.contiguous(a[..., :n, :]), c.values)


# The key of the draft head's history in a checkpoint, beside the layer
# indices: keys and values of each head cache that holds pairs, then the open
# hidden state; the proposer takes it back when a request resumes there.
HEAD = "head"


def _snapshot_bytes(snap: dict) -> int:
    # A window snapshot carries scalars next to its arrays; only arrays weigh.
    return sum(getattr(a, "nbytes", 0) for arrays in snap.values() for a in arrays)


@dataclass
class Entry:
    cache: list[Any]
    length: int
    # position -> layer index -> state at that position, and the draft
    # head's history under HEAD (empty for plain models without a head)
    checkpoints: dict[int, dict]
    cache_type: str
    nbytes: int = 0
    # The file an entry was read from or written to; None for one the
    # process computed and has not written.
    file: str | None = None

    def __post_init__(self):
        self.nbytes = sum(c.nbytes for c in self.cache) + sum(
            _snapshot_bytes(s) for s in self.checkpoints.values()
        )

    def add_checkpoint(self, position: int, snap: dict[int, list]) -> None:
        self.checkpoints[position] = snap
        self.nbytes += _snapshot_bytes(snap)

    def drop_checkpoint(self, position: int) -> None:
        self.nbytes -= _snapshot_bytes(self.checkpoints.pop(position))

    def shrink(self, room: int, resume_at: int | None = None) -> None:
        """Drops checkpoints until the entry fits, the oldest first. Where a layer
        cannot trim, the state of one stays, or the entry would serve only an
        exact continuation: the last one at or before `resume_at`, where the next
        turn goes back to, else the last one before the end."""
        kept = None
        if recurrent_layers(self.cache) or stuck_layers(self.cache):
            usable = usable_points(self.cache, self.checkpoints)
            usable = [p for p in usable if p < self.length]
            if resume_at is not None:
                usable = [p for p in usable if p <= resume_at] or usable
            kept = max(usable, default=None)
        for position in sorted(self.checkpoints):
            if self.nbytes <= room:
                return
            if position != kept:
                self.drop_checkpoint(position)
        if self.nbytes > room and HEAD in self.checkpoints.get(kept, {}):
            # Without its history a draft head starts anew.
            snap = self.checkpoints[kept]
            self.drop_checkpoint(kept)
            self.add_checkpoint(kept, {i: s for i, s in snap.items() if i != HEAD})


@dataclass
class Hit:
    cache: list[Any]
    # tokens the restored cache already covers; the rest needs a prefill
    covered: int
    kind: str  # "exact", "longer", "shorter"
    # the entry's checkpoints at or before ``covered``, still valid - and
    # for a recurrent model always one at ``covered`` itself
    checkpoints: dict[int, dict] = field(default_factory=dict)


@dataclass
class StoreStats:
    lookups: int = 0
    hits: int = 0
    tokens_found: int = 0
    tokens_restored: int = 0
    # Entries dropped to make room for a prefill the valve had stalled.
    evicted_for_memory: int = 0
    # Entries not taken in: the budget in bytes has no room for them.
    refused_for_size: int = 0


def stuck_layers(cache: list[Any]) -> list[int]:
    """The sliding-window layers that cannot trim: once a window rotated, the
    ring overwrote what a trim would need. Until then it trims like a
    full-attention layer."""
    return [i for i in window_layers(cache) if not cache[i].is_trimmable()]


def usable_points(cache: list[Any], checkpoints: dict[int, dict]) -> list[int]:
    """The checkpoints, oldest first, that hold every layer which goes back
    only with one."""
    need = [*recurrent_layers(cache), *stuck_layers(cache)]
    return sorted(p for p, snap in checkpoints.items() if all(i in snap for i in need))


def cut_back(cache: list[Any], entry_len: int, target: int, checkpoints) -> int:
    """Cut a restored cache to the last usable boundary at or before target.

    Returns the position the cache now stands at, or -1 when no boundary
    works (a recurrent layer without a checkpoint at or before target).
    """
    if target >= entry_len:
        return entry_len
    rec = recurrent_layers(cache)
    stuck = stuck_layers(cache)
    if rec or stuck:
        usable = [p for p in usable_points(cache, checkpoints) if p <= target]
        if not usable:
            return -1
        pos = max(usable)
    else:
        pos = target
    for i, c in enumerate(cache):
        if i in rec:
            c.cache = [
                None if a is None else copy.deepcopy(a) for a in checkpoints[pos][i]
            ]
        elif i in stuck:
            restore_window(c, checkpoints[pos][i])
        else:
            if not c.is_trimmable():
                return -1
            c.trim(entry_len - pos)
    return pos


class PrefixStore:
    def __init__(self, max_entries: int = 16, max_bytes: int = 1 << 63):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._trie = PromptTrie()
        self._lru: dict[str, deque] = {k: deque() for k in _ORDER}
        self._nbytes = 0
        self.stats = StoreStats()

    def __len__(self) -> int:
        return sum(len(q) for q in self._lru.values())

    @property
    def nbytes(self) -> int:
        return self._nbytes

    # -- lookup -------------------------------------------------------------

    def fetch(self, model: Any, tokens: list[int]) -> Hit | None:
        """A deep copy of the best entry, cut back so at least one token of
        ``tokens`` remains to prefill; None on a miss."""
        self.stats.lookups += 1
        want = len(tokens) - 1  # the generator needs one token to start
        res = self._trie.search(model, tokens)
        candidates: list[list[int]] = []
        for key in (res.exact, res.longer, res.shorter):
            if key is not None and key not in candidates:
                candidates.append(key)
        # Longest shared prefix first; a candidate that cannot be cut back to
        # a usable boundary yields to the next.
        scored = sorted(
            ((min(len(k), _common_prefix(k, tokens)), k) for k in candidates),
            key=lambda t: -t[0],
        )
        for shared, key in scored:
            entry = self._trie.get(model, key)
            target = min(shared, want)
            cache = copy.deepcopy(entry.cache)
            pos = cut_back(cache, entry.length, target, entry.checkpoints)
            if pos <= 0:
                continue
            self._touch(model, key, entry.cache_type)
            self.stats.hits += 1
            self.stats.tokens_found += shared
            self.stats.tokens_restored += pos
            carried = {p: s for p, s in entry.checkpoints.items() if p <= pos}
            stateful = checkpoint_layers(cache)
            if stateful and pos == entry.length:
                # Restored whole: the entry's end state is the restore point
                # this request stands on. Carried along (shared, not copied),
                # it survives the entry being replaced or evicted before the
                # request finishes. A head sidecar already there stays.
                end = dict(carried.get(pos, {}))
                for i in stateful:
                    if i not in end:
                        end[i] = (
                            entry.cache[i].cache
                            if isinstance(entry.cache[i], ArraysCache)
                            else snapshot_window(entry.cache[i])
                        )
                carried[pos] = end
            if len(key) == len(tokens):
                kind = "exact"
            elif len(key) < len(tokens):
                kind = "shorter"
            else:
                kind = "longer"
            return Hit(cache, pos, kind, carried)
        return None

    # -- insert and eviction ------------------------------------------------

    def insert(
        self,
        model: Any,
        tokens: list[int],
        cache: list[Any],
        checkpoints: dict[int, dict] | None = None,
        cache_type: str = "assistant",
        file: str | None = None,
        resume_at: int | None = None,
    ) -> bool:
        """Takes a finished cache in, in place of the entries it continues.
        `resume_at` is where the next turn is expected to go back to.
        Returns False for one that the budget has no room for even alone, which
        leaves every other entry as it is."""
        entry = Entry(
            cache, len(tokens), dict(checkpoints or {}), cache_type, file=file
        )
        room = self.max_bytes
        if cache_type == "assistant":
            # Conversations go before system entries.
            room -= sum(self._trie.get(*key).nbytes for key in self._lru["system"])
        entry.shrink(room, resume_at)
        if entry.nbytes > room:
            # It would push every other conversation out, and then go itself.
            self.stats.refused_for_size += 1
            logger.warning(
                "prompt cache: %d tokens not kept, they take %.2f GiB and it has "
                "room for %.2f GiB",
                len(tokens),
                entry.nbytes / 2**30,
                room / 2**30,
            )
            return False
        # extract() hands out lazy slices of the batch buffers; evaluated
        # here they own their bytes and the batch can be released.
        mx.eval(*_cache_arrays(cache))
        prev = self._trie.add(model, tokens, entry)
        if prev is not None:
            self._forget(model, tokens, prev)
        self._nbytes += entry.nbytes
        self._lru[cache_type].append((model, tokens))
        # Prefixes this entry can be cut back to are redundant copies - except
        # a system entry, which exists to outlive the conversations above it.
        stateful = checkpoint_layers(cache)
        cuttable = all(
            c.is_trimmable() for i, c in enumerate(cache) if i not in stateful
        )
        for prefix_len, old in self._trie.pop_prefixes(model, tokens):
            if old.cache_type == "system" or not cuttable:
                self._trie.add(model, tokens[:prefix_len], old)  # keep it
                continue
            if stateful:
                # Whatever the old entry could restore, the new one can too:
                # its checkpoints and its end state (the recurrent state at
                # prefix_len). Moved, not copied - the old KV cache is what
                # goes away. One entry per conversation, not one per turn.
                inherited = dict(old.checkpoints)
                end = dict(inherited.get(prefix_len, {}))
                for i in stateful:
                    if i not in end:
                        end[i] = (
                            old.cache[i].cache
                            if isinstance(old.cache[i], ArraysCache)
                            else snapshot_window(old.cache[i])
                        )
                inherited[prefix_len] = end
                for position, snap in sorted(inherited.items(), reverse=True):
                    size = _snapshot_bytes(snap)
                    if (
                        position <= prefix_len
                        and position not in entry.checkpoints
                        and entry.nbytes + size <= room
                    ):
                        entry.add_checkpoint(position, snap)
                        self._nbytes += size
            self._nbytes -= old.nbytes
            self._remove_lru(model, tokens[:prefix_len])
        self._evict()
        return True

    def has(self, model: Any, tokens: list[int]) -> bool:
        try:
            return self._trie.get(model, tokens) is not None
        except KeyError:
            return False

    def insert_prefix(
        self,
        model: Any,
        tokens: list[int],
        cache: list[Any],
        checkpoints: dict[int, dict],
        upto: int,
        cache_type: str = "system",
    ) -> bool:
        """Store the first ``upto`` tokens of a finished cache as an entry of
        its own; a recurrent layer needs a checkpoint at exactly ``upto``.
        Returns False when the prefix is already stored, cannot be cut or is
        larger than the budget."""
        if upto <= 0 or upto > len(tokens) or self.has(model, tokens[:upto]):
            return False
        copy_ = copy.deepcopy(cache)
        if cut_back(copy_, len(tokens), upto, checkpoints) != upto:
            return False
        compact_kv(copy_)
        kept = {p: s for p, s in checkpoints.items() if p <= upto}
        return self.insert(model, tokens[:upto], copy_, kept, cache_type)

    def _touch(self, model, key, cache_type) -> None:
        q = self._lru[cache_type]
        try:
            q.remove((model, key))
        except ValueError:
            return
        q.append((model, key))

    def _forget(self, model, key, entry) -> None:
        self._nbytes -= entry.nbytes
        self._remove_lru(model, key)

    def _remove_lru(self, model, key) -> None:
        for q in self._lru.values():
            try:
                q.remove((model, key))
                return
            except ValueError:
                pass

    @property
    def system_cap(self) -> int:
        """System entries outlive conversations, but only so many: past a
        quarter of the store they would crowd every conversation out."""
        return max(1, self.max_entries // 4)

    def _pop_victim(self):
        # Assistant entries go first, then system; within a type the least
        # recently used (surplus system entries went in _evict already).
        for kind in _ORDER:
            if self._lru[kind]:
                return self._lru[kind].popleft()
        return None

    def evict_one(self) -> bool:
        """Drop the entry the eviction order names next, whatever the
        budgets say - the memory a stalled prefill needs. False when the
        store is empty."""
        victim = self._pop_victim()
        if victim is None:
            return False
        model, key = victim
        self._nbytes -= self._trie.pop(model, key).nbytes
        self.stats.evicted_for_memory += 1
        return True

    def _evict(self) -> None:
        while len(self._lru["system"]) > self.system_cap:
            model, key = self._lru["system"].popleft()
            self._nbytes -= self._trie.pop(model, key).nbytes
        while len(self) > self.max_entries or self._nbytes > self.max_bytes:
            victim = self._pop_victim()
            if victim is None:
                return
            model, key = victim
            self._nbytes -= self._trie.pop(model, key).nbytes

    def entries(self):
        """(key, entry) in the order a save writes them: system entries,
        then assistant entries, newest first within a type."""
        for kind in reversed(_ORDER):
            for model, key in reversed(self._lru[kind]):
                yield key, self._trie.get(model, key)

    def describe(self) -> dict:
        s = self.stats
        return {
            "entries": len(self),
            "bytes": self._nbytes,
            "lookups": s.lookups,
            "hits": s.hits,
            "tokens_found": s.tokens_found,
            "tokens_restored": s.tokens_restored,
            "evicted_for_memory": s.evicted_for_memory,
            "refused_for_size": s.refused_for_size,
            "by_type": {k: len(q) for k, q in self._lru.items()},
        }

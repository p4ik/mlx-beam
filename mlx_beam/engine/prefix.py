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
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.generate import _cache_arrays
from mlx_beam._vendor.mlx_lm.models.cache import (
    ArraysCache,
    BatchRotatingKVCache,
    CacheList,
    RotatingKVCache,
)
from mlx_beam.engine.token_trie import TokenTrie, shared_tokens

logger = logging.getLogger(__name__)

# Bytes of a recurrent snapshot are counted like cache bytes.
# Eviction order: assistant entries (the conversations) go before the
# system entries (what they begin with, kept under their own cap). What a prompt
# in the queue starts from goes after all others.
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


def state_of(c: Any) -> list:
    """What a checkpoint holds of this layer, without a copy: for a cache of an entry,
    which nobody writes into."""
    if isinstance(c, ArraysCache):
        return c.cache
    return [c.keys, c.values, c.offset, c.keep, c.max_size, c._idx]


def put_state(c: Any, state: list) -> None:
    """The reverse of `state_of`; `cut_back` copies, for a row that writes."""
    if isinstance(c, ArraysCache):
        c.cache = list(state)
    else:
        c.keys, c.values, c.offset, c.keep, c.max_size, c._idx = state


def checkpoint_layers(cache: list[Any]) -> list[int]:
    """Layers a boundary checkpoint must capture: recurrent state and
    sliding windows. Full-attention layers trim to any position."""
    return sorted(set(recurrent_layers(cache)) | set(window_layers(cache)))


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


def _snapshot_arrays(snap: dict) -> list[mx.array]:
    # A window snapshot carries scalars next to its arrays; only arrays weigh.
    return [a for state in snap.values() for a in state if isinstance(a, mx.array)]


def _snapshot_bytes(snap: dict) -> int:
    return sum(a.nbytes for a in _snapshot_arrays(snap))


class Turn(NamedTuple):
    """Where the last turn of a conversation stands in the key of its entry."""

    # Where what opens the last answer begins, the call of a tool among them.
    answer: int
    # The same for the first answer to the last question, before every call of a tool;
    # None: not known.
    question: int | None = None
    # See `GenerationRequest.follows_answer`.
    follows_answer: bool = False


def next_start(positions: list[int], resume_at: int | None) -> int | None:
    """The checkpoint that the next turn starts from: the last one at or before
    `resume_at`, where it goes back to, else the last."""
    if resume_at is not None:
        positions = [p for p in positions if p <= resume_at] or positions
    return max(positions, default=None)


@dataclass
class Entry:
    cache: list[Any]
    length: int
    # position -> layer index -> state at that position, and the draft
    # head's history under HEAD (empty for plain models without a head)
    checkpoints: dict[int, dict]
    cache_type: str
    # All that it holds, as its file does; in memory others can hold a part of it.
    nbytes: int = 0
    # The file an entry was read from or written to; None for one the
    # process computed and has not written.
    file: str | None = None
    # None for a system entry and where its file does not say it.
    turn: Turn | None = None
    # The states behind this position can come from a fast verify of drafts, which
    # rounds in another way than single steps; None: no state does.
    fast_from: int | None = None

    def __post_init__(self):
        self.nbytes = sum(c.nbytes for c in self.cache) + sum(
            _snapshot_bytes(s) for s in self.checkpoints.values()
        )

    def arrays(self) -> Iterator[mx.array]:
        yield from _cache_arrays(self.cache)
        for snap in self.checkpoints.values():
            yield from _snapshot_arrays(snap)

    def end_state(self) -> dict[int, list]:
        """What a checkpoint at the end holds: the arrays of the cache themselves, so
        they are counted once."""
        return {i: state_of(self.cache[i]) for i in checkpoint_layers(self.cache)}

    def add_checkpoint(self, position: int, snap: dict[int, list]) -> None:
        self.checkpoints[position] = snap
        self.nbytes += _snapshot_bytes(snap)

    def drop_checkpoint(self, position: int) -> None:
        self.nbytes -= _snapshot_bytes(self.checkpoints.pop(position))

    def shrink(
        self,
        room: int,
        resume_at: int | None = None,
        shared: Collection[int] = (),
    ) -> None:
        """Drops checkpoints until the entry fits, the oldest first, but none of
        `shared`, which would free nothing. Where a layer
        cannot trim, the state of one stays, or the entry would serve only an
        exact continuation: the last one at or before `resume_at`, where the next
        turn goes back to, else the last one before the end."""
        kept = None
        if recurrent_layers(self.cache) or stuck_layers(self.cache):
            usable = usable_points(self.cache, self.checkpoints)
            kept = next_start([p for p in usable if p < self.length], resume_at)
        for position in sorted(self.checkpoints):
            if self.nbytes <= room:
                return
            if position != kept and position not in shared:
                self.drop_checkpoint(position)
        has_history = HEAD in self.checkpoints.get(kept, {})
        if self.nbytes > room and has_history and kept not in shared:
            # Without its history a draft head starts anew.
            snap = self.checkpoints[kept]
            self.drop_checkpoint(kept)
            self.add_checkpoint(kept, {i: s for i, s in snap.items() if i != HEAD})


@dataclass
class Hit:
    # The key of the entry, and how many tokens it shares with the prompt.
    key: list[int]
    shared: int
    cache: list[Any]
    # tokens the restored cache already covers; the rest needs a prefill
    covered: int
    kind: str  # "exact", "longer", "shorter"
    # the entry's checkpoints at or before ``covered``, still valid - and
    # for a recurrent model always one at ``covered`` itself
    checkpoints: dict[int, dict] = field(default_factory=dict)
    # `Turn.question` of the entry, where the prompt has that question too.
    question: int | None = None
    # `Entry.fast_from`, where the restored cache goes past it.
    fast_from: int | None = None


class Origin(NamedTuple):
    """What a prompt starts from: the key of the entry, None without one, and how
    many tokens it shares."""

    key: list[int] | None
    shared: int
    # `Hit.question`
    question: int | None = None
    # `Hit.fast_from`
    fast_from: int | None = None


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


def last_boundary(cache: list[Any], entry_len: int, target: int, checkpoints) -> int:
    """The last position at or before target that a cache can be cut back to, or
    -1 when no boundary works (a recurrent layer without a checkpoint there)."""
    if target >= entry_len:
        return entry_len
    held = {*recurrent_layers(cache), *stuck_layers(cache)}
    if not all(c.is_trimmable() for i, c in enumerate(cache) if i not in held):
        return -1
    if not held:
        return target
    points = usable_points(cache, checkpoints)
    return max((p for p in points if p <= target), default=-1)


def cut_back(cache: list[Any], entry_len: int, target: int, checkpoints) -> int:
    """Cut a restored cache to its `last_boundary`, the position it then stands
    at. At -1 it stays as it is."""
    pos = last_boundary(cache, entry_len, target, checkpoints)
    if pos in (-1, entry_len):
        return pos
    rec = recurrent_layers(cache)
    stuck = stuck_layers(cache)
    for i, c in enumerate(cache):
        if i in rec:
            c.cache = [
                None if a is None else copy.deepcopy(a) for a in checkpoints[pos][i]
            ]
        elif i in stuck:
            restore_window(c, checkpoints[pos][i])
        else:
            c.trim(entry_len - pos)
    return pos


def earliest(*positions: int | None) -> int | None:
    """The first of the positions; None where none is known."""
    return min((p for p in positions if p is not None), default=None)


def before_the_fast_verify(
    key: list[int], entry: Entry
) -> tuple[list[int], Entry] | None:
    """The entry up to the last position that it can be cut back to without a state
    of the fast verify; itself where it has none. None: there is no such position.
    The caches of `entry` are cut in place."""
    if entry.fast_from is None or entry.fast_from >= entry.length:
        return key, entry
    at = cut_back(entry.cache, entry.length, entry.fast_from, entry.checkpoints)
    if at <= 0:
        return None
    compact_kv(entry.cache)
    checkpoints = {p: s for p, s in entry.checkpoints.items() if p <= at}
    return key[:at], Entry(entry.cache, at, checkpoints, entry.cache_type)


class PrefixStore:
    def __init__(self, max_entries: int = 16, max_bytes: int = 1 << 63):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._trie: TokenTrie[Entry] = TokenTrie()
        self._lru: dict[str, deque] = {k: deque() for k in _ORDER}
        # What all entries take, and by its `id` how many times they hold an array:
        # one that several share counts once.
        self._nbytes = 0
        self._holds: Counter[int] = Counter()
        self.stats = StoreStats()
        # The prompts that wait, in the order they come in: a number of its own, the
        # model and the key of each. What they start from is evicted last.
        self.queue: Callable[[], Iterable[tuple[int, Any, list[int]]]] = lambda: ()
        # Asked before a part of an entry is copied into one of its own.
        self.has_room_for: Callable[[int], bool] = lambda size: True
        # By that number. A prompt is looked up again only after a change that can
        # give it another entry: with 100 in the queue that share a start of 128,000
        # tokens an insert that evicts takes 5 ms, and 110 with a search for all
        # (2026-12-24, M5 Ultra).
        self._needs: dict[int, Origin] = {}

    def __len__(self) -> int:
        return sum(len(q) for q in self._lru.values())

    @property
    def nbytes(self) -> int:
        return self._nbytes

    # -- lookup -------------------------------------------------------------

    def fetch(self, model: Any, tokens: list[int]) -> Hit | None:
        """A deep copy of the best entry, cut back so at least one token of
        ``tokens`` remains to prefill; None on a miss. Nothing counts and no entry
        moves in the eviction order before the prompt starts (`took`)."""
        found = self._best(model, tokens)
        if found is None:
            return None
        key, entry, shared, target = found
        cache = copy.deepcopy(entry.cache)
        pos = cut_back(cache, entry.length, target, entry.checkpoints)
        carried = {p: s for p, s in entry.checkpoints.items() if p <= pos}
        if pos == entry.length and (end := entry.end_state()):
            # Restored whole: the entry's end state is the restore point
            # this request stands on. Carried along (shared, not copied),
            # it survives the entry being replaced or evicted before the
            # request finishes. A head sidecar already there stays.
            carried[pos] = {**end, **carried.get(pos, {})}
        if len(key) == len(tokens):
            kind = "exact"
        elif len(key) < len(tokens):
            kind = "shorter"
        else:
            kind = "longer"
        question = None if entry.turn is None else entry.turn.question
        if question is not None and question > shared:
            question = None
        fast_from = entry.fast_from
        if fast_from is not None and fast_from >= pos:
            fast_from = None
        return Hit(key, shared, cache, pos, kind, carried, question, fast_from)

    def _best(self, model, tokens) -> tuple[list[int], Entry, int, int] | None:
        """The entry a prompt starts from: its key, the entry, the tokens it shares
        and those of them it may cover. Nothing is copied."""
        want = len(tokens) - 1  # the generator needs one token to start
        # An entry that cannot be cut back to a usable boundary yields to the next.
        for key, entry, shared in self._trie.search(model, tokens):
            target = min(shared, want)
            at = last_boundary(entry.cache, entry.length, target, entry.checkpoints)
            if at > 0:
                return key, entry, shared, target
        return None

    def took(self, model: Any, hit: Hit | None) -> None:
        """A prompt starts from what `fetch` gave for it."""
        self.stats.lookups += 1
        if hit is None:
            return
        self._touch(hit.key)
        self.stats.hits += 1
        self.stats.tokens_found += hit.shared
        self.stats.tokens_restored += hit.covered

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
        turn: Turn | None = None,
        origin: Origin | None = None,
        fast_from: int | None = None,
    ) -> bool:
        """Takes a finished cache in, in place of the entries it continues.
        `resume_at`: see `GenerationRequest`. `origin`: what its request started from.
        `fast_from`: see `Entry`.
        Returns False for one that the budget has no room for even alone, and for a
        system entry without a place in the store: every other entry stays as it
        is."""
        if cache_type == "system" and not self.system_cap:
            return False
        entry = Entry(
            cache,
            len(tokens),
            dict(checkpoints or {}),
            cache_type,
            file=file,
            turn=turn,
            fast_from=fast_from,
        )
        room, shared = self.max_bytes, set()
        if cache_type == "assistant":
            # Conversations go before system entries, and hold some of their states.
            held = {
                id(a): a.nbytes
                for key in self._lru["system"]
                for a in self._trie.get(*key).arrays()
            }
            shared = {
                position
                for position, snap in entry.checkpoints.items()
                if all(id(a) in held for a in _snapshot_arrays(snap))
            }
            room -= sum(held.values())
            room += sum(_snapshot_bytes(entry.checkpoints[p]) for p in shared)
        entry.shrink(room, resume_at, shared)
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
        tokens, prev = self._trie.add(model, tokens, entry)
        self._hold(entry.arrays())
        if prev is None:
            self._changed(tokens, new=entry)
        else:
            # Its own heir where it can be cut back to all points of the one before.
            is_heir = prev.checkpoints.keys() <= entry.checkpoints.keys()
            self._forget(tokens, prev, heir=tokens if is_heir else None)
        self._lru[cache_type].append((model, tokens))
        # Prefixes this entry can be cut back to are redundant copies - except
        # a system entry, which exists to outlive the conversations above it.
        stateful = checkpoint_layers(cache)
        cuttable = all(
            c.is_trimmable() for i, c in enumerate(cache) if i not in stateful
        )
        for prefix, old in self._trie.pop_prefixes(model, tokens):
            prefix_len = len(prefix)
            if old.cache_type == "system" or not cuttable:
                self._trie.add(model, prefix, old)  # keep it
                continue
            if stateful:
                # Whatever the old entry could restore, the new one can too:
                # its checkpoints and its end state (the recurrent state at
                # prefix_len). Moved, not copied - the old KV cache is what
                # goes away. One entry per conversation, not one per turn.
                inherited = dict(old.checkpoints)
                end = {**old.end_state(), **inherited.get(prefix_len, {})}
                inherited[prefix_len] = end
                for position, snap in sorted(inherited.items(), reverse=True):
                    size = _snapshot_bytes(snap)
                    if (
                        position <= prefix_len
                        and position not in entry.checkpoints
                        and entry.nbytes + size <= room
                    ):
                        entry.add_checkpoint(position, snap)
                        self._hold(_snapshot_arrays(snap))
                        if old.fast_from is not None and position > old.fast_from:
                            entry.fast_from = earliest(entry.fast_from, old.fast_from)
            self._forget(prefix, old, heir=tokens)
        # An entry that cannot be cut back serves nothing but what goes on from its end.
        if cuttable and origin and self._is_taken_on(model, origin, tokens, turn):
            old = self._trie.pop(model, origin.key)
            self._forget(origin.key, old, heir=tokens)
        self._evict()
        return True

    def _is_taken_on(
        self, model: Any, origin: Origin, tokens: list[int], turn: Turn | None
    ) -> bool:
        """Whether the new entry goes on with the conversation of the one its request
        started from, which then has only an old answer more. They part where the
        template leaves the reasoning out: in the last answer there, or, once the next
        question came, in any answer since the question before. A question in the middle
        of a loop of tools goes on with nothing: it can be that of a subagent."""
        known = [key for of, key in self._lru["assistant"] if of == model]
        if turn is None or not any(key is origin.key for key in known):
            return False
        old, at = self._trie.get(model, origin.key).turn, origin.shared
        # A prompt that was cut short can end before the two part.
        if old is None or at >= len(tokens):
            return False
        is_question = turn.question == turn.answer
        if is_question and not turn.follows_answer:
            return False
        first = old.question if is_question and old.question is not None else old.answer
        if not first <= at < turn.answer:
            return False
        # The prompt tells not whose answer it had: another agent with the same
        # question can be in the middle of its loop, whatever each answered.
        others = (key for key in known if key is not origin.key and key is not tokens)
        if any(shared_tokens(key, origin.key) >= first for key in others):
            return False
        self._needed()
        # A prompt in the queue can go on from that answer.
        return not any(
            need.key is origin.key and need.shared > at for need in self._needs.values()
        )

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
        fast_from: int | None = None,
    ) -> bool:
        """Store the first ``upto`` tokens of a finished cache as an entry of
        its own; a recurrent layer needs a checkpoint at exactly ``upto``.
        Returns False when the prefix is already stored, cannot be cut or is
        larger than the budget, or there is no place for a system entry or a copy."""
        if upto <= 0 or upto > len(tokens) or self.has(model, tokens[:upto]):
            return False
        if cache_type == "system" and not self.system_cap:
            return False
        copy_ = copy.deepcopy(cache)
        if cut_back(copy_, len(tokens), upto, checkpoints) != upto:
            return False
        compact_kv(copy_)
        if not self.has_room_for(sum(c.nbytes for c in copy_)):
            return False
        # The conversation holds the state there as well: one array, counted once.
        stateful = checkpoint_layers(copy_)
        for i, state in checkpoints.get(upto, {}).items():
            if i in stateful:
                put_state(copy_[i], state)
        kept = {p: s for p, s in checkpoints.items() if p <= upto}
        if fast_from is not None and fast_from >= upto:
            fast_from = None
        return self.insert(
            model, tokens[:upto], copy_, kept, cache_type, fast_from=fast_from
        )

    # A key is told by the list the trie keeps: two that are as long and begin alike
    # would be compared over all of that, for each entry and each prompt.

    def _touch(self, key) -> None:
        for kind, q in self._lru.items():
            used = [e for e in q if e[1] is key]
            self._lru[kind] = deque([e for e in q if e[1] is not key] + used)

    def _hold(self, arrays: Iterable[mx.array]) -> None:
        for a in arrays:
            self._holds[id(a)] += 1
            if self._holds[id(a)] == 1:
                self._nbytes += a.nbytes

    def _let_go(self, arrays: Iterable[mx.array]) -> None:
        for a in arrays:
            self._holds[id(a)] -= 1
            if not self._holds[id(a)]:
                del self._holds[id(a)]
                self._nbytes -= a.nbytes

    def _forget(self, key, entry, heir=None) -> None:
        """An entry has left the trie; `heir` is the key that goes on from it."""
        self._let_go(entry.arrays())
        for kind, q in self._lru.items():
            self._lru[kind] = deque(e for e in q if e[1] is not key)
        self._changed(key, heir)

    def _changed(self, key, heir=None, new: Entry | None = None) -> None:
        """An entry came (`new`) or went. A prompt has to be looked up again where it
        started from that one, or can share more with it: where both go on with the
        same token behind what the prompt shares now. The heir of an entry takes over
        its prompts, since it can do all that the entry could. So does a new one that
        shares as much and is not longer: a search takes the shorter one, and of equals
        the one on the newer branch, which nearly always is the new one."""
        kept, starts = {}, {}
        for number, _, tokens in self.queue() if self._needs else ():
            need = self._needs.get(number)
            if need is None:
                continue
            n = need.shared
            if need.key is key:
                if heir is not None:
                    kept[number] = Origin(heir, n)
            elif n < min(len(key), len(tokens)) and key[n] == tokens[n]:
                continue
            elif new is None or need.key is None or not n <= len(key) <= len(need.key):
                kept[number] = need
            else:
                # Once for all prompts that start from one entry at one place: they are
                # compared over all of it.
                target = min(n, len(tokens) - 1)
                case = id(need.key), n, target
                if case not in starts:
                    starts[case] = need.key
                    if shared_tokens(key, need.key) >= n:
                        points = new.checkpoints
                        at = last_boundary(new.cache, new.length, target, points)
                        starts[case] = key if at > 0 else None
                if starts[case] is not None:
                    kept[number] = Origin(starts[case], n)
        self._needs = kept

    def _needed(self) -> dict[int, int]:
        """By the `id` of its key, how many prompts come in before the first that
        starts from an entry."""
        needs, places = {}, {}
        for place, (number, model, tokens) in enumerate(self.queue()):
            if (need := self._needs.get(number)) is None:
                found = self._best(model, tokens)
                need = Origin(found[0], found[2]) if found else Origin(None, 0)
            needs[number] = need
            if need.key is not None:
                places.setdefault(id(need.key), place)
        self._needs = needs
        return places

    @property
    def system_cap(self) -> int:
        """System entries outlive conversations, but only so many: past a
        quarter of the store they would crowd every conversation out. A single
        place is for the conversation, which holds its system block too."""
        return max(1, self.max_entries // 4) if self.max_entries > 1 else 0

    def _drop_one(self, kinds: tuple[str, ...] = _ORDER) -> bool:
        """The entry goes that the queue can spare: one that no prompt there starts
        from, else the one that is needed last. Among those that can go, assistant
        entries before system ones, and within a type the least recently used."""
        entries = [entry for kind in kinds for entry in self._lru[kind]]
        if not entries:
            return False
        needed = self._needed()
        spare = (entry for entry in entries if id(entry[1]) not in needed)
        victim = next(spare, None) or max(entries, key=lambda e: needed[id(e[1])])
        self._forget(victim[1], self._trie.pop(*victim))
        return True

    def evict_one(self) -> bool:
        """Drop the entry the eviction order names next, whatever the
        budgets say - the memory a stalled prefill needs. False when the
        store is empty."""
        if not self._drop_one():
            return False
        self.stats.evicted_for_memory += 1
        return True

    def _evict(self) -> None:
        while len(self._lru["system"]) > self.system_cap:
            self._drop_one(("system",))
        while len(self) > self.max_entries or self._nbytes > self.max_bytes:
            if not self._drop_one():
                return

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

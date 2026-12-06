"""Prompt lookup: drafts copied from the row's own context.

A row's context is its prompt - the part the prefix store covered included -
and every token it went through since. When the last `min_match` tokens, the
newest being the token the target just sampled, occurred before, the tokens
that followed that occurrence are the draft (prompt lookup, Saxena 2023): no
forward, no head, a copy the verify keeps where the target writes the same.
Agent loops repeat tool output, JSON and code nearly verbatim; prose rarely
repeats, and a gate per row stops the copies there.

`ChainedProposer` asks the lookup first and the draft head where it finds
nothing: per row and cycle one of them drafts, and the other is handed the
pair it did not draft from, so the head's history stays what it is alone.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import mlx.core as mx

from mlx_beam.engine.proposer import takes_tokens

# Earlier start positions kept per n-gram, the newest; the longest match
# among them wins (placeholder).
OCCURRENCES = 3
# Drafts past this length need the row's copies to hold (placeholder).
GATE_BASE = 8
# Long drafts in a row that held under half before a row's drafts are cut
# to GATE_BASE (mlx-dspark's value; placeholder here).
GATE_LONG_MISSES = 2
# Lookup cycles in a row with nothing held before a row parks (placeholder).
GATE_MIN_CYCLES = 8
# A cut row probes a long draft every this many cycles, a parked row every
# this many calls (mlx-dspark's value; placeholder here).
GATE_PROBE_EVERY = 8

# What the prefix store's identity reads of a head (cli.cache_identity).
HEAD_IDENTITY = ("files", "form", "bits", "group_size", "norms_shifted", "source")


def _empty() -> mx.array:
    return mx.array([], dtype=mx.uint32)


class _GateRow:
    __slots__ = (
        "long_misses",
        "unscaled",
        "cycles",
        "empty",
        "parked",
        "calls",
        "probe",
    )

    def __init__(self):
        self.long_misses = 0
        self.unscaled = False
        self.cycles = 0
        self.empty = 0
        self.parked = False
        self.calls = 0
        self.probe: str | None = None


class LookupGate:
    """Per row, in tokens held - 8 of 16 held are 9 tokens from one forward,
    a gain: after GATE_LONG_MISSES long drafts in a row that held under
    half the row's drafts are cut to GATE_BASE, and a long probe every
    GATE_PROBE_EVERY cycles that holds half lifts the cut; after
    GATE_MIN_CYCLES cycles in a row that held nothing the row drafts
    nothing, and a probe at GATE_BASE every GATE_PROBE_EVERY calls that
    holds a token lifts the park. Copies hold near all or near nothing, and
    one row's prose must not stop another row's repetition."""

    def __init__(self):
        self._rows: dict[int, _GateRow] = {}
        self.probes = 0
        self.lifted = 0

    def _row(self, uid: int) -> _GateRow:
        row = self._rows.get(uid)
        if row is None:
            row = self._rows[uid] = _GateRow()
        return row

    def open(self, uid: int) -> bool:
        """Whether the row looks for a copy at this call."""
        row = self._rows.get(uid)
        if row is None or not row.parked:
            return True
        row.calls += 1
        return row.calls % GATE_PROBE_EVERY == 0

    def length(self, uid: int, n: int) -> int:
        """How much of a copy of `n` tokens the row drafts now."""
        row = self._row(uid)
        row.probe = None
        if row.parked:
            row.probe = "park"
            self.probes += 1
            return min(n, GATE_BASE)
        if not row.unscaled:
            return n
        row.cycles += 1
        if row.cycles % GATE_PROBE_EVERY == 0 and n > GATE_BASE:
            row.probe = "scale"
            self.probes += 1
            return n
        return min(n, GATE_BASE)

    def held(self, uid: int, drafted: int, accepted: int) -> None:
        """A draft of the row was verified: `accepted` of `drafted` held."""
        row = self._row(uid)
        probe, row.probe = row.probe, None
        if probe == "park":
            if accepted:
                row.parked = False
                self.lifted += 1
            return
        # A probe the cycle cut to the base tested no long copy.
        if probe == "scale" and drafted > GATE_BASE and 2 * accepted >= drafted:
            row.unscaled = False
            row.long_misses = 0
            self.lifted += 1
        row.empty = 0 if accepted else row.empty + 1
        if row.empty >= GATE_MIN_CYCLES:
            row.parked, row.calls, row.empty = True, 0, 0
        if drafted > GATE_BASE:
            if 2 * accepted < drafted:
                row.long_misses += 1
                if row.long_misses >= GATE_LONG_MISSES and not row.unscaled:
                    row.unscaled, row.cycles = True, 0
            else:
                row.long_misses = 0

    def drop(self, uid: int) -> None:
        self._rows.pop(uid, None)

    def describe(self) -> dict:
        rows = list(self._rows.values())
        return {
            "rows_parked": sum(r.parked for r in rows),
            "rows_unscaled": sum(r.unscaled for r in rows),
            "probes": self.probes,
            "lifted": self.lifted,
        }


class _Row:
    __slots__ = ("ctx", "index")

    def __init__(self):
        self.ctx: list[int] = []
        # n-gram -> its newest start positions in ctx
        self.index: dict[tuple[int, ...], deque] = {}


class LookupProposer:
    """Drafts copies from the row's context (module docstring). `depth` is
    its own cap, `--max-lookup-tokens`: it drafts up to that many whatever
    depth a cycle asks for, at depth 0 too. A match of m tokens drafts 2m,
    within the cap and the context. Nothing to do with the model: no
    forward, nothing in the prefix store. The engine's warm-up makes the
    target write zeros, on `engine.warmup_tokens` - zeros, 4 by default;
    with `min_match` above 3 set `[0] * (min_match + 1)` before `start()`."""

    kind = "lookup"
    # The regulator picks no depth for it, and the cycle asks it at depth 0.
    regulated = None
    free_depth = True

    # The CLI's defaults for --min-lookup-match and --max-lookup-tokens (placeholder).
    def __init__(self, min_match: int = 3, depth: int = 16):
        if min_match < 1 or depth < 1:
            raise ValueError("min_match and depth must be at least 1")
        self.min_match = min_match
        self.depth = depth
        self.gate = LookupGate()
        self._rows: dict[int, _Row] = {}
        # uid -> the length of the draft in flight
        self._drafted: dict[int, int] = {}
        self.matches = 0
        self.misses = 0
        self.drafted = 0
        self.accepted = 0
        # Token comparisons the backward match ran, over all rows.
        self.compared = 0

    def _row(self, uid: int) -> _Row:
        row = self._rows.get(uid)
        if row is None:
            row = self._rows[uid] = _Row()
        return row

    def _extend(self, row: _Row, tokens) -> None:
        n, ctx, index = self.min_match, row.ctx, row.index
        for t in tokens:
            ctx.append(t)
            if len(ctx) >= n:
                key = tuple(ctx[-n:])
                starts = index.get(key)
                if starts is None:
                    starts = index[key] = deque(maxlen=OCCURRENCES)
                starts.append(len(ctx) - n)

    def _copy(self, row: _Row, y: int) -> tuple[int, int] | None:
        """(where the copy starts, match length) for the context plus `y`, or
        None. Searched before `y` joins the context, so the needle's own
        occurrence is not a candidate; the longest match wins, the newer on
        a tie."""
        n, ctx = self.min_match, row.ctx
        if len(ctx) < n - 1:
            return None
        starts = row.index.get((*ctx[len(ctx) - n + 1 :], y))
        if not starts:
            return None
        needle = len(ctx) + 1 - n
        # Past half the cap a longer match drafts no more.
        limit = (self.depth + 1) // 2
        best, best_m = -1, 0
        for i in reversed(starts):
            m = n
            while m < limit and i - 1 - (m - n) >= 0:
                self.compared += 1
                if ctx[i - 1 - (m - n)] != ctx[needle - 1 - (m - n)]:
                    break
                m += 1
            if m > best_m:
                best, best_m = i, m
        return best + n, best_m

    def propose(self, uid, hidden, token, choose=None, depth=None):
        self._drafted.pop(uid, None)
        row = self._rows.get(uid)
        if row is None or not self.gate.open(uid):
            return _empty()
        y = int(token.item())
        found = self._copy(row, y)
        if found is None:
            self.misses += 1
            return _empty()
        start, m = found
        ctx = row.ctx
        # The copy may run on into the needle, y included.
        n = min(self.depth, 2 * m, len(ctx) + 1 - start)
        n = self.gate.length(uid, n)
        draft = ctx[start : start + n]
        if len(draft) < n:
            draft.append(y)
        self.matches += 1
        self.drafted += n
        self._drafted[uid] = n
        # y joins the context only with a draft; without one `follow` brings it.
        self._extend(row, [y])
        return mx.array(draft, dtype=mx.uint32)

    def cut(self, uid: int, n: int) -> None:
        """The cycle verifies only the first `n` of the row's draft: those
        count as drafted, and the gate judges them."""
        drafted = self._drafted.get(uid)
        if drafted is not None and n < drafted:
            self.drafted -= drafted - n
            self._drafted[uid] = n

    def commit(self, uid: int, hidden, tokens: list[int]) -> None:
        drafted = self._drafted.pop(uid, None)
        if drafted is not None:
            self.accepted += len(tokens)
            self.gate.held(uid, drafted, len(tokens))
        self._extend(self._row(uid), [int(t) for t in tokens])

    def follow(self, uid: int, hidden, token: mx.array) -> None:
        # None: the prompt's last token, which `begin` brought already.
        if hidden is not None:
            self._extend(self._row(uid), [int(token.item())])

    def begin(self, uid, prompt_len, snapshot, tokens=None):
        self.drop(uid)
        self._extend(self._row(uid), tokens or ())

    def prime(self, uid, hidden, tokens, start):
        pass  # the prompt came whole with `begin`

    def snapshot(self, uid):
        return None

    def drop(self, uid: int) -> None:
        self._rows.pop(uid, None)
        self._drafted.pop(uid, None)
        self.gate.drop(uid)

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "min_match": self.min_match,
            "max_tokens": self.depth,
            "rows": len(self._rows),
            "matches": self.matches,
            "misses": self.misses,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "gate": self.gate.describe(),
        }


class ChainedProposer:
    """`first` (the lookup) before `second` (the draft head), per row and
    cycle: the head drafts where the lookup finds nothing, and never at
    depth 0 (a parked regulator), where the lookup alone is asked. The part
    that did not draft is handed the pair it would have drafted from, then
    both take the verify's outcome - the head's history stays the one it
    builds alone, and the lookup sees every token."""

    kind = "chain"
    free_depth = True

    def __init__(self, first: Any, second: Any):
        self.first = first
        self.second = second
        # The regulator picks the head's depth.
        self.regulated = second.kind
        self._takes_tokens = (takes_tokens(first), takes_tokens(second))
        # uid -> the part that drafted the proposal in flight, and its length
        self._source: dict[int, tuple[Any, int]] = {}
        self._pair: dict[int, tuple] = {}
        # Rows the lookup sits out (the warm-up's head row).
        self._skip: set[int] = set()
        self.drafted_by = {first.kind: 0, second.kind: 0}
        self.accepted_by = {first.kind: 0, second.kind: 0}

    @property
    def depth(self) -> int:
        return max(self.first.depth, self.second.depth)

    def source_of(self, uid: int) -> str | None:
        """The kind of the part that drafted the row's last proposal."""
        part, _ = self._source.get(uid, (None, 0))
        return None if part is None else part.kind

    def skip_lookup(self, uid: int) -> None:
        self._skip.add(uid)

    def propose(self, uid, hidden, token, choose=None, depth=None):
        self._source.pop(uid, None)
        self._pair.pop(uid, None)
        parts = [] if uid in self._skip else [self.first]
        if depth != 0:
            parts.append(self.second)
        for part in parts:
            drafts = part.propose(uid, hidden, token, choose, depth)
            if drafts.shape[0]:
                self._source[uid] = (part, drafts.shape[0])
                self._pair[uid] = (hidden, token)
                self.drafted_by[part.kind] += drafts.shape[0]
                return drafts
        return _empty()

    def cut(self, uid: int, n: int) -> None:
        part, drafted = self._source.get(uid, (None, 0))
        if part is None or n >= drafted:
            return
        self._source[uid] = (part, n)
        self.drafted_by[part.kind] -= drafted - n
        if hasattr(part, "cut"):
            part.cut(uid, n)

    def commit(self, uid: int, hidden, tokens: list[int]) -> None:
        part, _ = self._source.pop(uid, (None, 0))
        pair = self._pair.pop(uid, None)
        if part is not None:
            self.accepted_by[part.kind] += len(tokens)
            other = self.second if part is self.first else self.first
            other.follow(uid, *pair)
        self.first.commit(uid, hidden, tokens)
        self.second.commit(uid, hidden, tokens)

    def follow(self, uid, hidden, token):
        self._source.pop(uid, None)
        self._pair.pop(uid, None)
        self.first.follow(uid, hidden, token)
        self.second.follow(uid, hidden, token)

    def begin(self, uid, prompt_len, snapshot, tokens=None):
        for part, takes, state in zip(
            (self.first, self.second), self._takes_tokens, (None, snapshot), strict=True
        ):
            part.begin(uid, prompt_len, state, **({"tokens": tokens} if takes else {}))

    def prime(self, uid, hidden, tokens, start):
        self.first.prime(uid, hidden, tokens, start)
        self.second.prime(uid, hidden, tokens, start)

    def snapshot(self, uid):
        return self.second.snapshot(uid)

    def drop(self, uid: int) -> None:
        self._source.pop(uid, None)
        self._pair.pop(uid, None)
        self._skip.discard(uid)
        self.first.drop(uid)
        self.second.drop(uid)

    def describe(self) -> dict:
        head = self.second.describe()
        return {
            # The head's identity on top: the prefix store keys its sidecars on it.
            **{k: head[k] for k in HEAD_IDENTITY if k in head},
            "kind": self.kind,
            "proposers": [self.first.describe(), head],
            "drafted_by": dict(self.drafted_by),
            "accepted_by": dict(self.accepted_by),
        }

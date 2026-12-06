"""Prompt lookup: drafts copied from the row's own context. Not built yet:
the lookup drafts nothing, the chain hands everything to its second part."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

OCCURRENCES = 3
GATE_BASE = 8
GATE_LONG_MISSES = 2
GATE_MIN_CYCLES = 8
GATE_PROBE_EVERY = 8


def _empty() -> mx.array:
    return mx.array([], dtype=mx.uint32)


class LookupGate:
    def drop(self, uid: int) -> None:
        pass

    def describe(self) -> dict:
        return {"rows_parked": 0, "rows_unscaled": 0, "probes": 0, "lifted": 0}


class _Row:
    def __init__(self):
        self.ctx: list[int] = []
        self.index: dict = {}


class LookupProposer:
    kind = "lookup"
    regulated = None
    free_depth = True

    def __init__(self, min_match: int = 3, depth: int = 16):
        self.min_match = min_match
        self.depth = depth
        self.gate = LookupGate()
        self._rows: dict[int, _Row] = {}
        self.matches = self.misses = self.drafted = self.accepted = 0
        self.compared = 0

    def _row(self, uid: int) -> _Row:
        return self._rows.setdefault(uid, _Row())

    def _extend(self, row: _Row, tokens) -> None:
        row.ctx.extend(tokens)

    def propose(self, uid, hidden, token, choose=None, depth=None):
        return _empty()

    def commit(self, uid, hidden, tokens):
        self._extend(self._row(uid), [int(t) for t in tokens])

    def follow(self, uid, hidden, token):
        if hidden is not None:
            self._extend(self._row(uid), [int(token.item())])

    def begin(self, uid, prompt_len, snapshot, tokens=None):
        self._rows[uid] = _Row()
        self._extend(self._rows[uid], tokens or ())

    def prime(self, uid, hidden, tokens, start):
        pass

    def snapshot(self, uid):
        return None

    def drop(self, uid):
        self._rows.pop(uid, None)

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "min_match": self.min_match,
            "max_tokens": self.depth,
            "rows": 0,
            "matches": 0,
            "misses": 0,
            "drafted": 0,
            "accepted": 0,
            "gate": self.gate.describe(),
        }


class ChainedProposer:
    kind = "chain"
    free_depth = True

    def __init__(self, first: Any, second: Any):
        self.first = first
        self.second = second
        self.regulated = second.kind
        self.drafted_by = {first.kind: 0, second.kind: 0}
        self.accepted_by = {first.kind: 0, second.kind: 0}

    @property
    def depth(self) -> int:
        return self.second.depth

    @depth.setter
    def depth(self, value: int) -> None:
        self.second.depth = value

    def source_of(self, uid):
        return self.second.kind

    def skip_lookup(self, uid):
        pass

    def propose(self, uid, hidden, token, choose=None, depth=None):
        return self.second.propose(uid, hidden, token, choose, depth)

    def commit(self, uid, hidden, tokens):
        self.second.commit(uid, hidden, tokens)

    def follow(self, uid, hidden, token):
        self.second.follow(uid, hidden, token)

    def begin(self, uid, prompt_len, snapshot, tokens=None):
        self.second.begin(uid, prompt_len, snapshot)

    def prime(self, uid, hidden, tokens, start):
        self.second.prime(uid, hidden, tokens, start)

    def snapshot(self, uid):
        return self.second.snapshot(uid)

    def drop(self, uid):
        self.first.drop(uid)
        self.second.drop(uid)

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "proposers": [self.first.describe(), self.second.describe()],
            "drafted_by": dict(self.drafted_by),
            "accepted_by": dict(self.accepted_by),
        }

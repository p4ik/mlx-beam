"""Where a token leaves a UTF-8 character open: what the reasoning budget
reads to finish a character before it forces a close."""

from __future__ import annotations

import mlx.core as mx

# UTF-8 writes a character in at most four bytes: three follow the lead.
MAX_MISSING = 3


def missing_after(missing: int, data: bytes) -> int:
    """Bytes the open character still needs after `data`, when it needed
    `missing` before. A byte that cannot continue it starts afresh."""
    for b in data:
        if missing and 0x80 <= b <= 0xBF:
            missing -= 1
        elif 0xC0 <= b <= 0xDF:
            missing = 1
        elif 0xE0 <= b <= 0xEF:
            missing = 2
        elif 0xF0 <= b <= 0xF7:
            missing = 3
        else:
            missing = 0
    return missing


def continues_only(data: bytes) -> bool:
    """`data` is continuation bytes only: it can only end a character."""
    return bool(data) and all(0x80 <= b <= 0xBF for b in data)


class UTF8Table:
    """Per token id of a vocabulary: the bytes a character still needs after
    the token, and the tokens that only continue a character. Built once
    per tokenizer; `vocab` holds each id's bytes."""

    def __init__(self, vocab: list[bytes]):
        need = [
            [missing_after(s, data) for data in vocab] for s in range(MAX_MISSING + 1)
        ]
        self._need = need
        # Each token the wait admits ends at least one byte.
        self.reserve = max(need[0], default=0)
        length = [len(data) if continues_only(data) else 0 for data in vocab]
        if self.reserve and 1 not in length:
            raise ValueError(
                "no token of one continuation byte: a character the reasoning "
                "budget cuts cannot be finished"
            )
        self._length = length
        # Device forms per logits width: a model's vocabulary can be wider
        # than its tokenizer's.
        self._rows: dict[tuple[int, int], mx.array] = {}
        self._waits: dict[tuple[int, int], mx.array] = {}

    def need(self, missing: int, token: int) -> int:
        """Bytes the open character needs after `token`, `missing` before."""
        row = self._need[missing]
        return row[token] if token < len(row) else 0

    def need_row(self, missing: int, vocab: int) -> mx.array:
        """`need(missing, t)` for every t below `vocab`, on the device."""
        row = self._rows.get((missing, vocab))
        if row is None:
            values = self._need[missing][:vocab]
            values += [0] * (vocab - len(values))
            row = self._rows[(missing, vocab)] = mx.array(values, dtype=mx.int8)
        return row

    def wait(self, missing: int, vocab: int) -> mx.array:
        """The tokens that may follow while `missing` bytes are open: only
        continuation bytes, `missing` at most."""
        mask = self._waits.get((missing, vocab))
        if mask is None:
            values = [0 < k <= missing for k in self._length[:vocab]]
            values += [False] * (vocab - len(values))
            mask = self._waits[(missing, vocab)] = mx.array(values)
        return mask

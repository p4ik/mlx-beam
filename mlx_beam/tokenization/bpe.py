"""Byte pair encoding by rank over the family's split expression.

The text is cut into pieces by one regular expression. A piece that is a
token is that token; any other piece starts as single bytes, and the
adjacent pair whose joined bytes have the lowest rank is merged, the
leftmost first, until no joined pair is a token.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from heapq import heapify, heappop, heappush

import regex

from mlx_beam.tokenization import unicode_classes

# The expression as the checkpoint's files write it.
SPLIT_EXPRESSION = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_CLASSES = (
    (r"\p{L}", unicode_classes.LETTER),
    (r"\p{M}", unicode_classes.MARK),
    (r"\p{N}", unicode_classes.NUMBER),
    (r"\s", unicode_classes.WHITE_SPACE),
)


def _spans(ranges: str) -> list[tuple[int, int]]:
    out = []
    for word in ranges.split():
        low, _, high = word.partition("-")
        out.append((int(low, 16), int(high or low, 16)))
    return out


def _class_body(ranges: str) -> str:
    return "".join(
        f"\\U{low:08x}" if low == high else f"\\U{low:08x}-\\U{high:08x}"
        for low, high in _spans(ranges)
    )


def _expression(letter: str, mark: str, number: str, space: str) -> str:
    """`SPLIT_EXPRESSION` over the four classes as given; the long s is what
    the reference's case folding adds to `'s`."""
    return (
        "'(?:[sSſ]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])"
        rf"|[^\r\n{letter}{number}]?[{letter}{mark}]+"
        rf"|[{number}]"
        rf"| ?[^{space}{letter}{mark}{number}]+[\r\n]*"
        rf"|[{space}]*[\r\n]+"
        rf"|[{space}]+(?![^{space}])"
        rf"|[{space}]+"
    )


class Splitter:
    """Cuts text into pieces with the classes of the pinned Unicode version.

    `regex` follows the newest Unicode version; a code point it puts in
    another class than the pinned tables would split, and so encode, another
    way. Its own classes are a table lookup and the written-out ones a scan
    of ranges (0.02 s against 0.45 s for 400,000 characters, 2026-12-06,
    Mac mini M4 Pro), so they serve every text that has no such code point.
    """

    def __init__(self):
        self._own = regex.compile(_expression(*(name for name, _ in _CLASSES)))
        self._pinned = None
        every = "".join(chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)
        differ: set[str] = set()
        for name, ranges in _CLASSES:
            pinned = {
                chr(cp) for low, high in _spans(ranges) for cp in range(low, high + 1)
            }
            differ.update(pinned.symmetric_difference(regex.findall(name, every)))
        self.differ = frozenset(differ)

    def pinned(self, text: str) -> list[str]:
        """The pieces by the written-out classes, whatever `regex` knows."""
        if self._pinned is None:
            bodies = (_class_body(ranges) for _, ranges in _CLASSES)
            self._pinned = regex.compile(_expression(*bodies))
        return self._pinned.findall(text)

    def __call__(self, text: str) -> list[str]:
        if self.differ.isdisjoint(text):
            return self._own.findall(text)
        return self.pinned(text)


@cache
def splitter() -> Splitter:
    """One for the process: it depends on the installed `regex` only."""
    return Splitter()


def merge_list(tokens: Sequence[bytes]) -> list[tuple[bytes, bytes]]:
    """The merges under which a BPE model that applies them in order gives
    the ids of the rank algorithm: for each token by rank, the two parts the
    algorithm leaves of its bytes. A token it leaves in more parts has
    none; only a piece that is the whole token reaches it."""
    ranks = {token: rank for rank, token in enumerate(tokens)}
    out = []
    for token in tokens:
        parts = [token[i : i + 1] for i in range(len(token))]
        while len(parts) > 2:
            pairs = [
                (ranks[parts[i] + parts[i + 1]], i)
                for i in range(len(parts) - 1)
                if parts[i] + parts[i + 1] in ranks
            ]
            if not pairs:
                break
            i = min(pairs)[1]
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        if len(parts) == 2:
            out.append((parts[0], parts[1]))
    return out


class RankBPE:
    """Encoder and decoder over a rank table and a table of control tokens.

    `tokens[rank]` is the token's bytes; `controls` maps a control token's
    text to its id. Control ids continue after the last rank.
    """

    def __init__(self, tokens: Sequence[bytes], controls: Mapping[str, int]):
        self._ranks = {token: rank for rank, token in enumerate(tokens)}
        self._controls = dict(controls)
        self._split = splitter()
        # Longest first: where one name starts another, the longer one is meant.
        names = sorted(self._controls, key=len, reverse=True)
        self._control_split = (
            regex.compile("|".join(regex.escape(name) for name in names))
            if names
            else None
        )
        table = list(tokens) + [b""] * len(self._controls)
        for name, token_id in self._controls.items():
            table[token_id] = name.encode()
        self._bytes = table

    def __len__(self) -> int:
        return len(self._bytes)

    def token_bytes(self, token_id: int) -> bytes:
        """The bytes of one id; a control token gives its text."""
        if not 0 <= token_id < len(self._bytes):
            raise KeyError(token_id)
        return self._bytes[token_id]

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(map(self.token_bytes, ids))

    def decode(self, ids: Iterable[int]) -> str:
        """The text of the ids; bytes that form no character become U+FFFD."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def encode(self, text: str, *, allow_special: bool) -> list[int]:
        """The ids of `text`. With `allow_special` a control token's text
        gives its id; without it the same text is encoded as plain text."""
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            # A lone surrogate has no UTF-8 form; the reference replaces it.
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        if not allow_special or self._control_split is None:
            return self._ordinary(text)
        ids: list[int] = []
        start = 0
        for match in self._control_split.finditer(text):
            if match.start() > start:
                ids.extend(self._ordinary(text[start : match.start()]))
            ids.append(self._controls[match.group()])
            start = match.end()
        if start < len(text):
            ids.extend(self._ordinary(text[start:]))
        return ids

    def _ordinary(self, text: str) -> list[int]:
        ranks = self._ranks
        ids: list[int] = []
        for piece in self._split(text):
            data = piece.encode("utf-8")
            rank = ranks.get(data)
            if rank is not None:
                ids.append(rank)
            else:
                ids.extend(self._merge(data))
        return ids

    def _merge(self, data: bytes) -> list[int]:
        """The ids of a piece that is no token itself.

        A part is named by its start offset; a popped pair counts only if
        both parts stand as pushed (same start, same rank: same bytes). One
        piece of 16,000 letters: 0.02 s, a scan per merge 8.1 s (2026-12-06,
        Mac mini M4 Pro).
        """
        ranks = self._ranks
        n = len(data)
        end = list(range(1, n + 1))
        before = list(range(-1, n - 1))
        heap = []
        for i in range(n - 1):
            rank = ranks.get(data[i : i + 2])
            if rank is not None:
                heap.append((rank, i))
        heapify(heap)
        while heap:
            rank, i = heappop(heap)
            j = end[i]
            # end is 0 for a part that was merged into its left neighbour.
            if j == 0 or j >= n or ranks.get(data[i : end[j]]) != rank:
                continue
            stop = end[j]
            end[i] = stop
            end[j] = 0
            if stop < n:
                before[stop] = i
                joined = ranks.get(data[i : end[stop]])
                if joined is not None:
                    heappush(heap, (joined, i))
            left = before[i]
            if left >= 0:
                joined = ranks.get(data[left:stop])
                if joined is not None:
                    heappush(heap, (joined, left))
        ids = []
        i = 0
        while i < n:
            ids.append(ranks[data[i : end[i]]])
            i = end[i]
        return ids

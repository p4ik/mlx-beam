"""Byte pair encoding over a rank table in tiktoken's format, by tiktoken.

The text is cut into pieces by one regular expression. A piece that is a
token is that token; any other piece starts as single bytes, and the
adjacent pair whose joined bytes have the lowest rank is merged, the
leftmost first, until no joined pair is a token.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from functools import cached_property
from queue import SimpleQueue

import regex
import tiktoken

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

# tiktoken's expression engine gives up on so many white space characters in a
# row without a line break (0.13.0 and 0.14.0, 2026-12-24, M5 Ultra).
LONG_SPACE = 999_999

# From this length on, one thread encodes all texts: tiktoken keeps the memory
# it used for white space, and keeps it per thread. 32 requests at once with
# 900,000 spaces left 617 MiB, through one thread 24 MiB (2026-12-24, M5 Ultra).
LONG_TEXT = 100_000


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


class _OneThread:
    """Runs calls one after the other on a daemon thread: the end of the
    process does not wait for them."""

    def __init__(self):
        self._start = threading.Lock()
        self._thread = threading.Thread()
        self._calls: SimpleQueue = SimpleQueue()

    def run(self, call: Callable, *args):
        """What `call` returns or raises."""
        result: Future = Future()
        with self._start:
            # A forked process has the object but not the thread.
            if not self._thread.is_alive():
                self._calls = SimpleQueue()
                self._thread = threading.Thread(
                    target=self._work,
                    args=(self._calls,),
                    name="beam-long-texts",
                    daemon=True,
                )
                self._thread.start()
            self._calls.put((result, call, args))
        return result.result()

    @staticmethod
    def _work(calls: SimpleQueue) -> None:
        while True:
            result, call, args = calls.get()
            try:
                result.set_result(call(*args))
            except BaseException as e:
                result.set_exception(e)
            # The wait for the next call would keep the text and the ids.
            del result, call, args


_long_texts = _OneThread()


class RankBPE:
    """Encoder and decoder over a rank table and a table of control tokens.

    `tokens[rank]` is the token's bytes; `controls` maps a control token's
    text to its id. Control ids continue after the last rank.
    """

    def __init__(self, tokens: Sequence[bytes], controls: Mapping[str, int]):
        self._ranks = {token: rank for rank, token in enumerate(tokens)}
        self._controls = dict(controls)
        self._encoding = self._build(SPLIT_EXPRESSION, self._controls)
        # Longest first: where one name starts another, the longer one is meant.
        names = sorted(self._controls, key=len, reverse=True)
        self._control_split = (
            regex.compile("|".join(regex.escape(name) for name in names))
            if names
            else None
        )

    def _build(self, expression: str, controls: dict[str, int]) -> tiktoken.Encoding:
        return tiktoken.Encoding(
            "mlx-beam",
            pat_str=expression,
            mergeable_ranks=self._ranks,
            special_tokens=controls,
        )

    @cached_property
    def _one_piece(self) -> tiktoken.Encoding:
        # Built for the first text that needs it: 56 ms and 50 MiB for 248,044
        # ranks (2026-12-24, M5 Ultra).
        return self._build(r"[\s\S]+", {})

    def __len__(self) -> int:
        return self._encoding.n_vocab

    def token_bytes(self, token_id: int) -> bytes:
        """The bytes of one id; a control token gives its text."""
        if not 0 <= token_id < len(self):
            raise KeyError(token_id)
        return self._encoding.decode_single_token_bytes(token_id)

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(map(self.token_bytes, ids))

    def decode(self, ids: Iterable[int]) -> str:
        """The text of the ids; bytes that form no character become U+FFFD."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def encode(self, text: str, *, allow_special: bool) -> list[int]:
        """The ids of `text`. With `allow_special` a control token's text
        gives its id; without it the same text is encoded as plain text. A
        lone surrogate has no UTF-8 form and counts as U+FFFD."""
        if len(text) < LONG_TEXT:
            return self._encode(text, allow_special)
        return _long_texts.run(self._encode, text, allow_special)

    def _encode(self, text: str, allow_special: bool) -> list[int]:
        if not allow_special or self._control_split is None:
            return self._ordinary(text)
        # The replacement of a lone surrogate can be a control token's text.
        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        # tiktoken's `allowed_special` copies all names on each call, 15 us for
        # 276 of them (2026-12-24, M5 Ultra), and a chat has many calls.
        ids: list[int] = []
        start = 0
        for match in self._control_split.finditer(text):
            if match.start() > start:
                ids += self._ordinary(text[start : match.start()])
            ids.append(self._controls[match.group()])
            start = match.end()
        if start < len(text):
            ids += self._ordinary(text[start:])
        return ids

    def _ordinary(self, text: str) -> list[int]:
        if len(text) < LONG_SPACE:
            return self._encoding.encode(text, disallowed_special=())
        return self._around_long_space(text)

    def _around_long_space(self, text: str) -> list[int]:
        """The ids of `text`, its long white space cut out as the pieces that
        `SPLIT_EXPRESSION` makes of it."""
        ids: list[int] = []
        start = 0
        # The loop checks the length: `regex` writes a counted repeat out, 0.5 s
        # and 518 MiB for this one (2026-12-24, M5 Ultra).
        for match in regex.finditer(r"[^\S\r\n]+", text):
            begin, end = match.span()
            # A line break takes the white space before it in a piece.
            if end - begin < LONG_SPACE or text[end : end + 1] in ("\r", "\n"):
                continue
            # The last character belongs to the text that follows.
            if end < len(text):
                end -= 1
            ids += self._encoding.encode(text[start:begin], disallowed_special=())
            ids += self._one_piece.encode_ordinary(text[begin:end])
            start = end
        return ids + self._encoding.encode(text[start:], disallowed_special=())

"""An answer that pauses for want of memory (`--max-memory-bytes`).

Its caches leave the memory, for the folder of the prompt cache on disk where
there is one. What decides how the text goes on stays: the sampler with its
position, the thinking budget, the progress in a stop sequence. The last token
drawn was not sent and no cache holds it: the answer goes on with it, so that no
cache is cut back, which one with a recurrent state or a sliding window could not
be. Read back from disk an answer goes on as if it had not paused. Without a file
its text is read again.
"""

from __future__ import annotations

import copy
import logging
import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx.utils import tree_map

from mlx_beam.engine import persist
from mlx_beam.engine.prefix import Entry, Hit, Origin
from mlx_beam.engine.request import ResultStream

logger = logging.getLogger(__name__)


def shapes(caches: list[Any]) -> list[Any]:
    """The same caches over arrays that are never computed: they say what it takes to
    have them back."""

    def empty(value: Any) -> Any:
        return mx.zeros_like(value) if isinstance(value, mx.array) else value

    caches = copy.deepcopy(caches)
    for cache in caches:
        for leaf in getattr(cache, "caches", None) or (cache,):
            for name, value in vars(leaf).items():
                setattr(leaf, name, tree_map(empty, value))
    return caches


@dataclass
class Paused:
    # The uid under which the request still counts as running.
    uid: int
    stream: ResultStream
    # What the caches held: the prompt and the answer up to the drawn token.
    tokens: list[int]
    # The response with that token, as the batch would have given it.
    drawn: Any
    # How many tokens may follow it.
    tokens_left: int
    sampler: Any
    processors: Any
    matcher: Any
    thinking: Any
    coupling: Any
    origin: Origin | None
    # From which token on its states are of the fast verify (`Entry.fast_from`).
    fast_from: int | None
    # The bytes of its caches and checkpoints, and the caches without their values.
    size: int
    shapes: list[Any]
    path: str | None = None
    # What `persist.read_entry` holds the file against.
    expected: dict | None = None

    @property
    def text(self) -> list[int]:
        return [*self.tokens, self.drawn.token]

    @property
    def disk_bytes(self) -> int:
        return 0 if self.expected is None else self.expected["bytes"]

    def reserve(self, folder: str, size: int) -> None:
        """A file of its own, readable for its owner alone, that counts as `size` bytes
        before they are written. No manifest names it: after a crash the next start
        removes it."""
        name = f"{persist.PAUSED}{secrets.token_hex(16)}.safetensors"
        path = os.path.join(folder, name)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.path = path
        try:
            os.truncate(fd, size)
        finally:
            os.close(fd)

    def write(self, key: list[int], entry: Entry, identity: dict) -> None:
        """The caches into that file."""
        head, vision = identity.get("head_digest"), identity.get("vision")
        size = persist.write_entry(self.path, key, entry, head, vision)
        self.expected = {
            "bytes": size,
            "classes": persist.class_tree(entry.cache),
            "vision": vision,
            "head_digest": head,
        }

    def read(self, admits: Callable[[int], bool]) -> Hit:
        """The caches back from the file, which stays until the answer goes on."""
        key, entry = persist.read_entry(self.path, self.expected, admits)
        n = entry.length
        return Hit(key, n, entry.cache, n, "shorter", entry.checkpoints)

    def forget_file(self) -> None:
        """A file that cannot be removed is no reason to end an answer: the next start
        removes it."""
        path, self.path, self.expected = self.path, None, None
        if path is None:
            return
        try:
            persist.unlink(path)
        except OSError:
            logger.exception("the file of a paused answer could not be removed")

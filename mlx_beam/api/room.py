"""Room in memory that requests share until the engine has read their prompts."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

logger = logging.getLogger("beam.room")

# How often a request that waits looks whether it is still wanted (placeholder).
CHECK_S = 1.0


class Room:
    """Room for `most` bytes or tokens. Alone, a request has room for any number."""

    def __init__(self, name: str, most: int):
        self.name = name
        self.most = most
        self.taken = 0
        self.refused = 0
        self._line: list[object] = []
        self._changed = threading.Condition()

    def take(self, n: int) -> bool:
        """Whether there was room for `n`, which is taken then."""
        with self._changed:
            if not self._fits(n):
                self.refused += 1
                return False
            self.taken += n
            return True

    def wait_for(self, n: int, still_wanted: Callable[[], object]) -> None:
        """Takes `n` when there is room and no one waits ahead. `still_wanted` is asked
        meanwhile, and what it raises ends the wait."""
        place = object()
        with self._changed:
            if self._line or not self._fits(n):
                logger.info(
                    "a request waits for room for %d %s: %d of %d are taken",
                    n,
                    self.name,
                    self.taken,
                    self.most,
                )
            self._line.append(place)
            try:
                while self._line[0] is not place or not self._fits(n):
                    self._changed.wait(CHECK_S)
                    still_wanted()
                self.taken += n
            finally:
                self._line.remove(place)
                self._changed.notify_all()

    def give_back(self, n: int) -> None:
        with self._changed:
            self.taken -= n
            self._changed.notify_all()

    def _fits(self, n: int) -> bool:
        return not self.taken or self.taken + n <= self.most

    def describe(self) -> dict:
        with self._changed:
            return {
                "most": self.most,
                "taken": self.taken,
                "waiting": len(self._line),
                "refused": self.refused,
            }

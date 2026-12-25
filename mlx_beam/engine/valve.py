"""The prefill valve: the next prefill call's peak is estimated before it
is sent, because Metal's "Insufficient Memory" cannot be caught after.

Bytes per prompt token of a prefill call are learned from the allocator's
peak as calls run, what the last calls took by the tokens they read. A call
that also copies caches says nothing about a token; where there is no room for
that, they are copied before it, some layers at a time (`make_room`). The
ceiling is the smaller of the device's recommended working set and what the
process holds plus what the system has free - dynamic, since other engines may
share the memory. The buffers MLX keeps for later count as free and are given
back before a call that needs them. A call whose estimate does not fit is cut to
the width that does, on a grid of 64 tokens; below the smallest width the
admission stalls for this round instead of the engine dying. A scheduler round
decides against one reading of what is held (`round`).
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from bisect import bisect_right
from collections.abc import Callable
from contextlib import contextmanager
from itertools import accumulate

import mlx.core as mx

# Smoothing of the bytes-per-token estimate: a few full calls of memory. A
# narrow call can take as much as a full one where a cache grows, so it counts
# and makes the others forgotten only for its share of a full one (both
# placeholder: the default slice of a prompt).
EMA = 1 / 4
FULL_CALL = 512
# Width grid and floor: a call narrower than this is not worth its overhead, and
# what it takes is no price of a token (placeholder).
GRID = 64
MIN_WIDTH = 64
# How long a reading of the system's free memory is trusted.
FREE_MEMORY_TTL_S = 1.0


def _free_memory_darwin() -> int | None:
    # Not `host_statistics64`: macOS answers that from a cache up to a second old.
    # With its path and `close_fds=False` Python spawns `vm_stat` and does not fork:
    # 2 ms instead of 9 beside 1.5 GiB of memory (2026-12-24, M5 Ultra).
    try:
        text = subprocess.run(
            ["/usr/bin/vm_stat"],
            capture_output=True,
            text=True,
            timeout=2,
            close_fds=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = 4096
    free = 0
    for line in text.splitlines():
        if line.startswith("Mach Virtual Memory Statistics"):
            if "page size of" in line:
                page = int(line.split("page size of")[1].split()[0])
        elif line.startswith(("Pages free", "Pages speculative", "Pages inactive")):
            free += int(line.split(":")[1].strip().rstrip("."))
    return free * page if free else None


def _free_memory_linux() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def free_memory() -> int | None:
    """Bytes the system has free for us now; None where it cannot be read."""
    if sys.platform == "darwin":
        return _free_memory_darwin()
    if sys.platform.startswith("linux"):
        return _free_memory_linux()
    return None


class PeakMemory:
    """MLX keeps one peak for the process. Here a call gets a peak of its own,
    and the highest of all stays for /health."""

    def __init__(self) -> None:
        self._highest = 0
        # Nobody reset the peak since the call began.
        self._is_whole = True
        # /health reads and resets from another thread than the worker.
        self._lock = threading.Lock()

    def begin(self) -> None:
        with self._lock:
            self._highest = max(self._highest, int(mx.get_peak_memory()))
            mx.reset_peak_memory()
            self._is_whole = True

    def of_call(self) -> int | None:
        """The peak since `begin`; None when `reset` came in between."""
        with self._lock:
            return int(mx.get_peak_memory()) if self._is_whole else None

    def highest(self) -> int:
        with self._lock:
            return max(self._highest, int(mx.get_peak_memory()))

    def reset(self) -> None:
        with self._lock:
            self._highest, self._is_whole = 0, False
            mx.reset_peak_memory()


PEAK = PeakMemory()


class PrefillValve:
    def __init__(
        self,
        active: Callable[[], int] = lambda: int(mx.get_active_memory()),
        peak: Callable[[], int | None] = PEAK.of_call,
        begin_peak: Callable[[], None] = PEAK.begin,
        pool: Callable[[], int] = lambda: int(mx.get_cache_memory()),
        give_back: Callable[[], None] = mx.clear_cache,
        free: Callable[[], int | None] = free_memory,
        recommended: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        narrowest: int = MIN_WIDTH,
        outside: Callable[[], int] = lambda: 0,
    ):
        # What MLX holds, and what is held beside it and MLX does not count.
        self._active = active
        self._outside = outside
        self._peak = peak
        self._begin_peak = begin_peak
        self._pool = pool
        self._give_back = give_back
        self._free = free
        self._clock = clock
        # What a call below it takes is no price of a token: it is the warm-up's
        # or what is left of a prompt.
        self.narrowest = narrowest
        # None: ask the device; 0: known to be unknown (nothing to hold
        # against on that side, the free reading alone decides).
        if recommended is None:
            recommended = mx.device_info().get("max_recommended_working_set_size")
        self.recommended = recommended
        self.bytes_per_token: float | None = None
        # Whether that is only what a call too narrow for a price took.
        self._is_guess = False
        # What the valve let through of the next call, 0 for a call that fits.
        self._let_through = 0
        # The smoothed bytes and tokens of the calls, and their number.
        self._taken = self._read = 0.0
        self.samples = 0
        self.shrunk_calls = 0
        self.stalled_calls = 0
        self.last_width: int | None = None
        self.last_ceiling: int | None = None
        # What the process and the system have together: a buffer that moves
        # between them does not change it.
        self._total_cached: tuple[float, int | None] = (float("-inf"), None)
        self._before: int | None = None
        # What is held, read once by `round()` for every decision of the
        # round; None between rounds, when every decision reads anew.
        self._round_held: int | None = None
        # Whether the round has read the free memory for a refusal already, and
        # whether it did after the pool went back for the copies of caches.
        self._read_anew = self._read_for_copies = False

    # -- the ceiling ------------------------------------------------------------

    def _total(self, anew: bool = False) -> int | None:
        stamp, value = self._total_cached
        now = self._clock()
        if anew or now - stamp > FREE_MEMORY_TTL_S:
            # What macOS calls inactive of the pool counts twice: none of 16 GiB,
            # idle for 20 s once 3.1 of 8 (2026-12-24, M5 Ultra 96 GiB).
            free = self._free()
            value = None if free is None else self._in_use() + self._pool() + free
            self._total_cached = (now, value)
        return value

    @contextmanager
    def round(self):
        """One scheduler round: what is held is read once here, and every
        `peek` and `width` inside decides against that reading, so a call a
        query saw room for is not stalled by memory another thread took
        moments later. The reading expires with the round. A round inside a round
        is a part of it."""
        if self._round_held is not None:
            yield
            return
        self._round_held = self._in_use()
        self._read_anew = self._read_for_copies = False
        try:
            yield
        finally:
            self._round_held = None
            self._read_anew = self._read_for_copies = False

    def _in_use(self) -> int:
        return self._active() + self._outside()

    def _held(self) -> int:
        return self._in_use() if self._round_held is None else self._round_held

    def ceiling(self, anew: bool = False) -> int | None:
        """min(recommended working set, held + pool + free); None when neither
        is known - then the valve lets every call through."""
        self.last_ceiling = self._ceiling(anew)
        return self.last_ceiling

    def _ceiling(self, anew: bool = False) -> int | None:
        candidates = [c for c in (self.recommended, self._total(anew)) if c]
        return min(candidates) if candidates else None

    # -- the decision -----------------------------------------------------------

    def _allowed(
        self, wanted: int, beside: int, ceiling: int | None, held: int
    ) -> int | None:
        """`wanted` when its estimated peak fits under the ceiling beside
        `beside` bytes, a narrower width on the grid when it does not, None
        below the narrowest (stall); `wanted` as well while nothing is known.
        While all that is known is a guess, a call that may not fit runs where
        there is any room, as narrow as it can be, and is the first measured."""
        if ceiling is None:
            return wanted
        room = ceiling - held - beside
        if self.bytes_per_token is None:
            return None if beside and room < 0 else wanted
        fits = int(room // self.bytes_per_token)
        if fits >= wanted:
            return wanted
        width = max(0, (fits // GRID) * GRID)
        if width < MIN_WIDTH and self._is_guess and room > 0:
            return min(wanted, MIN_WIDTH)
        return None if width < MIN_WIDTH else width

    def width(self, wanted: int) -> int | None:
        """The width the next call may have: `wanted` when its estimated
        peak fits under the ceiling, a narrower width on the grid when it
        does not, None when not even the narrowest fits (stall)."""
        self._let_through = 0
        if self.bytes_per_token is None or wanted <= 0:
            self.last_width = wanted
            return wanted
        width = self._allowed(wanted, 0, self.ceiling(), self._held())
        if width is None and (self._empty_pool() or self._may_read_anew()):
            width = self._allowed(wanted, 0, self.ceiling(anew=True), self._held())
        if width is None:
            self.stalled_calls += 1
        elif width < wanted:
            self.shrunk_calls += 1
        self.last_width = width
        if width is not None and not self._surely_fits(wanted):
            self._let_through = width
        return width

    def _surely_fits(self, tokens: int) -> bool:
        """Whether a call of `tokens` fits by its estimate, not on a guess only."""
        ceiling = self._ceiling()
        return ceiling is None or self.takes(tokens) <= ceiling - self._held()

    def peek(self, wanted: int, beside: int = 0) -> int | None:
        """What `width` would answer now, with `beside` more bytes held, nothing
        counted and nothing recorded: the scheduler asks this for a call it may
        not make (a call grown over an image block, rows that would join)."""
        if wanted <= 0 or self.bytes_per_token is None and not beside:
            return wanted
        width = self._allowed(wanted, beside, self._ceiling(), self._held())
        if width != wanted and self._may_read_anew():
            ceiling = self._ceiling(anew=True)
            width = self._allowed(wanted, beside, ceiling, self._held())
        return width

    def fits(self, tokens: int) -> bool:
        """Whether a call of `tokens` that cannot be cut may run, nothing counted.
        A guess holds none up while there is any room. The pool goes back before
        the answer is no: an entry of the prompt cache may go for it."""
        for anew in (False, True):
            if anew and not (self._empty_pool() or self._may_read_anew()):
                break
            width = self._allowed(tokens, 0, self._ceiling(anew), self._held())
            if width is not None and (width >= tokens or self._is_guess):
                self._let_through = 0 if self._surely_fits(tokens) else tokens
                return True
        return False

    def make_room(self, sizes: list[int]) -> int:
        """How many of the buffers of `sizes` bytes, from the first on, fit
        beside what is held now. The pool goes back when there is no room for
        them beside it, and the free memory is read again, once a round."""
        ends = list(accumulate(sizes))
        for anew in (False, True):
            if anew:
                self._empty_pool()
                anew = not self._read_for_copies
                self._read_for_copies = self._round_held is not None
            ceiling = self._ceiling(anew)
            n = len(ends)
            if ceiling is not None:
                n = bisect_right(ends, ceiling - self._in_use())
            if n:
                self._free_pool(ends[n - 1])
                return n
        return 0

    def takes(self, tokens: int) -> int:
        """What a call of `tokens` is estimated to take, 0 while nothing is
        known."""
        return int(tokens * (self.bytes_per_token or 0))

    def _free_pool(self, size: float) -> None:
        pool, ceiling = self._pool(), self._ceiling()
        if pool and ceiling is not None and size > ceiling - self._in_use() - pool:
            self._give_back()

    def _empty_pool(self) -> bool:
        """Before anything is given up for want of room the buffers MLX keeps go,
        so that the free memory is read and not reckoned; whether there were any."""
        if not self._pool():
            return False
        self._give_back()
        return True

    def _may_read_anew(self) -> bool:
        """Before anything is given up for want of room, the free memory is read
        again, once a round: others may have made room since the last reading."""
        if self._read_anew:
            return False
        self._read_anew = self._round_held is not None
        return True

    def begin(self, tokens: int) -> None:
        """A call of `tokens` runs now, whoever decided on its width: the pool
        goes back when the system has no room for the call beside it."""
        self._before = self._active()
        self._begin_peak()
        self._free_pool(self.takes(tokens))

    def observe(self, tokens: int) -> None:
        """The call of `tokens` ran: its peak over what was held before is what
        it took. Of a call narrower than the narrowest that is a guess, too high,
        which stands until the first call that may not fit, or the first wider."""
        before, self._before = self._before, None
        peak = None if before is None else self._peak()
        if tokens <= 0 or peak is None or peak <= before:
            return
        took = peak - before
        # The rows share what was let through: 3 rows read 63 of 64 tokens. More
        # than half is read, unless some of them wait at an image block.
        is_price = 0 < self._let_through < 2 * tokens
        if tokens < self.narrowest and not is_price:
            if self.bytes_per_token is None:
                self.bytes_per_token, self._is_guess = took / tokens, True
            return
        share = min(1.0, tokens / FULL_CALL)
        kept = (1 - EMA) ** share
        self._taken = kept * self._taken + share * took
        self._read = kept * self._read + share * tokens
        self.bytes_per_token, self._is_guess = self._taken / self._read, False
        self.samples += 1

    def begin_warm_up(self) -> None:
        self.begin(0)

    def end_warm_up(self, tokens: int) -> None:
        """What the warm-up took for its `tokens` is a guess, however it read them."""
        before, self._before = self._before, None
        peak = None if before is None else self._peak()
        if peak is not None and peak > before:
            self.bytes_per_token = (peak - before) / tokens
            self._is_guess = True

    def reading(self) -> str:
        """What a decision rests on now, for the log."""
        held, total, limit = self._in_use(), self._total(), self.recommended
        parts = [f"{held / 2**30:.2f} GiB held"]
        if total is not None:
            free = f"{(total - held) / 2**30:.2f} GiB free"
            parts.append(f"{free} with the buffers MLX keeps")
        if limit:
            parts.append(f"limit of the device {limit / 2**30:.2f} GiB")
        price = (self.bytes_per_token or 0) / 2**20
        return ", ".join([*parts, f"{price:.2f} MiB estimated per token"])

    def describe(self) -> dict:
        return {
            "bytes_per_token": (
                None if self.bytes_per_token is None else round(self.bytes_per_token)
            ),
            "samples": self.samples,
            "ceiling": self.last_ceiling,
            "recommended": self.recommended,
            "shrunk_calls": self.shrunk_calls,
            "stalled_calls": self.stalled_calls,
            "last_width": self.last_width,
        }

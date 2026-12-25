"""The prefill valve: the next prefill call's peak is estimated before it
is sent, because Metal's "Insufficient Memory" cannot be caught after.

What a call takes is read from the allocator's peak as it runs. It grows with the
tokens of the call and with those in the cache at its end, at the most in proportion
to each, and with fewer rows for as many of both: a token attends to its own row. So
each measured call bounds every other, and the lowest of these bounds is the
estimate. Where only a loose bound is known and does not fit, a call of 64 tokens
runs if its share of the measured call does, and is measured itself. A call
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
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from itertools import accumulate
from typing import NamedTuple

import mlx.core as mx

# Calls alike, with tokens and cache each within a factor of two, count by the dearest
# of the last few: the peak of the same call varies. With 15 % of that, 6 of 100,000
# simulated calls took more than there was, 64 with the last two (2026-12-25;
# placeholder until it is measured on a GPU).
LAST_CALLS = 4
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


class _Call(NamedTuple):
    """A call: its tokens and those in the cache at its end, over all its rows, and
    what it took."""

    tokens: int
    cached: int
    rows: int
    took: int = 0

    def most(self, other: _Call) -> float:
        """What the call `other` takes at the most."""
        more, longer = other.tokens / self.tokens, other.cached / self.cached
        apart = self.rows / other.rows
        return self.took * max(1.0, more) * max(1.0, longer) * max(1.0, apart)

    def share(self, other: _Call, *, is_tried: bool) -> float:
        """What it takes when all of a call grows with its tokens. Behind a longer
        context, or with fewer rows, that can still be too low. Only a call that is
        tried may take less behind a shorter one: it is small, and is measured."""
        part = self.took * other.tokens / self.tokens
        part *= min(1.0, self.rows / other.rows)
        return part * min(1.0, other.cached / self.cached) if is_tried else part

    def least(self, other: _Call, *, is_tried: bool) -> float:
        """The same for a call that may be wider: then it takes no less than this."""
        narrower = other._replace(tokens=min(other.tokens, self.tokens))
        return self.share(narrower, is_tried=is_tried)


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
        # The tokens in the cache before the call asked for, over all its rows, and
        # their number: the scheduler says it before it asks.
        self.context = 0
        self.batch_rows = 1
        # What the buffers of these rows take new in a call of so many tokens. The
        # scheduler reckons it, for a buffer grows only now and then.
        self.grows: Callable[[int], int] = lambda tokens: 0
        # None: ask the device; 0: known to be unknown (nothing to hold
        # against on that side, the free reading alone decides).
        if recommended is None:
            recommended = mx.device_info().get("max_recommended_working_set_size")
        self.recommended = recommended
        self._bytes_per_token: float | None = None
        # Whether that is only what a call too narrow for a price took.
        self._is_guess = False
        # What the valve let through of the next call, 0 for a call that fits.
        self._let_through = 0
        # The calls measured, and the last of them for /health.
        self.samples = 0
        self.last_call: dict | None = None
        self._estimate = 0
        # The last measured calls of each size: as many rows, and as many tokens and as
        # much cache, each within a factor of two.
        self._measured: dict[tuple[int, int, int], deque[_Call]] = {}
        # Whether the call that runs may not fit by its estimate, and the last that ran
        # so: what it took is known now.
        self._is_tried = False
        self._tried: _Call | None = None
        self.shrunk_calls = 0
        self.stalled_calls = 0
        self.last_width: int | None = None
        self.last_ceiling: int | None = None
        # What the process and the system have together: a buffer that moves
        # between them does not change it.
        self._total_cached: tuple[float, int | None] = (float("-inf"), None)
        self._before: int | None = None
        # What of the call that runs now is for buffers that grow.
        self._grown, self._least = 0, 0.0
        # What is held, read once by `round()` for every decision of the
        # round; None between rounds, when every decision reads anew.
        self._round_held: int | None = None
        # Whether the round has read the free memory for a refusal already, and
        # whether it did after the pool went back for the copies of caches.
        self._read_anew = self._read_for_copies = False

    @property
    def bytes_per_token(self) -> float | None:
        """What a token took in the last call: the estimate until one is measured, None
        while nothing is known."""
        return self._bytes_per_token

    @bytes_per_token.setter
    def bytes_per_token(self, price: float) -> None:
        """A price from elsewhere holds for every call until one is measured."""
        self._bytes_per_token = price
        self._measured.clear()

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
        Where not even the narrowest surely fits it runs all the same if it may, and
        is measured: `_share`."""
        if ceiling is None:
            return wanted
        room = ceiling - held - beside
        if self._knows_nothing(wanted):
            return None if beside and room < 0 else wanted
        if self.takes(wanted) <= room:
            return wanted
        width = GRID * bisect_right(range(GRID, wanted, GRID), room, key=self.takes)
        if width >= MIN_WIDTH:
            return width
        narrowest = min(wanted, MIN_WIDTH)
        room -= self.grows(narrowest)
        return narrowest if 0 < room >= self._share(narrowest) else None

    def _knows_nothing(self, tokens: int) -> bool:
        """Whether no call told what a token takes, and no buffer grows."""
        return self.bytes_per_token is None and not self.grows(tokens)

    def width(self, wanted: int) -> int | None:
        """The width the next call may have: `wanted` when its estimated
        peak fits under the ceiling, a narrower width on the grid when it
        does not, None when not even the narrowest fits (stall)."""
        self._let_through = 0
        if wanted <= 0 or self._knows_nothing(wanted):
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
        if not beside and (wanted <= 0 or self._knows_nothing(wanted)):
            return wanted
        width = self._allowed(wanted, beside, self._ceiling(), self._held())
        if width != wanted and self._may_read_anew():
            ceiling = self._ceiling(anew=True)
            width = self._allowed(wanted, beside, ceiling, self._held())
        return width

    def fits(self, tokens: int) -> bool:
        """Whether a call of `tokens` that cannot be cut may run, nothing counted.
        No smaller call can be measured first, so its share is enough. The pool goes
        back before the answer is no: an entry of the prompt cache may go for it."""
        for anew in (False, True):
            if anew and not (self._empty_pool() or self._may_read_anew()):
                break
            ceiling = self._ceiling(anew)
            width = self._allowed(tokens, 0, ceiling, self._held())
            least = self._share(tokens, is_tried=False) + self.grows(tokens)
            if width is not None and (
                width >= tokens or least <= ceiling - self._held()
            ):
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
        """The most a call of `tokens` takes by the measured calls and what the caches
        grow by, 0 for one that reads nothing."""
        most = tokens * (self.bytes_per_token or 0)
        if self._measured and tokens:
            call = self._call(tokens)
            most = self._nearest(call).most(call)
        return int(most) + self.grows(tokens)

    def _share(self, tokens: int, is_tried: bool = True) -> float:
        """What a call of `tokens` takes by its share of the call that `takes` goes by,
        and no less than the last one that was tried so. 0 for a guess. What the caches
        grow by comes on top: that is known."""
        if not self._measured:
            return 0.0 if self._is_guess else tokens * (self.bytes_per_token or 0)
        call = self._call(tokens)
        share = self._nearest(call).share(call, is_tried=is_tried)
        if self._tried is None:
            return share
        return max(share, self._tried.least(call, is_tried=is_tried))

    def _at_least(self, tokens: int) -> float:
        """What a call of `tokens` takes at the least by the one that `takes` goes by."""
        if not self._measured:
            return 0.0
        call = self._call(tokens)
        return self._nearest(call).least(call, is_tried=True)

    def _call(self, tokens: int) -> _Call:
        """The call of `tokens` that is asked for."""
        return _Call(tokens, self.context + tokens, self.batch_rows)

    def _nearest(self, asked: _Call) -> _Call:
        """The measured call with the lowest bound for the one `asked` for; of calls
        alike the dearest counts."""

        def most(call: _Call) -> float:
            return call.most(asked)

        return min((max(c, key=most) for c in self._measured.values()), key=most)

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
        self._estimate = self.takes(tokens)
        self._free_pool(self._estimate)
        self._is_tried = not self._surely_fits(tokens)
        self._grown = self.grows(tokens)
        # What is left of a call without its buffers can be next to nothing, where it gave
        # memory back meanwhile: half of what its like took counts (placeholder).
        self._least = self._at_least(tokens) / 2 if self._grown else 0.0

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
        # What the buffers took is reckoned anew for the next call.
        rest = max(took - self._grown, self._least)
        if rest <= 0:
            return
        self._bytes_per_token, self._is_guess = rest / tokens, False
        self.last_call = {"tokens": tokens, "estimated": self._estimate, "took": took}
        call = self._call(tokens)._replace(took=rest)
        size = (tokens - 1).bit_length(), (call.cached - 1).bit_length(), call.rows
        alike = self._measured.setdefault(size, deque(maxlen=LAST_CALLS))
        alike.append(call)
        if self._is_tried:
            self._tried = call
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
        takes = self.takes(MIN_WIDTH) / 2**20
        return ", ".join([*parts, f"{takes:.0f} MiB estimated for {MIN_WIDTH} tokens"])

    def describe(self) -> dict:
        return {
            # Bytes: what the valve expected of the last call it measured, and what
            # that took.
            "last_call": self.last_call,
            "context": self.context,
            "samples": self.samples,
            "ceiling": self.last_ceiling,
            "recommended": self.recommended,
            "shrunk_calls": self.shrunk_calls,
            "stalled_calls": self.stalled_calls,
            "last_width": self.last_width,
        }

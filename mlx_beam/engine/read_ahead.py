"""Records read before the model asks for them, on a thread of their own: those
of a prefill call and of the call after it."""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Iterable
from concurrent.futures import Future
from concurrent.futures import wait as wait_for_all

import numpy as np

from mlx_beam.engine.records import ReadError, ReadStopped, Records

logger = logging.getLogger(__name__)

# What the reading works with for each row, numbers and lists of them: 58 bytes with a
# table in four parts, 32 with many (tracemalloc, 2026-12-24, M5 Ultra).
WORKING_BYTES = 64
# NumPy copies rows by way of a second array: no more at a time (placeholder).
COPIED_ROWS = 256
# So long the end waits for a thread: a read from an SSD is back within milliseconds,
# and a thread whose read hangs ends by itself when that comes back (placeholder).
ENDS_WITHIN_S = 1.0


class Wave:
    """Distinct rows, ascending, that are read together."""

    def __init__(
        self, number: int, rows: np.ndarray, row_bytes: int, sources: list[Wave]
    ):
        # The higher, the newer.
        self.number = number
        self.rows = rows
        self.nbytes = rows.nbytes + rows.size * row_bytes
        # Waves that hold rows of this one, until it is read.
        self.sources = sources
        self.stop = threading.Event()
        self.has_begun = False
        self.read: Future[list[np.ndarray]] = Future()

    def find(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each of `rows` its place in the wave, and whether it is there."""
        at = np.minimum(np.searchsorted(self.rows, rows), self.rows.size - 1)
        return at, self.rows[at] == rows


def _without_frames(error: BaseException) -> BaseException:
    """The frames of the reading hold its rows."""
    link: BaseException | None = error
    while link is not None:
        link.__traceback__ = None
        link = link.__cause__ or link.__context__
    return error


class ReadAhead:
    """Holds two waves, the rows of the call at hand and those of the next one,
    which one thread reads in this order, and those it still copies from. 24 threads
    that share Python's lock took 330 us a token from the page cache, one took 28
    (2026-12-20, M5 Ultra); from the SSD the number is a placeholder."""

    def __init__(self, records: Records):
        self.records = records
        self._held: tuple[Wave, ...] = ()
        # Given back while their read was at hand: it may fail yet.
        self._given: tuple[Wave, ...] = ()
        # What the thread reads, and what it reads next. It waits for a change.
        self._reading: tuple[Wave, ...] = ()
        self._change = threading.Condition()
        self._numbers = itertools.count()
        # The thread ends when it is no longer this one.
        self._reader: threading.Thread | None = None

    @property
    def nbytes(self) -> int:
        """What the waves take in memory, with those that the thread still reads or
        copies from and the numbers it works with."""
        reading = self._reading
        copied = [wave for reader in reading for wave in reader.sources]
        # One wave is read at a time.
        numbers = max((wave.rows.size for wave in reading), default=0) * WORKING_BYTES
        return numbers + sum(w.nbytes for w in {*self._held, *reading, *copied})

    def want(self, now: np.ndarray, then: np.ndarray) -> tuple[Wave, np.ndarray]:
        """Start to read what is not held of `now`, then of `then`, which may be
        empty, and let go of everything else. Returns the wave with the rows of
        `now` and their places in it."""
        self.records.count_up(rows_asked=now.size)
        # The thread begins no wave meanwhile: one that is passed over here because it
        # has not begun could fail then, and nobody would hear of it.
        with self._change:
            # The oldest first: what it has is read, where a newer one may still copy.
            # One whose read failed stays: the prompt that needs it gets its error.
            known = sorted(self._known(), key=lambda wave: wave.number)
            given, self._given = self._given, ()
            current, places = self._find(now, known)
            if current is None:
                sources = [*self._sources(now, known), *given]
                current, places = self._start(now, sources)
            held = [current]
            if then.size:
                others = [wave for wave in known if wave is not current]
                upcoming, _ = self._find(then, [current, *others])
                if upcoming is None:
                    # Behind the call's own wave: when that fails, nobody needs this.
                    sources = [current, *self._sources(then, others)]
                    upcoming, _ = self._start(then, sources)
                if upcoming is not current:
                    held.append(upcoming)
            self._held = tuple(held)
            # Whoever a wave copies from is read to its end.
            needed = list(held)
            for wave in needed:
                needed += wave.sources
            self._stop([w for w in {*known, *self._reading} if w not in needed])
        return current, places

    def _known(self) -> set[Wave]:
        """The waves held and those they copy from."""
        return {*self._held, *(s for wave in self._held for s in wave.sources)}

    def _sources(self, rows: np.ndarray, known: list[Wave]) -> list[Wave]:
        """The waves to copy `rows` from, the newest first, and none whose rows a
        newer one has: else each call would add one while the thread is behind. A
        wave that the thread has not begun has no rows."""
        sources, is_missing = [], np.ones(rows.size, dtype=bool)
        for wave in reversed(known):
            is_there = wave.find(rows)[1] & is_missing
            if wave.has_begun and is_there.any():
                sources.append(wave)
                is_missing &= ~is_there
        return sources

    def _find(
        self, rows: np.ndarray, held: Iterable[Wave]
    ) -> tuple[Wave | None, np.ndarray | None]:
        """The wave that has all `rows`, and their places in it."""
        for wave in held:
            places, is_there = wave.find(rows)
            if is_there.all():
                return wave, places
        return None, None

    def _start(self, rows: np.ndarray, sources: list[Wave]) -> tuple[Wave, np.ndarray]:
        """A wave for `rows` that copies what `sources` have, and their places."""
        unique, places = np.unique(rows, return_inverse=True)
        row_bytes = sum(self.records.strides)
        wave = Wave(next(self._numbers), unique, row_bytes, sources)
        with self._change:
            if self._reader is None:
                # A daemon: a read that never comes back does not hold up the exit.
                reader = threading.Thread(
                    target=self._read, name="beam-read-ahead", daemon=True
                )
                reader.start()
                self._reader = reader
            self._reading += (wave,)
            self._change.notify_all()
        return wave, places.reshape(-1)

    def _stop(self, waves: Iterable[Wave]) -> None:
        """Nobody waits for them any more. One that the thread has not begun leaves
        the queue at once."""
        with self._change:
            for wave in waves:
                wave.stop.set()
            dropped = [w for w in self._reading if w.stop.is_set() and not w.has_begun]
            self._reading = tuple(w for w in self._reading if w not in dropped)
        for wave in dropped:
            wave.sources = []
            wave.read.set_exception(ReadStopped())

    def _read(self) -> None:
        me = threading.current_thread()
        while True:
            with self._change:
                self._change.wait_for(lambda: self._next() or self._reader is not me)
                if self._reader is not me:
                    return
                wave = self._next()
                wave.has_begun = True
            self._fill(wave)
            # Its rows go with the last who holds them, not with the next wave.
            del wave

    def _next(self) -> Wave | None:
        return next((wave for wave in self._reading if not wave.has_begun), None)

    def take(self, wave: Wave) -> list[np.ndarray]:
        """The rows of a wave, one array per source; waits until they are read
        and raises what the reading raised."""
        began = time.perf_counter()
        parts = wave.read.result()
        self.records.count_up(ahead_wait_us=round(1e6 * (time.perf_counter() - began)))
        return parts

    def _fill(self, wave: Wave) -> None:
        parts, error = None, None
        try:
            parts = self._parts(wave)
        except BaseException as e:  # noqa: BLE001 - raised to whoever takes the wave
            error = e
        wave.sources = []
        if isinstance(error, ReadError):
            # Also when nobody takes the wave any more.
            logger.warning("reading rows ahead failed: %s", error)
        with self._change:
            self._reading = tuple(w for w in self._reading if w is not wave)
            if error is None and wave.stop.is_set():
                # Nobody takes the rows, and nobody counts them from here on.
                error = ReadStopped()
            if error is None:
                wave.read.set_result(parts)
            else:
                wave.read.set_exception(_without_frames(error))

    def _parts(self, wave: Wave) -> list[np.ndarray]:
        """What the waves before it hold is copied, the rest is read."""
        if wave.stop.is_set():
            raise ReadStopped
        out = self.records.new_arrays(wave.rows.size)
        is_missing = np.ones(wave.rows.size, dtype=bool)
        for other in wave.sources:
            # One thread reads: the waves before this one have ended.
            error = other.read.exception()
            if isinstance(error, ReadError):
                # Not read again: whoever takes this wave gets the reason.
                raise error
            if error is not None:
                continue
            at, is_there = other.find(wave.rows)
            is_there &= is_missing
            to, of = np.flatnonzero(is_there), at[is_there]
            for mine, theirs in zip(out, other.read.result(), strict=True):
                for i in range(0, to.size, COPIED_ROWS):
                    mine[to[i : i + COPIED_ROWS]] = theirs[of[i : i + COPIED_ROWS]]
            is_missing &= ~is_there
        places = np.flatnonzero(is_missing)
        self.records.read_into(out, places, wave.rows[places], wave.stop)
        self.records.count_up(ahead_waves=1)
        return out

    def let_go(self) -> None:
        """Nobody reads a prompt any more."""
        self._stop({*self._held, *self._reading})
        self._held = self._given = ()

    def give_back(self, seconds: float) -> None:
        """Frees the rows of prompts that go on, which read them anew. Waits up to
        `seconds` for the read at hand, whose rows `nbytes` counts until it ends.
        Raises what a read of theirs raised, now or when they ask again: none is
        tried twice."""
        known = {*self._known(), *self._given}
        self.let_go()
        wait_for_all([wave.read for wave in known], seconds)
        self._given = tuple(wave for wave in known if not wave.read.done())
        for wave in known.difference(self._given):
            if isinstance(error := wave.read.exception(), ReadError):
                raise error

    def close(self) -> None:
        """Ends the reading and its thread; one whose read hangs ends later."""
        self.let_go()
        with self._change:
            reader, self._reader = self._reader, None
            self._change.notify_all()
        if reader is not None:
            reader.join(ENDS_WITHIN_S)

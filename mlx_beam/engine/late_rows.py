"""Rows on disk for the tokens of a step, which the GPU may still compute, or for
drafts. The forward is sent off without them: a kernel in it waits while a thread of
the host reads them."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from queue import SimpleQueue

import mlx.core as mx
import numpy as np

from mlx_beam.engine.read_ahead import ENDS_WITHIN_S
from mlx_beam.engine.records import Records
from mlx_beam.mlx_kernels import wait_for_host
from mlx_beam.mlx_kernels.wait_for_host import FAILED, HEAD, KEEPS_LOCK

# A forward over more tokens than this reads the table before it is sent off
# (placeholder: the eight rows that decode together by default, three drafts each).
MOST_TOKENS = 32
# The host ends the wait of a kernel after this time. macOS ended one after 5 s on an
# M2 Ultra (https://github.com/ml-explore/mlx/issues/3302); a table on an SSD answers
# within milliseconds (placeholder).
PATIENCE_S = 3.0
# Forwards that nobody asked about, as in the checks at the start (placeholder).
MOST_UNCHECKED = 8


class RowsLate(RuntimeError):
    """A forward went on without its rows: what it computed is no value."""


@dataclass
class _Forward:
    # The row numbers, an array of its own: two threads must not wait on one.
    told: mx.array
    # The memory the kernel waits on, as the host sees it.
    blocks: np.ndarray
    # Not zero for each token whose rows were right.
    looked: mx.array | None = None
    # When the host knew the rows, so when the kernel began to wait.
    began: float = math.inf
    is_fed: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None

    def fail(self, error: BaseException) -> None:
        self.error = error
        self.blocks[:, 0] = FAILED
        self.is_fed.set()


class LateRows:
    """The rows of one table, `heads` for each token, for forwards that are sent
    off before their rows are read.

    Python's lock is free while MLX evaluates, so the thread reads although the
    loop sends work off. It must not be the loop: MLX blocks who sends more than 10
    command buffers, and the GPU works none off before the rows are there. That is
    why the time is kept on a thread as well."""

    def __init__(self, records: Records, offsets: np.ndarray):
        self.records = records
        self.offsets = offsets
        heads = len(offsets)
        sizes = [heads * stride for stride in records.strides]
        self.sizes = [size // 4 for size in sizes]
        self.gap = wait_for_host.gap()
        if any(size % 4 for size in sizes):
            self.gap = "the rows of a token are no whole words"
        if np.diff([*offsets, records.count]).max() > 1 << 32:
            self.gap = "a head has more rows than a 32-bit number counts"
        if (name := records.far_file()) is not None:
            # A server that does not answer would hold Python's lock, which the clock
            # needs to end the wait.
            self.gap = f"{name} is not on a local volume"
        # Where each head's record goes in a token's block, in bytes.
        starts = np.cumsum([HEAD + heads, *self.sizes[:-1]]) * 4
        strides = np.array(records.strides)[:, None]
        self._places = starts[:, None] + np.arange(heads) * strides
        # Forwards that waited for their rows, how often their kernels looked in vain,
        # and forwards that had their rows before they were sent off.
        self.forwards = self.looks = self.read_first = 0
        # It stands: whatever is computed after it rests on wrong rows.
        self._failure: BaseException | None = None
        self._unchecked: deque[_Forward] = deque()
        # The last forward of all, when it is one of these: it is on its way.
        self._newest: _Forward | None = None
        self._requests: SimpleQueue[_Forward | None] | None = None
        self._threads: list[threading.Thread] = []
        self._ends = threading.Event()

    def takes(self, tokens: int) -> bool:
        """Whether a forward over `tokens` may wait for its rows, where it runs."""
        return tokens <= MOST_TOKENS and self._has_kernel()

    def _has_kernel(self) -> bool:
        return self.gap is None and mx.default_device() == mx.Device(mx.gpu)

    def __call__(self, rows: mx.array, after: mx.array) -> list[mx.array]:
        """The records of (..., heads) `rows`, one (tokens, words) uint32 array for
        each source. The kernel waits behind `after`, work that needs no rows."""
        keys = rows.reshape(-1, rows.shape[-1])
        told = keys.astype(mx.uint32)
        # On its own: its end tells the host the rows before the forward runs.
        mx.async_eval(keys, told)
        blocks = wait_for_host.new_blocks(keys.shape[0], keys.shape[1], self.sizes)
        forward = _Forward(told=told, blocks=np.array(blocks, copy=False))
        if not self._threads:
            self._start()
        self._requests.put(forward)
        parts, forward.looked = wait_for_host.wait_for(
            mx.depends(blocks, after), keys, self.sizes
        )
        self.forwards += 1
        self._add(forward)
        return parts

    def had_rows(self) -> None:
        """Another forward had its rows before it was sent off."""
        self.read_first += 1
        self._newest = None

    def _add(self, forward: _Forward) -> None:
        self._newest = forward
        self._unchecked.append(forward)
        while len(self._unchecked) > MOST_UNCHECKED:
            self._check_oldest()

    def fed(self) -> None:
        """Call it when a forward is sent off, before the loop goes on: the thread
        needs Python's lock to read. Raises what a read raised, and RowsLate for
        the forwards before that one, whose tokens go out next."""
        for forward in self._unchecked:
            self._wait(forward)
        self._raise_failure()
        while self._unchecked and self._unchecked[0] is not self._newest:
            self._check_oldest()

    def check(self) -> None:
        """Waits for the forwards and raises RowsLate for one that went on without
        its rows. Call it before what they computed is used."""
        while self._unchecked:
            self._check_oldest()
        self._raise_failure()

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise self._failure

    def _wait(self, forward: _Forward) -> None:
        # `_watch` ends it, for one of `_unchecked`.
        forward.is_fed.wait()
        if forward.error is not None:
            self._failure = forward.error
        self._raise_failure()

    def _check_oldest(self) -> None:
        forward = self._unchecked[0]
        self._wait(forward)
        looked = np.array(forward.looked)
        if not looked.all():
            self._failure = RowsLate(
                "the rows of a step came too late or were not those of its tokens"
            )
            raise self._failure
        self.looks += int(looked.max()) - 1
        self._unchecked.popleft()

    def _start(self) -> None:
        self._requests, self._ends = SimpleQueue(), threading.Event()
        for name, work, told in (
            ("beam-late-rows", self._feed, self._requests),
            ("beam-late-rows-watch", self._watch, self._ends),
        ):
            thread = threading.Thread(target=work, args=(told,), name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def _watch(self, ends: threading.Event) -> None:
        """Ends the wait of the kernels by the clock: their own count of looks takes
        longer on a slow GPU than macOS may allow. One thread reads, so the others
        wait behind the one whose read hangs."""
        while not ends.wait(PATIENCE_S / 4):
            waiting = [f for f in tuple(self._unchecked) if not f.is_fed.is_set()]
            began = min((f.began for f in waiting), default=math.inf)
            waited = time.monotonic() - began
            if waited > PATIENCE_S:
                for forward in waiting:
                    file = self.records.reader.waits_for or "the files"
                    said = f"no rows came from {file} for {waited:.1f} s"
                    forward.fail(RowsLate(said))

    def _feed(self, requests: SimpleQueue[_Forward | None]) -> None:
        while (forward := requests.get()) is not None:
            try:
                with self.records.reader.in_use():
                    self._fill(forward)
                forward.is_fed.set()
            except BaseException as e:  # noqa: BLE001 - raised to the loop
                forward.fail(e)
            # The array and the memory go with the loop's own reference.
            del forward

    def _fill(self, forward: _Forward) -> None:
        rows, blocks = np.array(forward.told), forward.blocks
        forward.began = time.monotonic()
        tokens, heads = rows.shape
        # In slices that keep Python's lock; a record lies on two pages at the most.
        step = max(1, KEEPS_LOCK // (2 * heads * len(self._places)))
        reads = []
        for a in range(0, tokens, step):
            some, its = blocks[a : a + step], rows[a : a + step]
            some[:, HEAD : HEAD + heads] = its
            # (sources, tokens, heads) addresses.
            block = np.arange(len(its))[:, None] * blocks.strides[0]
            to = some.ctypes.data + block + self._places[:, None]
            asked = (its + self.offsets).reshape(-1)
            reads.append(self.records.ask_each(asked, to.reshape(len(to), -1)))
        # The system has heard of all pages before the first read waits for one.
        for read in reads:
            read()
        self.records.count_up(waves=1)
        wait_for_host.seal(blocks)

    def close(self) -> None:
        """Ends the threads. One that hangs in a read is left behind; it is a
        daemon."""
        self._unchecked.clear()
        self._newest = self._failure = None
        if self._threads:
            self._ends.set()
            self._requests.put(None)
            for thread in self._threads:
                thread.join(ENDS_WITHIN_S)
            self._threads = []

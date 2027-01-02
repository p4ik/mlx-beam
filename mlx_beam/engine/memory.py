"""A hard limit for the memory of the whole process, `--max-memory-bytes`.

What counts is what macOS charges the process with (`phys_footprint`): the
weights, the caches, the buffers MLX keeps, and all that Python and its
libraries hold beside MLX. That rest is measured and not reckoned, so whatever
is added to the process later is in it.

Three things hold the limit. The prefill valve takes it for one more ceiling.
Before every decode step there is a look whether the step has room (`opens`).
And MLX knows it (`mx.set_memory_limit`): inside a call it then gives kept
buffers back, and waits for the work it sent off, before it takes more.

What MLX gives back the system counts for up to 0.3 s more, unless the GPU gets a new
buffer. No estimate of a call knows how much of that lies beside its own, so a part of
the room beside the model stays free for it (`RESERVE`), and more where a model takes
more (`_learn`). Work that has no room beside it takes a small new buffer first, and
waits until it is gone (`make_way`).
"""

from __future__ import annotations

import collections
import ctypes
import logging
import math
import os
import sys
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_beam.engine.valve import PEAK, PeakMemory

logger = logging.getLogger(__name__)

# What beam does about the limit now, the mildest first.
STAGES = ("normal", "frees", "waits", "pauses")
# The share of the room beside the model that stays free at first, and the least of it.
# The first call at the limit took up to 6.1 % of the room of it for a moment (Qwen4 35B
# as it is served), and with 0.6 GiB of room 73 MiB, where steps with drafts and without
# take turns and neither uses the buffers of the other (2027-01-02, M5 Ultra).
RESERVE = 1 / 10
LEAST_RESERVE = 96 * 2**20
# So many times what was taken of it stays free from then on, up to that share of the
# room: Gemma 4 12B took 8.2 % in the end, from one call to the next up to 1.7 times as
# much as before (2027-01-01, M5 Ultra). The share: placeholder.
RESERVE_GROWS, MOST_RESERVE = 2, 1 / 4
# Back to normal when nothing had to give way for so long: near the limit that changes
# with each call (placeholder).
CALM_S = 10.0
# GPU memory beside MLX's buffers, the driver's own, is the lower quarter of the
# readings of this time: 213 MiB in most of them, more while buffers are on their way
# back, less while new ones are not written yet (2026-12-24, M5 Ultra). The time and
# how often it is read: placeholder.
SETTLED_WINDOW_S = 10.0
SETTLED_EVERY_S = 0.05
# One page, which makes macOS take back what MLX gave back: 0.9 of 2 GiB were gone 23 ms
# after it, and 86 to 280 ms without it (2027-01-01, M5 Ultra).
NEW_BUFFER = 16 * 2**10
# When nothing of it went back for so long it is the driver's own after all: without
# a new buffer it took up to 0.29 s (2027-01-01, M5 Ultra).
RELEASE_WAIT_S = 0.4
# How often it is looked meanwhile (placeholder).
RELEASE_POLL_S = 0.002
# How much of what a step took is still expected after the next one: a call that
# took much is forgotten in some 20 steps (placeholder).
STEP_DECAY = 0.9
# So much is on top of the least limit that a start is told: what the process takes
# differs from one start to the next, by up to 24 MiB in seven (Qwen4 35B with its draft
# head, 2027-01-02, M5 Ultra).
STARTS_DIFFER = 32 * 2**20
# So little more or less is not told to MLX, and not waited for (placeholder).
LEAST = 2**20

# Weights are read in parts of so much of the room that is left. All in one go 32 GiB
# took 4 GiB beside them (2027-01-01, M5 Ultra, Qwen4 35B); the share: placeholder.
READ_SHARE = 1 / 4

# glibc keeps freed blocks below a threshold, which it raises up to 32 MiB by itself, and
# Linux goes on charging for them: 121 MiB for buffers that grow as those of ten answers
# do, and none with a threshold that stays (2027-01-02, glibc 2.41). The size: placeholder.
KEPT_BLOCK = 2**20

_LIBC = ctypes.CDLL(None)
_M_MMAP_THRESHOLD = -3
_TASK_VM_INFO = 22
# `struct rusage_info_v4` of <sys/resource.h> in numbers of 8 bytes, and where in it
# `ri_interval_max_phys_footprint` is.
_USAGE_V4, _USAGE_FIELDS, _USAGE_HIGHEST = 4, 37, 35


class _TaskVMInfo(ctypes.Structure):
    """`struct task_vm_info` of <mach/task_info.h> up to its third revision."""

    _fields_ = [
        ("before_footprint", ctypes.c_uint64 * 18),
        ("phys_footprint", ctypes.c_uint64),
        ("addresses", ctypes.c_uint64 * 2),
        ("ledger_phys_footprint_peak", ctypes.c_int64),
        ("before_graphics", ctypes.c_int64 * 12),
        ("ledger_tag_graphics_footprint", ctypes.c_int64),
        ("ledger_tag_graphics_footprint_compressed", ctypes.c_int64),
        ("after_graphics", ctypes.c_int64 * 6),
    ]


class ProcessMemory(NamedTuple):
    """Bytes the system charges this process with: now, the most it ever did, and
    what of it now are buffers for the GPU (None where the system does not say)."""

    used: int
    peak: int
    graphics: int | None


def _process_memory_darwin() -> ProcessMemory | None:
    info = _TaskVMInfo()
    count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
    task = ctypes.c_uint32.in_dll(_LIBC, "mach_task_self_")
    if _LIBC.task_info(task, _TASK_VM_INFO, ctypes.byref(info), ctypes.byref(count)):
        return None
    graphics = (
        info.ledger_tag_graphics_footprint
        + info.ledger_tag_graphics_footprint_compressed
    )
    return ProcessMemory(
        info.phys_footprint, info.ledger_phys_footprint_peak, max(0, graphics)
    )


def _process_memory_linux() -> ProcessMemory | None:
    found = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                name, _, value = line.partition(":")
                if name in ("VmRSS", "VmHWM"):
                    found[name] = int(value.split()[0]) * 1024
    except OSError:
        return None
    if len(found) < 2:
        return None
    return ProcessMemory(found["VmRSS"], found["VmHWM"], None)


def process_memory() -> ProcessMemory | None:
    """None where it cannot be read."""
    if sys.platform == "darwin":
        return _process_memory_darwin()
    if sys.platform.startswith("linux"):
        return _process_memory_linux()
    return None


def give_freed_blocks_back() -> None:
    """Has glibc hand back from now on what is freed in large blocks. Else it counts as
    used, though the next call would take it again: one that has room finds none."""
    if sys.platform.startswith("linux") and hasattr(_LIBC, "mallopt"):
        _LIBC.mallopt(_M_MMAP_THRESHOLD, KEPT_BLOCK)


def highest_since_last() -> int | None:
    """The most bytes the system charged this process with since the last call, as it
    keeps them itself; None where it does not."""
    reset = getattr(_LIBC, "proc_reset_footprint_interval", None)
    if sys.platform != "darwin" or reset is None:
        return None
    usage, process = (ctypes.c_uint64 * _USAGE_FIELDS)(), os.getpid()
    if _LIBC.proc_pid_rusage(process, _USAGE_V4, usage) or reset(process):
        return None
    return usage[_USAGE_HIGHEST]


class LimitTooLow(ValueError):
    """The model does not fit under the limit, or leaves no room for a request."""


def take_new_buffer() -> None:
    """The GPU gets a small buffer that is none of those MLX keeps: one it had before
    does not make macOS take anything back. It is mapped at once under the wired limit
    that the engine sets. Where MLX keeps very many of that size there is none, and
    macOS takes its time."""
    if not mx.metal.is_available():
        return
    taken = []
    while len(taken) * NEW_BUFFER < LEAST:
        held = mx.get_active_memory() + mx.get_cache_memory()
        taken.append(mx.array(bytes(NEW_BUFFER)))
        if mx.get_active_memory() + mx.get_cache_memory() != held:
            return


class Settled:
    """The reading of the last seconds below which a `share` of them lies, of 0 the
    lowest, and no less than `least`."""

    def __init__(self, share: float = 1 / 4) -> None:
        self._readings: collections.deque[tuple[float, int]] = collections.deque()
        self._share, self.value, self.least = share, 0, 0

    def restart(self, now: float, reading: int) -> None:
        self._readings.clear()
        self.add(now, reading)

    def add(self, now: float, reading: int) -> int:
        readings = self._readings
        if not readings or now - readings[-1][0] >= SETTLED_EVERY_S:
            readings.append((now, reading))
            while now - readings[0][0] > SETTLED_WINDOW_S:
                readings.popleft()
            ordered = sorted(value for _, value in readings)
            self.value = max(self.least, ordered[int(self._share * len(ordered))])
        return self.value


class MemoryLimit:
    """Holds the process under `limit` bytes; the module says how."""

    def __init__(
        self,
        limit: int,
        *,
        process: Callable[[], ProcessMemory | None] = process_memory,
        active: Callable[[], int] = lambda: int(mx.get_active_memory()),
        pool: Callable[[], int] = lambda: int(mx.get_cache_memory()),
        give_back: Callable[[], None] = mx.clear_cache,
        set_mlx_limit: Callable[[int], int] = mx.set_memory_limit,
        peak: PeakMemory = PEAK,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        finish_work: Callable[[], None] = mx.synchronize,
        take_new: Callable[[], None] = take_new_buffer,
        highest: Callable[[], int | None] = highest_since_last,
    ):
        if process() is None:
            raise ValueError(
                "a memory limit needs a system that says what a process uses"
            )
        give_freed_blocks_back()
        self.limit = limit
        self._process = process
        self._active = active
        self._pool = pool
        self._give_back = give_back
        self._set_mlx_limit = set_mlx_limit
        self._peak = peak
        self._clock = clock
        self._sleep = sleep
        self._finish_work = finish_work
        self._take_new = take_new
        self._highest = highest
        self._others = Settled()
        # What the process held beside MLX at the last reading.
        self._rest = 0
        # What MLX holds of the model, the room beside the model, and what of that stays
        # free, at the least and by what was taken of it: known once the model is loaded.
        self._model, self._room = 0, limit
        self._least_reserve = self._learned_reserve = 0
        # The steps of the warm-up are measured, and none is held back: nobody would make
        # room for it.
        self._warms_up = False
        # One request is left and has no room: it may take all but the least reserve, does
        # without drafts, and nobody comes in beside it.
        self.is_last = False
        # What stays free since the last `hold`, the least that did while what is charged
        # for now was taken, until when that was so, and the time of that `hold`.
        self._held = self._line = 0
        self._line_until = self._began = -math.inf
        # What MLX was told last or held already then, and what MLX had before the first
        # time.
        self._told: int | None = None
        self._allowed = 0
        self._mlx_default: int | None = None
        self._is_mlx_free = False
        # What a decode step takes at the most for a row over what is held before it, by
        # its kind: "beside" the step before, which still runs, "plain" alone, or with a
        # "draft". MLX copies the caches the GPU still reads, so the first can be a
        # multiple. The warm-up measures the others first, and that holds again when
        # nobody decodes: what one step took may not keep all later ones out.
        self._takes: dict[str, float] = {}
        self._first_takes: dict[str, float] = {}
        # What a short request takes beside the model, by the warm-up.
        self._short_request = 0.0
        # The room the next one needs alone, with longer buffers for the caches, and what
        # was asked for last.
        self.step_needs = self.needs = 0
        self._grows, self._rows = 0, 1
        # What the next step unpacks of quantized caches if it drafts, told before it is
        # asked for. It goes with the context and is not in the price of a draft.
        self.unpacks = 0
        self._before: tuple[int, int] | None = None
        # Whether the step runs alone, and whether for want of room.
        self._is_alone = self._is_short = False
        # What the requests hold, what the process does beside them without what only
        # comes and goes, and since when the last request waits for such memory.
        self._requests, self._beside_requests = 0, Settled(0)
        self._short_since: float | None = None
        self.stage, self._gave_way = STAGES[0], -math.inf
        self.evicted = 0
        self.ended = 0
        # Answers that paused, that came back, of those the ones whose text was read again,
        # and the bytes that went to disk.
        self.pauses = self.resumed = self.read_again = self.written = 0
        # Steps that ran alone, or in which MLX had to give buffers back, and the time
        # beam waited for macOS to take buffers back: slower, and no stage says so.
        self.tight_steps = 0
        self.was_tight = False
        self.waited_s = 0.0
        self._has_told_late = False

    @property
    def reserve(self) -> int:
        """What stays free of the room beside the model."""
        return max(self._least_reserve, self._learned_reserve)

    @property
    def _in_force(self) -> int:
        """The last request ends only when it has no room beside the least of it: its
        steps alone take little of that."""
        return self._least_reserve if self.is_last else self.reserve

    # -- what is held -----------------------------------------------------------

    def rest(self) -> int:
        """What the process holds beside MLX. Buffers MLX gave back are not in it,
        though macOS still charges for them."""
        process = self._process()
        if process.graphics is None:
            self._rest = max(0, process.used - self._active() - self._pool())
            return self._rest
        settled = self._others.add(self._clock(), self._beside_mlx(process))
        self._rest = process.used - process.graphics + settled
        return self._rest

    def _beside_mlx(self, process: ProcessMemory) -> int:
        """GPU memory that is in none of MLX's buffers. macOS charges for a new
        buffer only when it is written."""
        return max(0, (process.graphics or 0) - self._active() - self._pool())

    def used(self) -> int:
        """What the process needs now: the buffers MLX keeps are not in it."""
        return self._active() + self.rest()

    def for_mlx(self) -> int:
        """What MLX may hold now, the buffers it keeps included."""
        return max(1, self.limit - self._in_force - self.rest())

    def left(self) -> int:
        """What MLX may take now beside what it uses."""
        return max(0, self.for_mlx() - self._active())

    def for_prompts(self) -> int:
        """What MLX may hold for a prompt: the next step of the answers that are
        written keeps its room."""
        return max(1, self.for_mlx() - self.step_needs)

    # -- MLX --------------------------------------------------------------------

    def hold(self) -> int:
        """Tells MLX what it may hold now, and returns that. MLX gives kept buffers
        back only when it takes others."""
        self._learn()
        if self._mlx_default is None:
            self._mlx_default = self._set_mlx_limit(1)
        value = self.for_mlx()
        if self._active() + self._pool() > value:
            self._give_back()
        told = self._mlx_default if self._is_mlx_free else value
        if self._told is None or abs(told - self._told) >= LEAST:
            # Above its own limit MLX would let the Mac run out of memory.
            self._set_mlx_limit(min(told, self._mlx_default))
            self._told = told
        self._allowed = max(value, self._active())
        return value

    def _learn(self) -> None:
        """Keeps more free where the work since the last time took much of what stays
        free. What macOS still counts was taken beside the reserve of then: it counts
        against that one, or the same moment would raise the reserve again and again."""
        began, self._began = self._began, self._clock()
        if self._held == self._line:
            self._line_until = self._began
        elif began - self._line_until > RELEASE_WAIT_S:
            self._line = self._held
        # The warm-up is not held to the limit.
        highest = self._highest() if self._held and not self._warms_up else None
        if highest is not None:
            taken = highest - (self.limit - self._line)
            learned = min(RESERVE_GROWS * taken, int(MOST_RESERVE * self._room))
            self._learned_reserve = max(self._learned_reserve, learned)
        self._held = self._in_force
        self._line = min(self._line, self._held)

    def release(self) -> None:
        """MLX has its own limit again."""
        if self._mlx_default is not None:
            self._set_mlx_limit(self._mlx_default)
        self._told = self._mlx_default = None

    def load(self, weights: Any) -> None:
        """`mx.eval` for weights that are not read yet: `LimitTooLow` before that
        where they do not fit beside what there is, and then some at a time, for what
        they are put together from lies beside them while they are read."""
        arrays = [array for _, array in tree_flatten(weights)]
        total, used = sum(array.nbytes for array in arrays), self.used()
        if total + used > self.limit:
            raise LimitTooLow(
                f"--max-memory-bytes: the weights take {total / 2**30:.2f} GiB and the "
                f"process {used / 2**30:.2f} GiB beside them, the limit is "
                f"{self.limit / 2**30:.2f} GiB"
            )
        some, size = [], 0
        for array in arrays:
            if some and size + array.nbytes > READ_SHARE * self.left():
                self._read(some, size)
                some, size = [], 0
            some.append(array)
            size += array.nbytes
        self._read(some, size)

    def _read(self, weights: list[mx.array], size: int) -> None:
        self.hold()
        self.make_way(size)
        mx.eval(weights)
        self._finish_work()
        self._give_back()

    def model_is_loaded(self, warms_up: bool = False) -> None:
        """Before the warm-up, which begins then, and after it. What is left beside the
        model is the room for caches and calls."""
        self._settle()
        self._warms_up = self._is_mlx_free = warms_up
        self._model, self._room = self._active(), self.limit - self.used()
        self._first_takes = dict(self._takes)
        self._least_reserve = max(LEAST_RESERVE, int(RESERVE * self._room))
        highest = self._highest() or 0
        if not warms_up:  # else it is that of the load
            self._demand_room(highest)
        self._held = self._line = self.reserve
        self._began = self._line_until = self._clock()
        self._note_others()
        self.hold()

    def note_short_request(self, call: float) -> None:
        """The first call of the warm-up, the narrowest that reads a prompt, took `call`
        bytes, with its cache and a longer one. Only from now on MLX knows the limit: near
        it a call takes less than where it has room, and longer, for MLX waits inside it.
        """
        highest, self._short_request = self._highest() or 0, call
        self._settle()
        self._demand_room(highest)
        self._is_mlx_free = False
        self.hold()

    def _demand_room(self, highest: int = 0) -> None:
        """`LimitTooLow` where a short request has no room beside the model, or where the
        process was over the limit, at `highest`."""
        used = self.used() - self._active() + self._model
        call = max(self._takes.get("plain", 0), self._short_request)
        if max(highest, used + self.reserve + call) < self.limit:
            return
        least = max(highest, used + max(LEAST_RESERVE + call, call / (1 - RESERVE)))
        raise LimitTooLow(
            f"--max-memory-bytes {self.limit}: the model, with its draft head and image "
            f"part, takes {used} bytes and leaves no room for requests; it needs at "
            f"least {math.ceil(least / LEAST) * LEAST + STARTS_DIFFER}"
        )

    def _settle(self) -> None:
        """Waits until nothing goes back any more: what the GPU holds beside MLX's buffers
        is the driver's own then. It gives most of it back when it has no work for a second
        or so, and has it again with the next: 4 and 216 MiB (2027-01-02, M5 Ultra)."""
        self._finish_work()
        self._give_back()
        lowest, changed = math.inf, self._clock()
        while (now := self._clock()) - changed <= RELEASE_WAIT_S:
            beside = self._beside_mlx(self._process())
            if beside < lowest - LEAST:
                lowest, changed = beside, now
            self._sleep(RELEASE_POLL_S)
        self._others.least = int(lowest)
        self._others.restart(now, int(lowest))

    def make_way(self, takes: float) -> bool:
        """Right before work that takes `takes` bytes. Where it has no room beside
        what MLX gave back and macOS still counts, macOS is made to take that back, and
        the work waits for it. False where macOS does not: that counts as used from then
        on, and whether the work has room is asked once more."""
        self._short_since = None
        started = changed = self._clock()
        lowest, is_asked, helps = math.inf, False, True
        self.rest()
        while True:
            process = self._process()
            unreleased = self._beside_mlx(process) - self._others.value
            now = self._clock()
            new = max(0, takes - self._pool())
            if process.used + new <= self.limit - self._held or unreleased < LEAST:
                break
            if not is_asked:
                self._take_new()
                is_asked = True
            if unreleased < lowest:
                lowest, changed = unreleased, now
            elif now - changed > RELEASE_WAIT_S:
                self._others.restart(now, self._beside_mlx(process))
                helps = False
                break
            self._sleep(RELEASE_POLL_S)
        self.waited_s += now - started
        # What is less than that has room in what stays free.
        if not helps and unreleased > self._held and not self._has_told_late:
            self._has_told_late = True
            logger.warning(
                "memory limit: the system still counts %.0f MiB that MLX gave back, for "
                "%.1f s now. They count as used, and work waits that has no room beside "
                "them (this is said once)",
                unreleased / 2**20,
                now - started,
            )
        return helps

    # -- the decode step --------------------------------------------------------

    def opens(
        self, grows: int, rows: int, may_draft: bool = False, rebuilt: int = 0
    ) -> bool:
        """Whether the next decode step of `rows` rows has room, for which the buffers
        of the caches take `grows` bytes, and with drafts `rebuilt` at the least. Where it
        has none beside the step before, that one ends first: then nothing is copied for
        it."""
        self._grows, self._rows = grows, max(rows, 1)
        allowed = self.hold()
        # One that may draft may also not do so.
        kinds = ("plain", "draft") if may_draft else ("plain",)
        takes = max(self._takes.get(kind, 0) for kind in kinds) * self._rows
        takes = max(takes, rebuilt if may_draft else 0)
        takes += self.unpacks if may_draft else 0
        # Beside another step it takes no less than alone, and no more than that and a
        # copy of all that is held beside the model.
        beside = self._takes.get("beside", math.inf) * self._rows
        beside = max(takes, min(beside, takes + self._active() - self._model))
        self._is_short = self.is_last or self._active() + beside + grows > allowed
        self._is_alone = self._is_short or self._warms_up
        if self._is_alone:
            self._finish_work()
            self._note_others()
            allowed = self.hold()
        self.step_needs = int(takes) + grows
        is_new = bool(grows or may_draft and self.unpacks)
        has_room = self._has_room(self.step_needs, allowed, is_new)
        if may_draft and not has_room:
            # One that never runs is never measured: a wrong price must fall all the same.
            self._takes["draft"] = STEP_DECAY * self._takes.get("draft", 0)
        return has_room

    def nobody_decodes(self) -> None:
        self.step_needs, self._is_alone = 0, False
        self._takes |= self._first_takes

    def joins(self, more: int, rows: int) -> bool:
        """Whether `rows` rows that take `more` bytes beside those that decode have
        room, and the step of all after them too."""
        needs = more + self._step_with(rows)
        return self._has_room(needs, self.hold(), True)

    def admits(self, size: int) -> bool:
        """Whether `size` bytes that are read from a file have room."""
        return self._has_room(size, self.hold(), True)

    def has_room(self, more: float, rows: int) -> bool:
        """Whether `rows` rows more, which take `more` bytes, have room beside what is
        held, and the next step of all."""
        needs = self.used() + more + self._step_with(rows)
        return needs <= self.limit - self.reserve

    def _step_with(self, rows: int) -> int:
        return self.step_needs + int(self._takes.get("plain", 0) * rows)

    def _has_room(self, needs: int, allowed: int, is_new: bool) -> bool:
        """`is_new`: the buffers have other sizes than those that are kept, which are
        of no use for them."""
        active, self.needs = self._active(), needs
        if active + needs > allowed and not self._warms_up:
            return False
        if is_new and active + self._pool() + needs > allowed:
            self._give_back()
        helps = self.make_way(needs)
        return helps or self._warms_up or active + needs <= self.for_mlx()

    def note_requests(self, requests: int) -> None:
        """Once a round: the requests and what is stored of earlier ones hold `requests`
        bytes."""
        self._requests = requests
        if not self._is_alone:  # else `opens` does it, with no step on its way
            self._note_others()

    def _note_others(self) -> None:
        self._beside_requests.add(self._clock(), self.used() - self._requests)

    def is_short_by_others(self, needs: float) -> bool:
        """Whether the last request, for which the process needs `needs` bytes in all,
        would have room without what others took in the last seconds, such as an image
        that is read. What does not go in that time is the process's own."""
        now, beside = self._clock(), self._beside_requests.value
        if self._short_since is None:
            self._short_since = now
        is_over = now - self._short_since >= SETTLED_WINDOW_S
        return not is_over and beside + needs <= self.limit - self._least_reserve

    def begin_step(self) -> None:
        self._before = self._active(), self._pool()
        self._peak.begin()

    def end_step(self, is_price: bool, has_drafted: bool = False) -> None:
        """The step ran. One that copied caches says nothing about the next, to
        longer buffers or because rows came or went (`is_price` is False)."""
        (active, pool), self._before = self._before, None
        peak = self._peak.of_call_alone()
        if peak is not None and is_price and not self._grows:
            alone = "draft" if has_drafted else "plain"
            kind = alone if self._is_alone or has_drafted else "beside"
            took = peak - active - (self.unpacks if has_drafted else 0)
            took = max(0, took) / self._rows
            self._takes[kind] = max(took, STEP_DECAY * self._takes.get(kind, 0.0))
        if self.is_last:
            self.is_last = not self.has_room(0, 1)
        # With no room for new buffers beside those it keeps MLX gives some back. Far
        # from the limit it does that as well, where more are kept than it may keep.
        most = active if peak is None else peak
        is_at_limit = most + pool > self._allowed > 0
        has_given_back = self._active() + self._pool() < active + pool
        self.was_tight = (
            self._is_short or is_at_limit and (has_given_back or most > self._allowed)
        )
        self.tight_steps += self.was_tight

    # -- the stages -------------------------------------------------------------

    def enters(self, stage: str) -> bool:
        """Something gives way; whether beam does more about the limit than before."""
        self._gave_way = self._clock()
        if STAGES.index(stage) <= STAGES.index(self.stage):
            return False
        self.stage = stage
        return True

    def settles(self, is_idle: bool) -> bool:
        """Back to normal where nothing gave way for a while or there is no request;
        whether that is news."""
        is_calm = is_idle or self._clock() - self._gave_way >= CALM_S
        if self.stage == STAGES[0] or not is_calm:
            return False
        self.stage = STAGES[0]
        return True

    def reading(self) -> str:
        """What a decision rests on now, for the log and for the client."""
        return (
            f"{self.used() / 2**30:.2f} GiB used of the limit of "
            f"{self.limit / 2**30:.2f} GiB"
        )

    def describe(self) -> dict:
        process = self._process()
        return {
            "bytes": self.limit,
            # What of it stays free for what the system takes back late.
            "reserve": self._in_force,
            # As the system counts it, with the buffers MLX keeps.
            "used": process.used,
            "peak": process.peak,
            "outside_mlx": self._rest,
            "stage": self.stage,
            "evicted": self.evicted,
            "pauses": self.pauses,
            "resumed": self.resumed,
            "read_again": self.read_again,
            "written": self.written,
            "ended": self.ended,
            "tight_steps": self.tight_steps,
            "waited_ms": round(1000 * self.waited_s),
        }

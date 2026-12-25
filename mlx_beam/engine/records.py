"""Fixed-stride records of a checkpoint's safetensors tensors, read while the
model runs: the rows of a table, or the experts of a stacked expert tensor."""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import json
import math
import mmap
import os
import struct
import sys
import threading
import time
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

# Bytes per element of the safetensors dtypes.
ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


# macOS: F_RDADVISE of <sys/fcntl.h>, which Python's fcntl does not name, and its
# struct radvisory (offset, count).
_F_RDADVISE = 44
_RADVISORY = struct.Struct("@qi4x")
# And of its struct stat with 64-bit inodes: st_mtimespec and st_size, 144 bytes.
_STAT = struct.Struct("=48x2q32xq40x")
# Of its struct statfs with 64-bit inodes: f_flags, 2168 bytes; MNT_LOCAL there.
_STATFS = struct.Struct("=64xI2100x")
_MNT_LOCAL = 0x1000


# Called with Python's lock held, unlike the functions of `os`.
_LIBC = ctypes.PyDLL(None, use_errno=True)
_LIBC.pread.argtypes = (
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_longlong,
)
_LIBC.pread.restype = ctypes.c_ssize_t
_LIBC.mincore.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
_LIBC.madvise.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
_LIBC.fstat.argtypes = ctypes.c_int, ctypes.c_void_p
_LIBC.statfs.argtypes = ctypes.c_char_p, ctypes.c_void_p


# After so long without a read from it a disk may sleep, and it can take longer to
# wake up than a kernel may wait. Below the shortest time macOS can be set to, one
# minute (`disksleep` in pmset(1)); placeholder.
PAUSE_S = 30.0
# So many pages, picked at random, are asked about to find one that is not in memory,
# in 0.8 ms (2026-12-24, M5 Ultra). When all are there, hardly a step needs the disk.
SAMPLED_PAGES = 1000


class ReadError(RuntimeError):
    """Records could not be read as the index describes them."""


class ReadStopped(Exception):
    """Nobody waits for the records any more."""


@dataclass(frozen=True)
class Tensor:
    """One tensor of the index: where its data starts in its file."""

    name: str
    path: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int

    def records(self) -> RecordSource:
        """The tensor as records along its first axis."""
        if not self.shape or self.shape[0] == 0:
            raise ValueError(f"{self.name}: no first axis to read records along")
        count = self.shape[0]
        return RecordSource(self.path, self.offset, self.nbytes // count, count)


@dataclass(frozen=True)
class RecordSource:
    path: Path
    offset: int
    stride: int
    count: int


@dataclass(frozen=True)
class RecordGroup:
    """Sources read for the same record numbers (a quantized row's codes,
    scales and biases)."""

    sources: tuple[RecordSource, ...]

    def __post_init__(self):
        counts = {s.count for s in self.sources}
        if len(counts) != 1:
            raise ValueError(f"the sources of a group differ in length: {counts}")

    @property
    def count(self) -> int:
        return self.sources[0].count


def _header(path: Path, size: int) -> tuple[dict, int]:
    """The header's JSON and where the data starts."""
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise ValueError(f"{path}: shorter than a safetensors header")
        n = int.from_bytes(head, "little")
        if n > size - 8:
            raise ValueError(f"{path}: header length {n} runs past the file")
        try:
            header = json.loads(f.read(n))
        except ValueError as e:
            raise ValueError(f"{path}: header is not JSON ({e})") from None
    if not isinstance(header, dict):
        raise ValueError(f"{path}: header is not a JSON object")
    return header, 8 + n


class TensorIndex:
    """Every tensor of the safetensors files matching `pattern` in `folder`,
    where its header places it; ValueError for a name in two files."""

    def __init__(self, folder: str | os.PathLike, pattern: str = "model*.safetensors"):
        self.folder = Path(folder)
        self.tensors: dict[str, Tensor] = {}
        # path -> (device, inode, size, modification time): the file the
        # index read.
        self.files: dict[Path, tuple[int, int, int, int]] = {}
        for path in sorted(self.folder.glob(pattern)):
            st = path.stat()
            self.files[path] = _identity(st)
            header, start = _header(path, st.st_size)
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if name in self.tensors:
                    raise ValueError(
                        f"{name} is in {self.tensors[name].path.name} and in {path.name}"
                    )
                self.tensors[name] = _tensor(name, entry, path, start, st.st_size)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def __getitem__(self, name: str) -> Tensor:
        return self.tensors[name]


def _identity(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _stat(fd: int, path: Path) -> os.stat_result:
    try:
        return os.fstat(fd)
    except OSError as e:
        raise ReadError(f"{path.name}: cannot read its size and time ({e})") from e


class _Stat(NamedTuple):
    st_size: int
    st_mtime_ns: int


def _stat_in_lock(fd: int, path: Path) -> _Stat | os.stat_result:
    """`_stat` that keeps Python's lock, where the layout of the answer is known."""
    if sys.platform != "darwin":
        return _stat(fd, path)
    answer = ctypes.create_string_buffer(_STAT.size)
    if _LIBC.fstat(fd, answer):
        reason = os.strerror(ctypes.get_errno())
        raise ReadError(f"{path.name}: cannot read its size and time ({reason})")
    seconds, ns, size = _STAT.unpack(answer)
    return _Stat(size, seconds * 1_000_000_000 + ns)


def _is_local(path: Path) -> bool:
    """Whether the volume of the file belongs to this machine; asked on macOS alone,
    the one system where a kernel waits for a read."""
    if sys.platform != "darwin":
        return True
    answer = ctypes.create_string_buffer(_STATFS.size)
    if _LIBC.statfs(os.fsencode(path), answer):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(path))
    (flags,) = _STATFS.unpack(answer)
    return bool(flags & _MNT_LOCAL)


def _tensor(name: str, entry, path: Path, start: int, size: int) -> Tensor:
    try:
        dtype, shape = entry["dtype"], tuple(int(d) for d in entry["shape"])
        begin, end = (int(x) for x in entry["data_offsets"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"{path.name}: {name} has no dtype, shape and offsets"
        ) from None
    if dtype not in ITEMSIZE:
        raise ValueError(f"{path.name}: {name} has the unknown dtype {dtype}")
    nbytes = math.prod(shape) * ITEMSIZE[dtype]
    if min(shape, default=0) < 0 or not 0 <= begin <= end or end - begin != nbytes:
        raise ValueError(f"{path.name}: {name} has offsets that do not fit its shape")
    if start + end > size:
        raise ValueError(f"{path.name}: {name} runs past the end of the file")
    return Tensor(name, path, dtype, shape, start + begin, nbytes)


# The records of a source to read, ascending, the array they go to, and their rows
# in it, which ascend as well.
Part = tuple[RecordSource, np.ndarray, np.ndarray, np.ndarray]


def _by_place(parts: Sequence[Part]) -> list[Part]:
    """By file and offset: every file is read forward."""
    return sorted(parts, key=lambda part: (str(part[0].path), part[0].offset))


def _runs(
    src: RecordSource, idx: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs that are consecutive in the file and in the array are one read each:
    where they begin and end in the file, and where they begin in the array."""
    is_cut = (np.diff(idx) != 1) | (np.diff(rows) != 1)
    first = np.concatenate(([0], np.flatnonzero(is_cut) + 1))
    last = np.concatenate((first[1:], [idx.size])) - 1
    begin = src.offset + idx[first] * src.stride
    end = src.offset + (idx[last] + 1) * src.stride
    return begin, end, rows[first] * src.stride


def _read(path: Path, fd: int, view: memoryview, offset: int) -> None:
    try:
        got = os.preadv(fd, [view], offset)
    except OSError as e:
        raise _failed(path, offset, e) from e
    if got != len(view):
        raise _short(path, offset, got, len(view))


def _failed(path: Path, offset: int, error: OSError) -> ReadError:
    return ReadError(f"{path.name}: read at {offset} failed ({error})")


def _short(path: Path, offset: int, got: int, size: int) -> ReadError:
    return ReadError(f"{path.name}: short read at {offset}, {got} of {size} bytes")


def _not_cached(addresses: list[int], sizes: list[int]) -> list[int]:
    """Which of these ranges, each from where a page begins, are not all in memory."""
    if not addresses:
        return []
    most = -(-max(sizes) // mmap.PAGESIZE)
    present = np.ones((len(addresses), most), dtype=np.uint8)
    to = present.ctypes.data + most * np.arange(len(addresses))
    # In C from one to the next: this is asked for each row of each step.
    failed = np.array(list(map(_LIBC.mincore, addresses, sizes, to.tolist())))
    return np.flatnonzero(failed | ~(present & 1).all(axis=1)).tolist()


def _now() -> float:
    """Seconds, with the time that the system slept (clock_gettime(3))."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def _will_need(fd: int, offset: int, size: int) -> None:
    if sys.platform == "darwin":
        # The count is an int: 1 GiB at a time.
        for at in range(offset, offset + size, 1 << 30):
            count = min(offset + size - at, 1 << 30)
            fcntl.fcntl(fd, _F_RDADVISE, _RADVISORY.pack(at, count))
    else:
        os.posix_fadvise(fd, offset, size, os.POSIX_FADV_WILLNEED)


class RecordReader:
    """Reads records from the files of one index. ReadError, before a byte
    of it is read, for a file that is not the one the index read (device,
    inode, size, modification time) or has changed since; ReadError too for
    one that changes during a wave. `close` gives the descriptors back; a
    later read opens them again. Two threads may read."""

    def __init__(self, index: TensorIndex):
        self.files = dict(index.files)
        self._fds: dict[Path, int] = {}
        self._opening = threading.Lock()
        # path -> (the mapping, its address), for `ask_each`.
        self._maps: dict[Path, tuple[mmap.mmap, int]] = {}
        # When a page last came from the disk for sure.
        self._disk_at = -math.inf
        self._random = np.random.default_rng()
        # The file that a read of `ask_each` waits for.
        self.waits_for: str | None = None
        self._users, self._closes = 0, False

    @contextlib.contextmanager
    def in_use(self) -> Iterator[None]:
        """In here the descriptors stay, also when somebody else calls `close`: the
        system would give the number of a closed one to the next file opened."""
        with self._opening:
            self._users += 1
        try:
            yield
        finally:
            with self._opening:
                self._users -= 1
                self._close_unused()

    @property
    def open_files(self) -> int:
        return len(self._fds)

    def _fd(self, path: Path) -> int:
        with self._opening:
            fd = self._fds.get(path)
            return self._open(path) if fd is None else fd

    def _open(self, path: Path) -> int:
        if path not in self.files:
            raise ReadError(f"{path} is not a file of the index")
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        except OSError as e:
            raise ReadError(f"{path.name}: cannot open ({e})") from e
        try:
            if _identity(_stat(fd, path)) != self.files[path]:
                raise ReadError(f"{path.name} is not the file the index read")
        except BaseException:
            os.close(fd)
            raise
        self._fds[path] = fd
        return fd

    def _unchanged(self, paths, stat=_stat) -> None:
        for path in paths:
            st = stat(self._fd(path), path)
            _, _, size, mtime = self.files[path]
            if st.st_size != size:
                raise ReadError(f"{path.name} changed its size since the index read it")
            if st.st_mtime_ns != mtime:
                raise ReadError(f"{path.name} was modified since the index read it")

    def advise(self, parts: Sequence[Part], stop: threading.Event) -> None:
        """Ask the system to load the pages of `parts` into its cache and do not
        wait for them: the SSD reads many at a time, `read` one after the other."""
        for src, idx, _, rows in _by_place(parts):
            begin, end, _ = _runs(src, idx, rows)
            first, last = begin // mmap.PAGESIZE, (end - 1) // mmap.PAGESIZE
            # Pages side by side are one call.
            is_apart = first[1:] > last[:-1] + 1
            first = first[np.concatenate(([True], is_apart))] * mmap.PAGESIZE
            size = (last[np.concatenate((is_apart, [True]))] + 1) * mmap.PAGESIZE
            fd = self._fd(src.path)
            # Advice that fails is no error: `read` reports what is wrong.
            with contextlib.suppress(OSError):
                for offset, stretch in zip(
                    first.tolist(), (size - first).tolist(), strict=True
                ):
                    if stop.is_set():
                        raise ReadStopped
                    _will_need(fd, offset, stretch)

    def read(self, parts: Sequence[Part], stop: threading.Event | None = None) -> int:
        """For each (source, record numbers, out, rows): the records, ascending and
        without repeats, into those rows of `out`, a C-contiguous (n, stride) uint8
        array. Returns the number of reads it took; ReadStopped once `stop` is
        set."""
        for src, idx, out, rows in parts:
            if idx.size > 1 and not (np.diff(idx) > 0).all():
                raise ValueError("record numbers must ascend without repeats")
            if out.shape[1:] != (src.stride,) or not out.flags.c_contiguous:
                raise ValueError("out must be a C-contiguous (n, stride) array")
            if rows.size != idx.size or (rows.size and rows[-1] >= len(out)):
                raise ValueError("every record needs a row of out")
            if idx.size and (idx[0] < 0 or idx[-1] >= src.count):
                raise ReadError(
                    f"{src.path.name}: records {int(idx[0])}..{int(idx[-1])} are "
                    f"not all within the {src.count} at offset {src.offset}"
                )
        parts = [part for part in _by_place(parts) if part[1].size]
        paths = sorted({part[0].path for part in parts})
        self._unchanged(paths)
        reads = 0
        for src, idx, out, rows in parts:
            fd, view = self._fd(src.path), memoryview(out).cast("B")
            begin, end, at = _runs(src, idx, rows)
            reads += at.size
            for offset, size, a in zip(
                begin.tolist(), (end - begin).tolist(), at.tolist(), strict=True
            ):
                if stop is not None and stop.is_set():
                    raise ReadStopped
                _read(src.path, fd, view[a : a + size], offset)
        # Again after the reads: a write during the wave changes the
        # modification time.
        self._unchanged(paths)
        return reads

    def ask_each(
        self,
        files: Sequence[Path],
        which: np.ndarray,
        offsets: np.ndarray,
        sizes: np.ndarray,
        to: np.ndarray,
    ) -> Callable[[], None]:
        """Asks the system for a few records that somebody waits for. The call it
        returns reads them: `sizes[i]` bytes at `offsets[i]` of file `which[i]` go to
        address `to[i]`. No read gives Python's lock up for a page in memory, and one
        at a time does for those from the disk: beside threads that compute, each time
        costs 5 ms for every one of them. A page that leaves memory in the moment
        between the last look and its read is read from the disk with the lock held."""
        fds = np.array([self._fd(path) for path in files])[which].tolist()
        begin = offsets // mmap.PAGESIZE * mmap.PAGESIZE
        pages = np.array([self._map(path) for path in files])[which] + begin
        spans = (offsets + sizes - begin).tolist()
        pages, sizes, offsets = pages.tolist(), sizes.tolist(), offsets.tolist()
        absent = _not_cached(pages, spans)
        for i in absent:
            # Advice that fails is no error: the read reports what is wrong.
            _LIBC.madvise(pages[i], spans[i], mmap.MADV_WILLNEED)

        def read_one(i: int) -> None:
            path = files[which[i]]
            _read(path, fds[i], memoryview(bytearray(sizes[i])), offsets[i])

        def read() -> None:
            waiting = absent
            while waiting:
                # While this one waits for the disk the others come as well.
                i, *rest = waiting
                self.waits_for = files[which[i]].name
                read_one(i)
                self.waits_for, self._disk_at = None, _now()
                still = _not_cached([pages[j] for j in rest], [spans[j] for j in rest])
                waiting = [rest[k] for k in still]
            got = list(map(_LIBC.pread, fds, to.tolist(), sizes, offsets))
            if -1 in got:
                # The system keeps the reason of the last one that failed.
                code = ctypes.get_errno()
                i = len(got) - 1 - got[::-1].index(-1)
                error = OSError(code, os.strerror(code))
                raise _failed(files[which[i]], offsets[i], error)
            if got != sizes:
                i = next(i for i, size in enumerate(sizes) if got[i] != size)
                raise _short(files[which[i]], offsets[i], got[i], sizes[i])
            # After the reads alone: nobody uses the records before.
            self._unchanged(files, _stat_in_lock)

        return read

    def keep_awake(self, files: Sequence[Path]) -> None:
        """Reads a page that is not in memory when none came from the disk for
        PAUSE_S: that wakes a disk up, or keeps it awake. It may take seconds."""
        if _now() - self._disk_at <= PAUSE_S:
            return
        if (found := self._absent_page(files)) is not None:
            path, at = found
            size = min(mmap.PAGESIZE, self.files[path][2] - at)
            _read(path, self._fd(path), memoryview(bytearray(size)), at)
        # Also when none was found: not each step looks for one.
        self._disk_at = _now()

    def _absent_page(self, files: Sequence[Path]) -> tuple[Path, int] | None:
        """(file, offset) of a page that is not in memory, from a random sample."""
        counts = np.array([-(-self.files[path][2] // mmap.PAGESIZE) for path in files])
        ends = np.cumsum(counts)
        picked = self._random.integers(0, ends[-1], SAMPLED_PAGES)
        which = np.searchsorted(ends, picked, side="right")
        offsets = (picked - (ends - counts)[which]) * mmap.PAGESIZE
        addresses = np.array([self._map(path) for path in files])[which] + offsets
        absent = _not_cached(addresses.tolist(), [1] * SAMPLED_PAGES)
        if not absent:
            return None
        return files[which[absent[0]]], int(offsets[absent[0]])

    def _map(self, path: Path) -> int:
        """Where the file is mapped. Nobody reads there: a file that got shorter
        would end the process. It is to ask which of its pages are in memory."""
        fd = self._fd(path)
        with self._opening:
            if path not in self._maps:
                mapped = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                address = np.frombuffer(mapped, dtype=np.uint8).ctypes.data
                self._maps[path] = mapped, address
            return self._maps[path][1]

    def close(self) -> None:
        """At once, or when the last who is in `in_use` leaves."""
        with self._opening:
            self._closes = True
            self._close_unused()

    def _close_unused(self) -> None:
        if self._closes and not self._users:
            maps, self._maps = self._maps, {}
            for mapped, _ in maps.values():
                mapped.close()
            fds, self._fds, self._closes = self._fds, {}, False
            for fd in fds.values():
                os.close(fd)


@dataclass(frozen=True)
class ReadStats:
    waves: int = 0
    rows_asked: int = 0
    rows_read: int = 0
    reads: int = 0
    bytes_read: int = 0
    read_errors: int = 0
    # Waves read before the model asked for them, and how long prefill calls
    # waited for theirs.
    ahead_waves: int = 0
    ahead_wait_us: int = 0


class Records:
    """Groups laid end to end: record `i` is record `i - start` of the
    group whose range holds it. `stats` is one frozen value: whoever reads it
    has the numbers of whole waves."""

    def __init__(self, reader: RecordReader, groups: Sequence[RecordGroup]):
        if not groups:
            raise ValueError("no record groups")
        width = {len(g.sources) for g in groups}
        if len(width) != 1:
            raise ValueError("the groups differ in their number of sources")
        self.strides = tuple(s.stride for s in groups[0].sources)
        if any(tuple(s.stride for s in g.sources) != self.strides for g in groups):
            raise ValueError("the groups differ in the record widths of their sources")
        self.reader = reader
        self.groups = tuple(groups)
        self.starts = np.cumsum([0] + [g.count for g in groups], dtype=np.int64)
        self._starts = self.starts.tolist()
        # (sources, groups): the file of each part of the table and its offset there.
        sources = [[g.sources[m] for g in groups] for m in range(len(self.strides))]
        self._files = sorted({s.path for part in sources for s in part})
        self._which = np.array(
            [[self._files.index(s.path) for s in p] for p in sources]
        )
        self._offsets = np.array([[s.offset for s in part] for part in sources])
        self.stats = ReadStats()
        self._counting = threading.Lock()

    @property
    def count(self) -> int:
        return int(self.starts[-1])

    @property
    def nbytes(self) -> int:
        return sum(s.stride * s.count for g in self.groups for s in g.sources)

    def count_up(self, **more: int) -> None:
        with self._counting:
            self.stats = replace(
                self.stats, **{k: getattr(self.stats, k) + n for k, n in more.items()}
            )

    def read(self, rows: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """(one array of the distinct rows per source of a group, in
        ascending row order; for each entry of `rows` its place in them).
        Each distinct row is read once."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        unique, inverse = np.unique(rows, return_inverse=True)
        out = self.new_arrays(unique.size)
        self.read_into(out, np.arange(unique.size), unique)
        self.count_up(rows_asked=rows.size)
        return out, inverse.reshape(-1)

    def new_arrays(self, count: int) -> list[np.ndarray]:
        """One array per source of a group for `count` rows, with no values yet."""
        return [np.empty((count, w), dtype=np.uint8) for w in self.strides]

    def read_into(
        self,
        out: list[np.ndarray],
        places: np.ndarray,
        unique: np.ndarray,
        stop: threading.Event | None = None,
    ) -> None:
        """The rows `unique` into `places` of `out`; both ascend without repeats.
        With `stop` as one large wave: the system is asked for all pages first, and
        ReadStopped ends it once `stop` is set."""
        try:
            parts = self._parts(unique, out, places)
            with self.reader.in_use():
                if stop is not None:
                    self.reader.advise(parts, stop)
                reads = self.reader.read(parts, stop)
        except ReadError:
            self.count_up(read_errors=1)
            raise
        self.count_up(
            waves=1,
            rows_read=unique.size,
            reads=reads,
            bytes_read=unique.size * sum(self.strides),
        )

    def far_file(self) -> str | None:
        """A file that is not on a volume of this machine."""
        return next((path.name for path in self._files if not _is_local(path)), None)

    def keep_awake(self) -> None:
        """`RecordReader.keep_awake` for the files of the table."""
        try:
            with self.reader.in_use():
                self.reader.keep_awake(self._files)
        except ReadError:
            self.count_up(read_errors=1)
            raise

    def ask_each(self, rows: np.ndarray, to: np.ndarray) -> Callable[[], None]:
        """Asks the system for a few `rows` that somebody waits for. The call it returns
        reads each source's record of `rows[i]` straight to address `to[source, i]`."""
        try:
            if rows.min() < 0 or rows.max() >= self.count:
                raise ReadError(f"a row of {rows} is outside the {self.count} rows")
            # `searchsorted` gives Python's lock up, however few the rows are.
            group = np.array([bisect_right(self._starts, r) - 1 for r in rows.tolist()])
            local = rows - self.starts[group]
            strides = np.array(self.strides)[:, None]
            offsets = self._offsets[:, group] + local * strides
            sizes = np.broadcast_to(strides, offsets.shape)
            fetch = self.reader.ask_each(
                self._files,
                self._which[:, group].reshape(-1),
                offsets.reshape(-1),
                sizes.reshape(-1),
                to.reshape(-1),
            )
        except ReadError:
            self.count_up(read_errors=1)
            raise

        def read() -> None:
            try:
                fetch()
            except ReadError:
                self.count_up(read_errors=1)
                raise
            self.count_up(
                rows_asked=rows.size,
                rows_read=rows.size,
                reads=offsets.size,
                bytes_read=rows.size * sum(self.strides),
            )

        return read

    def _parts(
        self, unique: np.ndarray, out: list[np.ndarray], places: np.ndarray
    ) -> list[Part]:
        if unique.size and (unique[0] < 0 or unique[-1] >= self.count):
            bad = int(unique[0] if unique[0] < 0 else unique[-1])
            raise ReadError(f"row {bad} is outside the {self.count} rows")
        # `unique` ascends, so each group's rows are one slice of it.
        group = np.searchsorted(self.starts, unique, side="right") - 1
        local = unique - self.starts[group]
        present = np.unique(group)
        lo = np.searchsorted(group, present, side="left").tolist()
        hi = np.searchsorted(group, present, side="right").tolist()
        return [
            (src, local[a:b], out[m], places[a:b])
            for g, a, b in zip(present.tolist(), lo, hi, strict=True)
            for m, src in enumerate(self.groups[g].sources)
        ]

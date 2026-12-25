"""Fixed-stride records of a checkpoint's safetensors tensors, read while the
model runs: the rows of a table, or the experts of a stacked expert tensor."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import mmap
import os
import struct
import sys
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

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

    def _unchanged(self, paths) -> None:
        for path in paths:
            st = _stat(self._fd(path), path)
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
                try:
                    got = os.preadv(fd, [view[a : a + size]], offset)
                except OSError as e:
                    raise ReadError(
                        f"{src.path.name}: read at {offset} failed ({e})"
                    ) from e
                if got != size:
                    raise ReadError(
                        f"{src.path.name}: short read at {offset}, {got} of {size} "
                        "bytes"
                    )
        # Again after the reads: a write during the wave changes the
        # modification time.
        self._unchanged(paths)
        return reads

    def close(self) -> None:
        """At once, or when the last who is in `in_use` leaves."""
        with self._opening:
            self._closes = True
            self._close_unused()

    def _close_unused(self) -> None:
        if self._closes and not self._users:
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

"""Weights read from the checkpoint's safetensors files while the model runs.

A header index says where each tensor's data lies. A record source is a
tensor read as fixed-stride records along its first axis: the rows of a
table, or the experts of a stacked expert tensor. A group is several
sources read for the same records, and `Records` lays groups end to end,
so one index addresses a table split into shards. Every read of `Records`
is one wave: each record once, sorted by file and offset, neighbours
merged into one read. There is no cache of its own: the page cache is the
cache.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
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


class ReadError(RuntimeError):
    """Records could not be read as the index describes them."""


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
    """Every tensor of the safetensors files that match `pattern` in
    `folder`, read from their headers: a header's key order and the order
    of the data say nothing about each other. A name in two files is
    refused, since which one a loader takes is not defined."""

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


class RecordReader:
    """Reads records by `os.preadv` from the files of one index. A file is
    opened on its first read and checked to be the one the index read
    (device, inode, size, modification time); each wave checks before and
    after its reads that no file it reads changed its size or modification
    time. `close` gives the descriptors back; a read after it opens the
    files again."""

    def __init__(self, index: TensorIndex):
        self.files = dict(index.files)
        self._fds: dict[Path, int] = {}

    @property
    def open_files(self) -> int:
        return len(self._fds)

    def _fd(self, path: Path) -> int:
        fd = self._fds.get(path)
        if fd is not None:
            return fd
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

    def read(self, parts: Sequence[tuple[RecordSource, np.ndarray, np.ndarray]]) -> int:
        """For each (source, record numbers, out): the records, ascending and
        without repeats, into `out`, a C-contiguous (n, stride) uint8 array.
        Returns the number of reads it took."""
        runs = []
        for k, (src, idx, out) in enumerate(parts):
            idx = np.asarray(idx, dtype=np.int64)
            if idx.size > 1 and not (np.diff(idx) > 0).all():
                raise ValueError("record numbers must ascend without repeats")
            if out.shape != (idx.size, src.stride) or not out.flags.c_contiguous:
                raise ValueError("out must be a C-contiguous (n, stride) array")
            if idx.size and (idx[0] < 0 or idx[-1] >= src.count):
                raise ReadError(
                    f"{src.path.name}: records {int(idx[0])}..{int(idx[-1])} are "
                    f"not all within the {src.count} at offset {src.offset}"
                )
            if not idx.size:
                continue
            # Runs of consecutive records are one read each.
            cut = np.flatnonzero(np.diff(idx) != 1) + 1
            first = np.concatenate(([0], cut)).tolist()
            last = np.concatenate((cut, [idx.size])).tolist()
            for a, b in zip(first, last, strict=True):
                runs.append((src.path, src.offset + int(idx[a]) * src.stride, k, a, b))
        runs.sort(key=lambda r: (str(r[0]), r[1]))
        paths = sorted({r[0] for r in runs})
        self._unchanged(paths)
        for path, offset, k, a, b in runs:
            view = memoryview(parts[k][2][a:b]).cast("B")
            try:
                got = os.preadv(self._fd(path), [view], offset)
            except OSError as e:
                raise ReadError(f"{path.name}: read at {offset} failed ({e})") from e
            if got != len(view):
                raise ReadError(
                    f"{path.name}: short read at {offset}, {got} of {len(view)} bytes"
                )
        # Again after the reads: a write during the wave changes the
        # modification time.
        self._unchanged(paths)
        return len(runs)

    def close(self) -> None:
        fds, self._fds = self._fds, {}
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


class Records:
    """Groups laid end to end: record `i` is record `i - start` of the
    group whose range holds it. One read is one wave over all groups.

    The counters are written only by the thread that reads (the engine's
    worker, which alone runs the model) and published as one frozen value
    per wave, so another thread reads them in one load, never half a wave."""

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

    @property
    def count(self) -> int:
        return int(self.starts[-1])

    @property
    def nbytes(self) -> int:
        return sum(s.stride * s.count for g in self.groups for s in g.sources)

    def read(self, rows: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """(one array of the distinct rows per source of a group, in
        ascending row order; for each entry of `rows` its place in them)."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        stats = self.stats
        try:
            unique, inverse = np.unique(rows, return_inverse=True)
            if unique.size and (unique[0] < 0 or unique[-1] >= self.count):
                bad = int(unique[0] if unique[0] < 0 else unique[-1])
                raise ReadError(f"row {bad} is outside the {self.count} rows")
            # `unique` ascends, so each group's rows are one slice of it.
            group = np.searchsorted(self.starts, unique, side="right") - 1
            local = unique - self.starts[group]
            present = np.unique(group)
            lo = np.searchsorted(group, present, side="left").tolist()
            hi = np.searchsorted(group, present, side="right").tolist()
            out = [np.empty((unique.size, w), dtype=np.uint8) for w in self.strides]
            parts = [
                (src, local[a:b], out[m][a:b])
                for g, a, b in zip(present.tolist(), lo, hi, strict=True)
                for m, src in enumerate(self.groups[g].sources)
            ]
            reads = self.reader.read(parts)
        except ReadError:
            self.stats = replace(stats, read_errors=stats.read_errors + 1)
            raise
        self.stats = replace(
            stats,
            waves=stats.waves + 1,
            rows_asked=stats.rows_asked + rows.size,
            rows_read=stats.rows_read + unique.size,
            reads=stats.reads + reads,
            bytes_read=stats.bytes_read + sum(c.nbytes for c in out),
        )
        return out, inverse.reshape(-1)

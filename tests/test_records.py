"""The reader of fixed-stride records in safetensors files: where a tensor
lies comes from the header alone, records come back exactly as stored at
any byte alignment, and every way the file can fail the index is an
error, never other bytes."""

import ctypes
import errno
import json
import mmap
import os
import threading

import numpy as np
import pytest

from mlx_beam.engine import records as module
from mlx_beam.engine.records import (
    ReadError,
    RecordGroup,
    RecordReader,
    Records,
    TensorIndex,
    _stat_in_lock,
)

DTYPES = {np.dtype("uint8"): "U8", np.dtype("<u4"): "U32", np.dtype("<u2"): "BF16"}


def write(path, tensors, *, header_order=None, header_pad=0):
    """A safetensors file with the data in the order of `tensors` (name,
    array) and the header's keys in `header_order`; the header is padded
    to a multiple of 8 bytes plus `header_pad`."""
    data, entries, at = [], {}, 0
    for name, array in tensors:
        raw = np.ascontiguousarray(array).tobytes()
        entries[name] = {
            "dtype": DTYPES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [at, at + len(raw)],
        }
        data.append(raw)
        at += len(raw)
    order = header_order or [n for n, _ in tensors]
    header = json.dumps({n: entries[n] for n in order}).encode()
    header += b" " * ((-len(header)) % 8 + header_pad)
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"".join(data))
    return path


def rows(n, width, seed, dtype="<u4"):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 16, (n, width), dtype=np.uint64).astype(dtype)


def table(index, names, reader=None):
    reader = reader or RecordReader(index)
    group = RecordGroup(tuple(index[n].records() for n in names))
    return Records(reader, [group]), reader


def test_where_a_tensor_lies_comes_from_its_header_not_the_key_order(tmp_path):
    a, b, c = rows(5, 4, 1), rows(7, 2, 2), rows(3, 8, 3)
    write(
        tmp_path / "model.safetensors",
        [("c", c), ("a", a), ("b", b)],
        header_order=["b", "a", "c"],
    )
    index = TensorIndex(tmp_path)
    assert list(index.tensors) == ["b", "a", "c"]
    assert index["c"].offset < index["a"].offset < index["b"].offset
    for name, want in (("a", a), ("b", b), ("c", c)):
        records, _ = table(index, [name])
        (got,), inverse = records.read(np.arange(len(want)))
        assert np.array_equal(got.view("<u4")[inverse], want)


@pytest.mark.parametrize("shift", [1, 2, 3])
def test_records_at_an_offset_off_the_word_read_as_stored(tmp_path, shift):
    codes = rows(9, 16, shift)
    write(
        tmp_path / "model.safetensors",
        [("lead", np.zeros(shift, dtype=np.uint8)), ("codes", codes)],
    )
    index = TensorIndex(tmp_path)
    assert index["codes"].offset % 4 == shift
    records, _ = table(index, ["codes"])
    (got,), inverse = records.read(np.array([8, 0, 4]))
    assert np.array_equal(got.view("<u4")[inverse], codes[[8, 0, 4]])


def test_a_group_spread_over_files_reads_the_same_records(tmp_path):
    codes, scales = rows(6, 4, 4), rows(6, 2, 5, "<u2")
    write(tmp_path / "model-00001-of-00002.safetensors", [("w", codes)])
    write(tmp_path / "model-00002-of-00002.safetensors", [("s", scales)])
    index = TensorIndex(tmp_path)
    assert index["w"].path != index["s"].path
    records, reader = table(index, ["w", "s"])
    (w, s), inverse = records.read(np.array([5, 1]))
    assert np.array_equal(w.view("<u4")[inverse], codes[[5, 1]])
    assert np.array_equal(s.view("<u2")[inverse], scales[[5, 1]])
    assert reader.open_files == 2


def test_groups_end_to_end_read_each_row_once_and_merge_neighbours(tmp_path):
    shards = [rows(n, 4, 10 + i) for i, n in enumerate((4, 3, 5))]
    write(tmp_path / "model.safetensors", [(f"s{i}", s) for i, s in enumerate(shards)])
    index = TensorIndex(tmp_path)
    reader = RecordReader(index)
    groups = [RecordGroup((index[f"s{i}"].records(),)) for i in range(3)]
    records = Records(reader, groups)
    whole = np.concatenate(shards)
    asked = np.array([[11, 3, 4], [5, 3, 0]])
    (got,), inverse = records.read(asked)
    assert np.array_equal(got.view("<u4")[inverse], whole[asked.reshape(-1)])
    # Rows 0, 3, 4-5, 11: four reads. 3 and 4 lie side by side in the file
    # but in two groups; 4 and 5 are neighbours in one.
    stats = records.stats
    assert (stats.rows_asked, stats.rows_read, stats.waves) == (6, 5, 1)
    assert stats.reads == 4 and stats.bytes_read == 5 * 16
    (got,), _ = records.read(np.array([0, 1, 2, 3]))
    assert records.stats.reads == 4 + 1


def test_a_wave_reads_each_file_by_rising_offsets(tmp_path, monkeypatch):
    """The later group and the scales lie first in their files: read in the
    order the groups and sources are asked, the offsets would fall."""
    w = [rows(6, 4, 21 + g) for g in range(2)]
    s = [rows(6, 2, 23 + g, "<u2") for g in range(2)]
    write(tmp_path / "model-00001-of-00002.safetensors", [("w1", w[1]), ("w0", w[0])])
    write(tmp_path / "model-00002-of-00002.safetensors", [("s1", s[1]), ("s0", s[0])])
    index = TensorIndex(tmp_path)
    groups = [
        RecordGroup((index[f"w{g}"].records(), index[f"s{g}"].records()))
        for g in range(2)
    ]
    records = Records(RecordReader(index), groups)
    seen = []
    real = os.preadv

    def recording(fd, buffers, offset):
        seen.append((os.fstat(fd).st_ino, offset))
        return real(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", recording)
    asked = np.array([11, 0, 7, 2, 4, 9])
    (got_w, got_s), inverse = records.read(asked)
    assert np.array_equal(got_w.view("<u4")[inverse], np.concatenate(w)[asked])
    assert np.array_equal(got_s.view("<u2")[inverse], np.concatenate(s)[asked])
    by_file = {}
    for inode, offset in seen:
        by_file.setdefault(inode, []).append(offset)
    assert sorted(len(o) for o in by_file.values()) == [6, 6]
    for offsets in by_file.values():
        assert offsets == sorted(set(offsets)), offsets


def test_the_last_record_of_a_file_is_read(tmp_path):
    codes = rows(4, 4, 6)
    path = write(tmp_path / "model.safetensors", [("w", codes)])
    index = TensorIndex(tmp_path)
    assert index["w"].offset + index["w"].nbytes == path.stat().st_size
    records, _ = table(index, ["w"])
    (got,), _ = records.read(np.array([3]))
    assert np.array_equal(got.view("<u4"), codes[3:])


def test_a_row_past_the_end_is_an_error_and_counted(tmp_path):
    write(tmp_path / "model.safetensors", [("w", rows(4, 4, 7))])
    records, reader = table(TensorIndex(tmp_path), ["w"])
    with pytest.raises(ReadError, match="row 4 is outside the 4 rows"):
        records.read(np.array([1, 4]))
    with pytest.raises(ReadError, match="row -1 is outside"):
        records.read(np.array([-1]))
    assert records.stats.read_errors == 2 and records.stats.waves == 0
    source = records.groups[0].sources[0]
    out = np.empty((1, source.stride), dtype=np.uint8)
    with pytest.raises(ReadError, match="not all within the 4"):
        reader.read([(source, np.array([4]), out, np.array([0]))])


def test_a_short_read_is_an_error(tmp_path, monkeypatch):
    write(tmp_path / "model.safetensors", [("w", rows(4, 4, 8))])
    records, _ = table(TensorIndex(tmp_path), ["w"])
    real = os.preadv
    monkeypatch.setattr(os, "preadv", lambda fd, b, off: real(fd, b, off) - 1)
    with pytest.raises(ReadError, match="short read at .*, 15 of 16 bytes"):
        records.read(np.array([2]))
    assert records.stats.read_errors == 1


def test_an_io_error_is_a_read_error(tmp_path, monkeypatch):
    write(tmp_path / "model.safetensors", [("w", rows(4, 4, 9))])
    records, _ = table(TensorIndex(tmp_path), ["w"])

    def failing(fd, buffers, offset):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "preadv", failing)
    with pytest.raises(ReadError, match="read at .* failed"):
        records.read(np.array([0]))
    assert records.stats.read_errors == 1


@pytest.mark.parametrize("change", ["shorter", "longer"])
def test_a_file_that_changed_its_size_is_an_error(tmp_path, change):
    path = write(tmp_path / "model.safetensors", [("w", rows(4, 4, 10))])
    records, _ = table(TensorIndex(tmp_path), ["w"])
    records.read(np.array([0]))
    size = path.stat().st_size
    if change == "shorter":
        os.truncate(path, size - 8)
    else:
        with path.open("ab") as f:
            f.write(b"\0" * 8)
    with pytest.raises(ReadError, match="changed its size"):
        records.read(np.array([0]))
    assert records.stats.read_errors == 1


@pytest.mark.parametrize(
    "first_read, said",
    [
        (False, "not the file the index read"),
        (True, "was modified since the index read it"),
    ],
    ids=["before the first read", "after it"],
)
def test_a_file_rewritten_in_place_is_an_error(tmp_path, first_read, said):
    codes = rows(4, 4, 19)
    path = write(tmp_path / "model.safetensors", [("w", codes)])
    records, _ = table(TensorIndex(tmp_path), ["w"])
    if first_read:
        records.read(np.array([0]))
    stamp = path.stat()
    with path.open("r+b") as f:
        f.seek(-16, os.SEEK_END)
        f.write(rows(1, 4, 20).tobytes())
    # Stamped a second later: some file systems keep coarse clock ticks.
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
    assert path.stat().st_size == stamp.st_size
    with pytest.raises(ReadError, match=said):
        records.read(np.array([3]))
    assert records.stats.read_errors == 1


def test_a_file_changed_before_a_wave_is_not_read(tmp_path, monkeypatch):
    path = write(tmp_path / "model.safetensors", [("w", rows(4, 4, 22))])
    records, _ = table(TensorIndex(tmp_path), ["w"])
    records.read(np.array([0]))
    stamp = path.stat()
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
    offsets = []
    real = os.preadv
    monkeypatch.setattr(
        os, "preadv", lambda fd, b, off: offsets.append(off) or real(fd, b, off)
    )
    with pytest.raises(ReadError, match="was modified since the index read it"):
        records.read(np.array([1, 3]))
    assert offsets == [] and records.stats.read_errors == 1


@pytest.mark.parametrize("first_read", [False, True], ids=["at the open", "in a wave"])
def test_a_file_that_cannot_be_statted_is_a_read_error(
    tmp_path, monkeypatch, first_read
):
    write(tmp_path / "model.safetensors", [("w", rows(4, 4, 23))])
    records, reader = table(TensorIndex(tmp_path), ["w"])
    if first_read:
        records.read(np.array([0]))
    asked = []

    def failing(fd):
        asked.append(fd)
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as m:
        m.setattr(os, "fstat", failing)
        with pytest.raises((ReadError, OSError)) as raised:
            records.read(np.array([1]))
    assert type(raised.value) is ReadError, raised.value
    assert records.stats.read_errors == 1
    # A descriptor opened for the check goes back at once, one opened
    # before it with the others.
    assert reader.open_files == (1 if first_read else 0)
    reader.close()
    with pytest.raises(OSError):
        os.fstat(asked[0])


def test_the_check_that_keeps_the_lock_sees_the_same(tmp_path):
    path = write(tmp_path / "model.safetensors", [("w", rows(4, 4, 23))])
    os.utime(path, ns=(1, 1_700_000_000_123_456_789))
    fd = os.open(path, os.O_RDONLY)
    seen, want = _stat_in_lock(fd, path), os.fstat(fd)
    assert (seen.st_size, seen.st_mtime_ns) == (want.st_size, want.st_mtime_ns)
    os.close(fd)
    with pytest.raises(ReadError, match="model.safetensors: cannot read its size"):
        _stat_in_lock(fd, path)


def test_a_page_is_read_when_none_came_from_the_disk_for_long(tmp_path, monkeypatch):
    write(tmp_path / "model.safetensors", [("w", rows(4000, 16, 23))])
    records, reader = table(TensorIndex(tmp_path), ["w"])
    offsets, absent, real = [], [mmap.PAGESIZE], os.preadv

    def counted(fd, buffers, offset):
        offsets.append((offset, len(buffers[0])))
        return real(fd, buffers, offset)

    def asked(pause=0.0):
        offsets.clear()
        reader._disk_at -= pause
        records.keep_awake()
        return list(offsets)

    monkeypatch.setattr(os, "preadv", counted)
    monkeypatch.setattr(
        reader,
        "_absent_page",
        lambda files: None if absent[0] is None else (files[0], absent[0]),
    )
    assert asked() == [(mmap.PAGESIZE, mmap.PAGESIZE)]
    assert asked(module.PAUSE_S - 1) == [] and asked(2) != []
    # All is in memory: it is not looked for again with each step.
    absent[0] = None
    assert asked(module.PAUSE_S + 1) == []
    absent[0] = 0
    assert asked() == []
    # The last page of a file has less than a page of bytes.
    size = (tmp_path / "model.safetensors").stat().st_size
    absent[0] = size // mmap.PAGESIZE * mmap.PAGESIZE
    assert size % mmap.PAGESIZE
    assert asked(module.PAUSE_S + 1) == [(absent[0], size - absent[0])]
    # A step whose row came from the disk counts as well.
    reader._disk_at -= module.PAUSE_S + 1
    monkeypatch.setattr(module, "_not_cached", lambda at, _: list(range(len(at))))
    to = records.new_arrays(1)[0]
    records.ask_each(np.array([3]), np.array([[to.ctypes.data]]))()
    assert asked() == []
    reader.close()


def test_a_page_that_is_not_in_memory_is_found_in_a_sample(tmp_path, monkeypatch):
    """However large the table is and however much of it is in memory, no more pages
    are asked about than the sample has."""
    # 48 pages, however large a page is here: with 1,000 picks none of them is missed.
    in_page = mmap.PAGESIZE // 64
    a = write(tmp_path / "model-1.safetensors", [("a", rows(12 * in_page - 9, 16, 1))])
    b = write(tmp_path / "model-2.safetensors", [("b", rows(36 * in_page - 9, 16, 2))])
    reader = RecordReader(TensorIndex(tmp_path))
    files = [a, b]
    starts = [reader._map(path) for path in files]
    absent, asked = set(), []

    def mincore(address, size, to):
        start, path = max(
            place for place in zip(starts, files, strict=True) if place[0] <= address
        )
        page = (path, address - start)
        assert size == 1 and 0 <= page[1] < page[0].stat().st_size
        asked.append(page)
        ctypes.memset(to, page not in absent, 1)
        return 0

    monkeypatch.setattr(module._LIBC, "mincore", mincore)
    assert reader._absent_page(files) is None
    assert len(asked) == module.SAMPLED_PAGES
    # Each page of both files can be the one, the last with its few bytes as well.
    pages = {(p, at) for p in files for at in range(0, p.stat().st_size, mmap.PAGESIZE)}
    assert set(asked) == pages
    for page in pages:
        absent = {page}
        asked.clear()
        assert reader._absent_page(files) == page
        assert len(asked) == module.SAMPLED_PAGES
    reader.close()


@pytest.mark.parametrize("row", [-1, 4])
def test_a_row_outside_the_table_is_an_error_for_a_step(tmp_path, row):
    write(tmp_path / "model.safetensors", [("w", rows(4, 4, 23))])
    records, reader = table(TensorIndex(tmp_path), ["w"])
    to = records.new_arrays(2)[0]
    with pytest.raises(ReadError, match="outside the 4 rows"):
        records.ask_each(np.array([1, row]), to.ctypes.data + np.array([[0, 16]]))
    assert records.stats.read_errors == 1
    reader.close()


def test_a_file_written_during_a_wave_is_an_error(tmp_path, monkeypatch):
    path = write(tmp_path / "model.safetensors", [("w", rows(4, 4, 21))])
    records, _ = table(TensorIndex(tmp_path), ["w"])
    stamp = path.stat()
    real = os.preadv

    def writing(fd, buffers, offset):
        got = real(fd, buffers, offset)
        with path.open("r+b") as f:
            f.seek(-16, os.SEEK_END)
            f.write(bytes(16))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
        return got

    monkeypatch.setattr(os, "preadv", writing)
    with pytest.raises(ReadError, match="was modified since the index read it"):
        records.read(np.array([0, 3]))
    assert records.stats.read_errors == 1


def test_a_file_replaced_after_the_index_is_refused(tmp_path):
    path = write(tmp_path / "model.safetensors", [("w", rows(4, 4, 11))])
    records, _ = table(TensorIndex(tmp_path), ["w"])
    write(tmp_path / "other.safetensors", [("w", rows(4, 4, 12))])
    os.replace(tmp_path / "other.safetensors", path)
    with pytest.raises(ReadError, match="not the file the index read"):
        records.read(np.array([0]))


def test_a_file_replaced_once_open_is_still_read_as_indexed(tmp_path):
    """The open descriptor keeps the file the index read; a new file under
    its name is checked when the descriptors are opened again."""
    codes = rows(4, 4, 11)
    path = write(tmp_path / "model.safetensors", [("w", codes)])
    records, reader = table(TensorIndex(tmp_path), ["w"])
    records.read(np.array([0]))
    write(tmp_path / "other.safetensors", [("w", rows(4, 4, 12))])
    os.replace(tmp_path / "other.safetensors", path)
    (got,), _ = records.read(np.array([2]))
    assert np.array_equal(got.view("<u4"), codes[2:3])
    reader.close()
    with pytest.raises(ReadError, match="not the file the index read"):
        records.read(np.array([2]))


def test_a_header_the_index_cannot_trust_is_refused(tmp_path):
    write(tmp_path / "model-00001-of-00002.safetensors", [("w", rows(2, 4, 13))])
    write(tmp_path / "model-00002-of-00002.safetensors", [("w", rows(2, 4, 14))])
    with pytest.raises(ValueError, match="w is in model-00001.* and in model-00002"):
        TensorIndex(tmp_path)
    bad = tmp_path / "bad"
    bad.mkdir()
    path = write(bad / "model.safetensors", [("w", rows(2, 4, 15))])
    os.truncate(path, path.stat().st_size - 1)
    with pytest.raises(ValueError, match="runs past the end of the file"):
        TensorIndex(bad)


def test_a_file_replaced_with_the_same_size_and_time_is_refused(tmp_path):
    """Size and modification time can match; the device and inode tell
    another file apart."""
    path = write(tmp_path / "model.safetensors", [("w", rows(4, 4, 11))])
    before = path.stat()
    records, _ = table(TensorIndex(tmp_path), ["w"])
    other = write(tmp_path / "other.safetensors", [("w", rows(4, 4, 12))])
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(other, path)
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(ReadError, match="not the file the index read"):
        records.read(np.array([0]))


def test_a_file_on_another_device_is_refused(tmp_path, monkeypatch):
    """The same inode, size and time on another device is another file."""
    from types import SimpleNamespace

    from mlx_beam.engine import records as module

    write(tmp_path / "model.safetensors", [("w", rows(4, 4, 11))])
    records, _ = table(TensorIndex(tmp_path), ["w"])
    stat = module._stat

    def moved(fd, path):
        st = stat(fd, path)
        return SimpleNamespace(
            st_dev=st.st_dev + 1,
            st_ino=st.st_ino,
            st_size=st.st_size,
            st_mtime_ns=st.st_mtime_ns,
        )

    monkeypatch.setattr(module, "_stat", moved)
    with pytest.raises(ReadError, match="not the file the index read"):
        records.read(np.array([0]))


def raw_file(path, header: bytes, data: bytes, length=None):
    """A file with `header` as written and a header length of `length`."""
    path.parent.mkdir()
    n = len(header) if length is None else length
    path.write_bytes(n.to_bytes(8, "little") + header + data)
    return path


def test_offsets_or_a_header_length_that_do_not_fit_are_refused(tmp_path):
    entry = {"dtype": "U32", "shape": [4, 4], "data_offsets": [0, 4]}
    header = json.dumps({"w": entry}).encode().ljust(64)
    raw_file(tmp_path / "short" / "model.safetensors", header, bytes(64))
    with pytest.raises(ValueError, match="w has offsets that do not fit its shape"):
        TensorIndex(tmp_path / "short")
    raw_file(tmp_path / "long" / "model.safetensors", b"{}", b"", length=1000)
    with pytest.raises(ValueError, match="header length 1000 runs past the file"):
        TensorIndex(tmp_path / "long")


def test_a_stacked_expert_tensor_reads_as_one_record_per_expert(tmp_path):
    experts = rows(6 * 5, 8, 16).reshape(6, 5, 8)
    scales = rows(6 * 5, 2, 17, "<u2").reshape(6, 5, 2)
    write(tmp_path / "model.safetensors", [("gate", experts), ("scales", scales)])
    index = TensorIndex(tmp_path)
    source = index["gate"].records()
    assert (source.count, source.stride) == (6, 5 * 8 * 4)
    records, _ = table(index, ["gate", "scales"])
    (w, s), inverse = records.read(np.array([4, 1, 4]))
    assert np.array_equal(w.view("<u4").reshape(-1, 5, 8)[inverse], experts[[4, 1, 4]])
    assert np.array_equal(s.view("<u2").reshape(-1, 5, 2)[inverse], scales[[4, 1, 4]])


def test_close_gives_the_descriptors_back_and_a_read_opens_them_again(tmp_path):
    codes = rows(4, 4, 18)
    write(tmp_path / "model.safetensors", [("w", codes)])
    records, reader = table(TensorIndex(tmp_path), ["w"])
    records.read(np.array([1]))
    (fd,) = reader._fds.values()
    os.fstat(fd)
    reader.close()
    assert reader.open_files == 0
    with pytest.raises(OSError):
        os.fstat(fd)
    (got,), _ = records.read(np.array([1]))
    assert np.array_equal(got.view("<u4"), codes[1:2]) and reader.open_files == 1
    reader.close()


def test_a_descriptor_stays_until_the_read_at_hand_is_back(tmp_path, monkeypatch):
    """Closed under it, its number would go to the next file that is opened."""
    a = rows(5, 4, 1)
    write(tmp_path / "model.safetensors", [("a", a)])
    records, reader = table(TensorIndex(tmp_path), ["a"])
    hangs, go, real = threading.Event(), threading.Event(), os.preadv
    used, got = [], []

    def hanging(fd, buffers, offset):
        used.append(fd)
        hangs.set()
        assert go.wait(30)
        return real(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", hanging)
    thread = threading.Thread(target=lambda: got.append(records.read(np.arange(5))))
    thread.start()
    assert hangs.wait(30)
    reader.close()
    other = os.open(tmp_path, os.O_RDONLY)
    os.close(other)
    still_open = reader.open_files
    go.set()
    thread.join(30)
    assert other not in used and still_open == 1
    ((parts, _),) = got
    assert np.array_equal(parts[0].view("<u4"), a) and reader.open_files == 0


def test_a_thread_left_behind_closes_nothing_under_a_new_start(tmp_path, monkeypatch):
    """It ends while the new start reads a page to keep the disk awake."""
    path = write(tmp_path / "model.safetensors", [("a", rows(5, 4, 1))])
    records, reader = table(TensorIndex(tmp_path), ["a"])
    left_behind, seen = reader.in_use(), []
    left_behind.__enter__()
    reader._fd(path)
    reader.close()

    def reading(fd, buffers, offset):
        left_behind.__exit__(None, None, None)
        seen.append(reader.open_files)
        return len(buffers[0])

    monkeypatch.setattr(reader, "_absent_page", lambda files: (path, 0))
    monkeypatch.setattr(os, "preadv", reading)
    records.keep_awake()
    assert seen == [1] and reader.open_files == 0

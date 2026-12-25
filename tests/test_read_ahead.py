"""Rows read before the model asks for them: they are the rows the files hold,
each is read once, two waves are held at the most, and no error or thread stays
behind for a later request."""

import gc
import os
import threading
import time
import tracemalloc
import weakref

import numpy as np
import pytest

from mlx_beam.engine import read_ahead as module
from mlx_beam.engine import records as records_module
from mlx_beam.engine.read_ahead import ReadAhead
from mlx_beam.engine.records import (
    ReadError,
    ReadStopped,
    RecordGroup,
    RecordReader,
    Records,
    TensorIndex,
)
from tests.test_records import rows, write

COUNT = 400


@pytest.fixture
def table(tmp_path):
    """(the records, their codes, their scales) of a table in two shards."""
    codes = [rows(COUNT // 2, 4, 30 + g) for g in range(2)]
    scales = [rows(COUNT // 2, 2, 40 + g, "<u2") for g in range(2)]
    parts = [(f"w{g}", w) for g, w in enumerate(codes)]
    parts += [(f"s{g}", s) for g, s in enumerate(scales)]
    write(tmp_path / "model.safetensors", parts)
    index = TensorIndex(tmp_path)
    groups = [
        RecordGroup((index[f"w{g}"].records(), index[f"s{g}"].records()))
        for g in range(2)
    ]
    records = Records(RecordReader(index), groups)
    yield records, np.concatenate(codes), np.concatenate(scales)
    records.reader.close()


@pytest.fixture
def ahead(table):
    ahead = ReadAhead(table[0])
    yield ahead
    ahead.close()


def reading_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if "read-ahead" in t.name]


def taken(ahead, table, now, then) -> None:
    """Takes the rows of `now` and holds them against the table."""
    _, codes, scales = table
    wave, places = ahead.want(np.array(now), np.array(then, dtype=np.int64))
    w, s = ahead.take(wave)
    assert np.array_equal(w.view("<u4")[places], codes[now])
    assert np.array_equal(s.view("<u2")[places], scales[now])


def test_the_rows_of_the_next_call_are_there_when_it_comes(table, ahead):
    records = table[0]
    first, second, third = [7, 3, 3, 250], [3, 9, 399, 0], [250, 251, 9]
    taken(ahead, table, first, second)
    ahead._held[-1].read.result()
    before = records.stats
    taken(ahead, table, second, third)
    ahead._held[-1].read.result()
    # Each row is read once: 3 and 250 came with the first call, 9 with the second.
    assert before.rows_read == 3 + 3
    assert records.stats.rows_read == before.rows_read + 1
    assert records.stats.rows_asked == len(first) + len(second)
    assert records.stats.ahead_waves == 3


@pytest.mark.parametrize("width", [40, 10, 5])
def test_a_thread_that_is_behind_reads_each_row_once_and_holds_few(table, ahead, width):
    """No clock: when a call comes, the thread has just begun the newest wave."""
    prompt = np.random.default_rng(width).permutation(COUNT)[:240]
    begun, goes = threading.Semaphore(0), threading.Semaphore(0)
    at, real = [None], ahead._fill

    def fill(wave):
        at[0] = wave
        begun.release()
        assert goes.acquire(timeout=30)
        real(wave)

    ahead._fill = fill
    for i in range(0, len(prompt), width):
        now, then = prompt[i : i + width], prompt[i + width : i + width + 40]
        wave, places = ahead.want(now, then)
        newest = ahead._held[-1]
        while at[0] is not newest and not newest.read.done():
            if at[0] is not None:
                goes.release()
            assert begun.acquire(timeout=30)
        # The call's own wave is read: the thread is at the one behind it.
        if not wave.read.done():
            goes.release()
        codes = ahead.take(wave)[0]
        assert np.array_equal(codes.view("<u4")[places], table[1][now])
        assert all(len(w.sources) <= 2 for w in ahead._reading)
        held = {
            *ahead._held,
            *ahead._reading,
            *(s for w in ahead._reading for s in w.sources),
        }
        assert len(held) <= 4 and not any(w.stop.is_set() for w in held)
    for _ in range(9):
        goes.release()
    ahead.close()
    assert table[0].stats.rows_read == len(prompt)


@pytest.mark.parametrize("ends", ["stopped", "failed"])
def test_a_wave_that_ends_without_its_rows_frees_them(ahead, monkeypatch, ends):
    """At once: the error holds no frame that has them."""
    buffers, real = [], Records.new_arrays

    def new_arrays(self, count):
        out = real(self, count)
        buffers.extend(weakref.ref(part) for part in out)
        return out

    monkeypatch.setattr(Records, "new_arrays", new_arrays)
    waits, go, _ = held_up(monkeypatch)
    if ends == "failed":
        failing_once(monkeypatch)
    gc.disable()
    try:
        wave, _ = ahead.want(np.arange(0, 60, 2), np.array([], dtype=np.int64))
        assert waits.wait(30)
        if ends == "stopped":
            ahead.let_go()
        go.set()
        error = wave.read.exception(30)
        assert isinstance(error, ReadStopped if ends == "stopped" else ReadError)
        deadline = time.monotonic() + 30
        while any(b() is not None for b in buffers) and time.monotonic() < deadline:
            time.sleep(0.001)
        assert buffers and all(b() is None for b in buffers)
    finally:
        gc.enable()


def test_an_idle_thread_keeps_no_rows(table, ahead):
    """The memory goes when nobody holds it, not with the next prompt."""
    wave, _ = ahead.want(np.arange(4), np.array([], dtype=np.int64))
    codes = weakref.ref(ahead.take(wave)[0])
    ahead.let_go()
    del wave
    deadline = time.monotonic() + 30
    while codes() is not None and time.monotonic() < deadline:
        time.sleep(0.001)
    assert codes() is None and ahead.nbytes == 0


def test_all_waves_stop_when_nobody_reads(table, ahead, monkeypatch):
    """Also one that is held only for the wave that copies from it."""
    waits, go, _ = held_up(monkeypatch)
    ahead.want(np.arange(4), np.arange(4, 44))
    assert waits.wait(30)
    go.set()
    ahead._held[-1].read.result(30)
    waits.clear()
    go.clear()
    ahead.want(np.arange(4, 8), np.arange(8, 48))
    assert waits.wait(30)
    ahead.want(np.arange(8, 12), np.arange(12, 52))
    waves = {*ahead._held, *ahead._reading}
    assert len(waves) > len(ahead._held)
    ahead.let_go()
    assert all(wave.stop.is_set() for wave in waves)
    go.set()


def test_a_thread_that_cannot_start_leaves_nothing_to_wait_for(ahead, monkeypatch):
    def failing(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", failing)
    with pytest.raises(RuntimeError, match="can't start"):
        ahead.want(np.arange(4), np.arange(4, 8))
    ahead.close()


def test_a_call_cut_short_reads_only_what_is_missing(table, ahead):
    taken(ahead, table, [0, 1], list(range(10, 110)))
    taken(ahead, table, list(range(10, 20)), list(range(20, 115)))
    ahead._held[-1].read.result()
    assert table[0].stats.rows_read == 2 + 100 + 5


@pytest.mark.parametrize("width", [40, 20, 10, 3])
def test_calls_narrower_than_announced_read_each_row_once(table, ahead, width):
    """As when memory is short: each call is told the rows of the widest one."""
    prompt = np.random.default_rng(width).permutation(COUNT)[:240]
    for i in range(0, len(prompt), width):
        now, then = prompt[i : i + width], prompt[i + width : i + width + 40]
        taken(ahead, table, now, then)
        ahead._held[-1].read.result()
    assert table[0].stats.rows_read == len(prompt)


def test_waves_do_not_pile_up_behind_a_slow_disk(table, ahead, monkeypatch):
    taken(ahead, table, list(range(40)), [])
    waits, go, seen = held_up(monkeypatch)
    for i in range(0, 40, 4):
        # Its rows are there; those that follow need the disk.
        ahead.take(ahead.want(np.arange(i, i + 4), np.arange(i + 4, i + 44))[0])
        assert waits.wait(30)
        # The one that is read, and one more: others are not even counted.
        assert len(ahead._reading) <= 2
        assert ahead.nbytes <= 4 * 40 * (16 + 4 + 8) + 40 * module.WORKING_BYTES
    go.set()
    taken(ahead, table, list(range(40, 80)), [])
    # Also the wave that only one behind it in the queue copies from is read once.
    assert len(seen) == len(set(seen))


def test_nothing_is_read_for_calls_that_do_not_follow(table, ahead):
    taken(ahead, table, [1, 2], [])
    assert table[0].stats.ahead_waves == 1 and len(ahead._held) == 1


def test_rows_of_another_prompt_join(table, ahead):
    taken(ahead, table, [0, 1], [2, 3, 4])
    taken(ahead, table, [2, 3, 4, 300, 301], [5, 302])
    ahead._held[-1].read.result()
    assert table[0].stats.rows_read == 2 + 3 + 2 + 2


def test_two_waves_are_held_once_they_are_read(table, ahead):
    assert ahead.nbytes == 0
    for i in range(0, 300, 30):
        taken(ahead, table, list(range(i, i + 30)), list(range(i + 30, i + 60)))
        ahead._held[-1].read.result()
        # The records, and the number of each.
        assert ahead.nbytes == 2 * 30 * (16 + 4 + 8)
    ahead.let_go()
    assert ahead.nbytes == 0


def test_all_that_lies_in_memory_is_counted(tmp_path):
    """Also while a wave is read, and while it copies from those before it."""
    count, width = 40_000, 256
    write(tmp_path / "wide.safetensors", [("w", rows(count, width, 1))])
    index = TensorIndex(tmp_path, "wide.safetensors")
    records = Records(RecordReader(index), [RecordGroup((index["w"].records(),))])
    ahead, real, counted = ReadAhead(records), Records.read_into, []

    wanted = threading.Event()

    def reading(self, *args, **kwargs):
        # Not before `want` is back, or the waves that go would still be held.
        assert wanted.wait(30)
        real(self, *args, **kwargs)
        counted.append((ahead.nbytes, tracemalloc.get_traced_memory()[0]))

    def wave(k):
        return np.arange(k * 2000, (k + 1) * 2000)

    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Records, "read_into", reading)
            for now, then in (
                (wave(0), wave(1)),
                (wave(1), wave(2)),
                # Another prompt joins: the call needs more than its wave has.
                (np.concatenate([wave(2), wave(5)]), wave(3)),
            ):
                tracemalloc.reset_peak()
                wanted.clear()
                wave, _ = ahead.want(now, then)
                wanted.set()
                ahead.take(wave)
                del wave
                ahead._held[-1].read.result()
                peak = tracemalloc.get_traced_memory()[1] - before
                most = max(held for held, _ in counted)
                # The numbers that the reading works with are not counted.
                assert peak < 1.1 * most, (peak, most)
        assert len(counted) == 5
        ahead.close()
        records.reader.close()
    finally:
        tracemalloc.stop()


def test_scattered_narrow_rows_take_no_more_than_is_counted(tmp_path):
    """As a hash gives them: the numbers weigh as much as the rows."""
    count, asked, parts = 60_000, 8000, 4
    names = [f"w{g}" for g in range(parts)]
    write(
        tmp_path / "narrow.safetensors",
        [(name, rows(count // parts, 20, g)) for g, name in enumerate(names)],
    )
    index = TensorIndex(tmp_path, "narrow.safetensors")
    groups = [RecordGroup((index[name].records(),)) for name in names]
    records = Records(RecordReader(index), groups)
    ahead, most, real = ReadAhead(records), [0], Records.read_into
    prompt = np.random.default_rng(1).permutation(count)

    def reading(self, *args, **kwargs):
        real(self, *args, **kwargs)
        most[0] = max(most[0], ahead.nbytes)

    tracemalloc.start()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Records, "read_into", reading)
            for k in range(4):
                before = tracemalloc.get_traced_memory()[0] - ahead.nbytes
                now, then = (
                    prompt[k * asked :][:asked],
                    prompt[(k + 1) * asked :][:asked],
                )
                tracemalloc.reset_peak()
                wave, places = ahead.want(now, then)
                ahead.take(wave)
                ahead._held[-1].read.result()
                peak = tracemalloc.get_traced_memory()[1] - before
                # The caller counts the places.
                assert k == 0 or peak - 2 * places.nbytes <= most[0]
                del wave, places
        ahead.close()
        records.reader.close()
    finally:
        tracemalloc.stop()


def test_waves_nobody_waits_for_are_not_read_to_the_end(table, ahead, monkeypatch):
    """Another prompt is read now: what was read for the one before ends."""
    waits, go, seen = held_up(monkeypatch)
    old = ahead.want(np.arange(0, 200, 2), np.arange(1, 200, 2))[0]
    upcoming = ahead._held[-1]
    assert waits.wait(30)
    wave, _ = ahead.want(np.arange(300, 310), np.arange(320, 330))
    go.set()
    ahead.take(wave)
    ahead._held[-1].read.result(30)
    for gone in (old, upcoming):
        with pytest.raises(ReadStopped):
            gone.read.result(30)
    # One read of the wave that ended, and the two parts of each new one.
    assert len(seen) == 1 + 2 + 2


def test_a_call_whose_rows_come_from_a_failed_wave_gets_the_reason(
    table, ahead, monkeypatch
):
    """The wave of the next call still runs when a prompt joins, and fails then."""
    taken(ahead, table, [0, 5], [])
    waits, go, _ = held_up(monkeypatch)
    slow = os.preadv

    def failing(fd, buffers, offset):
        slow(fd, buffers, offset)
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(os, "preadv", failing)
    ahead.want(np.array([0, 5]), np.arange(200, 260, 2))
    assert waits.wait(30)
    wave, _ = ahead.want(np.append(np.arange(200, 260, 2), 399), np.array([7]))
    go.set()
    with pytest.raises(ReadError, match="model.safetensors: .*Input/output error"):
        ahead.take(wave)


def test_the_system_hears_of_every_page_before_the_first_read(
    table, ahead, monkeypatch
):
    seen = []
    real = os.preadv
    page = records_module.mmap.PAGESIZE

    def reading(fd, buffers, offset):
        seen.append(("read", offset // page))
        return real(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", reading)
    monkeypatch.setattr(
        records_module,
        "_will_need",
        lambda fd, offset, size: seen.append(("advice", offset // page)),
    )
    taken(ahead, table, [0, 5, 399], [0])
    kinds = [kind for kind, _ in seen]
    assert kinds == sorted(kinds) and kinds[0] == "advice"
    advised = [p for kind, p in seen if kind == "advice"]
    assert {p for kind, p in seen if kind == "read"} <= set(advised)


def test_rows_side_by_side_are_asked_for_in_one_stretch(tmp_path, monkeypatch):
    page = records_module.mmap.PAGESIZE
    row = page // 4
    write(tmp_path / "wide.safetensors", [("w", rows(40, row // 4, 1))])
    index = TensorIndex(tmp_path, "wide.safetensors")
    source = index["w"].records()
    reader, asked = RecordReader(index), []
    monkeypatch.setattr(
        records_module, "_will_need", lambda fd, *place: asked.append(place)
    )
    # Five pages and more in a run, then a row far behind it.
    idx = np.array([*range(20), 39])
    out = np.empty((idx.size, source.stride), dtype=np.uint8)
    reader.advise([(source, idx, out, np.arange(idx.size))], threading.Event())
    reader.close()
    pages = {p for at, size in asked for p in range(at // page, (at + size) // page)}
    begin = source.offset + idx * source.stride
    ends = begin + source.stride - 1
    assert pages == {
        p
        for a, b in zip(begin, ends, strict=True)
        for p in range(a // page, b // page + 1)
    }
    assert len(pages) >= 6 and len(asked) == 2


def test_a_file_system_that_takes_no_advice_is_read_all_the_same(
    table, ahead, monkeypatch
):
    def refusing(fd, offset, size):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(records_module, "_will_need", refusing)
    taken(ahead, table, [0, 5, 399], [1, 2])
    assert table[0].stats.read_errors == 0


def test_a_read_error_reaches_the_call_that_needs_the_rows(tmp_path, table, ahead):
    path = tmp_path / "model.safetensors"
    taken(ahead, table, [0, 1], [2, 3])
    ahead._held[-1].read.result()
    os.truncate(path, path.stat().st_size - 40)
    # Read before the file changed: the right rows.
    taken(ahead, table, [2, 3], [4, 5])
    wave, _ = ahead.want(np.array([4, 5]), np.array([6]))
    with pytest.raises(ReadError, match="changed its size since the index read it"):
        ahead.take(wave)


@pytest.mark.parametrize("ends", ["before", "after"])
def test_one_read_error_reaches_the_prompt_whenever_it_happens(
    table, ahead, monkeypatch, caplog, ends
):
    """The read of the next call's rows fails once. No second try hides that,
    whether it ended before the call came or ends after."""
    taken(ahead, table, [0, 5], [])
    waits, go, _ = held_up(monkeypatch)
    failing_once(monkeypatch)
    ahead.want(np.array([0, 5]), np.arange(200, 260, 2))
    assert waits.wait(30)
    if ends == "before":
        go.set()
        assert ahead._held[-1].read.exception(30) is not None
    # The call is narrower, or a prompt joins: both need rows of that wave.
    for now in (np.arange(200, 220, 2), np.append(np.arange(200, 260, 2), 399)):
        wave, _ = ahead.want(now, np.array([7]))
        go.set()
        with pytest.raises(ReadError, match="model.safetensors: .*Input/output error"):
            ahead.take(wave)
    assert table[0].stats.read_errors == 1
    assert "reading rows ahead failed" in caplog.text


@pytest.mark.parametrize("ends", ["before", "after"])
def test_rows_given_back_leave_no_read_error_behind(table, ahead, monkeypatch, ends):
    """The prompt goes on and would read them again: it gets the error of the one
    read, whether that ended before its rows go or is still at work."""
    taken(ahead, table, [0, 5], [])
    waits, go, _ = held_up(monkeypatch)
    failing_once(monkeypatch)
    ahead.want(np.array([0, 5]), np.arange(200, 260, 2))
    assert waits.wait(30)
    upcoming, got = ahead._held[-1], []
    if ends == "before":
        go.set()
        assert upcoming.read.exception(30) is not None

    def giving_back():
        try:
            ahead.give_back(30)
        except ReadError as e:
            got.append(str(e))

    thread = threading.Thread(target=giving_back)
    thread.start()
    assert upcoming.stop.wait(30)
    go.set()
    thread.join(30)
    assert len(got) == 1 and "Input/output error" in got[0]
    assert ahead.nbytes == 0 and table[0].stats.read_errors == 1


def test_rows_given_back_are_read_anew(table, ahead, monkeypatch):
    """A read that was stopped is no error."""
    waits, go, _ = held_up(monkeypatch)
    ahead.want(np.arange(0, 60, 2), np.arange(100, 160, 2))
    assert waits.wait(30)
    first = ahead._held[0]
    threading.Thread(target=lambda: first.stop.wait(30) and go.set()).start()
    ahead.give_back(30)
    assert ahead.nbytes == 0 and isinstance(first.read.exception(), ReadStopped)
    taken(ahead, table, list(range(0, 60, 2)), [100])


@pytest.mark.parametrize("then", ["read on", "given back"])
def test_rows_are_given_back_while_a_read_hangs(table, ahead, monkeypatch, then):
    """Nobody waits for the disk, and its rows count until it is back. When it fails,
    that is the error of the prompt that reads on, or gives its rows back again."""
    waits, go, _ = held_up(monkeypatch)
    failing_once(monkeypatch)
    ahead.want(np.array([0, 5]), np.arange(200, 260, 2))
    assert waits.wait(30)
    hangs = ahead._held[0]
    ahead.give_back(0)
    assert not hangs.read.done() and ahead.nbytes >= hangs.nbytes
    if then == "read on":
        wave, _ = ahead.want(np.array([0, 5]), np.array([7]))
        go.set()
        with pytest.raises(ReadError, match="Input/output error"):
            ahead.take(wave)
    else:
        go.set()
        with pytest.raises(ReadError, match="Input/output error"):
            ahead.give_back(30)
        assert ahead.nbytes == 0
    assert table[0].stats.read_errors == 1


def test_a_wave_does_not_begin_while_another_takes_its_place(
    table, ahead, monkeypatch
):
    """The rows of the next call wait behind a slow read when a prompt joins, and
    their read fails once: no second try hides that."""
    waits, go, _ = held_up(monkeypatch)
    slow, failed = os.preadv, []

    def failing(fd, buffers, offset):
        got = slow(fd, buffers, offset)
        if first not in ahead._reading and not failed:
            failed.append(offset)
            raise OSError(5, "Input/output error")
        return got

    monkeypatch.setattr(os, "preadv", failing)
    first, _ = ahead.want(np.array([0, 5]), np.arange(200, 260, 2))
    assert waits.wait(30)
    upcoming, real = ahead._held[-1], ahead._sources

    def sources(rows, known):
        found = real(rows, known)
        if not go.is_set():
            # From here on the thread could begin the wave that was passed over.
            go.set()
            deadline = time.monotonic() + 0.5
            while not upcoming.has_begun and time.monotonic() < deadline:
                time.sleep(0.001)
            if upcoming.has_begun:
                upcoming.read.exception(30)
        return found

    ahead._sources = sources
    wave, _ = ahead.want(np.append(np.arange(200, 260, 2), 399), np.array([7]))
    with pytest.raises(ReadError, match="Input/output error"):
        ahead.take(wave)
    assert table[0].stats.read_errors == 1


def test_a_failed_wave_is_not_held_against_the_same_rows_later(
    table, ahead, monkeypatch
):
    """The request it was read for may be gone, and the same prompt come again."""
    real = os.preadv

    def failing(fd, buffers, offset):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(os, "preadv", failing)
    wave, _ = ahead.want(np.array([0, 1]), np.array([2, 3]))
    with pytest.raises(ReadError, match="Input/output error"):
        ahead.take(wave)
    # The next wave was not read as well.
    assert isinstance(ahead._held[-1].read.exception(), ReadError)
    assert table[0].stats.read_errors == 1
    monkeypatch.setattr(os, "preadv", real)
    # The prompt it was read for is gone.
    ahead.let_go()
    taken(ahead, table, [0, 1], [2, 3])
    taken(ahead, table, [2, 3], [4])


def held_up(monkeypatch) -> tuple[threading.Event, threading.Event, list[int]]:
    """Every read waits: (set once one waits, set to let them go, their offsets)."""
    waits, go, seen = threading.Event(), threading.Event(), []
    real = os.preadv

    def slow(fd, buffers, offset):
        seen.append(offset)
        waits.set()
        assert go.wait(30)
        return real(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", slow)
    return waits, go, seen


def failing_once(monkeypatch) -> None:
    """The next read fails, and no other."""
    real, failed = os.preadv, []

    def once(fd, buffers, offset):
        got = real(fd, buffers, offset)
        if not failed:
            failed.append(offset)
            raise OSError(5, "Input/output error")
        return got

    monkeypatch.setattr(os, "preadv", once)


def test_rows_nobody_wants_any_more_are_not_read_to_the_end(table, ahead, monkeypatch):
    waits, go, seen = held_up(monkeypatch)
    wave, _ = ahead.want(np.arange(0, 200, 2), np.arange(1, 200, 2))
    assert waits.wait(30)
    upcoming = ahead._held[-1]
    ahead.let_go()
    go.set()
    for gone in (wave, upcoming):
        with pytest.raises(ReadStopped):
            gone.read.result(30)
    assert len(seen) == 1
    taken(ahead, table, [5, 6], [7])


def test_close_ends_a_running_wave_and_its_thread(table, ahead, monkeypatch):
    waits, go, seen = held_up(monkeypatch)
    ahead.want(np.arange(0, 200, 2), np.arange(1, 200, 2))
    assert waits.wait(30) and reading_threads()
    # A read that never came back would not hold up the end of the process.
    assert ahead._reader.daemon
    closing = threading.Thread(target=ahead.close)
    closing.start()
    while ahead._held:
        time.sleep(0.001)
    go.set()
    closing.join(30)
    assert not closing.is_alive() and reading_threads() == []
    assert len(seen) == 1 and ahead.nbytes == 0
    # A new start of the engine reads on.
    taken(ahead, table, [5, 6], [7])


def test_a_read_that_hangs_holds_up_neither_the_end_nor_a_new_start(
    table, ahead, monkeypatch
):
    monkeypatch.setattr(module, "ENDS_WITHIN_S", 0.01, raising=False)
    waits, go, real = threading.Event(), threading.Event(), os.preadv

    def hanging(fd, buffers, offset):
        if not waits.is_set():
            waits.set()
            assert go.wait(60)
        return real(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", hanging)
    ahead.want(np.arange(0, 60, 2), np.arange(100, 160, 2))
    assert waits.wait(30)
    (hangs,) = [t for t in threading.enumerate() if "read-ahead" in t.name]
    closing = threading.Thread(target=ahead.close, daemon=True)
    closing.start()
    closing.join(5)
    has_ended = not closing.is_alive()
    if has_ended:
        # The thread that hangs takes nothing of the new one.
        taken(ahead, table, [5, 6], [7])
    go.set()
    assert has_ended
    hangs.join(30)
    assert not hangs.is_alive() and len(reading_threads()) == 1
    taken(ahead, table, [7, 8], [])

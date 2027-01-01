"""A forward sent off before its rows are read: the kernel takes only the rows it
asked for, whole; one that waits in vain says so, and nothing computed without rows
is given out or stored. Whatever happens, no kernel and no thread waits for ever."""

import ctypes
import importlib.util
import os
import platform
import re
import sys
import threading
import time
from queue import SimpleQueue
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.generate import (
    BatchGenerator,
    GenerationBatch,
    _merge_caches,
)
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache
from mlx_beam.choice import Choice
from mlx_beam.engine import EngineDead, GenerationRequest, core
from mlx_beam.engine import late_rows as late_module
from mlx_beam.engine import ngram_table as ngram
from mlx_beam.engine import records as records_module
from mlx_beam.engine.late_rows import LateRows, RowsLate, _Forward
from mlx_beam.engine.lookup import LookupProposer
from mlx_beam.engine.proposer import BundledHeadProposer
from mlx_beam.engine.records import (
    ReadError,
    RecordGroup,
    RecordReader,
    Records,
    TensorIndex,
)
from mlx_beam.engine.speculative import SpeculativeGenerationBatch, arm, take_back
from mlx_beam.families import DecodeBuffer
from mlx_beam.mlx_kernels import wait_for_host
from mlx_beam.mlx_kernels.wait_for_host import EXPECTED, FAILED, HEAD, THERE
from tests.test_held_prompt import Full, put_in
from tests.test_model_classes import collect
from tests.test_qwen4_mtp import new_head
from tests.test_qwen4_ngram import checkpoints  # noqa: F401 - a fixture
from tests.test_qwen4_ngram import (
    SLICE,
    events,
    prompt_of,
    same_bits,
    small_calls,
    streamed,
)
from tests.test_records import rows, write
from tests.test_speculative import FixedDraftProposer, submit_together

on_metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the kernel runs on Metal"
)
HEADS, SHARD = 4, 64


@pytest.fixture
def table(tmp_path):
    """(records of 8 shards, one array for each source, the heads' offsets)."""
    sources = (("w", 8, "<u4"), ("s", 2, "<u2"), ("b", 2, "<u2"))
    parts = [
        (f"{name}{g}", rows(SHARD, width, 10 * i + g, dtype))
        for g in range(8)
        for i, (name, width, dtype) in enumerate(sources)
    ]
    write(tmp_path / "model.safetensors", parts)
    index = TensorIndex(tmp_path)
    records = Records(
        RecordReader(index),
        [
            RecordGroup(tuple(index[f"{name}{g}"].records() for name, *_ in sources))
            for g in range(8)
        ],
    )
    whole = [
        np.concatenate([a for key, a in parts if key[0] == name])
        for name, *_ in sources
    ]
    yield records, whole, np.arange(HEADS) * 2 * SHARD
    records.reader.close()


@pytest.fixture
def late(table):
    late = LateRows(table[0], table[2])
    yield late
    late.close()


def asked(tokens, seed=0):
    return np.random.default_rng(seed).integers(0, 2 * SHARD, (tokens, HEADS))


def same_words(parts, table, keys) -> bool:
    """Whether the words of each source are those of the files."""
    _, whole, offsets = table
    at = (keys + offsets).reshape(-1)
    return all(
        np.array_equal(np.array(part).view(want.dtype).reshape(len(at), -1), want[at])
        for part, want in zip(parts, whole, strict=True)
    )


def reading_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("beam-late")]


def request(late, keys) -> _Forward:
    """What the thread gets for a forward, without a kernel that waits for it."""
    blocks = wait_for_host.new_blocks(len(keys), HEADS, late.sizes)
    told = mx.array(keys.astype(np.uint32))
    return _Forward(told=told, blocks=np.array(blocks, copy=False))


def looking_on_the_host(blocks, keys, sizes, patience=None):
    """What the kernel does, for a machine without Metal."""
    mx.eval(blocks, keys)
    seen = np.array(blocks, copy=False)
    while not seen[:, 0].all():
        time.sleep(1e-4)
    whole = seen.copy()
    wait_for_host.seal(whole)
    heads = keys.shape[1]
    is_right = (seen == whole).all(1) & (seen[:, HEAD : HEAD + heads] == keys).all(1)
    cuts = np.cumsum([HEAD + heads, *sizes])
    parts = [mx.array(seen[:, a:b]) for a, b in zip(cuts, cuts[1:], strict=False)]
    return parts, mx.array(is_right.astype(np.uint32))


@pytest.fixture(params=["host", pytest.param("metal", marks=on_metal)])
def waiting(request, monkeypatch):
    """Steps wait for their rows, in the kernel or in a loop that stands for it."""
    if request.param == "host":
        monkeypatch.setattr(wait_for_host, "wait_for", looking_on_the_host)
        monkeypatch.setattr(wait_for_host, "gap", lambda: None)
        monkeypatch.setattr(LateRows, "_has_kernel", lambda self: self.gap is None)
        was = mx.default_device()
        mx.set_default_device(mx.cpu)
        yield
        mx.set_default_device(was)
    else:
        yield


class InVain:
    """From now on the `at`-th forward that waits for its rows waits in vain, of those
    over `tokens` where that is given."""

    def __init__(self, monkeypatch, at, then=lambda: None, tokens=None):
        self.at, self.then, self.count, self.tokens = at, then, 0, tokens
        self.real = wait_for_host.wait_for
        monkeypatch.setattr(wait_for_host, "wait_for", self)

    def __call__(self, blocks, keys, sizes):
        self.count += self.tokens in (None, len(keys))
        if self.count != self.at or self.tokens not in (None, len(keys)):
            return self.real(blocks, keys, sizes)
        self.then()
        parts = [mx.zeros((len(keys), size), mx.uint32) for size in sizes]
        return parts, mx.zeros((len(keys),), mx.uint32)


# -- the host's side, on every device ---------------------------------------------


def test_a_block_holds_its_key_and_the_records_of_the_files(late, table):
    keys = asked(5)
    forward = request(late, keys)
    late._fill(forward)
    assert (forward.blocks[:, 0] == THERE).all()
    assert np.array_equal(forward.blocks[:, HEAD : HEAD + HEADS], keys)
    cuts = np.cumsum([HEAD + HEADS, *late.sizes])
    parts = [
        forward.blocks[:, a:b].copy() for a, b in zip(cuts, cuts[1:], strict=False)
    ]
    assert same_words(parts, table, keys)
    stats = table[0].stats
    assert (stats.waves, stats.reads, stats.rows_asked) == (1, 5 * HEADS * 3, 5 * HEADS)


def test_a_block_says_that_it_is_there_after_all_else(late, monkeypatch):
    """By a store that nobody sees before what was written ahead of it, the GPU
    neither."""
    forward, stored = request(late, asked(2)), []

    def store(address, value, order):
        start, step = forward.blocks.ctypes.data, forward.blocks.strides[0]
        at, rest = divmod(address - start, step)
        assert rest == 0
        stored.append((at, value, order, forward.blocks[at].tolist()))

    monkeypatch.setattr(wait_for_host, "_store", store, raising=False)
    late._fill(forward)
    monkeypatch.undo()
    whole = request(late, asked(2))
    late._fill(whole)
    want = whole.blocks.tolist()
    # 5: sequentially consistent, what the atomics of MLX's fences use.
    assert stored == [(i, THERE, 5, [EXPECTED, *want[i][1:]]) for i in range(2)]


def test_without_an_ordered_store_no_kernel_waits(monkeypatch):
    """The start goes on and has a reason to give."""

    class Library:
        def __getitem__(self, name):
            raise AttributeError(f"symbol not found: {name}")

    monkeypatch.setattr(ctypes, "PyDLL", lambda name: Library())
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(platform, "mac_ver", lambda: ("26.0", ("", "", ""), "arm64"))
    spec = importlib.util.spec_from_file_location("anew", wait_for_host.__file__)
    anew = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(anew)
    except AttributeError as e:
        pytest.fail(f"the import ends the start: {e}")
    assert "__atomic_store_4" in anew.gap()


@pytest.mark.parametrize("what", ["Input/output error", "short read at"])
def test_a_read_that_fails_sets_the_kernel_free_and_stands(
    late, table, monkeypatch, what
):
    """With the reason of that read: a second one would not fail."""
    real = records_module._LIBC.pread

    def pread(fd, to, size, offset):
        if what == "short read at":
            return real(fd, to, size - 1, offset)
        ctypes.set_errno(5)
        return -1

    monkeypatch.setattr(records_module._LIBC, "pread", pread)
    forward = request(late, asked(1))
    late._add(forward)
    requests = SimpleQueue()
    requests.put(forward)
    requests.put(None)
    late._feed(requests)
    assert (forward.blocks[:, 0] == FAILED).all()
    for ask in (late.fed, late.check, late.fed):
        with pytest.raises(ReadError, match=f"model.safetensors: .*{what}"):
            ask()
    assert table[0].stats.read_errors == 1


@pytest.mark.parametrize("asks", ["fed", "check", "many"])
def test_a_read_that_does_not_come_back_ends_by_the_clock(late, monkeypatch, asks):
    """The disk hangs: all kernels are set free, also those behind it, and the loop
    gets an error wherever it waits."""
    monkeypatch.setattr(late_module, "PATIENCE_S", 0.1)
    comes_back, got = threading.Event(), []
    hangs = lambda *args: lambda: comes_back.wait(60)  # noqa: E731
    monkeypatch.setattr(Records, "ask_each", hangs)
    late._start()
    count = late_module.MOST_UNCHECKED + (asks == "many")
    forwards = [request(late, asked(1, seed=i)) for i in range(count)]

    def waiting_loop():
        try:
            for forward in forwards:
                late._requests.put(forward)
                late._add(forward)
            late.fed() if asks == "fed" else late.check()
        except RowsLate as e:
            got.append(str(e))

    # On a thread: without the clock it never comes back.
    loop = threading.Thread(target=waiting_loop, daemon=True)
    loop.start()
    loop.join(20)
    ended = [bool((f.blocks[:, 0] == FAILED).all()) for f in forwards]
    comes_back.set()
    assert len(got) == 1 and "no rows came from the files" in got[0]
    assert all(ended)


def test_a_large_step_is_read_in_slices_that_keep_the_lock(late, table, monkeypatch):
    """NumPy gives it up in a call over 500 elements. The system still hears of all
    pages before the first read waits for one."""
    done, real = [], RecordReader.ask_each

    def ask_each(self, files, which, offsets, sizes, to):
        read = real(self, files, which, offsets, sizes, to)
        done.append(to.size)
        return lambda: (done.append("read"), read())

    monkeypatch.setattr(RecordReader, "ask_each", ask_each)
    keys = asked(50)
    forward = request(late, keys)
    late._fill(forward)
    # Each of them on up to two pages.
    slices = done[: done.index("read")]
    assert sum(slices) == 50 * HEADS * 3 and 2 * max(slices) <= 500
    assert done[len(slices) :] == ["read"] * len(slices) and len(slices) == 3
    assert (forward.blocks[:, 0] == THERE).all()
    assert np.array_equal(forward.blocks[:, HEAD : HEAD + HEADS], keys)
    assert table[0].stats.waves == 1
    cuts = np.cumsum([HEAD + HEADS, *late.sizes])
    parts = [
        forward.blocks[:, a:b].copy() for a, b in zip(cuts, cuts[1:], strict=False)
    ]
    assert same_words(parts, table, keys)


class Watched(np.ndarray):
    """Notes the size of each calculation with it."""

    sizes: list[int] = []

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = [np.asarray(x) for x in inputs]
        self.sizes.append(max(x.size for x in inputs))
        return getattr(ufunc, method)(*inputs, **kwargs)


def test_wide_rows_are_summed_in_pieces_that_keep_the_lock(waiting, tmp_path):
    """A table of 8 bits has more than 500 words in a block."""
    write(tmp_path / "model.safetensors", [("w", rows(HEADS * SHARD, 160, 1, "<u4"))])
    index = TensorIndex(tmp_path)
    records = Records(RecordReader(index), [RecordGroup((index["w"].records(),))])
    late = LateRows(records, np.arange(HEADS) * SHARD)
    keys = asked(2)
    forward = request(late, keys)
    blocks = wait_for_host.new_blocks(2, HEADS, late.sizes)
    forward.blocks = np.array(blocks, copy=False)
    late._fill(forward)
    words = forward.blocks[:, HEAD:].astype(object)
    assert words.shape[1] == HEADS * 161
    total = (words * (2 * np.arange(words.shape[1]) + 1)).sum(axis=1)
    assert forward.blocks[:, 1].tolist() == [
        (wait_for_host.SEED + t) % 2**32 for t in total
    ]
    # The kernel comes to the same sum.
    (part,), looked = wait_for_host.wait_for(
        blocks, mx.array(keys.astype(np.uint32)), late.sizes, patience=1000
    )
    assert np.array(looked).all()
    want = records.read((keys + late.offsets).reshape(-1))
    assert np.array_equal(
        np.array(part).view(np.uint8).reshape(-1, 640), want[0][0][want[1]]
    )
    Watched.sizes.clear()
    wait_for_host.seal(forward.blocks.view(Watched))
    assert Watched.sizes and max(Watched.sizes) <= 500
    records.reader.close()


def test_the_error_names_the_file_that_does_not_come(late, table, monkeypatch):
    monkeypatch.setattr(late_module, "PATIENCE_S", 0.1)
    comes_back = threading.Event()
    everything = lambda at, _: list(range(len(at)))  # noqa: E731
    monkeypatch.setattr(records_module, "_not_cached", everything)
    monkeypatch.setattr(os, "preadv", lambda *args: comes_back.wait(60))
    late._start()
    forward = request(late, asked(1))
    late._add(forward)
    late._requests.put(forward)
    (path,) = table[0]._files
    with pytest.raises(RowsLate, match=f"no rows came from {re.escape(path.name)} for"):
        late.fed()
    comes_back.set()


def test_a_read_that_hangs_keeps_its_descriptors(late, table, monkeypatch):
    """The end does not wait for it, and what it reads with stays its own."""
    monkeypatch.setattr(late_module, "ENDS_WITHIN_S", 0.01, raising=False)
    hangs, comes_back, reader = threading.Event(), threading.Event(), table[0].reader
    used, real = [], os.preadv

    def hanging(fd, buffers, offset):
        used.append(fd)
        hangs.set()
        assert comes_back.wait(60)
        return real(fd, buffers, offset)

    everything = lambda at, _: list(range(len(at)))  # noqa: E731
    monkeypatch.setattr(records_module, "_not_cached", everything)
    monkeypatch.setattr(os, "preadv", hanging)
    late._start()
    (reading,) = [t for t in threading.enumerate() if t.name == "beam-late-rows"]
    keys = asked(1)
    forward = request(late, keys)
    late._requests.put(forward)
    assert hangs.wait(30)
    late.close()
    reader.close()
    other = os.open(".", os.O_RDONLY)
    os.close(other)
    still_open = reader.open_files
    comes_back.set()
    reading.join(30)
    assert other not in used and still_open == 1
    assert not reading.is_alive() and reader.open_files == 0
    assert (forward.blocks[:, 0] == THERE).all()


def test_the_lock_is_given_up_for_the_disk_alone(table, monkeypatch):
    """However many heads there are: no call that gives it up for a row that is in
    memory, and one for each time that a page is waited for."""
    records, whole, offsets = table
    keys = asked(8)
    rows_ = (keys + offsets).reshape(-1)
    calls, absent, real = [], [], os.preadv

    def counted(fd, buffers, offset):
        calls.append(offset)
        absent.clear()  # while one is read the others come
        return real(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", counted)
    monkeypatch.setattr(
        records_module, "_not_cached", lambda at, _: list(range(len(at) * len(absent)))
    )

    def read():
        parts = records.new_arrays(rows_.size)
        to = [p.ctypes.data + np.arange(rows_.size) * p.shape[1] for p in parts]
        records.ask_each(rows_, np.array(to))()
        assert same_words(parts, table, keys)
        return len(calls)

    assert read() == 0
    absent.append("every page")
    assert read() == 1


# -- the kernel -------------------------------------------------------------------


@on_metal
def test_the_kernel_waits_for_what_the_host_writes(late, table):
    keys = asked(3)
    forward = request(late, keys)
    blocks = wait_for_host.new_blocks(3, HEADS, late.sizes)
    forward.blocks = np.array(blocks, copy=False)
    parts, looked = wait_for_host.wait_for(blocks, mx.array(keys), late.sizes)
    mx.async_eval(*parts, looked)
    time.sleep(0.05)
    late._fill(forward)
    assert same_words(parts, table, keys)
    assert min(looked.tolist()) > 1


@on_metal
@pytest.mark.parametrize("what", ["nothing", "failed", "other key", "torn", "state"])
def test_the_kernel_takes_no_other_rows(late, what):
    """A block that is not whole when its state says so is looked at again. Where
    the state alone has come, zeros are no rows, also when row 0 is asked for."""
    keys = asked(2)
    if what == "state":
        keys = np.zeros_like(keys)
    forward = request(late, keys)
    blocks = wait_for_host.new_blocks(2, HEADS, late.sizes)
    forward.blocks = np.array(blocks, copy=False)
    if what == "failed":
        forward.blocks[:, 0] = FAILED
    elif what == "other key":
        forward.told = mx.array(asked(2, seed=1).astype(np.uint32))
        late._fill(forward)
    elif what == "torn":
        late._fill(forward)
        forward.blocks[:, -1] ^= 1
    elif what == "state":
        forward.blocks[:, 0] = THERE
    parts, looked = wait_for_host.wait_for(
        blocks, mx.array(keys), late.sizes, patience=1000
    )
    mx.eval(*parts, looked)
    assert looked.tolist() == [0, 0]


# -- the engine -------------------------------------------------------------------


def answers(model, stream, asks, **kwargs) -> list:
    """What an engine answers to `asks`, each a list of requests sent together."""
    with small_calls(model, stream, **kwargs) as engine:
        out = []
        for together in asks:
            running = [
                engine.submit(GenerationRequest(prompt, max_tokens=n))
                for prompt, n in together
            ]
            out.append([events(row) for row in running])
        return out


@pytest.fixture
def models(checkpoints):  # noqa: F811
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    return resident, model, stream


def test_steps_sent_off_before_their_rows_give_the_resident_answers(waiting, models):
    """Alone and with tokens the same bit for bit; a follow-up starts from a cache
    that a step without its rows' check would have spoilt."""
    resident, model, stream = models
    first = prompt_of(150, 1)
    asks = [[(first, 40)], [(first, 40)], [([*first, *prompt_of(20, 2)], 20)]]
    want = answers(resident, None, asks)
    assert answers(model, stream, asks) == want
    late = stream.describe()["late_rows"]
    assert late["wait"] == "kernel" and late["reason"] is None
    assert late["forwards"] >= 100
    assert reading_threads() == []


def verified(model) -> list[mx.array]:
    """The logits of two rows: the prompt, a step, a block with drafts of which one
    row keeps 1 token and the other 3, and two steps after that."""
    prompts = mx.array([prompt_of(30, 3), prompt_of(30, 4)])
    blocks = mx.array([prompt_of(4, 5), prompt_of(4, 6)])
    caches = _merge_caches([make_prompt_cache(model) for _ in range(2)])
    out = [model(prompts, cache=caches), model(blocks[:, :1], cache=caches)]
    recurrent, windows = arm(caches)
    try:
        out.append(model(blocks, cache=caches))
        take_back(caches, windows, [1, 3], 4)
    finally:
        for cache in recurrent:
            cache.stash = None
    for i in (2, 3):
        # Sent off before the token is known: it comes from the step before.
        token = mx.argmax(out[-1][:, -1:], axis=-1) if i == 3 else blocks[:, 2:3]
        out.append(model(token, cache=caches))
        mx.async_eval(out[-1])
    return out


@pytest.mark.exactness
def test_drafts_that_are_taken_back_leave_the_right_rows(waiting, models):
    resident, model, stream = models
    for want, got in zip(verified(resident), verified(model), strict=True):
        assert same_bits(got, want)
    stream.check()
    late = stream.describe()["late_rows"]
    stream.close()
    # All but the prompt, which has more tokens than a kernel waits for.
    assert late["forwards"] == 4 and 2 * 30 > late_module.MOST_TOKENS


@pytest.mark.parametrize("proposer", ["fixed", "lookup"])
def test_an_answer_with_drafts_comes_to_its_end(waiting, models, proposer):
    """How deep a cycle drafts is up to the clock, and Metal rounds by the width:
    here only that every row was right and none was missing."""
    _, model, stream = models
    drafts = FixedDraftProposer([2, 4, 6]) if proposer == "fixed" else LookupProposer()
    with small_calls(model, stream, proposer=drafts) as engine:
        engine.warmup_tokens = [0] * 8
        prompts = [prompt_of(90, 3), prompt_of(200, 4)]
        running = [engine.submit(GenerationRequest(p, max_tokens=30)) for p in prompts]
        assert [len(collect(row)) for row in running] == [30, 30]
        assert engine.speculator.describe()["cycles"] > 0


class Followers(FixedDraftProposer):
    """Drafts what followed a token in answers it knows: often right, not always."""

    def __init__(self, answers=()):
        super().__init__([2, 4, 6])
        self.next = {
            a: b for row in answers for a, b in zip(row, row[1:], strict=False)
        }

    def propose(self, uid, hidden, token, choose=None, depth=None):
        chain = [int(token.item())]
        for fallback in self.drafts:
            chain.append(self.next.get(chain[-1], fallback))
        return mx.array(chain[1:], dtype=mx.uint32)


@pytest.mark.exactness
def test_four_answers_with_drafts_are_those_of_the_table_in_memory(
    waiting, models, monkeypatch
):
    """Rows that keep a different number of drafts, beside prompts that are read. The
    clock must not say how many steps run between two prefill calls: rows that are a
    token further give the others more padding, and Metal rounds by that."""
    resident, model, stream = models
    prompts, sizes = [prompt_of(n, n) for n in (60, 60, 90, 40)], []
    fill = LateRows._fill

    def filling(self, forward):
        sizes.append(len(forward.blocks))
        fill(self, forward)

    monkeypatch.setattr(LateRows, "_fill", filling)

    def answered(model_, stream_, known):
        proposer = Followers(known)
        with small_calls(
            model_, stream_, proposer=proposer, decode_share=0.0
        ) as engine:
            regulator = engine.speculator.regulator
            regulator.choose = lambda width: (3, False)
            all_here, admit = threading.Event(), engine._admit
            engine._admit = lambda *a: (all_here.wait(30), admit(*a))[1]
            requests = [GenerationRequest(p, max_tokens=40) for p in prompts]
            running = [engine.submit(request) for request in requests]
            all_here.set()
            out = [events(row) for row in running]
            return out, engine.speculator.cycles, engine.speculator.accepted

    first, _, _ = answered(resident, None, ())
    known = [[token for token, _ in row] for row in first]
    want = answered(resident, None, known)
    assert answered(model, stream, known) == want
    # Four rows of four tokens each, of which some hold and some do not.
    assert sizes.count(16) > 5 and 0 < want[2] < 3 * sum(n // 4 for n in sizes if n > 3)


@on_metal
def test_a_step_of_many_command_buffers_gets_its_rows(models, monkeypatch):
    """MLX blocks who sends more than 10 command buffers while the GPU waits: the
    rows must come from another thread than the one that sends."""
    resident, model, stream = models
    real = LateRows._fill

    def slow(self, forward):
        time.sleep(0.02)
        real(self, forward)

    asks = [[(prompt_of(20, 5), 12)]]
    want = answers(resident, None, asks)
    monkeypatch.setattr(LateRows, "_fill", slow)
    buffer = DecodeBuffer(operations=1, elements=200, kv_bytes=1 << 30)
    one = Choice(buffer, "model family")
    assert answers(model, stream, asks, decode_buffer=one) == want


def given_out(engine, prompt, tokens) -> list[tuple[int, float]]:
    """What a client gets of an answer until the engine ends it with an error."""
    got = []
    with pytest.raises(EngineDead):
        for event in engine.submit(GenerationRequest(prompt, max_tokens=tokens)):
            if hasattr(event, "token"):
                got.append((event.token, event.logprob))
    assert not engine.alive and engine.health()["prompt_cache"]["entries"] == 0
    return got


# The first step takes the prompt's last token; the one after the last token of an
# answer writes to the cache that would be kept.
@pytest.mark.parametrize("at", [1, 2, 12, 30, 31])
def test_nothing_computed_without_rows_is_given_out(waiting, models, monkeypatch, at):
    resident, model, stream = models
    prompt = prompt_of(100, 6)
    ((want,),) = answers(resident, None, [[(prompt, 30)]])
    with small_calls(model, stream) as engine:
        InVain(monkeypatch, at)
        got = given_out(engine, prompt, 30)
        assert "came too late" in engine.health()["error"]
    # Step n computes token n.
    assert len(got) < at and got == want[: len(got)]
    assert reading_threads() == []


def test_a_read_error_in_a_step_ends_the_answer(waiting, models, monkeypatch):
    resident, model, stream = models
    prompt = prompt_of(100, 6)
    ((want,),) = answers(resident, None, [[(prompt, 30)]])
    with small_calls(model, stream) as engine:
        count, real = [0], LateRows._fill

        def fill(self, forward):
            count[0] += 1
            if count[0] == 12:
                raise ReadError("a read that this test makes fail")
            real(self, forward)

        monkeypatch.setattr(LateRows, "_fill", fill)
        got = given_out(engine, prompt, 30)
        assert "this test makes fail" in engine.health()["error"]
    assert 0 < len(got) < 12 and got == want[: len(got)]


def test_a_plain_step_gives_nothing_out_without_the_rows_before(
    waiting, models, monkeypatch
):
    """The loop without drafts: the token of the step before goes out next."""
    _, model, stream = models
    batch = type("Batch", (GenerationBatch,), {"late_rows": stream})
    gen = BatchGenerator(model, generation_batch=batch, prefill_scope=stream.prefill)
    gen.insert([prompt_of(30, 9)], max_tokens=[60])
    want = []
    for _ in range(6):
        want += [r.token for r in gen.next()[1]]
    gen.close()
    InVain(monkeypatch, 4)
    gen = BatchGenerator(model, generation_batch=batch, prefill_scope=stream.prefill)
    gen.insert([prompt_of(30, 9)], max_tokens=[60])
    got = []
    with pytest.raises(RowsLate):
        for _ in range(30):
            got += [r.token for r in gen.next()[1]]
    stream.close()
    # Step n computes token n.
    assert len(got) < 4 and got == want[: len(got)]


def test_a_file_that_changes_in_an_answer_ends_it(waiting, models, tmp_path):
    """Between two steps, whose rows are all in memory."""
    _, model, stream = models
    records = stream.embeddings[1]._table.records
    path = records._files[0]
    stamp = path.stat()
    try:
        with small_calls(model, stream) as engine:
            answer = engine.submit(GenerationRequest(prompt_of(60, 3), max_tokens=400))
            got = []
            with pytest.raises(EngineDead, match="was modified since"):
                for event in answer:
                    if hasattr(event, "token"):
                        got.append(event.token)
                        if len(got) == 5:
                            os.utime(
                                path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1)
                            )
        assert 5 <= len(got) < 400
    finally:
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def drafting(engine, monkeypatch, answer=()) -> list[int]:
    """From now on every step after the first is a cycle over three drafts, those of
    `answer` where it has some, which hold. Returns how many tokens of the answer the
    cycles before each one gave out; clear it for the next answer."""
    spec, began, before = engine.speculator, [], [0]
    real = spec.proposer.propose

    def propose(*args, **kwargs):
        given = spec.cycles + spec.accepted
        if not began:
            before[0] = given
        began.append(given - before[0])
        # The token after those given out begins the cycle.
        right = answer[began[-1] + 1 :][:3]
        return mx.array(right, dtype=mx.uint32) if right else real(*args, **kwargs)

    monkeypatch.setattr(spec.proposer, "propose", propose)
    monkeypatch.setattr(spec.regulator, "choose", lambda width: (3, False))
    return began


def test_the_rows_of_drafts_are_read_beside_the_loop(waiting, models, monkeypatch):
    """The loop reads none itself before it sends the forward off."""
    _, model, stream = models
    readers, real = [], Records.ask_each

    def ask_each(self, rows, to):
        readers.append((threading.current_thread().name, rows.size // HEADS))
        return real(self, rows, to)

    with small_calls(model, stream, proposer=FixedDraftProposer([2, 4, 6])) as engine:
        began = drafting(engine, monkeypatch)
        monkeypatch.setattr(Records, "ask_each", ask_each)
        request = GenerationRequest(prompt_of(90, 3), max_tokens=30)
        assert len(collect(engine.submit(request))) == 30
    drafts = [name for name, tokens in readers if tokens == 4]
    assert len(drafts) == len(began) and set(drafts) == {"beam-late-rows"}


@on_metal
def test_a_forward_over_drafts_is_sent_off_before_its_rows_are_read(
    models, monkeypatch
):
    """The GPU says so itself: its kernel looks for rows that are not there yet."""
    _, model, stream = models
    looks, wait_for, ask_each = [], wait_for_host.wait_for, Records.ask_each

    def waiting_for(blocks, keys, sizes):
        parts, looked = wait_for(blocks, keys, sizes)
        if len(keys) == 4:
            looks.append(looked)
        return parts, looked

    def reading(self, rows, to):
        if rows.size == 4 * HEADS:
            time.sleep(0.02)
        return ask_each(self, rows, to)

    with small_calls(model, stream, proposer=FixedDraftProposer([2, 4, 6])) as engine:
        drafting(engine, monkeypatch)
        monkeypatch.setattr(wait_for_host, "wait_for", waiting_for)
        monkeypatch.setattr(Records, "ask_each", reading)
        request = GenerationRequest(prompt_of(90, 3), max_tokens=30)
        assert len(collect(engine.submit(request))) == 30
    # A kernel that starts when its rows are there looks once.
    assert len(looks) > 5 and max(np.array(looked).min() for looked in looks) > 1


def test_a_start_without_its_rows_says_so(waiting, models, monkeypatch):
    """The check of the head compares two forwards. When one had no rows, the head is
    not to blame."""
    _, model, stream = models
    real = core.check_head

    def check_head(*args):
        InVain(monkeypatch, 1)
        return real(*args)

    monkeypatch.setattr(core, "check_head", check_head)
    engine = small_calls(model, stream, proposer=FixedDraftProposer([2, 4, 6]))
    with pytest.raises(EngineDead, match="came too late"):
        engine.start()
    assert reading_threads() == []


@pytest.mark.parametrize("count", [1, 2])
def test_drafts_that_the_gpu_still_computes_get_the_right_rows(waiting, models, count):
    """The check of a head's drafts is sent off before anyone knows them, so the thread
    that reads their rows waits for them too."""
    resident, model, stream = models
    requests = [
        GenerationRequest(prompt_of(60, 3 + i), max_tokens=20 + 3 * i)
        for i in range(count)
    ]

    def answers(model, stream):
        told = {"kind": "mtp", "form": "qwen4_mtp"}
        head = BundledHeadProposer(model, new_head(model), 3, told)
        with small_calls(model, stream, proposer=head, exact_verify="off") as engine:
            engine.speculator.regulator.fixed = 3
            streams = submit_together(engine, requests)
            return [events(s) for s in streams], engine.speculator.cycles

    want, _ = answers(resident, None)
    got, cycles = answers(model, stream)
    assert got == want and cycles > 5
    assert stream.describe()["late_rows"]["forwards"] > cycles


@pytest.mark.parametrize("cycle", [1, 2, 5])
@pytest.mark.parametrize("what", ["late", "other", "error"])
def test_drafts_without_their_rows_give_nothing_out(
    waiting, models, monkeypatch, what, cycle
):
    """In the middle of an answer: the tokens of the cycles before are right, there is
    none of this one, and no cache is kept."""
    _, model, stream = models
    prompt = prompt_of(90, 3)
    with small_calls(model, stream, proposer=FixedDraftProposer([2, 4, 6])) as engine:
        right = []
        began = drafting(engine, monkeypatch, right)
        for _ in range(2):
            began.clear()
            want = events(engine.submit(GenerationRequest(prompt, max_tokens=60)))
            right[:] = [token for token, _ in want]
            engine.prefix_store.evict_one()
        # The second time the drafts held, and a cycle gave out up to four tokens.
        assert len(want) == 60 and len(began) < 30
        began.clear()
        fill, wait_for = LateRows._fill, wait_for_host.wait_for

        def is_the_one(tokens):
            return tokens == 4 and len(began) == cycle

        def filling(self, forward):
            if is_the_one(len(forward.blocks)):
                if what == "error":
                    raise ReadError("a read that this test makes fail")
                if what == "other":
                    # Whole and sealed, for the tokens beside them.
                    told = np.array(forward.told)
                    forward.told = mx.array(np.where(told > 0, told - 1, 1))
            fill(self, forward)

        def waiting_in_vain(blocks, keys, sizes):
            if what != "late" or not is_the_one(len(keys)):
                return wait_for(blocks, keys, sizes)
            parts = [mx.zeros((len(keys), size), mx.uint32) for size in sizes]
            return parts, mx.zeros((len(keys),), mx.uint32)

        monkeypatch.setattr(LateRows, "_fill", filling)
        monkeypatch.setattr(wait_for_host, "wait_for", waiting_in_vain)
        got = given_out(engine, prompt, 60)
        reason = "this test makes fail" if what == "error" else "too late or were not"
        assert reason in engine.health()["error"]
    # A cycle gives its tokens out at its end, the one it began with among them.
    assert len(began) == cycle and len(got) <= began[-1] and got == want[: len(got)]


@pytest.mark.parametrize("tokens", [31, 32, 33])
def test_a_forward_waits_for_as_many_tokens_as_the_limit_says(waiting, models, tokens):
    """One more, and it reads its rows before it is sent off, with the same values."""
    resident, model, stream = models
    assert late_module.MOST_TOKENS == 32
    prompt, block = mx.array([prompt_of(60, 8)]), mx.array([prompt_of(tokens, 9)])

    def forward(model_):
        cache = make_prompt_cache(model_)
        mx.eval(model_(prompt, cache=cache))
        return mx.eval(out := model_(block, cache=cache)) or out

    want, before = forward(resident), stream.describe()["late_rows"]
    assert same_bits(forward(model), want)
    stream.check()
    after = stream.describe()["late_rows"]
    assert after["forwards"] - before["forwards"] == (tokens <= 32)
    # The prompt is one that had its rows first.
    assert after["read_first"] - before["read_first"] == 1 + (tokens > 32)
    stream.close()


@pytest.mark.parametrize("most", [4, 3])
def test_drafts_over_the_limit_read_their_rows_first(
    waiting, models, monkeypatch, most
):
    """A cycle feeds four tokens: the answer is the same on both sides of the limit."""
    _, model, stream = models
    request = GenerationRequest(prompt_of(90, 3), max_tokens=30)
    with small_calls(model, stream, proposer=FixedDraftProposer([2, 4, 6])) as engine:
        began = drafting(engine, monkeypatch)
        want = events(engine.submit(request))
        engine.prefix_store.evict_one()
        monkeypatch.setattr(late_module, "MOST_TOKENS", most)
        before, cycles = stream.describe()["late_rows"]["forwards"], len(began)
        assert events(engine.submit(request)) == want
        cycles = len(began) - cycles
        waited = stream.describe()["late_rows"]["forwards"] - before
    # The steps wait on both sides, the cycles where they fit.
    assert cycles > 5 and (waited >= cycles) == (most == 4)
    assert waited - cycles * (most == 4) <= 2


def test_a_disk_that_may_sleep_is_woken_where_no_kernel_waits(
    waiting, models, monkeypatch
):
    """After a pause, and in an answer whose rows are all in memory. The prompt comes
    from the cache, so nothing else reads before."""
    _, model, stream = models
    late, pages, real = stream.embeddings[1]._late, [], os.preadv

    def told(fd, buffers, offset):
        is_free = all(forward.is_fed.is_set() for forward in late._unchecked)
        pages.append((threading.current_thread().name, is_free))
        return real(fd, buffers, offset)

    monkeypatch.setattr(
        records_module.RecordReader, "_absent_page", lambda self, files: (files[0], 0)
    )
    monkeypatch.setattr(os, "preadv", told)
    with small_calls(model, stream) as engine:

        def answer(pause=lambda count: False):
            pages.clear()
            tokens = []
            request = GenerationRequest(prompt_of(100, 6), max_tokens=60)
            for event in engine.submit(request):
                if pause(len(tokens)):
                    stream.reader._disk_at -= records_module.PAUSE_S + 1
                tokens.append(event.token)
            return tokens, list(pages)

        want, _ = answer()
        assert answer() == (want, [])
        stream.reader._disk_at -= records_module.PAUSE_S + 1
        assert answer() == (want, [("beam-engine", True)])
        assert answer(lambda count: count == 5) == (want, [("beam-engine", True)])


@pytest.mark.parametrize("ask", ["fed", "check"])
@pytest.mark.parametrize("had", [[1, 0], [0, 1]])
def test_a_step_that_misses_the_rows_of_one_request_is_an_error(late, ask, had):
    """Two rows of a batch: the kernel had those of one alone."""
    for looked in (had, [1, 1]):
        forward = request(late, asked(2))
        forward.looked = mx.array(looked, dtype=mx.uint32)
        forward.is_fed.set()
        late._add(forward)
    with pytest.raises(RowsLate, match="too late or were not those"):
        getattr(late, ask)()


def test_a_head_with_more_rows_than_a_kernel_can_name_is_read_first(table):
    records, _, offsets = table
    assert "32-bit" not in (LateRows(records, offsets).gap or "")
    many = SimpleNamespace(
        strides=records.strides, count=(1 << 32) + HEADS, far_file=lambda: None
    )
    assert "32-bit" in LateRows(many, np.arange(HEADS)).gap


@pytest.mark.skipif(sys.platform != "darwin", reason="asked on macOS alone")
def test_a_table_on_a_network_volume_is_read_before_a_step(
    models, checkpoints, monkeypatch  # noqa: F811
):
    """No kernel waits for a server, and health says why."""
    resident, _, local = models
    assert "local volume" not in (local.describe()["late_rows"]["reason"] or "")
    real = records_module._LIBC.statfs

    def statfs(path, answer):
        code = real(path, answer)
        flags = int.from_bytes(answer.raw[64:68], "little")
        assert code == 0 and flags & 0x1000
        ctypes.memset(ctypes.byref(answer, 65), (flags >> 8 & 0xFF) & ~0x10, 1)
        return code

    monkeypatch.setattr(records_module._LIBC, "statfs", statfs)
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    asks = [[(prompt_of(40, 11), 10)]]
    assert answers(model, stream, asks) == answers(resident, None, asks)
    late = stream.describe()["late_rows"]
    assert late["wait"] == "host" and late["forwards"] == 0
    assert re.fullmatch(
        r"model\S*\.safetensors is not on a local volume", late["reason"]
    )


@pytest.mark.parametrize("at", [None, 12, 31])
def test_an_answer_beside_a_held_prompt_gets_its_rows(waiting, models, monkeypatch, at):
    """The prompt finds no room while the answer is written. The steps beside it wait
    for their rows as others do, and one without them ends the answer: step 12, or the
    one after its last token, which writes to the cache that would be kept."""
    resident, model, stream = models
    asks = [(prompt_of(100, 6), 30), (prompt_of(90, 7), 5)]
    want = [answers(resident, None, [[ask]])[0][0] for ask in asks]
    readers, ask_each, got = [], Records.ask_each, []

    def reading(self, rows, to):
        readers.append((threading.current_thread().name, len(valve.beside)))
        return ask_each(self, rows, to)

    with small_calls(model, stream, prompt_concurrency=1) as engine:
        valve = Full(SimpleNamespace(now=0.0), most_rows=0)
        put_in(engine, valve)
        monkeypatch.setattr(Records, "ask_each", reading)
        if at is not None:
            InVain(monkeypatch, at)
        answer, held = submit_together(
            engine, [GenerationRequest(prompt, max_tokens=n) for prompt, n in asks]
        )
        if at is None:
            assert [events(answer), events(held)] == want
        else:
            with pytest.raises(EngineDead, match="came too late"):
                for event in answer:
                    if hasattr(event, "token"):
                        got.append((event.token, event.logprob))
            with pytest.raises(EngineDead):
                events(held)
            assert len(got) < at and got == want[0][: len(got)]
            assert engine.health()["prompt_cache"]["entries"] == 0
    # The steps after the first try of the prompt.
    beside = [name for name, tries in readers if tries]
    assert len(beside) > 5 and set(beside) == {"beam-late-rows"}


def test_the_counters_stay_when_the_worker_ends(waiting, models):
    """Health still has all of them then, and none is lower than before."""
    _, model, stream = models
    with small_calls(model, stream) as engine:
        events(engine.submit(GenerationRequest(prompt_of(100, 6), max_tokens=10)))
        before = engine.health()["streamed"]["ngram_table"]
    after = engine.health()["streamed"]["ngram_table"]
    assert after.keys() == before.keys()
    for one, other in ((before, after), (before["late_rows"], after["late_rows"])):
        # What is open or held now ends with the worker.
        counters = one.keys() - {"open_files", "ahead_bytes"}
        assert all(
            other[name] >= one[name] for name in counters if type(one[name]) is int
        )
    assert before["reads"] > 0 and before["late_rows"]["forwards"] >= 10


def test_a_cancelled_answer_without_its_rows_is_not_kept(waiting, models, monkeypatch):
    """The step on its way when the client leaves wrote to the cache."""
    _, model, stream = models
    with small_calls(model, stream) as engine:
        running = []
        InVain(monkeypatch, 9, then=lambda: running[0].cancel())
        running.append(
            engine.submit(GenerationRequest(prompt_of(100, 6), max_tokens=200))
        )
        with pytest.raises(EngineDead, match="came too late"):
            events(running[0])
            # The answer may have ended before the engine did.
            events(engine.submit(GenerationRequest([5, 6], max_tokens=1)))
        assert engine.health()["prompt_cache"]["entries"] == 0


@pytest.mark.parametrize("at", range(4, 16, 3))
def test_no_cycle_builds_on_a_step_without_its_rows(waiting, models, monkeypatch, at):
    """The first token of a cycle is that of the step before."""
    _, model, stream = models
    prompt = prompt_of(90, 3)
    with small_calls(model, stream, proposer=FixedDraftProposer([2, 4, 6])) as engine:
        spec, real = engine.speculator, SpeculativeGenerationBatch._step
        steps, cycles = InVain(monkeypatch, at, tokens=1), []

        def step(self):
            out = real(self)
            cycles.append(spec.cycles)
            return out

        monkeypatch.setattr(SpeculativeGenerationBatch, "_step", step)
        # As many plain steps as cycles, whatever the clock says.
        turn = iter(range(10**6))
        monkeypatch.setattr(
            spec.regulator, "choose", lambda width: (3, next(turn) % 2 == 0)
        )
        got = given_out(engine, prompt, 60)
    assert steps.count == at
    # The tokens of the cycles before, and one for each step before this one.
    accepted = spec.accepted
    assert len(got) <= at - 1 + spec.cycles + accepted


def test_a_step_that_reads_first_checks_the_one_before(waiting, models, monkeypatch):
    """A row joins, its own first step waits in vain, and the next one has more rows
    than a kernel waits for: it reads its rows before it is sent off."""
    _, model, stream = models
    monkeypatch.setattr(late_module, "MOST_TOKENS", 1)
    with small_calls(model, stream) as engine:
        gen, real, in_vain = engine._gen, wait_for_host.wait_for, []

        def wait_for(blocks, keys, sizes):
            is_joining = (
                gen._generation_batch.uids and gen._counters.prompt_tokens > 180
            )
            if in_vain or not is_joining or gen._currently_processing:
                return real(blocks, keys, sizes)
            in_vain.append(True)
            parts = [mx.zeros((1, size), mx.uint32) for size in sizes]
            return parts, mx.zeros((1,), mx.uint32)

        monkeypatch.setattr(wait_for_host, "wait_for", wait_for)
        asked_ = [(prompt_of(40, 12), 400), (prompt_of(150, 13), 20)]
        first, second = (
            engine.submit(GenerationRequest(p, max_tokens=n)) for p, n in asked_
        )
        with pytest.raises(EngineDead, match="came too late"):
            for event in second:
                assert not hasattr(event, "token"), "a token of a step without rows"
        with pytest.raises(EngineDead, match="came too late"):
            events(first)
    assert in_vain


def test_a_client_that_leaves_in_the_middle_of_an_answer_harms_nobody(waiting, models):
    resident, model, stream = models
    first, second = prompt_of(120, 7), prompt_of(90, 8)
    ((want,),) = answers(resident, None, [[(second, 20)]])
    with small_calls(model, stream) as engine:
        for n in (1, 3, 9):
            leaving = engine.submit(GenerationRequest(first, max_tokens=200))
            for i, _ in enumerate(e for e in leaving if hasattr(e, "token")):
                if i == n:
                    leaving.cancel()
                    break
            assert (
                events(engine.submit(GenerationRequest(second, max_tokens=20))) == want
            )
        running = engine.submit(GenerationRequest(first, max_tokens=5000))
        next(e for e in running if hasattr(e, "token"))
        began = time.monotonic()
    # The engine ends in the middle of the answer.
    assert time.monotonic() - began < 5
    assert reading_threads() == []


def generated(model, stream) -> list[list[tuple[int, float]]]:
    """An answer beside which a long prompt is read, and the answer to that. The
    second comes in after five rounds and each prefill call gives one decode step,
    so that both models run the same batches: Metal rounds by their width."""
    late = {} if stream is None else {"late_rows": stream}
    gen = BatchGenerator(
        model,
        generation_batch=type("Batch", (GenerationBatch,), late),
        prefill_scope=None if stream is None else stream.prefill,
        prefill_slice=SLICE,
        decode_share=0.0,
    )
    out = {uid: [] for uid in gen.insert([prompt_of(30, 9)], max_tokens=[60])}
    running, rounds = set(out), 0
    while running:
        rounds += 1
        if rounds == 5:
            (uid,) = gen.insert([prompt_of(700, 10)], max_tokens=[20])
            out[uid] = []
            running.add(uid)
        for r in gen.next()[1]:
            out[r.uid].append((r.token, r.logprobs[r.token].item()))
            if r.finish_reason:
                running.remove(r.uid)
    gen.close()
    if stream is not None:
        stream.check()
        stream.close()
    return list(out.values())


def test_an_answer_goes_on_beside_a_prompt_that_is_read(waiting, models):
    resident, model, stream = models
    want = generated(resident, None)
    assert [len(answer) for answer in want] == [60, 20]
    assert generated(model, stream) == want
    stats = stream.describe()
    assert stats["ahead_waves"] > 0 and stats["late_rows"]["forwards"] >= 60


def test_without_metal_a_step_reads_its_rows_first(models, monkeypatch):
    """The start says so, and the answer is the same."""
    resident, model, stream = models
    for embedding in stream.embeddings.values():
        embedding._late.gap = "a reason this test makes"
    asks = [[(prompt_of(40, 11), 10)]]
    assert answers(model, stream, asks) == answers(resident, None, asks)
    late = stream.describe()["late_rows"]
    assert (late["wait"], late["reason"], late["forwards"]) == (
        "host",
        "a reason this test makes",
        0,
    )

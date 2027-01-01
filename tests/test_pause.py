"""An answer that pauses for want of memory and comes back: the same text as without
the pause, for every kind of cache, and nothing left behind."""

import itertools
import stat
import tempfile
import threading
import time
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.models import qwen3_next
from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest, KVPolicy, persist
from mlx_beam.engine.lookup import LookupProposer
from mlx_beam.engine.prefix import HEAD
from mlx_beam.engine.request import SamplingParams
from tests.test_engine import IDENTITY, TINY_HYBRID, tiny_hybrid
from tests.test_memory_limit import Told
from tests.test_quantized_kv import tiny_llama
from tests.test_qwen4_moe import MOE
from tests.test_qwen4_moe import tiny as tiny_qwen4
from tests.test_speculative import tiny_qwen35
from tests.test_valve import long_prompt
from tests.test_vision_core import block, gemma_with_blocks


class Short(Told):
    """Room for one answer only from the time `after` tokens of the younger one went
    out, until `is_short` is taken back."""

    def __init__(self, after=7):
        super().__init__()
        self.after, self.is_short = after, False
        self.gate = threading.Event()
        # The worker stands still after the round in which `until` comes true.
        self.until, self.is_there = None, threading.Event()

    def model_is_loaded(self, warms_up=False):
        self.gate.set()
        super().model_is_loaded(warms_up)
        self.gate.clear()

    def hold(self):
        if not self._warms_up:
            self.gate.wait(20)
        return super().hold()

    def watch(self, engine):
        self.room = lambda: not self.is_short or len(self.batch(engine)) < 2
        self.has_room = lambda more, rows=1: not self.is_short
        next_ = engine._gen.next

        def step():
            out = next_()
            batch = engine._gen._generation_batch
            if len(batch) == 2 and min(batch._num_tokens) >= self.after:
                self.is_short, self.after = True, float("inf")
            return out

        engine._gen.next = step
        self.stand_still(engine)

    def stand_still(self, engine):
        keep = engine._keep_the_limit

        def keep_the_limit(*args):
            keep(*args)
            if self.until is not None and self.until():
                self.until = None
                self.gate.clear()
                self.is_there.set()
                self.gate.wait(20)

        engine._keep_the_limit = keep_the_limit

    def go_on(self, until=None):
        """Until the worker stands still again, with `until`."""
        self.is_there.clear()
        self.until = until
        self.gate.set()
        assert until is None or self.is_there.wait(20)

    @staticmethod
    def batch(engine):
        return engine._gen._generation_batch.uids


def told(engine, requests):
    """The events of each request, submitted together, or its error."""
    limit = engine.memory_limit
    if limit is not None:
        limit.watch(engine)
    streams = [engine.submit(request) for request in requests]
    if limit is not None:
        limit.gate.set()
    return [list(stream) for stream in streams]


FOLDER = pytest.mark.parametrize(
    "has_folder", [True, False], ids=["from disk", "read again"]
)

CASES = {
    "plain": (tiny_llama, {}, {}),
    "quantized after the prompt": (tiny_llama, dict(kv_policy=KVPolicy(bits=8)), {}),
    "quantized": (
        tiny_llama,
        dict(kv_policy=KVPolicy(bits=8, prefill="quantized")),
        {},
    ),
    "quantized beside an indexer": (
        lambda: tiny_qwen4(MOE),
        dict(kv_policy=KVPolicy(bits=8, group_size=32)),
        {},
    ),
    "the same with drafts": (
        lambda: tiny_qwen4(MOE),
        dict(
            kv_policy=KVPolicy(bits=8, group_size=32),
            proposer=LookupProposer(2, 4),
            max_draft_tokens=3,
        ),
        {},
    ),
    "recurrent": (tiny_hybrid, {}, {}),
    "sliding window and image": (gemma_with_blocks, {}, {"is_image": True}),
    "drafts": (
        tiny_qwen35,
        dict(proposer=LookupProposer(2, 4), max_draft_tokens=3),
        {},
    ),
    "seeded": (tiny_llama, {}, {"sampling": SamplingParams(temperature=0.9, seed=5)}),
    "penalty": (
        tiny_llama,
        {},
        {"sampling": SamplingParams(repetition_penalty=1.3, repetition_context_size=9)},
    ),
}


def requests_for(is_image=False, **options):
    spans = {"spans": [block(4, 20, 3)]} if is_image else {}
    return [
        GenerationRequest(long_prompt(30), max_tokens=60, **options),
        GenerationRequest(long_prompt(41, 5), max_tokens=40, **spans, **options),
    ]


@FOLDER
@pytest.mark.parametrize("case", CASES)
def test_an_answer_that_paused_is_the_same(case, has_folder, tmp_path, caplog):
    make, engine_options, options = CASES[case]
    model = make()
    with Engine(model, **engine_options) as engine:
        want = told(engine, requests_for(**options))
        written = engine.health()["counters"]["generation_tokens"]
    limit = Short()
    folder = {"prompt_cache_dir": str(tmp_path), "cache_identity": IDENTITY}
    with Engine(
        model, **engine_options, **(folder if has_folder else {}), memory_limit=limit
    ) as engine:
        got = told(engine, requests_for(**options))
        health = engine.health()
    for mine, theirs in zip(got, want, strict=True):
        assert [e.token for e in mine] == [e.token for e in theirs]
        assert mine[-1].finish_reason == theirs[-1].finish_reason
        assert [e.logprob for e in mine] == pytest.approx(
            [e.logprob for e in theirs], abs=1e-2
        )
    report = health["memory_limit"]
    assert (report["pauses"], report["resumed"], report["paused"]) == (1, 1, 0)
    assert report["ended"] == 0 and (report["written"] > 0) == has_folder
    # The token that was drawn before the pause counts, as all others do.
    assert health["counters"]["generation_tokens"] == written
    assert "an answer pauses at" in caplog.text
    assert not list(Path(tmp_path).rglob("paused-*"))


@FOLDER
def test_the_draft_head_goes_on_after_a_pause(has_folder, tmp_path, monkeypatch):
    """Its own cache of the answer comes back with the others, or is built again, and
    the text is that of the model alone. It is as long as without the pause: from the
    window before the prompt's end on, which is shorter than what is there."""
    from mlx_beam.engine import proposer
    from tests.test_lookup import chain_engine

    monkeypatch.setattr(proposer, "HEAD_HISTORY", 16)
    model, lengths = tiny_qwen35(), {}

    def note_length(engine):
        keep = engine._head_checkpoint

        def head_checkpoint(uid, checkpoints, position):
            keep(uid, checkpoints, position)
            lengths[position] = checkpoints[position][HEAD][0].shape[2]

        engine._head_checkpoint = head_checkpoint

    (tmp_path / "alone").mkdir()
    engine, *_ = chain_engine(tmp_path / "alone", model)
    with engine:
        note_length(engine)
        want = told(engine, requests_for())
        alone = dict(lengths)
        lengths.clear()
    folder = {
        "prompt_cache_dir": str(tmp_path / "store"),
        "cache_identity": {**IDENTITY, "head_digest": "tiny"},
    }
    engine, _, head, _ = chain_engine(
        tmp_path, model, memory_limit=Short(), **(folder if has_folder else {})
    )
    begun, begin = [], head.begin

    def noted(uid, length, state, **options):
        begun.append((length, state is not None))
        return begin(uid, length, state, **options)

    head.begin = noted
    with engine:
        begun.clear()
        note_length(engine)
        got = told(engine, requests_for())
        health = engine.health()
    assert [[e.token for e in g] for g in got] == [[e.token for e in w] for w in want]
    report = health["memory_limit"]
    assert report["pauses"] == report["resumed"] == 1
    assert (report["written"] > 0) == has_folder
    # The third to begin is the answer that came back, with the state of the head where
    # that was kept.
    _, _, (length, has_state) = begun
    assert lengths | alone == lengths and min(alone.values()) > 16
    assert length == 41 and has_state == has_folder


@FOLDER
def test_an_entry_still_says_from_where_on_drafts_were_checked_fast(
    has_folder, tmp_path
):
    """A start with exact checks takes it only up to there."""
    folder = {"prompt_cache_dir": str(tmp_path), "cache_identity": IDENTITY}
    with Engine(
        tiny_qwen35(),
        proposer=LookupProposer(2, 4),
        max_draft_tokens=3,
        memory_limit=Short(),
        **(folder if has_folder else {}),
    ) as engine:
        pause = engine._pause

        def pause_after_a_fast_check(gen, uid):
            engine.speculator.fast_from[uid] = 43
            pause(gen, uid)

        engine._pause = pause_after_a_fast_check
        first, second = requests_for()
        told(engine, [first, second])
        assert engine.memory_limit.resumed == 1
        start = tuple(second.tokens)
        marks = [
            entry.fast_from
            for key, entry in engine.prefix_store.entries()
            if tuple(key[: len(start)]) == start
        ]
    assert marks == [43]


def test_an_entry_says_so_too_where_the_answer_was_read_from_another():
    """The same answer was written by another request meanwhile, and its end came from a
    fast check. The one that paused starts from its caches, which it had not done at
    first."""
    with engine_that_pauses() as engine:
        store = engine.prefix_store
        first, second = requests_for()
        (stream,) = submit_all(engine, [second])
        list(stream)
        ((key, entry),) = store.entries()
        streams = submit_all(engine, [first, second], lambda: engine._paused)
        store.insert(engine.model_key, key, entry.cache, {}, "assistant", fast_from=43)
        engine.memory_limit.is_short = False  # else the entry goes first
        engine.memory_limit.go_on()
        assert [len(list(stream)) for stream in streams] == [60, 40]
        assert engine.memory_limit.read_again == 1
        marks = {tuple(k): e.fast_from for k, e in store.entries()}
    assert marks[tuple(key)] == 43


def paused_file(folder):
    return list(Path(folder).rglob("paused-*"))


def engine_that_pauses(folder=None, limit=None, model=None, **options):
    if folder is not None:
        options |= {"prompt_cache_dir": str(folder), "cache_identity": IDENTITY}
    return Engine(model or tiny_llama(), memory_limit=limit or Short(), **options)


def submit_all(engine, requests, until=None):
    """All come in together; the worker stands still once `until` is true."""
    engine.memory_limit.watch(engine)
    streams = [engine.submit(request) for request in requests]
    engine.memory_limit.go_on(until)
    return streams


def test_the_file_is_for_its_owner_alone_and_counts_against_the_disk_cap(tmp_path):
    """It holds a conversation, and is larger than its caches. With no room under the
    cap the text is read again. What others write into the folder counts too."""
    with engine_that_pauses(tmp_path / "size") as engine:
        streams = submit_all(engine, requests_for(), lambda: engine._paused)
        size, caches = engine._paused[0].disk_bytes, engine._paused[0].size
        engine.memory_limit.go_on()
        assert size > caches and [len(list(s)) for s in streams] == [60, 40]
    for cap, others, fits in (
        (size, 0, True),
        (size - 1, 0, False),
        (size, 4096, False),
    ):
        folder = tmp_path / f"{cap}-{others}"
        with engine_that_pauses(folder, prompt_cache_disk_bytes=cap) as engine:
            streams = submit_all(engine, requests_for(), lambda: True)
            other = folder / ("0" * len(engine._namespace))
            other.mkdir()
            (other / "entry.safetensors").write_bytes(bytes(others))
            engine.memory_limit.go_on(lambda: engine._paused)
            files = paused_file(folder)
            assert len(files) == fits
            for file in files:
                assert stat.S_IMODE(file.stat().st_mode) == 0o600
            engine.memory_limit.go_on()
            assert [len(list(stream)) for stream in streams] == [60, 40]
            assert not paused_file(folder)


@pytest.mark.parametrize("how", ["written", "fails"])
def test_others_count_a_file_before_it_is_written_and_need_not_wait(
    how, tmp_path, monkeypatch
):
    """Else two processes would see the same room, or stand still for each other."""
    write, seen = persist.write_entry, []

    def watched(path, key, entry, *args):
        with persist.budget_lock(tmp_path, 0.0) as is_free:
            seen.append((is_free, persist.disk_bytes(tmp_path) >= entry.nbytes))
        if how == "fails":
            raise OSError(28, "No space left on device")
        return write(path, key, entry, *args)

    with engine_that_pauses(tmp_path) as engine:
        monkeypatch.setattr(persist, "write_entry", watched)
        streams = submit_all(engine, requests_for(), lambda: engine._paused)
        files = paused_file(tmp_path)
        assert seen == [(True, True)] and len(files) == (how == "written")
        assert all(stat.S_IMODE(file.stat().st_mode) == 0o600 for file in files)
        engine.memory_limit.go_on()
        assert [len(list(stream)) for stream in streams] == [60, 40]


def test_a_lock_that_another_process_keeps_holds_nobody_up(
    tmp_path, monkeypatch, caplog
):
    """An answer that is read again costs less than all others that stand still."""
    slept = []
    with engine_that_pauses(tmp_path) as engine:
        while not engine._persist_loaded:  # the start takes the lock too
            time.sleep(0.01)
        monkeypatch.setattr(
            persist, "sleep", lambda s: slept.append(s) or time.sleep(s)
        )
        with persist.budget_lock(tmp_path, 0.0):
            streams = submit_all(engine, requests_for(), lambda: engine._paused)
        assert 0 < sum(slept) < 1
        engine.memory_limit.go_on()
        assert [len(list(stream)) for stream in streams] == [60, 40]
        assert engine.memory_limit.read_again == 1
    assert "another process holds the lock" in caplog.text


@pytest.mark.parametrize("is_alone", [True, False])
def test_an_answer_whose_file_has_no_room_waits_on_with_it(is_alone, caplog):
    """The file is whole. Only where nobody is left who could make room its text is read
    again, and the log does not say that the disk failed."""
    asked = []
    with tempfile.TemporaryDirectory() as folder, engine_that_pauses(folder) as engine:
        limit = engine.memory_limit
        streams = submit_all(engine, requests_for(), lambda: engine._paused)
        (file,) = paused_file(folder)
        if is_alone:
            streams[0].cancel()
        limit.has_room, limit.is_short = lambda more, rows=1: True, False
        may_return = engine._may_return
        engine._may_return = lambda *args: is_alone or may_return(*args)
        admits = limit.admits

        def none_at_first(size):
            asked.append((size, file.exists()))
            return admits(size) if len(asked) > 1 and not is_alone else False

        limit.admits = none_at_first
        limit.go_on()
        assert len(list(streams[1])) == 40 and limit.read_again == is_alone
    sizes = [size for size, is_there in asked if is_there and size > 1000]
    assert len(sizes) >= 1 + (not is_alone)
    assert ("had no room in memory" in caplog.text) == is_alone
    assert "could not be read" not in caplog.text


@pytest.mark.parametrize("why", [None, "no --prompt-cache-dir", "not be written"])
def test_a_text_that_is_read_again_is_counted_and_said_once(
    why, tmp_path, monkeypatch, caplog
):
    """It can go on in another way than without the pause, and nobody who reads it sees
    that."""
    write = persist.write_entry

    def fails(path, *args):
        if why is not None and persist.PAUSED in path:
            raise OSError(28, "No space left on device")
        return write(path, *args)

    monkeypatch.setattr(persist, "write_entry", fails)
    limit, folder = ForRows(3), None if why and "dir" in why else tmp_path
    with engine_that_pauses(folder, limit, decode_concurrency=3) as engine:
        requests = [
            GenerationRequest(long_prompt(n), max_tokens=80) for n in (9, 20, 30)
        ]
        streams = submit_all(engine, requests, lambda: len(ForRows.batch(engine)) == 3)
        limit.rows = 1
        limit.go_on()
        assert [len(list(stream)) for stream in streams] == [80] * 3
        report = engine.health()["memory_limit"]
    assert (report["resumed"], report["read_again"]) == (2, 2 if why else 0)
    said = [r.getMessage() for r in caplog.records if "read again because" in r.message]
    assert len(said) == (why is not None)
    assert why is None or why in said[0] and "with --prompt-cache-dir" in said[0]


@pytest.mark.parametrize("how", ["cancel", "stop"])
def test_an_answer_that_goes_while_it_is_paused_leaves_nothing(how, tmp_path):
    engine = engine_that_pauses(tmp_path)
    with engine:
        first, second = requests_for()
        first.max_tokens = 400
        streams = submit_all(engine, [first, second], lambda: engine._paused)
        assert len(paused_file(tmp_path)) == 1
        if how == "cancel":
            streams[1].cancel()
        engine.memory_limit.go_on()
        if how == "cancel":
            assert len(list(streams[1])) >= 7
            assert not engine._paused and not paused_file(tmp_path)
            assert len(list(streams[0])) == 400
            assert engine.health()["in_flight"] == 0
    assert not engine._paused and not paused_file(tmp_path)


@FOLDER
def test_an_answer_that_goes_on_its_way_back_leaves_nothing(has_folder, tmp_path):
    """It is in the queue or among the prompts then."""
    limit = Short()
    engine = engine_that_pauses(
        tmp_path if has_folder else None, limit, prefill_slice=8
    )
    with engine:
        first, second = requests_for()
        first.max_tokens = 400
        bring_back, ends = engine._bring_back, []

        def bring_and_cancel(gen):
            bring_back(gen)
            if engine._returned and not ends:
                ends.append(len(paused_file(tmp_path)))
                streams[1].cancel()

        engine._bring_back = bring_and_cancel
        streams = submit_all(engine, [first, second], lambda: engine._paused)
        limit.is_short = False
        limit.go_on()
        assert 7 <= len(list(streams[1])) < 40 and ends == [int(has_folder)]
        assert len(list(streams[0])) == 400
        assert not engine._returned and not engine._gen.returning
        assert not engine._paused and not paused_file(tmp_path)
        assert engine.health()["in_flight"] == 0


def test_a_file_that_cannot_be_read_costs_time_and_no_text(tmp_path, caplog):
    model = tiny_llama()
    with Engine(model) as engine:
        want = told(engine, requests_for())
    with engine_that_pauses(tmp_path, model=model) as engine:
        streams = submit_all(engine, requests_for(), lambda: engine._paused)
        (file,) = paused_file(tmp_path)
        file.write_bytes(b"no such thing")
        engine.memory_limit.go_on()
        got = [list(stream) for stream in streams]
    assert [[e.token for e in g] for g in got] == [[e.token for e in w] for w in want]
    assert "read again because its file could not be read" in caplog.text


def test_two_answers_with_one_request_id_have_a_file_each(tmp_path):
    """The id comes from the caller, and may hold anything."""
    limit = ForRows(3)
    with engine_that_pauses(tmp_path, limit, decode_concurrency=3) as engine:
        requests = [
            GenerationRequest(long_prompt(n), max_tokens=80, request_id="../../same")
            for n in (10, 20, 30)
        ]
        streams = submit_all(engine, requests, lambda: len(ForRows.batch(engine)) == 3)
        limit.rows = 1
        limit.go_on(lambda: len(engine._paused) == 2)
        files = paused_file(tmp_path)
        assert len(files) == 2 and not any("same" in file.name for file in files)
        assert {file.parent.parent for file in files} == {tmp_path}
        limit.go_on()
        assert [len(list(stream)) for stream in streams] == [80] * 3


@pytest.mark.parametrize("how", ["comes back", "cancel", "stop"])
def test_a_file_that_cannot_be_removed_ends_no_answer(how, tmp_path, monkeypatch):
    """The next start removes it, also where it cannot read the manifest."""
    unlink = persist.unlink

    def fails(path):
        if persist.PAUSED in str(path):
            raise PermissionError(path)
        return unlink(path)

    engine = engine_that_pauses(tmp_path)
    with engine:
        first, second = requests_for()
        streams = submit_all(engine, [first, second], lambda: engine._paused)
        monkeypatch.setattr(persist, "unlink", fails)
        if how == "cancel":
            streams[1].cancel()
        if how == "stop":
            engine.memory_limit.gate.set()
        else:
            engine.memory_limit.go_on()
            assert len(list(streams[0])) == 60
            assert len(list(streams[1])) == 40 or how == "cancel"
            assert (
                len(list(engine.submit(GenerationRequest([3, 7], max_tokens=2)))) == 2
            )
    (file,) = paused_file(tmp_path)
    monkeypatch.undo()
    (file.parent / persist.MANIFEST).write_bytes(b"no such thing")
    with engine_that_pauses(tmp_path) as engine:
        engine.memory_limit.go_on()
        list(engine.submit(GenerationRequest([3, 7], max_tokens=1)))
        assert not paused_file(tmp_path)


def test_the_files_go_before_the_prompt_cache_is_saved(tmp_path):
    """They would take the disk and the cap from it, and be there without a lock."""
    engine, seen = engine_that_pauses(tmp_path), []
    save = engine._save_persistent
    engine._save_persistent = lambda: seen.append(paused_file(tmp_path)) or save()
    with engine:
        submit_all(engine, requests_for(), lambda: engine._paused)
        assert len(paused_file(tmp_path)) == 1
        engine.memory_limit.gate.set()
    assert seen == [[]]


@pytest.mark.parametrize("was_saved", [True, False])
def test_the_next_start_removes_the_file_of_a_process_that_died(was_saved, tmp_path):
    """It is no entry of the prompt cache, and holds a conversation."""
    model = tiny_llama()
    with engine_that_pauses(tmp_path, model=model) as engine:
        streams = submit_all(engine, requests_for(), lambda: engine._paused)
        (file,) = paused_file(tmp_path)
        content = file.read_bytes()
        engine.memory_limit.go_on()
        for stream in streams:
            list(stream)
    if not was_saved:
        for other in file.parent.iterdir():
            other.unlink()
    file.write_bytes(content)
    with engine_that_pauses(tmp_path, model=model) as engine:
        engine.memory_limit.go_on()
        list(engine.submit(GenerationRequest([3, 7], max_tokens=1)))
        assert not paused_file(tmp_path)


def test_an_answer_whose_drawn_token_is_its_last_ends_instead_of_pausing(caplog):
    """It has its text, and to come back for one token would take the others' room."""
    first, second = requests_for()
    second.max_tokens = 9
    with engine_that_pauses(limit=Short(after=8)) as engine:
        ends = [list(stream) for stream in submit_all(engine, [first, second])]
        report = engine.health()["memory_limit"]
    assert [len(events) for events in ends] == [60, 9]
    assert ends[1][-1].finish_reason == "length" and report["pauses"] == 0
    assert "answers pause" not in caplog.text


@pytest.mark.parametrize("is_last", [True, False])
def test_the_rows_of_the_drawn_token_are_checked_before_it_goes_out(is_last):
    """With the n-gram table on disk a step can have run without its rows: its token is
    none then, also where the answer ends with it."""
    order, seen = [], []
    with engine_that_pauses(limit=Short(after=8)) as engine:
        relieve, deliver = engine._relieve_decode, engine._deliver
        remove = engine._gen.remove
        engine._check_rows = lambda: order.append("check")
        engine._deliver = lambda *args: order.append("out") or deliver(*args)
        engine._gen.remove = lambda *a, **k: order.append("left") or remove(*a, **k)

        def watched(gen):
            order.clear()
            relieve(gen)
            seen.extend(order)

        engine._relieve_decode = watched
        first, second = requests_for()
        second.max_tokens = 9 if is_last else 40
        for stream in submit_all(engine, [first, second]):
            list(stream)
    assert seen.index("check") < seen.index("out" if is_last else "left")


@FOLDER
def test_a_stop_sequence_ends_the_answer_across_a_pause(has_folder, tmp_path):
    """Its first token went out before the pause."""
    model = tiny_llama()
    first, second = requests_for(sampling=SamplingParams(temperature=2.0, seed=5))
    with Engine(model) as engine:
        tokens = [e.token for e in told(engine, [first, second])[1]]
    # Seven tokens went out when it pauses, the eighth is drawn.
    second.stop_sequences = [tokens[5:12]]
    with Engine(model) as engine:
        want = told(engine, [first, second])[1]
    with engine_that_pauses(tmp_path if has_folder else None, model=model) as engine:
        got = told(engine, [first, second])[1]
        assert engine.health()["memory_limit"]["pauses"] == 1
        assert engine.memory_limit.read_again == (not has_folder)
    assert [e.token for e in got] == [e.token for e in want]
    assert got[-1].finish_reason == want[-1].finish_reason == "stop"


@FOLDER
@pytest.mark.parametrize("budget", [5, 7, 8, 9, 10, 14])
def test_a_reasoning_budget_ends_the_block_at_the_same_token(
    budget, has_folder, tmp_path
):
    """The close is forced around the pause, before it or behind it."""
    from dataclasses import replace

    from tests.test_thinking import LIMITS

    model = tiny_llama()
    first, second = requests_for()
    second.reasoning = replace(LIMITS, max_tokens=budget, seeded=True)
    with Engine(model) as engine:
        want = told(engine, [first, second])[1]
    with engine_that_pauses(tmp_path if has_folder else None, model=model) as engine:
        got = told(engine, [first, second])[1]
        assert engine.health()["memory_limit"]["pauses"] == 1
        assert engine.memory_limit.read_again == (not has_folder)

    def seen(events):
        return [(e.token, e.forced, e.reasoning_counted) for e in events]

    assert seen(got) == seen(want) and any(e.forced for e in want)


class ForRows(Short):
    """Room for `rows` answers; asks for one less each time `fewer` is due."""

    def __init__(self, rows):
        super().__init__(after=float("inf"))
        self.rows, self.order, self.seen = rows, [], set()

    def watch(self, engine):
        self.room = lambda: len(self.batch(engine)) <= self.rows
        self.joins = lambda more, rows=1: len(self.batch(engine)) < self.rows
        self.has_room = self.joins
        pause, on = engine._pause, engine._goes_on

        def note(what, uid):
            self.order.append((what, len(engine._live[uid].request.tokens)))

        engine._pause = lambda gen, uid: note("pauses", uid) or pause(gen, uid)
        engine._goes_on = lambda gen, uid: note("decodes", uid) or on(gen, uid)
        self.stand_still(engine)


def test_the_youngest_pauses_first_and_the_one_that_waits_longest_comes_back_first():
    """Three answers, then room for one. A prompt that comes meanwhile waits until
    both are back."""
    limit = ForRows(3)
    with engine_that_pauses(limit=limit, decode_concurrency=3) as engine:
        streams = submit_all(
            engine,
            [GenerationRequest(long_prompt(n), max_tokens=80) for n in (10, 20, 30)],
            lambda: len(ForRows.batch(engine)) == 3,
        )
        limit.rows = 1
        limit.go_on(lambda: len(engine._paused) == 2)
        streams.append(engine.submit(GenerationRequest(long_prompt(40), max_tokens=5)))
        limit.go_on()
        assert [len(list(stream)) for stream in streams] == [80, 80, 80, 5]
        report = engine.health()["memory_limit"]
    assert limit.order == [
        ("decodes", 10),
        ("decodes", 20),
        ("decodes", 30),
        ("pauses", 30),
        ("pauses", 20),
        ("decodes", 30),
        ("decodes", 20),
        ("decodes", 40),
    ]
    assert report["pauses"] == report["resumed"] == 2 and report["ended"] == 0


def test_the_last_answer_never_pauses():
    """It has no room alone: it ends with the reason, and the one that paused before
    it comes back."""
    limit = ForRows(2)
    with engine_that_pauses(limit=limit) as engine:
        both = lambda: len(ForRows.batch(engine)) == 2  # noqa: E731
        streams = submit_all(engine, requests_for(), both)
        limit.rows = 0
        limit.go_on()
        with pytest.raises(ContextTooLong, match="under the memory limit"):
            list(streams[0])
        limit.rows = 2
        assert len(list(streams[1])) == 40
        report = engine.health()["memory_limit"]
    assert (report["pauses"], report["resumed"], report["ended"]) == (1, 1, 1)


def test_with_exact_checks_no_answer_pauses():
    """One request runs at a time there, and the last one never pauses: its text cannot
    be read again, which could round in another way."""
    model, options = tiny_qwen35(), dict(max_draft_tokens=3, exact_verify="on")
    with Engine(model, proposer=LookupProposer(2, 4), **options) as engine:
        want = [[e.token for e in engine.submit(r)] for r in requests_for()]
    limit = Told()
    with Engine(
        model, proposer=LookupProposer(2, 4), memory_limit=limit, **options
    ) as engine:
        # Of three questions two find no room: not with drafts, and not without.
        limit.room = lambda: limit.asked % 3 == 0
        limit.joins = lambda more, rows: True
        relieve, relieved = engine._relieve_decode, []
        engine._relieve_decode = lambda gen: relieved.append(gen) or relieve(gen)
        streams = [engine.submit(request) for request in requests_for()]
        got = [[event.token for event in stream] for stream in streams]
        report = engine.health()["memory_limit"]
    assert got == want and len(relieved) > 10
    assert (report["pauses"], report["ended"]) == (0, 0)


def test_a_short_answer_of_a_recurrent_model_needs_what_it_takes_to_come_back():
    """Its state is as large as that of a long one. Spread over its few tokens, and that
    times the tokens of the long one, there would be no room for it for a long time."""
    wide = dict.fromkeys(("linear_num_value_heads", "linear_num_key_heads"), 16)
    wide |= dict.fromkeys(("linear_key_head_dim", "linear_value_head_dim"), 64)
    model = qwen3_next.Model(qwen3_next.ModelArgs(**{**TINY_HYBRID, **wide}))
    mx.eval(model.parameters())
    with engine_that_pauses(model=model, decode_share=0) as engine:
        limit, asked = engine.memory_limit, []
        first = GenerationRequest(long_prompt(400), max_tokens=60)
        second = GenerationRequest(long_prompt(9, 5), max_tokens=40)
        streams = submit_all(engine, [first, second], lambda: engine._paused)
        caches = engine._gen._generation_batch.prompt_cache
        both = 2 * sum(cache.nbytes for cache in caches)
        limit.has_room = lambda more, rows=1: asked.append(more) or not limit.is_short
        limit.go_on(lambda: asked)
        limit.is_short = False
        limit.go_on()
        assert [len(list(stream)) for stream in streams] == [60, 40]
    # As long as the other one, and room for 512 tokens more for each.
    assert engine.memory_limit.resumed == 1 and asked[0] < 4 * both


def test_an_answer_that_ends_on_its_way_back_has_all_that_was_written():
    """The token that was drawn before the pause too."""
    model = tiny_llama()
    with Engine(model) as engine:
        want = [event.token for event in told(engine, requests_for())[1]]
    with engine_that_pauses(model=model) as engine:
        streams, got = submit_all(engine, requests_for(), lambda: engine._paused), []
        engine.memory_limit.joins = lambda more, rows: False
        engine.memory_limit.go_on()
        with pytest.raises(ContextTooLong, match="the answer ends here"):
            for event in streams[1]:
                got.append(event.token)
        paused_at = engine.memory_limit.pauses and len(got)
    assert got == want[:paused_at] and paused_at == 8


def test_an_answer_that_finds_no_room_on_its_way_back_waits_on():
    """Its text is read again beside another answer, which then needs the room: it
    gives way, still the first of those that wait, and loses no token."""
    model = tiny_llama()
    with Engine(model) as engine:
        want = told(engine, requests_for())
    limit = ForRows(2)
    with engine_that_pauses(model=model, limit=limit, prefill_slice=8) as engine:
        both = lambda: len(ForRows.batch(engine)) == 2  # noqa: E731
        streams = submit_all(engine, requests_for(), both)
        gen = engine._gen
        limit.rows = 1
        limit.go_on(lambda: engine._paused)
        limit.has_room = lambda more, rows=1: True
        limit.room = (
            lambda: not gen._prompt_batch.uids and len(ForRows.batch(engine)) < 2
        )
        limit.go_on()
        got = [list(stream) for stream in streams]
        report = engine.health()["memory_limit"]
    assert [[e.token for e in g] for g in got] == [[e.token for e in w] for w in want]
    assert report["pauses"] == report["resumed"] == 1
    assert limit.order.count(("decodes", 41)) == 2


def test_an_answer_that_had_no_room_right_after_it_came_back_waits_for_an_end():
    """Else it would come and go with each token of the other one."""
    limit = ForRows(2)
    with engine_that_pauses(limit=limit) as engine:
        both = lambda: len(ForRows.batch(engine)) == 2  # noqa: E731
        streams = submit_all(engine, requests_for(), both)
        limit.room = lambda: len(ForRows.batch(engine)) < 2
        limit.has_room = lambda more, rows=1: True
        limit.go_on()
        assert [len(list(stream)) for stream in streams] == [60, 40]
        report = engine.health()["memory_limit"]
    assert report["pauses"] == report["resumed"] == 2


def test_the_stage_stays_while_prompts_are_held_back():
    """Also with much room: they wait for an answer to end."""
    limit = ForRows(1)
    with engine_that_pauses(limit=limit, prefill_slice=8) as engine:
        gen = engine._gen
        first, second = requests_for()
        streams = submit_all(
            engine, [first, second], lambda: ForRows.batch(engine) and gen._prompt_batch
        )
        limit.room = lambda: not gen._prompt_batch.uids
        limit.go_on(lambda: gen.holds_prompts)
        limit.go_on(lambda: gen._generation_batch._num_tokens[0] > 30)
        assert limit.stage == "waits" and gen.holds_prompts
        limit.room = lambda: True
        limit.go_on()
        assert [len(list(stream)) for stream in streams] == [60, 40]


def test_an_answer_that_paused_does_not_count_as_running():
    """And when the last request has gone nothing gives way any more."""
    with engine_that_pauses() as engine:
        limit = engine.memory_limit
        streams = submit_all(engine, requests_for(), lambda: engine._paused)
        health = engine.health()
        assert (health["in_flight"], health["queued"]) == (1, 1)
        assert health["memory_limit"]["stage"] == "pauses"
        for stream in streams:
            stream.cancel()
        limit.go_on()
        for stream in streams:
            list(stream)
        deadline = time.monotonic() + 20
        while limit.stage != "normal" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert limit.stage == "normal"


def test_an_answer_that_finds_no_room_on_its_way_back_is_still_the_first():
    """Two wait. The first is read again beside the answer that runs, which needs the
    room: it does not go behind the other for that."""
    limit = ForRows(3)
    with engine_that_pauses(limit=limit, decode_concurrency=3) as engine:
        gen, again = engine._gen, engine._read_again
        orders = []

        def read_again(gen, uid):
            again(gen, uid)
            orders.append([len(p.stream.request.tokens) for p in engine._paused])

        engine._read_again = read_again
        streams = submit_all(
            engine,
            [GenerationRequest(long_prompt(n), max_tokens=80) for n in (10, 20, 30)],
            lambda: len(ForRows.batch(engine)) == 3,
        )
        limit.rows = 1
        limit.go_on(lambda: len(engine._paused) == 2)
        limit.room = lambda: not gen._prompt_batch.uids
        limit.has_room = lambda more, rows=1: True
        limit.go_on(lambda: orders)
        limit.has_room, limit.room = limit.joins, lambda: True
        limit.go_on()
        assert [len(list(stream)) for stream in streams] == [80] * 3
    assert orders[0] == [30, 20]


def test_an_image_s_positions_go_on_when_the_text_is_read_again():
    """The tokens that were generated sit where the decode had put them."""
    from mlx_beam._vendor.mlx_lm.models import qwen3_vl
    from tests.test_mrope import DELTA, POSITIONS, TOKENS, VL_CONFIG

    mx.random.seed(3)
    model = qwen3_vl.Model(qwen3_vl.ModelArgs("qwen3_vl", VL_CONFIG))
    mx.eval(model.parameters())

    def requests():
        return [
            GenerationRequest(long_prompt(30), max_tokens=60),
            GenerationRequest(
                TOKENS, max_tokens=30, positions=mx.array(POSITIONS), rope_delta=DELTA
            ),
        ]

    with Engine(model) as engine:
        want = told(engine, requests())
    with engine_that_pauses(model=model) as engine:
        got = told(engine, requests())
        assert engine.health()["memory_limit"]["resumed"] == 1
    assert [e.logprob for e in got[1]] == pytest.approx(
        [e.logprob for e in want[1]], abs=1e-3
    )


def test_every_moment_to_pause_gives_the_same_text():
    """Also right after the first token, and with the last ones left."""
    model = tiny_hybrid()
    with Engine(model) as engine:
        want = [e.token for e in told(engine, requests_for())[1]]
    for after in itertools.chain(range(1, 6), (20, 37, 38)):
        with engine_that_pauses(model=model, limit=Short(after)) as engine:
            got = [e.token for e in told(engine, requests_for())[1]]
            assert engine.health()["memory_limit"]["pauses"] == 1, after
        assert got == want, after

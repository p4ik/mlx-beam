"""A prompt the prefill valve finds no room for, beside answers that are written:
they go on at their pace, and it comes in as soon as there is room. The worker
reads a clock that only a decode step and a sleep move."""

import importlib
import itertools
import os
import sys

import pytest

from mlx_beam._vendor.mlx_lm.generate import BatchGenerator
from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest, core, speculative
from mlx_beam.engine.core import STALL_ROUNDS, STALL_SLEEP_S
from mlx_beam.engine.speculative import SpeculativeGenerationBatch
from mlx_beam.engine.valve import free_memory
from tests.test_engine import tiny_hybrid
from tests.test_speculative import (
    OracleProposer,
    collect,
    plain_transcript,
    run_speculative,
    submit_together,
    tiny_qwen35,
)
from tests.test_valve import Told

# The package exports a function of the same name.
generate = importlib.import_module("mlx_beam._vendor.mlx_lm.generate")
SHORT, OTHER, LONG = [5, 9, 13], [6, 2, 17], [1 + i % 60 for i in range(90)]


class Clock:
    """Stands in for the module `time` of the worker."""

    def __init__(self, step_s, monkeypatch):
        self.now, self.step_s = 100.0, step_s
        # When each decode step ended, and when each sleep began.
        self.steps, self.sleeps = [], []
        for module in (core, generate, speculative):
            monkeypatch.setattr(module, "time", self)

    def perf_counter(self):
        return self.now

    monotonic = perf_counter

    def sleep(self, seconds):
        self.sleeps.append(self.now)
        self.now += seconds

    def times(self, batch_class, name, monkeypatch):
        """Every call of this method is one decode step."""
        real = getattr(batch_class, name)

        def step(batch, *args):
            out = real(batch, *args)
            self.now += self.step_s
            self.steps.append(self.now)
            return out

        monkeypatch.setattr(batch_class, name, step)


class Full(Told):
    """Has room for the calls of short prompts, and for others where that many rows
    decode or fewer. Notes when it had none, beside rows that decode and alone."""

    def __init__(self, clock, most_rows=-1):
        super().__init__()
        self.clock, self.most_rows = clock, most_rows
        self.gen, self.beside, self.alone = None, [], []

    def width(self, wanted):
        rows = len(self.gen._generation_batch)
        if wanted <= len(SHORT) or rows <= self.most_rows:
            return wanted
        (self.beside if rows else self.alone).append(self.clock.now)
        return None


def gaps(times):
    return [b - a for a, b in itertools.pairwise(times)]


def put_in(engine, valve):
    valve.gen = engine._gen
    engine.prefill_valve = engine._gen.prefill_valve = valve


@pytest.mark.parametrize("step_s", [0.007, 0.03, 0.1])
def test_answers_keep_their_pace_while_a_prompt_waits(step_s, monkeypatch):
    """No step comes later than it would without the prompt, for steps shorter
    and longer than the pause between two tries. The answers are the same."""
    model = tiny_hybrid()
    truth = [plain_transcript(model, p, 60) for p in (SHORT, OTHER)]
    truth.append(plain_transcript(model, LONG, 3))
    clock = Clock(step_s, monkeypatch)
    clock.times(BatchGenerator, "_decode_step", monkeypatch)
    prompts = [(SHORT, 60), (OTHER, 60), (LONG, 3)]
    with Engine(model, prompt_concurrency=1) as engine:
        valve = Full(clock, most_rows=0)
        put_in(engine, valve)
        streams = submit_together(
            engine, [GenerationRequest(p, max_tokens=n) for p, n in prompts]
        )
        assert [collect(stream) for stream in streams] == truth
    tries = valve.beside
    steps = [t for t in clock.steps if tries[0] <= t <= tries[-1]]
    assert len(steps) > 20
    assert gaps(steps) == pytest.approx([step_s] * (len(steps) - 1))
    # Not behind every step, since a try costs time too: the first ones, which all
    # come before a row ends.
    pauses = gaps(tries[:6])
    assert len(pauses) == 5 and min(pauses) > STALL_SLEEP_S - 1e-9
    assert max(pauses) < STALL_SLEEP_S + 2 * step_s + 1e-9


@pytest.mark.parametrize("event", ["an answer ends", "an answer is cancelled", None])
def test_a_held_prompt_is_tried_at_once_when_a_row_leaves(event, monkeypatch):
    """The memory of the row may be what it waits for. With no such event the
    pause runs out first."""
    clock = Clock(0.01, monkeypatch)
    clock.times(BatchGenerator, "_decode_step", monkeypatch)
    valve = Full(clock)
    valve.gen = gen = BatchGenerator(
        tiny_hybrid(), prefill_valve=valve, prefill_batch_size=1, decode_share=0
    )
    ends = 5 if event == "an answer ends" else 100
    first, second = gen.insert([SHORT, OTHER], max_tokens=[100, ends])
    while len(gen._generation_batch) < 2:
        gen.next()
    gen.insert([LONG], max_tokens=[2])
    while not valve.beside:
        gen.next()
    gen.hold_prefill(10.0)
    held, left = clock.now, None
    for _ in range(40):
        _, responses = gen.next()
        if any(r.finish_reason for r in responses):
            left = clock.now
        if event == "an answer is cancelled" and left is None and clock.now > held:
            gen.remove([second])
            left = clock.now
    gen.close()
    tries = [t for t in valve.beside if t > held]
    if event is None:
        assert left is None and not tries
    else:
        assert tries and tries[0] <= left + clock.step_s + 1e-9


def test_the_regulator_gets_a_price_while_a_prompt_waits(monkeypatch):
    """A step longer than the pause: a try behind every one would leave none
    that follows its like, and drafts that lose would run on unmeasured."""
    model = tiny_qwen35()
    truth = plain_transcript(model, SHORT, 60)
    oracle = OracleProposer(lambda call: 0)
    engine = run_speculative(model, oracle, prompt_concurrency=1)
    clock = Clock(0.1, monkeypatch)
    for name in ("_step", "_cycle"):
        clock.times(SpeculativeGenerationBatch, name, monkeypatch)
    with engine:
        oracle.start({SHORT[-1]: [truth]})
        valve = Full(clock)
        put_in(engine, valve)
        regulator, priced = engine.speculator.regulator, []
        observe = regulator.observe_plain

        def observe_plain(width, seconds):
            if not valve.beside:
                regulator.plain_cost.clear()  # as at the end of a park
            observe(width, seconds)
            priced.append(regulator.plain_cost.get(width))

        regulator.observe_plain = observe_plain
        streams = submit_together(
            engine,
            [GenerationRequest(SHORT, max_tokens=60), GenerationRequest(LONG)],
        )
        assert collect(streams[0]) == truth
        streams[1].cancel()
    assert len(valve.beside) > 5
    assert priced[-1] == pytest.approx(0.1)


def test_nobody_is_looked_up_while_a_row_has_no_room(monkeypatch):
    """A prompt in the queue cannot join a row whose narrowest call does not fit, and
    each look into the prompt cache would hold up the answers."""
    clock = Clock(0.01, monkeypatch)
    clock.times(BatchGenerator, "_decode_step", monkeypatch)
    with Engine(tiny_hybrid(), prompt_concurrency=2) as engine:
        valve = Full(clock, most_rows=0)
        valve.most = 0
        put_in(engine, valve)
        fetch, looks = engine.prefix_store.fetch, []

        def looking(model, tokens):
            looks.append((clock.now, tokens))
            return fetch(model, tokens)

        engine.prefix_store.fetch = looking
        prompts = [(SHORT, 60), (LONG, 2), (OTHER, 2)]
        streams = submit_together(
            engine, [GenerationRequest(p, max_tokens=n) for p, n in prompts]
        )
        assert [len(collect(stream)) for stream in streams] == [60, 2, 2]
    tries = valve.beside
    assert len(tries) > 5
    held = [tokens for at, tokens in looks if tries[0] < at < tries[-1]]
    assert held == []


def test_a_prompt_is_looked_up_again_once_the_row_had_room(monkeypatch):
    """It can join the row while that is still read, not only when it is done."""
    clock = Clock(0.01, monkeypatch)
    clock.times(BatchGenerator, "_decode_step", monkeypatch)

    class FullForAWhile(Full):
        def width(self, wanted):
            if len(self.beside) == 5:
                self.most_rows = 9
            return super().width(wanted)

    with Engine(tiny_hybrid(), prompt_concurrency=2, prefill_slice=16) as engine:
        valve = FullForAWhile(clock, most_rows=0)
        valve.most = 0
        put_in(engine, valve)
        fetch, looks = engine.prefix_store.fetch, []

        def looking(model, tokens):
            looks.append((len(valve.gen._currently_processing), tokens))
            return fetch(model, tokens)

        engine.prefix_store.fetch = looking
        prompts = [(SHORT, 60), (LONG, 2), (OTHER, 2)]
        streams = submit_together(
            engine, [GenerationRequest(p, max_tokens=n) for p, n in prompts]
        )
        assert [len(collect(stream)) for stream in streams] == [60, 2, 2]
    assert len(valve.beside) == 5
    # Beside the long row, in the rounds after its first call.
    assert [rows for rows, tokens in looks if tokens == OTHER].count(1) > 1


def test_a_prompt_that_waits_alone_does_not_keep_the_worker_busy(monkeypatch):
    """With nothing to decode the worker sleeps between two tries, and after
    STALL_ROUNDS of them the prompt is refused."""
    clock = Clock(0.01, monkeypatch)
    clock.times(BatchGenerator, "_decode_step", monkeypatch)
    with Engine(tiny_hybrid(), prompt_cache_size=1, prompt_concurrency=1) as engine:
        valve = Full(clock)
        put_in(engine, valve)
        first, second = submit_together(
            engine, [GenerationRequest(p, max_tokens=20) for p in (SHORT, LONG)]
        )
        assert len(collect(first)) == 20
        with pytest.raises(ContextTooLong, match="does not fit in memory"):
            collect(second)
    # The first gives up the entry of the answer that ended.
    alone = valve.alone
    assert len(alone) == 1 + STALL_ROUNDS
    assert gaps(alone[1:]) == pytest.approx([STALL_SLEEP_S] * (STALL_ROUNDS - 1))
    assert clock.sleeps == alone[1:-1]


@pytest.mark.skipif(sys.platform != "darwin", reason="other systems have a file")
def test_the_free_memory_is_read_without_a_fork(monkeypatch):
    """A fork copies the memory map of this process, and the answers wait for it."""
    spawned, spawn = [], os.posix_spawn

    def posix_spawn(path, *args, **kwargs):
        spawned.append(path)
        return spawn(path, *args, **kwargs)

    monkeypatch.setattr(os, "posix_spawn", posix_spawn)
    assert free_memory() > 0 and len(spawned) == 1

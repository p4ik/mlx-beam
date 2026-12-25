"""What /health and /metrics count: every open request once, every token and
step once, and no counter that falls when the worker ends."""

import threading
import time

import pytest

from mlx_beam.api.metrics import render
from mlx_beam.engine import Engine, GenerationRequest, QueueFull
from tests.test_quantized_kv import tiny_llama
from tests.test_speculative import (
    OracleProposer,
    collect,
    plain_transcript,
    run_speculative,
    submit_together,
    tiny_qwen35,
)
from tests.test_valve import Told


def counters(health):
    """The counters of /metrics by name and labels."""
    values, kinds = {}, {}
    for line in render(health, "m").splitlines():
        if line.startswith("# TYPE"):
            _, _, name, kind = line.split()
            kinds[name] = kind
        elif not line.startswith("#"):
            key, value = line.rsplit(" ", 1)
            values[key] = float(value)
    # What is given under a name of vLLM has no TYPE.
    return {
        key: value
        for key, value in values.items()
        if kinds.get(key.split("{")[0], "counter") == "counter"
        and "_total" in key.split("{")[0]
    }


def after_every_round(engine, look):
    """`look(generator)` in the worker, after each round of the scheduler."""
    gen = engine._gen
    step = gen.next

    def looking():
        out = step()
        look(gen)
        return out

    gen.next = looking


def load_of(health):
    return health["in_flight"], health["queued"]


def idle_health(engine):
    """The first with no open request: the worker still has to take a row out
    when its last token is there already."""
    deadline = time.monotonic() + 60
    while load_of(health := engine.health()) != (0, 0):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return health


def test_a_request_that_waits_is_not_in_flight():
    """Two rows decode and one prompt is read at a time: in flight are the
    rows the generator holds, all others are queued, and none is both."""
    seen = []
    with Engine(tiny_llama(), decode_concurrency=2, prompt_concurrency=1) as engine:

        def look(gen):
            rows = {*gen._prompt_batch.uids, *gen._generation_batch.uids}
            # A row that finished in this round has its last token to deliver.
            ending = len(engine._live) - len(rows) - len(gen._unprocessed_sequences)
            load = len(rows) + ending, len(gen._unprocessed_sequences)
            seen.append((load, load_of(engine.health())))

        after_every_round(engine, look)
        requests = [GenerationRequest([3 + i, 7, 11], max_tokens=4) for i in range(5)]
        for stream in submit_together(engine, requests):
            collect(stream)
        health = idle_health(engine)
    assert all(real == told for real, told in seen)
    assert (1, 4) in [told for _, told in seen]
    assert max(running for _, (running, _) in seen) == 2
    lines = render(health, "m").splitlines()
    assert 'vllm:num_requests_running{model="m"} 0' in lines


def test_a_request_on_its_way_from_the_inbox_is_queued():
    """While the prompt cache is asked for it, it is neither in the inbox nor
    admitted: it counts as waiting, and against --max-queued."""
    asked, go_on = threading.Event(), threading.Event()
    model = tiny_llama()
    with Engine(
        model, max_queued=0, decode_concurrency=1, prompt_concurrency=1
    ) as engine:
        fetch = engine.prefix_store.fetch

        def slow(*args):
            asked.set()
            assert go_on.wait(60)
            return fetch(*args)

        engine.prefix_store.fetch = slow
        try:
            stream = engine.submit(GenerationRequest([3, 7, 11], max_tokens=4))
            assert asked.wait(60)
            load = load_of(engine.health())
            with pytest.raises(QueueFull):
                engine.submit(GenerationRequest([5, 9], max_tokens=4))
        finally:
            go_on.set()
        assert load == (0, 1)
        assert len(collect(stream)) == 4


def test_a_request_counts_at_the_moment_it_leaves_the_inbox():
    """A reader that comes in right then waits for the lock, and finds it."""
    seen = []
    engine = Engine(tiny_llama())
    reader = threading.Thread(target=lambda: seen.append(load_of(engine.health())))
    get, fetch = engine._inbox.get, engine.prefix_store.fetch

    def taken(*args, **kwargs):
        stream = get(*args, **kwargs)
        reader.start()
        # Without the lock it is done by now.
        reader.join(0.5)
        return stream

    def after_the_look(*args):
        reader.join(60)
        return fetch(*args)

    # Before the start: an idle worker may stand in `get` already.
    engine._inbox.get, engine.prefix_store.fetch = taken, after_the_look
    with engine:
        stream = engine.submit(GenerationRequest([3, 7, 11], max_tokens=2))
        assert len(collect(stream)) == 2
    assert seen == [(0, 1)]


def test_a_request_wakes_the_idle_worker():
    """However long it would wait else."""
    idle = threading.Event()
    with Engine(tiny_llama()) as engine:
        real = engine._next_request

        def patient(wait_s):
            if wait_s:
                idle.set()
            return real(600 * wait_s)

        engine._next_request = patient
        try:
            assert idle.wait(60)
            stream = engine.submit(GenerationRequest([3, 7, 11], max_tokens=1))
            assert stream.next_event(timeout=30).finish_reason == "length"
        finally:
            engine._next_request = real
            with engine._arrived:
                engine._arrived.notify()


def test_a_request_counts_once_while_its_draft_history_is_made():
    """The last part of its admission: it stands in the queue already."""
    seen = []

    class Looking(OracleProposer):
        def begin(self, uid, prompt_len, snapshot):
            if engine._ready.is_set():
                seen.append(load_of(engine.health()))

    engine = run_speculative(tiny_qwen35(), Looking(lambda call: 0))
    with engine:
        collect(engine.submit(GenerationRequest([3, 7, 11], max_tokens=2)))
    assert seen == [(0, 1)]


def test_a_request_whose_draft_history_fails_is_never_in_flight():
    seen = []

    class Failing(OracleProposer):
        def begin(self, uid, prompt_len, snapshot):
            if engine._ready.is_set():
                raise ValueError("no history for this row")

    engine = run_speculative(tiny_qwen35(), Failing(lambda call: 0))
    with engine:
        forget = engine._forget_row

        def forgetting(uid):
            forget(uid)
            seen.append(load_of(engine.health()))

        engine._forget_row = forgetting
        stream = engine.submit(GenerationRequest([3, 7, 11], max_tokens=2))
        with pytest.raises(ValueError, match="no history"):
            collect(stream)
        engine.stop()
    assert seen == [(0, 0)]


def test_a_prompt_that_starts_again_counts_once():
    """It goes back to the queue: in flight before, queued after, never both."""
    seen = []
    with Engine(tiny_llama(), prefill_slice=8, prompt_cache_size=0) as engine:

        def look(gen):
            if gen._prompt_batch.uids and not seen:
                seen.append(load_of(engine.health()))
                engine._read_again(gen, gen._prompt_batch.uids[0])
                seen.append(load_of(engine.health()))

        after_every_round(engine, look)
        stream = engine.submit(GenerationRequest(list(range(1, 41)), max_tokens=4))
        assert len(collect(stream)) == 4
    assert seen == [(1, 0), (0, 1)]


def test_a_prompt_that_is_looked_up_and_has_no_room_still_waits():
    """Beside a row that is read it asks the prompt cache in every round, and its
    cache does not fit. At each of these moments every request counts once."""
    seen, start = [], [3 + i % 50 for i in range(100)]
    with Engine(tiny_llama(), prefill_slice=16, prompt_concurrency=2) as engine:
        collect(engine.submit(GenerationRequest(start, max_tokens=2)))
        engine.prefill_valve = engine._gen.prefill_valve = Told(most=0)
        fetch = engine.prefix_store.fetch

        def looking(*args):
            seen.append(load_of(engine.health()))
            return fetch(*args)

        engine.prefix_store.fetch = looking
        requests = [
            GenerationRequest([61] * 200, max_tokens=2),
            GenerationRequest([*start, 60], max_tokens=2),
        ]
        answers = [collect(s) for s in submit_together(engine, requests)]
    assert [len(a) for a in answers] == [2, 2]
    # Both are asked at first; then the one that is left asks alone.
    assert seen[:2] == [(0, 2), (0, 2)]
    assert seen.count((1, 1)) > 5 and set(seen[2:]) <= {(1, 1), (0, 1)}


def test_requests_that_leave_together_are_never_in_flight_for_that():
    """The running one and four of the five that wait are cancelled at once, and
    then the worker dies: the one that waits is not counted as running."""
    seen = []
    engine = Engine(tiny_llama(), decode_concurrency=1, prompt_concurrency=1)
    with engine:
        gen = engine._gen
        step, remove = gen.next, gen.remove
        insert, hand_back = engine.prefix_store.insert, engine._hand_back_kernels
        state = {"rounds": 0}

        def note(where):
            seen.append((where, load_of(engine.health())))

        def stepping():
            state["rounds"] += 1
            if state["rounds"] == 4:
                for stream in streams[:5]:
                    stream.cancel()
            if state["rounds"] == 5:
                raise RuntimeError("the GPU is gone")
            return step()

        def removing(*args, **kwargs):
            out = remove(*args, **kwargs)
            note("removed")
            return out

        def inserting(*args, **kwargs):
            note("stored")
            return insert(*args, **kwargs)

        def ending():
            note("ended")
            hand_back()

        gen.next, gen.remove = stepping, removing
        engine.prefix_store.insert, engine._hand_back_kernels = inserting, ending
        requests = [GenerationRequest([3 + i, 7, 11], max_tokens=50) for i in range(6)]
        held = threading.Event()
        gen.next = lambda: held.wait(60) and stepping()
        streams = submit_together(engine, requests)
        held.set()
        assert [collect(s) for s in streams[1:5]] == [[]] * 4
        with pytest.raises(RuntimeError, match="the GPU is gone"):
            collect(streams[5])
        engine._thread.join(60)
    assert [where for where, _ in seen] == ["removed", "stored", "ended"]
    assert {load for _, load in seen} == {(0, 1)}


def test_a_cancelled_request_leaves_the_count():
    seen = []
    with Engine(tiny_llama(), decode_concurrency=1, prompt_concurrency=1) as engine:
        requests = [GenerationRequest([3 + i, 7, 11], max_tokens=6) for i in range(3)]

        def look(gen):
            if not seen:
                streams[2].cancel()
            seen.append(load_of(engine.health()))

        after_every_round(engine, look)
        held = threading.Event()
        inner = engine._gen.next

        def after_the_submit():
            assert held.wait(60)
            return inner()

        engine._gen.next = after_the_submit
        streams = submit_together(engine, requests)
        held.set()
        answers = [collect(s) for s in streams]
    assert [len(a) for a in answers] == [6, 6, 0]
    assert seen[0] == (1, 2) and seen[1] == (1, 1)


def test_a_cancelled_request_ends_also_when_the_worker_dies_over_it():
    """It is out of the count by then, so its end comes before the generator lets
    go of it."""

    def fail(*args, **kwargs):
        raise RuntimeError("the GPU is gone")

    with Engine(tiny_llama()) as engine:
        engine._gen.remove = fail

        def look(gen):
            for stream in engine._live.values():
                stream.cancel()

        after_every_round(engine, look)
        stream = engine.submit(GenerationRequest([3, 7, 11], max_tokens=40))
        engine._thread.join(60)
        assert not engine.alive
        while stream.next_event(timeout=10) is not None:
            pass


def test_no_counter_falls_when_the_worker_ends():
    """Neither at a stop nor at the death of the worker, those of a proposer
    included; what is only a state of the running worker goes."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13, 5]
    truth = plain_transcript(model, prompt, 12)
    for dies in (False, True):
        oracle = OracleProposer(lambda call: 2)
        engine = run_speculative(model, oracle)
        with engine:
            oracle.start(truth)
            collect(engine.submit(GenerationRequest(prompt, max_tokens=12)))
            engine.prefill_valve.stalled_calls = 3
            gen = engine._gen
            gen.starved_calls, gen.stalled_calls, gen.block_stalls = 4, 5, 6
            gen.parked_rows = 7
            before = engine.health()
            if dies:

                def fail():
                    raise RuntimeError("the GPU is gone")

                gen.next = fail
                with pytest.raises(RuntimeError, match="the GPU is gone"):
                    collect(engine.submit(GenerationRequest([5, 9], max_tokens=2)))
                engine._thread.join(60)
        after = engine.health()
        assert before["alive"] and not after["alive"]
        assert after["counters"] == before["counters"]
        for name in ("stalled_rounds", "block_stalled_rounds", "parked_rows"):
            assert after["prefill_valve"][name] == before["prefill_valve"][name] > 0
        was, now = counters(before), counters(after)
        assert was["mlx_beam_generation_tokens_total" + '{model="m"}'] > 12
        assert was["mlx_beam_speculative_cycles_total" + '{model="m"}'] > 0
        assert {key for key in was if now.get(key, -1) < was[key]} == set()
        assert "mlx_beam_speculative_depth" in render(before, "m")
        assert "mlx_beam_speculative_depth" not in render(after, "m")


def test_every_decode_step_is_a_cycle_or_a_plain_step():
    """Also where rows join and leave: no step counts twice, and no width that
    never decoded is named."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13, 5], [9, 7, 3]
    engine = run_speculative(model, OracleProposer(lambda call: 1))
    with engine:
        before = engine.health()
        engine.speculator.proposer.start([])
        lengths = (9, 5)
        requests = [
            GenerationRequest(p, max_tokens=n)
            for p, n in zip((a, b), lengths, strict=True)
        ]
        for stream in submit_together(engine, requests):
            collect(stream)
        after = engine.health()
    for health in (before, after):
        spec = health["speculative"]
        steps = spec["cycles"] + spec["plain_steps"]
        assert steps == health["counters"]["generation_steps"]
        widths = spec["by_width"].values()
        assert steps == sum(w["cycles"] + w["plain_steps"] for w in widths)
    made = (
        after["counters"]["generation_tokens"] - before["counters"]["generation_tokens"]
    )
    assert made == sum(lengths)

"""Prompts that wait: each goes on from what the prompt cache has as it comes in,
and holds nothing of it before."""

import time

import mlx.core as mx
import pytest

from mlx_beam.engine import Engine, GenerationRequest, KVPolicy
from mlx_beam.engine.core import DECODE_CONCURRENCY
from mlx_beam.engine.lookup import LookupProposer
from mlx_beam.engine.request import ImageSpan
from mlx_beam.engine.thinking import ReasoningLimits
from tests.test_engine import tiny_hybrid
from tests.test_model_classes import tiny
from tests.test_quantized_kv import tiny_llama
from tests.test_speculative import submit_together
from tests.test_valve import GIB, Told

SYSTEM = [2 + i * 7 % 60 for i in range(100)]


def chat(*said, max_tokens=6):
    """A chat behind the system block that all share."""
    n = len(SYSTEM)
    tokens = [*SYSTEM, *said]
    return GenerationRequest(
        tokens, max_tokens=max_tokens, boundaries=[n], system_end=n
    )


def answers(streams):
    return [[event.token for event in stream] for stream in streams]


def is_left_empty(*held):
    """The worker lets go of a request a moment after its stream has ended."""
    ends = time.monotonic() + 5
    while any(held) and time.monotonic() < ends:
        time.sleep(0.001)
    return not any(held)


def watched(engine, look):
    """`look` runs in the worker before each round of the scheduler."""
    generator = engine._gen
    next_round = generator.next

    def looked():
        look(generator)
        return next_round()

    generator.next = looked


@pytest.mark.parametrize(
    "build, policy",
    [
        (tiny_llama, None),
        (tiny_llama, KVPolicy(bits=8, group_size=32)),
        (tiny_hybrid, None),
        (lambda: tiny("gpt_oss"), None),
    ],
    ids=["plain", "quantized", "recurrent", "window"],
)
def test_a_shared_system_prompt_is_read_once_for_each_slot(build, policy):
    """The ones that come in before any answer has ended find nothing. All the
    others start from the system block, with the answer of a run alone from there."""
    model = build()
    requests = [chat(i + 2, 9, i + 30) for i in range(24)]
    # The last token of each prompt is read by its first step.
    whole = sum(len(request.tokens) - 1 for request in requests)
    alone = {}
    for size in (0, 16):
        with Engine(model, kv_policy=policy, prompt_cache_size=size) as engine:
            list(engine.submit(chat(60)))
            alone[size > 0] = [answers([engine.submit(r)])[0] for r in requests]
    if policy is None:
        # The codes of a quantized cache are read back with a loss.
        assert alone[True] == alone[False]
    for slots in (1, 3, DECODE_CONCURRENCY):
        with Engine(model, kv_policy=policy, decode_concurrency=slots) as engine:
            read = engine._gen._counters.prompt_tokens
            streams = submit_together(engine, requests)
            out = answers(streams)
            read = engine._gen._counters.prompt_tokens - read
            counts = engine.health()["prompt_cache"]
        cached = [stream.prompt_cached for stream in streams]
        assert out == [alone[n > 0][i] for i, n in enumerate(cached)]
        assert cached.count(0) <= slots and set(cached) == {0, len(SYSTEM)}
        assert read == whole - sum(cached)
        assert counts["lookups"] == len(requests)
        assert counts["hits"] == len(requests) - cached.count(0)
        assert counts["tokens_restored"] == sum(cached)


def test_an_entry_that_goes_while_prompts_wait_for_it_gives_its_memory_back():
    """They are read from their start then, with the same answers."""
    model, freed = tiny_llama(), []
    waiting = [chat(5), chat(6, 7)]
    with Engine(model, decode_concurrency=1) as engine:
        cached = answers([engine.submit(chat(7, 9)), *map(engine.submit, waiting)])
        store = engine.prefix_store

        def evict(generator):
            if len(generator._generation_batch) and not freed:
                assert len(generator._unprocessed_sequences) == len(waiting)
                held, entries = mx.get_active_memory(), store.nbytes
                while store.evict_one():
                    pass
                freed.append((held - mx.get_active_memory(), entries))

        watched(engine, evict)
        first = GenerationRequest([60, 61, 62], max_tokens=8)
        streams = submit_together(engine, [first, *waiting])
        assert answers(streams)[1:] == cached[1:]
    [(gone, entries)] = freed
    assert gone >= entries > 0


@pytest.mark.parametrize("build", [tiny_llama, tiny_hybrid])
def test_answers_do_not_push_out_what_the_queue_goes_on_from(build):
    """Follow-ups wait behind new chats, whose answers go into the prompt cache as
    well. Every follow-up finds its conversation, and the limit holds."""
    talks = [[60 - i] * 20 for i in range(6)]
    with Engine(build(), decode_concurrency=1, prompt_cache_size=8) as engine:
        said = [answers([engine.submit(GenerationRequest(t, 2))])[0] for t in talks]
        most = []
        watched(engine, lambda _: most.append(len(engine.prefix_store)))
        new = [GenerationRequest([i + 2] * 9, max_tokens=2) for i in range(6)]
        follow_ups = [
            GenerationRequest([*talk, *out, 7, 8], max_tokens=2)
            for talk, out in zip(talks, said, strict=True)
        ]
        streams = submit_together(engine, [*new, *follow_ups])
        answers(streams)
    assert [stream.prompt_cached for stream in streams] == [0] * 6 + [22] * 6
    assert max(most) <= 8


@pytest.mark.parametrize("slots", [1, 3])
@pytest.mark.parametrize("build", [tiny_llama, tiny_hybrid])
def test_a_turn_leaves_the_entry_that_a_waiting_prompt_goes_on_from(build, slots):
    """The first turn that comes in drops the reasoning of the answer before it. One
    behind it has the answer word for word and finds all of it."""
    asked, frame = [*SYSTEM, 5, 6, 7], [61, 62, 63]

    def turn(tokens):
        n = len(tokens)
        return GenerationRequest(
            [*tokens, *frame],
            max_tokens=6,
            boundaries=[n],
            resume_at=n,
            follows_answer=len(tokens) > len(asked),
        )

    with Engine(build(), decode_concurrency=slots) as engine:
        said = answers([engine.submit(turn(asked))])[0]
        whole = [*asked, *frame, *said]
        dropped = [
            turn([*asked, *frame[:2], 60, *said[3:], 8, 9 + n]) for n in range(3)
        ]
        streams = submit_together(engine, [*dropped, turn([*whole, 8, 9])])
        out = answers(streams)
        assert streams[-1].prompt_cached == len(whole)
        assert all(s.prompt_cached >= len(asked) for s in streams[:-1])
        kept = [key for key, _ in engine.prefix_store.entries()]
    # The entry they started from has gone, each of the four has its own.
    assert whole not in kept and len(kept) == 4 and len(out) == 4


def test_a_prompt_without_room_holds_and_counts_nothing_until_it_comes_in():
    """It has a slot, but its cache does not fit beside the row that is read."""
    seen = []
    with Engine(tiny_llama(), prefill_slice=16, prompt_concurrency=2) as engine:
        list(engine.submit(chat(7, 9)))
        engine.prefill_valve = engine._gen.prefill_valve = Told(most=0)
        counts = engine.prefix_store.describe

        def look(generator):
            waiting = generator._unprocessed_sequences
            if waiting and len(generator._prompt_batch):
                held = sum(cache.nbytes for seq in waiting for cache in seq[3])
                seen.append((held, counts()["lookups"], counts()["hits"]))

        watched(engine, look)
        long = GenerationRequest([61] * 200, max_tokens=2)
        first, second = submit_together(engine, [long, chat(5)])
        assert [len(out) for out in answers([first, second])] == [2, 6]
        assert counts()["lookups"] == 3 and counts()["hits"] == 1
    assert second.prompt_cached == len(SYSTEM)
    # The first request of the test and the long one have been looked up.
    assert len(seen) > 5 and set(seen) == {(0, 2, 0)}


def test_a_prompt_that_starts_again_asks_the_prompt_cache_again():
    """Two rows have no room beside each other, and the prompt cache is emptied for
    them. The one that goes back to the queue has nothing of it there."""
    model = tiny_llama()
    prompts = [chat(*range(2, 32), max_tokens=2), chat(*range(32, 42), max_tokens=2)]
    with Engine(model, prompt_cache_size=0) as cold:
        alone = answers([cold.submit(prompt) for prompt in prompts])

    class ForOne(Told):
        def width(self, wanted):
            rows = gen._currently_processing
            return None if len(rows) > 1 and rows[-1][1] else wanted

    with Engine(model, prefill_slice=8, prompt_concurrency=2) as engine:
        list(engine.submit(chat(60)))
        gen, start_of, read_again = engine._gen, engine._start_of, engine._read_again
        engine.prefill_valve = gen.prefill_valve = ForOne()
        looks, waiting = [], []

        def looking(uid):
            start = start_of(uid)
            looks.append((engine._live[uid].request, len(start.tokens)))
            return start

        def going_back(gen, uid):
            request = engine._live[uid].request
            read_again(gen, uid)
            for new, _, _, cache, *_ in gen._unprocessed_sequences:
                if engine._live[new].request is request:
                    waiting.append((request, cache, new in engine._bookkeeping))

        gen.start_of, engine._read_again = looking, going_back
        streams = submit_together(engine, prompts)
        assert answers(streams) == alone
    [(request, cache, is_kept)] = waiting
    assert cache == [] and not is_kept
    [stream] = [stream for stream in streams if stream.request is request]
    covered = [n for asked, n in looks if asked is request]
    assert len(covered) > 1 and covered[0] == len(SYSTEM)
    assert stream.prompt_cached == covered[-1]


def test_a_cancelled_prompt_that_waited_leaves_nothing():
    with Engine(tiny_hybrid(), decode_concurrency=1) as engine:
        list(engine.submit(chat(7, 9)))
        list(engine.submit(GenerationRequest([3, 4, 5], max_tokens=2)))
        store = engine.prefix_store
        before, order = store.describe(), [key for key, _ in store.entries()]

        def cancel(generator):
            queue = generator._unprocessed_sequences
            if queue and len(generator._generation_batch):
                engine._live[queue[0][0]].cancel()

        watched(engine, cancel)
        first = GenerationRequest([60, 61, 62], max_tokens=8)
        running, waiting = submit_together(engine, [first, chat(5)])
        assert list(waiting) == [] and waiting.prompt_cached == 0
        assert len(list(running)) == 8
        after = store.describe()
        kept = [key for key, _ in store.entries() if key in order]
        assert is_left_empty(
            engine._live, engine._bookkeeping, engine._stride, engine._spec_coupling
        )
        assert not engine._gen._unprocessed_sequences
    # The running one was looked up, and nothing was found for it.
    assert after["lookups"] == before["lookups"] + 1
    assert after["hits"] == before["hits"] and kept == order


@pytest.mark.parametrize("most", [0, GIB], ids=["no room for two", "room"])
@pytest.mark.parametrize("slots", [1, 2, 3])
def test_prompts_come_in_in_their_order_whatever_the_prompt_cache_has(slots, most):
    came = []
    with Engine(
        tiny_hybrid(), decode_concurrency=slots, prompt_concurrency=slots
    ) as engine:
        list(engine.submit(chat(7, 9)))
        engine.prefill_valve = engine._gen.prefill_valve = Told(most)
        make_batch = engine._gen._make_batch

        def noted(n):
            batch = make_batch(n)
            came.extend(batch.uids)
            return batch

        engine._gen._make_batch = noted
        others = [GenerationRequest([60 - i] * 9, max_tokens=3) for i in range(3)]
        requests = [others[0], chat(5), others[1], chat(6), chat(8), others[2]]
        streams = submit_together(engine, requests)
        assert all(len(out) in (3, 6) for out in answers(streams))
    assert len(came) == len(requests) and came == sorted(came)
    assert [bool(stream.prompt_cached) for stream in streams] == [
        len(request.tokens) > 100 for request in requests
    ]


@pytest.mark.parametrize("broken", ["image", "token", "boundary"])
def test_a_request_that_is_broken_ends_alone(broken):
    """Made in Python, past the checks of the API. The queue is asked for its key as
    an entry goes, and its prompt is cut as it comes in."""
    with Engine(tiny_llama(), decode_concurrency=1) as engine:
        bad = chat(5, 6, 7)
        if broken == "image":
            features = mx.zeros((2, engine.model.args.hidden_size))
            bad.spans = [ImageSpan(2, 4, features, "no digest")]
        elif broken == "token":
            engine.vocab_size = None
            bad.tokens[len(SYSTEM)] = [5]
        else:
            # Behind all that the prompt cache can have of it.
            bad.boundaries = [len(SYSTEM) + 1.5]
        gone = []

        def evict(generator):
            if len(generator._generation_batch):
                gone.append(engine.prefix_store.evict_one())

        list(engine.submit(chat(7, 9)))
        watched(engine, evict)
        before, ends, behind = submit_together(engine, [chat(4), bad, chat(6)])
        assert len(list(before)) == 6
        with pytest.raises((TypeError, ValueError)):
            list(ends)
        assert len(list(behind)) == 6 and engine.alive
        assert True in gone and is_left_empty(engine._live, engine._bookkeeping)


@pytest.mark.parametrize("fails", ["fetch", "begin"])
def test_a_prompt_that_cannot_start_ends_alone(fails):
    """Its request gets the error, those before and behind it their answers."""
    engine = Engine(tiny_llama(), proposer=LookupProposer(), decode_concurrency=1)
    with engine:
        owner = {
            "fetch": engine.prefix_store,
            "begin": engine.speculator.proposer,
        }[fails]
        start = getattr(owner, fails)

        def refuses(*args, **kwargs):
            tokens = kwargs.get("tokens", args[1])
            if tokens[-1] == 5:
                raise ValueError("no start")
            return start(*args, **kwargs)

        setattr(owner, fails, refuses)
        counters = engine._gen._counters
        written = counters.generation_tokens
        requests = [chat(4), chat(5), chat(6)]
        limits = ReasoningLimits(start=(61,), end=(62,), close=(62,), max_tokens=4)
        hidden = engine.model.args.hidden_size
        for request in requests:
            request.reasoning = limits
            request.spans = [ImageSpan(2, 4, mx.zeros((2, hidden)), "ab" * 32)]
        before, bad, behind = submit_together(engine, requests)
        assert len(list(before)) == 6
        with pytest.raises(ValueError, match="no start"):
            list(bad)
        assert len(list(behind)) == 6 and engine.alive
        assert is_left_empty(
            engine._live,
            engine._bookkeeping,
            engine._budgets,
            engine._spans,
            engine._spec_coupling,
            engine.speculator.proposer._rows,
        )
        # Nothing was written for the one in between.
        assert counters.generation_tokens - written == 12

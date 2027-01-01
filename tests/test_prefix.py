"""Prefix store with recurrent-state checkpoints, on tiny models.

The acceptance: a hybrid that resumes from a checkpoint decodes the same
tokens as a cold run, and the store never hands out a state it cannot vouch
for."""

import gc
import json
import logging
import random
import sys
import time

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.generate import _cache_arrays
from mlx_beam._vendor.mlx_lm.models import falcon_h1, gemma4_text, gpt_oss, qwen3_next
from mlx_beam._vendor.mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    ChunkedKVCache,
    KVCache,
    RotatingKVCache,
)
from mlx_beam.api import chat, completions, messages, responses, roles
from mlx_beam.engine import Engine, GenerationRequest, KVPolicy, persist
from mlx_beam.engine import prefix as prefix_module
from mlx_beam.engine.kv_batch import MergeableQuantizedKVCache
from mlx_beam.engine.persist import (
    CorruptEntry,
    IncompatibleEntry,
    read_entry,
    write_entry,
)
from mlx_beam.engine.prefix import (
    HEAD,
    Entry,
    Origin,
    PrefixStore,
    Turn,
    _snapshot_bytes,
    cut_back,
    window_layers,
)
from mlx_beam.engine.request import SamplingParams
from tests.stub_tokenizer import THINK_END, THINK_START, StubTokenizer
from tests.test_engine import (
    GEMMA4_SHARED,
    IDENTITY,
    _tiny,
    assert_same_entry,
    assert_same_state,
    fake_clock,
    manifest,
    the_namespace,
    tiny_hybrid,
    tiny_hybrid_q,
    wait_loaded,
)
from tests.test_model_classes import CLASSES, SYSTEM, A, B, plain, tiny
from tests.test_quantized_kv import tiny_llama
from tests.test_recurrent_kernels import FAMILIES
from tests.test_speculative import submit_together
from tests.test_vendor_mlx_lm import TINY_HYBRID


def run(engine, tokens, max_tokens=4, boundaries=(), system_end=None):
    stream = engine.submit(
        GenerationRequest(
            list(tokens),
            max_tokens=max_tokens,
            boundaries=boundaries,
            system_end=system_end,
        )
    )
    out = [e.token for e in stream]
    return out, stream.prompt_cached


def test_plain_model_cuts_anywhere():
    store = PrefixStore()
    caches = [KVCache()]
    k = mx.zeros((1, 1, 10, 8))
    caches[0].update_and_fetch(k, k)
    store.insert("m", list(range(10)), caches)
    hit = store.fetch("m", list(range(6)) + [99])
    assert hit is not None and hit.kind == "longer" and hit.covered == 6
    assert hit.cache[0].offset == 6
    hit = store.fetch("m", list(range(10)))  # exact: one token stays
    assert hit.covered == 9
    hit = store.fetch("m", list(range(12)))  # shorter: whole entry
    assert hit.kind == "shorter" and hit.covered == 10
    miss = store.fetch("m", [42, 43])
    assert miss is None and store.describe()["lookups"] == 0
    # A lookup counts once a prompt starts from it.
    for start in (hit, miss):
        store.took("m", start)
    counts = store.describe()
    assert counts["lookups"] == 2 and counts["hits"] == 1
    assert counts["tokens_found"] == counts["tokens_restored"] == 10


@pytest.mark.parametrize("starts", [False, True])
def test_an_entry_a_prompt_starts_from_goes_after_the_others(starts):
    """A lookup for a prompt that waits on leaves the order as it is."""
    store = PrefixStore(max_entries=2)
    for first in (1, 2):
        store.insert("m", [first] * 4, kv_of(4))
    hit = store.fetch("m", [1] * 4 + [9])
    if starts:
        store.took("m", hit)
    store.insert("m", [3] * 4, kv_of(4))
    assert [key[0] for key, _ in store.entries()] == [3, 1 if starts else 2]


def queued(store, *prompts):
    """The prompts wait in this order."""
    store.queue = lambda: [(tuple(p), "m", p) for p in prompts]


def test_what_the_queue_starts_from_is_evicted_last():
    """First what no prompt needs, by its last use; then what is needed last. Short
    of memory all of it goes."""
    store = PrefixStore()
    talks = [[n] * 4 for n in range(6)]
    for talk in talks:
        store.insert("m", talk, kv_of(4))
    queued(store, talks[1] + [9], talks[4] + [9], talks[0] + [9], talks[1] + [8])
    gone = []
    while store.evict_one():
        left = [key for key, _ in store.entries()]
        gone += [talk[0] for talk in talks if talk not in left and talk[0] not in gone]
    assert gone == [2, 3, 5, 0, 4, 1] and store.nbytes == 0


def test_an_entry_that_the_queue_needs_stays_within_the_limits_only():
    """A new entry gives way where every other one is needed."""
    store = PrefixStore(max_entries=3, max_bytes=16 << 10)
    talks = [[n] * 4 for n in range(5)]
    for talk in talks[:3]:
        store.insert("m", talk, kv_of(4))
    queued(store, *(talk + [9] for talk in talks[:3]))
    store.insert("m", talks[3], kv_of(4))
    assert {key[0] for key, _ in store.entries()} == {0, 1, 2}
    # 6 KiB of a conversation that goes on: 14 of 16 with the others.
    store.insert("m", talks[0] + [9, 9], kv_of(6))
    assert len(store) == 3 and store.nbytes == 14 << 10
    # 10 more do not fit beside them: the one goes that is needed last, and its turn.
    store.insert("m", [7] * 4, kv_of(4), cache_type="system")
    assert len(store) <= 3 and store.nbytes <= 16 << 10


def test_a_system_entry_that_the_queue_needs_stays_when_a_talk_goes_on_from_it():
    store = PrefixStore()
    system, talk = [1, 2, 3, 4], [1, 2, 3, 4, 5, 6]
    store.insert("m", system, kv_of(4), cache_type="system")
    store.insert("m", talk, kv_of(6))
    queued(store, system + [9], talk + [7])
    assert store.evict_one()
    assert [key for key, _ in store.entries()] == [system]


def test_an_eviction_looks_up_only_whom_it_concerns():
    """Thirty prompts wait behind one system prompt, each with a talk of its own."""
    store = PrefixStore(max_entries=30)
    system = [1, 2, 3, 4]
    best, searches = store._best, []
    store._best = lambda *a: searches.append(a) or best(*a)
    talks = [system + [n] * 4 for n in range(10, 70)]
    queued(store, *(talk + [9] for talk in talks[:30]))
    for talk in talks[:30]:
        store.insert("m", talk, kv_of(8))
    assert not searches
    # Longer than what the prompts share with their own talks.
    store.insert("m", talks[30] * 2, kv_of(16))
    assert len(searches) == 30
    for talk in talks[31:]:
        store.insert("m", talk * 2, kv_of(16))
    # The new talks went again, which concerns nobody in the queue.
    assert len(searches) == 30 and len(store) == 30


class Token(int):
    """Counts how often two of them are compared that are not the same object."""

    compared = 0
    __hash__ = int.__hash__

    def __eq__(self, other):
        Token.compared += 1
        return int(self) == int(other)


def test_a_long_start_that_all_share_is_not_compared_for_each_that_waits():
    """Neither when an entry comes and another goes, nor when a talk goes on."""

    def talk(*own):
        return [Token(n) for n in (*range(500), *own)]

    def compared(waiting):
        store = PrefixStore(max_entries=4)
        for n in range(4):
            store.insert("m", talk(600 + n, 1), kv_of(502))
        queued(store, *(talk(700 + n, 1) for n in range(waiting)))
        store.insert("m", talk(610, 1), kv_of(502))
        Token.compared = 0
        store.insert("m", talk(611, 1), kv_of(502))
        for key in [key for key, _ in store.entries()]:
            store.insert("m", talk(*key[500:], 2), kv_of(503))
        store.insert("m", talk(612, 1, 2), kv_of(503))
        return Token.compared

    few, many = compared(5), compared(45)
    assert many - few < 500, f"{many - few} more comparisons for 40 more prompts"


@pytest.mark.parametrize("last", [[7], [7, 7, 7], [7, 7, 7, 7]])
def test_the_queue_needs_the_entry_that_a_search_finds(last):
    """A new entry on a branch of its own shares as much with the prompt as the one it
    needs. The shorter of the two is found, of equals the new one, and it stays; here
    it saves the state at the third token."""
    store = PrefixStore(max_entries=1)
    prompt = [1, 2, 3, 9]
    old, new = [1, 2, 3, 8, 8, 8], [1, 2, 3, *last]
    queued(store, prompt, prompt + [9])
    store.insert("m", old, _hybrid_caches(6), {2: _snap(2.0)})
    assert list(store._needed().values()) == [0]
    best, searches = store._best, []
    store._best = lambda *a: searches.append(a) or best(*a)
    store.insert("m", new, _hybrid_caches(len(new)), {3: _snap(3.0)})
    is_found = len(new) <= len(old)
    assert [key for key, _ in store.entries()] == [new if is_found else old]
    assert store.fetch("m", prompt).covered == (3 if is_found else 2)
    # What is known of the prompts told it, without another search.
    assert len(searches) == 1


def test_the_queue_does_not_need_a_new_entry_that_cannot_be_cut_back():
    """A search finds that one, which has no restore point, and nothing behind it."""
    store, prompt = PrefixStore(), [1, 2, 3, 9]
    queued(store, prompt)
    store.insert("m", [1, 2, 3, 8, 8, 8], _hybrid_caches(6), {2: _snap(2.0)})
    assert len(store._needed()) == 1
    store.insert("m", [1, 2, 3, 7], _hybrid_caches(4))
    assert store.fetch("m", prompt) is None and store._needed() == {}


def test_an_empty_store_asks_nothing_of_the_queue():
    """Short of memory it is asked for an entry again and again."""
    store = PrefixStore()
    store.queue = lambda: pytest.fail("the queue was read")
    assert not store.evict_one()


def test_a_surplus_system_entry_goes_that_the_queue_can_spare():
    """Not the one used longest ago, which a new chat waits for."""
    store = PrefixStore(max_entries=8)
    assert store.system_cap == 2
    systems = [[n] * 4 for n in range(3)]
    queued(store, systems[0] + [9])
    for system in systems:
        store.insert("m", system, kv_of(4), cache_type="system")
    assert {key[0] for key, _ in store.entries()} == {0, 2}


@pytest.mark.parametrize("more", [[7, 7], []], ids=["goes on", "comes again"])
def test_a_talk_that_goes_on_takes_over_the_prompts_of_its_last_turn(more):
    """Nobody is looked up again, though all share more with it than with others. So
    it is when the same prompt gets the same answer."""
    store = PrefixStore(max_entries=2)
    talk = [1, 2, 3, 4, 5, 6]
    best, searches = store._best, []
    store._best = lambda *a: searches.append(a) or best(*a)
    store.insert("m", talk, kv_of(6))
    store.insert("m", [8, 8], kv_of(2))
    queued(store, *([1, 2, 3, 4, n] for n in range(20, 30)))
    store.insert("m", [9, 9], kv_of(2))
    assert len(searches) == 10
    store.insert("m", talk + more, kv_of(6 + len(more)))
    store.insert("m", [7, 7], kv_of(2))
    assert len(searches) == 10
    assert talk + more in [key for key, _ in store.entries()]


def test_a_talk_that_comes_again_without_a_restore_point_leaves_its_prompts():
    """They start from the system block then, and that stays for them."""
    store = PrefixStore()
    system, talk = list(range(4)), [*range(6), 50, 51]
    store.insert("m", system, _hybrid_caches(4), cache_type="system")
    store.insert("m", talk, _hybrid_caches(8), {5: _snap(5.0)})
    prompt = [*range(6), 60, 61]
    queued(store, prompt)
    assert list(store._needed()) == [id(key) for key, _ in store.entries()][1:]
    store.insert("m", list(talk), _hybrid_caches(8))
    assert store.evict_one()
    assert [key for key, _ in store.entries()] == [system]
    assert store.fetch("m", prompt).covered == 4


def test_a_prompt_needs_the_entry_it_can_be_cut_back_to():
    """The longest one is of no use to it: a state has no restore point there."""
    store = PrefixStore()
    store.insert("m", list(range(4)), _hybrid_caches(4), cache_type="system")
    store.insert("m", [*range(6), 50, 51], _hybrid_caches(8))
    prompt = [*range(6), 60, 61]
    queued(store, prompt)
    assert store.fetch("m", prompt).covered == 4
    assert store.evict_one() and store.fetch("m", prompt).covered == 4


@pytest.mark.parametrize("is_hybrid", [False, True])
def test_the_queue_is_known_without_a_search_for_all_at_each_eviction(is_hybrid):
    """Random talks that come, wait, go on and part: what is remembered of a prompt
    is what a search finds, and few are searched for."""
    rng = random.Random(1)
    store = PrefixStore(max_entries=8)
    best, searches = store._best, []
    store._best = lambda *a: searches.append(a) or best(*a)
    waiting, came, known = [], 0, [[1]]
    store.queue = lambda: waiting
    for _ in range(600):
        action = rng.choice(["ask", "ask", "answer", "evict"])
        start = rng.choice(known[-12:])
        key = start[: rng.randint(1, len(start))] + rng.choices(range(3), k=3)
        if action == "ask" and len(waiting) < 20:
            came += 1
            waiting.append((came, "m", key))
        elif action == "answer":
            if waiting:
                key = waiting.pop(0)[2] + rng.choices(range(3), k=2)
            known.append(key)
            make = _hybrid_caches if is_hybrid else kv_of
            points = {n: _snap(1.0) for n in (len(key) // 2,) if n and is_hybrid}
            store.insert("m", key, make(len(key)), points)
        elif action == "evict":
            store.evict_one()
        assert len(store) <= 8
        asked = len(searches)
        needed = store._needed()
        del searches[asked:]
        store._needs, kept = {}, store._needs
        for number, _, tokens in waiting:
            found = best("m", tokens)
            assert kept[number].shared == (found[2] if found else 0)
            assert found is None or id(kept[number].key) in needed
        store._needs = kept
    assert len(searches) < 3 * came


def test_hybrid_needs_a_checkpoint():
    model = tiny_hybrid()
    with Engine(model) as engine:
        prompt = list(range(1, 21))
        cold, cached = run(engine, prompt)
        assert cached == 0
        # Stored with one checkpoint, before the prompt's last token: a
        # strict prefix cannot be served, a longer prompt continues from
        # there, and the same prompt again has one token left to prefill.
        assert engine.prefix_store.describe()["entries"] == 1
        _, cached = run(engine, prompt[:10] + [50, 51])
        assert cached == 0
        out, cached = run(engine, prompt + [60, 61])
        assert cached == 19
        again, cached = run(engine, prompt)
        assert cached == 19 and again == cold


def test_hybrid_resumes_from_boundary_exactly():
    model = tiny_hybrid()
    prompt = list(range(1, 25))
    # Cold references for the two prompts that share the first 12 tokens.
    with Engine(model) as engine:
        ref_a, _ = run(engine, prompt, boundaries=[12])
    with Engine(model) as engine:
        ref_b, _ = run(engine, prompt[:12] + [40, 41, 42], boundaries=[12])
    with Engine(model) as engine:
        out_a, _ = run(engine, prompt, boundaries=[12])
        assert out_a == ref_a
        store = engine.prefix_store
        entry = store._trie.get(engine.model_key, prompt + out_a)
        assert sorted(entry.checkpoints) == [12, 23]
        out_b, cached = run(engine, prompt[:12] + [40, 41, 42], boundaries=[12])
        assert cached == 12 and out_b == ref_b
        d = store.describe()
        assert d["tokens_restored"] == 12 and d["tokens_found"] >= 12


def test_cut_back_refuses_without_checkpoint():
    from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache

    rec = ArraysCache(2)
    rec.cache = [mx.zeros((1, 4)), mx.ones((1, 4))]
    kv = KVCache()
    k = mx.zeros((1, 1, 10, 8))
    kv.update_and_fetch(k, k)
    assert cut_back([kv, rec], 10, 5, {}) == -1
    snap = {1: [mx.full((1, 4), 7.0), None]}
    assert cut_back([kv, rec], 10, 5, {3: snap}) == 3
    assert kv.offset == 3 and rec.cache[0].tolist() == [[7.0] * 4]


def test_llama_conversation_collapses_to_one_entry():
    model = tiny_llama()
    with Engine(model, prompt_cache_size=4) as engine:
        turn1 = [2, 6, 1, 2, 7]
        out1, _ = run(engine, turn1, 3)
        turn2 = turn1 + out1 + [6, 3, 7]
        out2, cached = run(engine, turn2, 3)
        assert cached == len(turn1) + len(out1)
        assert engine.prefix_store.describe()["entries"] == 1


# What a template writes to open the turn of the model. The history has the first.
FRAME = [61, 62, 63]
KINDS = {
    "plain": tiny_llama,
    "recurrent": tiny_hybrid,
    "window": lambda: tiny("gpt_oss"),
}


def ask(engine, asked, after="user", max_tokens=6, question=None, follows=False):
    """One request of a chat: its prompt, the answer and what the cache covered.
    `question`: for a step of a loop of tools, where the question before it ends."""
    at = len(asked)
    stream = engine.submit(
        GenerationRequest(
            [*asked, *FRAME],
            max_tokens=max_tokens,
            boundaries=[question or at],
            resume_at=at if after == "user" else None,
            answer_start=at,
            follows_answer=follows,
        )
    )
    return [*asked, *FRAME], [e.token for e in stream], stream.prompt_cached


# How much of the frame the history leaves out, of an answer without its thoughts.
LEFT_OUT = {"user": 2, "tool": 1, "tool, without the frame": 3}


def without_thoughts(prompt, answer, after="user"):
    """The turn as the next prompt has it: of the frame only what the history keeps,
    of the answer only its end."""
    return [*prompt[: -LEFT_OUT[after]], 60, *answer[3:]]


def conversations(engine):
    return engine.prefix_store.describe()["by_type"]["assistant"]


@pytest.mark.parametrize("after", LEFT_OUT)
@pytest.mark.parametrize("kind", KINDS)
def test_a_conversation_whose_reasoning_drops_out_keeps_one_entry(kind, after):
    """After a user message as in a loop of tools, with the answers of a cold run.
    Each turn starts where the last one is as the history has it."""
    model = KINDS[kind]()
    with Engine(model) as engine:
        history, starts = [1 + i % 50 for i in range(30)], 0
        for turn in range(4):
            asked = [*history, 7 + turn, 8, 9]
            follows = after == "user" and turn > 0
            prompt, answer, cached = ask(engine, asked, after, follows=follows)
            assert (conversations(engine), cached) == (1, starts), turn
            with Engine(model, prompt_cache_size=1) as cold:
                assert ask(cold, asked, after)[1] == answer
            history = without_thoughts(prompt, answer, after)
            # A layer with a state goes back to a point it was kept at.
            has_state = after == "user" and kind != "plain"
            starts = len(prompt) - (3 if has_state else LEFT_OUT[after])


def step(engine, before, result, question):
    """The next step of a loop of tools, with all that was thought in it."""
    prompt, answer, _ = before
    return ask(engine, [*prompt, *answer, *result], "tool", question=question)


def looped(asked, steps):
    """A loop as the prompt has it once the next question came: each answer without
    its thoughts, with the result behind it."""
    told = [*asked, FRAME[0], 60]
    for (_, answer, _), result in steps:
        told += [*answer[3:], *result]
    return told


@pytest.mark.parametrize("kind", KINDS)
def test_the_next_question_takes_the_place_of_a_loop_of_tools(kind):
    """It parts from the loop in its first answer, far before the last one. The answers
    are those of a cold run."""
    model = KINDS[kind]()
    with Engine(model) as engine:
        history, starts = [1 + i % 50 for i in range(30)], 0
        for turn in range(3):
            asked, results = [*history, 7 + turn, 8, 9], ([40, 41], [42, 43], [])
            last, steps = ask(engine, asked, follows=turn > 0), []
            assert (conversations(engine), last[2]) == (1, starts), turn
            with Engine(model, prompt_cache_size=1) as cold:
                assert ask(cold, asked)[1] == last[1]
            for result in results:
                steps.append((last, result))
                if result:
                    last = step(engine, last, result, len(asked))
                    assert conversations(engine) == 1
            history = looped(asked, steps)
            starts = len(asked) + (kind == "plain")


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_a_question_in_the_middle_of_a_loop_leaves_the_loop(kind, steps):
    """Subagents with the history of an agent ask their own questions while it waits
    for them, as early as after its first call. It goes on with all that it thought."""
    with Engine(KINDS[kind]()) as engine:
        asked = [1 + i % 50 for i in range(30)]
        last, told = ask(engine, asked), []
        for n in range(steps):
            told.append((last, [40 + n, 41]))
            if n + 1 < steps:
                last = step(engine, last, told[-1][1], len(asked))
        for n in range(2):
            helper = ask(engine, [*looped(asked, told), 20 + n, 21])
            assert helper[2] >= len(asked)
        whole = len(last[0]) + len(last[1])
        assert step(engine, last, [44, 45], len(asked))[2] == whole


def drawn(engine, asked):
    """The first request of an agent that gets another answer than the likeliest."""
    prompt = [*asked, *FRAME]
    stream = engine.submit(
        GenerationRequest(
            prompt,
            max_tokens=6,
            boundaries=[len(asked)],
            resume_at=len(asked),
            answer_start=len(asked),
            sampling=SamplingParams(temperature=5.0, seed=3),
        )
    )
    return prompt, [e.token for e in stream], 0


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_the_next_question_of_an_agent_leaves_the_loop_of_another(kind, steps):
    """Both began with the same question. The prompt tells not whose loop it had, and
    the shorter one, which is found, is the one that still runs."""
    with Engine(KINDS[kind]()) as engine:
        asked = [1 + i % 50 for i in range(30)]
        first = ask(engine, asked)
        runs = first if steps == 1 else step(engine, first, [40, 41], len(asked))
        # The other one is a step ahead.
        other, told = drawn(engine, asked), []
        assert other[1] != first[1]
        for n in range(steps):
            told.append((other, [50 + n, 51]))
            other = step(engine, other, told[-1][1], len(asked))
        told.append((other, []))
        ask(engine, [*looped(asked, told), 22, 23], follows=True)
        whole = len(runs[0]) + len(runs[1])
        assert step(engine, runs, [42, 43], len(asked))[2] == whole


@pytest.mark.parametrize("kind", KINDS)
def test_the_next_question_leaves_the_loop_of_a_client_without_reasoning(kind):
    """Such a loop has its first answer as the history has it, and so shares more with
    the question than the entry of the agent that asks, which has the reasoning."""
    with Engine(KINDS[kind]()) as engine:
        asked = [1 + i % 50 for i in range(30)]
        other, first = drawn(engine, asked), ask(engine, asked)
        assert other[1][3:] != first[1][3:]
        told = looped(asked, [(first, [40, 41])])
        runs = ask(engine, told, "tool", question=len(asked))
        ask(engine, [*looped(asked, [(other, [])]), 22, 23], follows=True)
        whole = len(runs[0]) + len(runs[1])
        assert step(engine, runs, [42, 43], len(asked))[2] == whole


@pytest.mark.parametrize("kind", KINDS)
def test_a_first_question_takes_no_place_where_nothing_opens_the_answer(kind):
    """The templates of Mistral end behind the question. An agent asks the question of
    another one, and more, while that one waits for the result of its first call."""
    with Engine(KINDS[kind]()) as engine:

        def first(asked):
            at = len(asked)
            stream = engine.submit(
                GenerationRequest(
                    asked,
                    max_tokens=6,
                    boundaries=[at],
                    resume_at=at,
                    answer_start=at,
                )
            )
            return asked, [e.token for e in stream], stream.prompt_cached

        asked = [1 + i % 50 for i in range(30)]
        runs = first(asked)
        first([*asked, 20, 21])
        whole = len(runs[0]) + len(runs[1])
        assert step(engine, runs, [40, 41], len(asked))[2] == whole


@pytest.mark.parametrize("kind", KINDS)
def test_a_prompt_without_turns_takes_no_place(kind):
    """/v1/completions says of no prompt where a turn is. Two that part in their last
    token are no conversation."""
    with Engine(KINDS[kind]()) as engine:
        prompt = [1 + i % 50 for i in range(30)]
        first, _ = run(engine, [*prompt, 20])
        run(engine, [*prompt, 21, 22])
        assert run(engine, [*prompt, 20, *first, 22])[1] == len(prompt) + 1 + len(first)


def test_a_chat_tells_of_a_turn_where_the_template_hides_its_beginning():
    """Its conversation takes one place as others do; a prompt of /v1/completions is no
    turn."""

    class Refusing(StubTokenizer):
        def apply_chat_template(self, messages, add_generation_prompt=True, **kw):
            if not add_generation_prompt:
                raise ValueError("add_generation_prompt is required")
            return super().apply_chat_template(
                messages, add_generation_prompt=True, **kw
            )

    body = {"messages": [{"role": "user", "content": "w3"}]}
    request = chat.parse_chat_request(body, "m")
    asked = chat.to_generation_request(Refusing(), request)
    assert request.assistant_start == 0
    assert Engine._turn(asked, None).answer == len(asked.tokens) - 1
    raw = completions.parse_completion_request({"prompt": [3, 4, 5]}, "m")
    raw = completions.to_generation_request(StubTokenizer(), raw)
    assert Engine._turn(raw, None) is None


def test_a_prompt_has_the_question_of_an_entry_only_where_it_shares_it():
    store, key = PrefixStore(), list(range(10))
    cache, k = KVCache(), mx.zeros((1, 1, 10, 8))
    cache.update_and_fetch(k, k)
    store.insert("m", key, [cache], turn=Turn(answer=8, question=6))
    assert store.fetch("m", [*key[:6], 99]).question == 6
    assert store.fetch("m", [*key[:5], 99]).question is None


@pytest.mark.parametrize("kind", KINDS)
def test_an_older_question_asked_anew_leaves_a_loop_of_tools(kind):
    """It parts from the conversation before the question of the loop."""
    with Engine(KINDS[kind]()) as engine:
        asked = [1 + i % 50 for i in range(30)]
        history = without_thoughts(*ask(engine, asked)[:2])
        asked = [*history, 7, 8, 9]
        first = ask(engine, asked, follows=True)
        last = step(engine, first, [40, 41], len(asked))
        ask(engine, [*history, 45, 46], follows=True)
        whole = len(last[0]) + len(last[1])
        assert step(engine, last, [42, 43], len(asked))[2] == whole


def test_a_cache_that_cannot_be_cut_back_keeps_the_entry_before():
    """Falcon-H1 has a state and keys in one layer, without restore points. Asked
    again, the second turn starts from the first one."""
    mx.random.seed(0)
    model = falcon_h1.Model(falcon_h1.ModelArgs(**FAMILIES["falcon_h1"](16)))
    mx.eval(model.parameters())
    with Engine(model) as engine:
        prompt, answer, _ = ask(engine, [1 + i % 50 for i in range(30)])
        whole = [*prompt, *answer]
        for _ in range(2):
            assert ask(engine, [*whole, 7, 8, 9], follows=True)[2] == len(whole)


@pytest.mark.parametrize("kind", KINDS)
def test_an_answer_that_is_made_anew_leaves_the_first_one(kind):
    """The chat can go on from either, word for word."""
    with Engine(KINDS[kind]()) as engine:
        asked = [1 + i % 50 for i in range(30)]
        prompt, first, _ = ask(engine, asked)
        stream = engine.submit(
            GenerationRequest(
                prompt,
                max_tokens=6,
                boundaries=[len(asked)],
                resume_at=len(asked),
                sampling=SamplingParams(temperature=5.0, seed=3),
            )
        )
        second = [e.token for e in stream]
        assert second != first and conversations(engine) == 2
        for answer in (first, second):
            whole = [*prompt, *answer]
            assert ask(engine, [*whole, 5, 6])[2] == len(whole)


@pytest.mark.parametrize("kind", KINDS)
def test_two_branches_of_a_conversation_keep_an_entry_each(kind):
    """An older question asked anew leaves the conversation as it is, and both go
    on from their own end."""
    with Engine(KINDS[kind]()) as engine:
        history = [1 + i % 50 for i in range(30)]
        for turn in range(2):
            before, asked = history, [*history, 7 + turn, 8, 9]
            prompt, answer, _ = ask(engine, asked, follows=turn > 0)
            history = without_thoughts(prompt, answer)
        other = [*before, 40, 41, 42, 43]
        prompt, answer, _ = ask(engine, other, follows=True)
        assert conversations(engine) == 2
        for end, text in (
            (len(asked), history),
            (len(other), without_thoughts(prompt, answer)),
        ):
            assert ask(engine, [*text, 5, 6], follows=True)[2] >= end
            assert conversations(engine) == 2


@pytest.mark.parametrize("sends_thoughts", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_agents_with_the_same_first_question_leave_each_other_alone(
    kind, sends_thoughts
):
    """One that starts later takes nothing from one that is steps ahead."""
    asked = [1 + i % 50 for i in range(30)]

    def step(prompt, answer, result):
        told = [*prompt, *answer]
        if not sends_thoughts:
            told = without_thoughts(prompt, answer, "tool")
        return ask(engine, [*told, *result], "tool")

    with Engine(KINDS[kind]()) as engine:
        ahead = ask(engine, asked)
        for n in range(3):
            read, ahead = len(ahead[0]), step(*ahead[:2], [10 + n, 20])
            assert ahead[2] >= read - 1
        late = ask(engine, asked)
        for n in range(2):
            late = step(*late[:2], [30 + n, 40])
        read = len(ahead[0])
        assert step(*ahead[:2], [15, 20])[2] >= read - 1


def test_a_question_whose_end_is_not_known_stays_beside_another_one():
    """0: the template does not tell where the turn of the model begins."""
    with Engine(tiny_llama()) as engine:
        start = [1 + i % 50 for i in range(30)]
        unknown = GenerationRequest([*start, 7, 8, *FRAME], max_tokens=4, resume_at=0)
        list(engine.submit(unknown))
        assert ask(engine, [*start, 40, 41, 42])[2] == len(start)
        assert conversations(engine) == 2


def branched(store, kind="recurrent", first="assistant"):
    """Three branches that start from one entry: each holds the state at its end. A
    system entry is cut from a conversation, as the engine does it."""

    def caches(tokens):
        if kind == "window":
            state = window_of(tokens, 32)
        else:
            state = ArraysCache(1)
            state[0] = mx.ones((1, 64, 1024))
        mx.eval(*_cache_arrays([state]))
        return [*kv_of(tokens), state]

    base = list(range(64))
    branches = [[*base, 70 + n, *range(63)] for n in range(3)]
    if first == "system":
        _, state = caches(64)
        is_window = kind == "window"
        point = prefix_module.snapshot_window(state) if is_window else state.cache
        mx.eval([a for a in point if isinstance(a, mx.array)])
        points = {64: {1: point}}
        assert store.insert_prefix("m", branches[0], caches(128), points, 64)
    else:
        store.insert("m", base, caches(64), {})
    points = [store.fetch("m", branch).checkpoints for branch in branches]
    for branch, point in zip(branches, points, strict=True):
        assert store.insert("m", branch, caches(128), point)
    return store


@pytest.mark.parametrize("first", ["system", "assistant"])
@pytest.mark.parametrize("kind", ["recurrent", "window"])
def test_the_count_is_the_memory_that_the_entries_hold(kind, first):
    """A system entry stays beside its branches, a conversation goes. A scalar that
    another test leaves behind can go at any time, so the count is not taken to the
    byte: the smallest array here has 32 KiB."""

    def held():
        gc.collect()
        mx.synchronize()
        return pytest.approx(mx.get_active_memory() - before, abs=1024)

    gc.collect()
    mx.synchronize()
    before = mx.get_active_memory()
    store = branched(PrefixStore(), kind, first)
    assert len(store) == (4 if first == "system" else 3)
    while len(store):
        assert store.describe()["bytes"] == store.nbytes == held()
        assert store.evict_one()
    assert store.nbytes == 0 == held()


def with_large_states(kind):
    """A tiny model whose states take 128 KiB an array, so that a copy too many shows
    beside what MLX rounds up to whole pages."""
    mx.random.seed(0)
    if kind == "window":
        sizes = dict(num_key_value_heads=2, head_dim=256, sliding_window=64)
        args = gpt_oss.ModelArgs.from_dict({**CLASSES["gpt_oss"]["cfg"], **sizes})
        model = gpt_oss.Model(args)
    else:
        sizes = dict(linear_key_head_dim=128, linear_value_head_dim=128)
        sizes |= dict(num_key_value_heads=2, head_dim=128)
        model = qwen3_next.Model(qwen3_next.ModelArgs(**{**TINY_HYBRID, **sizes}))
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("kind", ["recurrent", "window"])
def test_a_system_entry_ends_with_the_restore_point_of_the_conversation(kind):
    """As the engine makes both: the state there is one, not a copy for each, and the
    count is no more than what MLX has back once all of it has gone."""
    system = [1 + i % 50 for i in range(200)]
    n = len(system)
    with Engine(with_large_states(kind)) as engine:
        for own in (5, 6):
            run(engine, [*system, own, 7, 8], boundaries=[n], system_end=n)
    store = engine.prefix_store
    kept = [entry for _, entry in store.entries()]
    [ends] = [entry.end_state() for entry in kept if entry.cache_type == "system"]
    assert len(kept) == 3 and ends
    for layer, state in ends.items():
        for entry in kept:
            for ours, theirs in zip(state, entry.checkpoints[n][layer], strict=True):
                assert ours is theirs or not isinstance(ours, mx.array)
    del kept, ends, state, entry, ours, theirs
    gc.collect()
    counted, held = store.nbytes, mx.get_active_memory()
    while store.evict_one():
        pass
    gc.collect()
    assert 1 << 20 < counted <= held - mx.get_active_memory()


def test_branches_stay_while_what_they_hold_fits():
    """Not only while each of them has room for all that it holds."""
    whole = branched(PrefixStore())
    full = sum(entry.nbytes for _, entry in whole.entries())
    assert whole.nbytes < full
    assert len(branched(PrefixStore(max_bytes=whole.nbytes))) == 3
    assert len(branched(PrefixStore(max_bytes=whole.nbytes - 1))) == 2


def test_a_state_of_the_system_block_takes_no_room_in_a_conversation():
    """The last restore point that has to go is one that frees memory."""
    points = {n: _snap(float(n)) for n in (4, 6, 8)}
    system = ("m", list(range(4)), _hybrid_caches(4), {4: points[4]}, "system")
    talk = ("m", list(range(10)), _hybrid_caches(10), points)
    store = PrefixStore()
    store.insert(*system)
    store.insert(*talk)
    for less, stay in ((0, {4, 6, 8}), (1, {4, 8})):
        tight = PrefixStore(max_bytes=store.nbytes - less)
        assert tight.insert(*system) and tight.insert(*talk)
        assert set(tight._trie.get("m", talk[1]).checkpoints) == stay
        assert tight.nbytes <= tight.max_bytes and len(tight) == 2


def test_the_history_in_a_state_of_the_system_block_makes_no_room():
    """Leaving it out frees nothing, so a conversation one byte too large is not
    taken in, and the count says so."""
    point = {4: {**_snap(4.0), HEAD: [mx.zeros((1, 8, 256))]}}
    system = ("m", list(range(4)), _hybrid_caches(4), point, "system")
    talk = ("m", list(range(10)), _hybrid_caches(10), point)
    store = PrefixStore()
    assert store.insert(*system) and store.insert(*talk)
    for less in (0, 1):
        tight = PrefixStore(max_bytes=store.nbytes - less)
        tight.insert(*system)
        assert tight.insert(*talk) == (not less)
        assert tight.stats.refused_for_size == less and len(tight) == 2 - less


def test_a_store_is_saved_where_the_disk_has_as_much_room_as_it_takes(tmp_path):
    """Its files take more, since each has all of its entry: those that fit."""
    model = tiny_hybrid()
    prompt = [1 + i % 50 for i in range(30)]

    def branches(engine):
        text = prompt + run(engine, prompt)[0]
        made = [GenerationRequest([*text, 20 + n, 21], max_tokens=4) for n in range(3)]
        for stream in submit_together(engine, made):
            list(stream)

    with Engine(model) as engine:
        branches(engine)
        room = engine.prefix_store.nbytes
    kw = {"prompt_cache_dir": str(tmp_path), "cache_identity": IDENTITY}
    kw |= {"prompt_cache_bytes": room, "prompt_cache_disk_bytes": room}
    with Engine(model, **kw) as engine:
        wait_loaded(engine)
        branches(engine)
        assert len(engine.prefix_store) == 3
    assert len(manifest(the_namespace(tmp_path))["entries"]) == 2


def test_a_file_has_all_that_its_entry_holds(tmp_path):
    """Entries from the disk share nothing: as many are loaded as have room then."""
    model = tiny_hybrid()
    kw = {"prompt_cache_dir": str(tmp_path), "cache_identity": IDENTITY}
    with Engine(model, **kw) as engine:
        wait_loaded(engine)
        prompt = [1 + i % 50 for i in range(30)]
        text = prompt + run(engine, prompt)[0]
        streams = submit_together(
            engine,
            [GenerationRequest([*text, 20 + n, 21], max_tokens=4) for n in range(3)],
        )
        for stream in streams:
            list(stream)
        store = engine.prefix_store
        held, sizes = store.nbytes, [entry.nbytes for _, entry in store.entries()]
    assert len(sizes) == 3 and held < sum(sizes)
    records = manifest(the_namespace(tmp_path))["entries"]
    assert [record["nbytes"] for record in records] == sizes[::-1]
    for room, loaded in ((sum(sizes), 3), (held, 2)):
        with Engine(model, prompt_cache_bytes=room, **kw) as engine:
            wait_loaded(engine)
            assert len(engine.prefix_store) == loaded
            assert engine.prefix_store.nbytes == sum(sizes[:loaded])


OLD, OLD_TURN = [*range(1, 11), 61, 62, 20, 21, 22], Turn(10, 10)
# The entry of a loop of tools: the question ends at 4, the last call begins at 10.
LOOP_TURN = Turn(10, 4)


@pytest.mark.parametrize(
    "key, turn, goes",
    [
        # Behind the question the answer without its reasoning, and a new question.
        ([*OLD[:12], 21, 22, 30, 31, 61, 62, 23], Turn(16, 16, True), True),
        ([*OLD[:10], 63, 21, 22, 30, 31, 61, 62, 23], Turn(15, 15, True), True),
        # The same question: an answer made anew, or one with the thinking switched.
        ([*OLD[:12], 25, 26], Turn(10, 10), False),
        ([*OLD[:11], 63, 64, 25, 26], Turn(10, 10), False),
        # An older question asked anew.
        ([*OLD[:8], 40, 41, 61, 62, 25, 26], Turn(10, 10, True), False),
        # A prompt that ends inside the answer.
        ([*OLD[:14], 26, 27], Turn(13), False),
        # A prompt that was cut short before the two part.
        (OLD[:11], Turn(16, 16, True), False),
        # An entry from a file that does not say where its turn stands.
        ([*OLD[:12], 21, 22, 30, 31, 61, 62, 23], None, False),
    ],
)
def test_an_entry_goes_when_a_request_took_its_conversation_on(key, turn, goes):
    assert goes == goes_on(OLD_TURN, key, turn)


@pytest.mark.parametrize(
    "key, turn, goes",
    [
        # The loop without its reasoning, and the next question.
        ([*OLD[:6], 21, 30, 31, 61, 62, 23], Turn(9, 9, True), True),
        # A question in the middle of the loop, and a call made anew.
        ([*OLD[:6], 21, 30, 31, 61, 62, 23], Turn(9, 9), False),
        ([*OLD[:12], 21, 30, 31, 61, 62, 23], Turn(15, 15), False),
        ([*OLD[:6], 21, 30, 31, 61, 62, 23], Turn(9, 4), False),
        # Its next call, without the reasoning of the last one.
        ([*OLD[:12], 21, 30, 31, 61, 62, 23], Turn(15, 4), True),
        # The question of the loop asked anew, another way.
        ([*OLD[:3], 21, 30, 31, 61, 62, 23], Turn(9, 9, True), False),
    ],
)
def test_a_loop_of_tools_goes_with_the_next_question(key, turn, goes):
    assert goes == goes_on(LOOP_TURN, key, turn)


def goes_on(old_turn, key, turn):
    """Whether the new entry `key` takes the place of `OLD`, from which its request
    started."""
    store = PrefixStore()
    store.insert("m", list(OLD), kv_of(len(OLD)), turn=old_turn)
    [(kept, _)] = store.entries()
    shared = next(
        (i for i, (a, b) in enumerate(zip(OLD, key)) if a != b),  # noqa: B905
        12,
    )
    store.insert("m", key, kv_of(len(key)), turn=turn, origin=Origin(kept, shared))
    left = [k for k, _ in store.entries()]
    assert left in ([key], [key, OLD])
    assert store.nbytes == sum(entry.nbytes for _, entry in store.entries())
    return left == [key]


def test_a_step_of_a_loop_takes_the_question_of_the_step_before():
    """Not that of an older turn, which is what it started from where the entry of its
    own loop had gone: another question came in between."""
    tokens = list(range(1, 51))

    def turn(origin, **kw):
        kw = {"boundaries": [10, 20, 30], "answer_start": 47, **kw}
        return Engine._turn(GenerationRequest(tokens, **kw), origin)

    assert turn(Origin(tokens, 45, 28)) == Turn(47, 28)
    assert turn(Origin(tokens, 15, 8)) == turn(Origin(tokens, 15)) == turn(None)
    assert turn(None) == Turn(47, None)
    # A question is its own, and an answer begins before the last token.
    assert turn(Origin(tokens, 45, 28), resume_at=47) == Turn(47, 47)
    assert turn(None, answer_start=50) == Turn(49, None)
    assert turn(None, answer_start=0) is None


def test_a_request_with_a_broken_place_harms_no_other():
    """Made in Python, past the checks of the API: others go on from the store."""
    with Engine(tiny_llama()) as engine:
        start = [1 + i % 50 for i in range(30)]
        prompt, answer, _ = ask(engine, start)
        before = engine.prefix_store.describe()
        broken = GenerationRequest([*start, 7, *FRAME], max_tokens=4, answer_start="3")
        assert len(list(engine.submit(broken))) == 4
        after = engine.prefix_store.describe()
        assert (after["entries"], after["bytes"]) == (1, before["bytes"])
        assert engine.store_failures == 1
        assert ask(engine, [*prompt, *answer, 5])[2] == len(prompt) + len(answer)


def test_an_entry_stays_that_was_put_in_again_after_the_request_took_it():
    """The request knows the one it started from, which has gone."""
    store = PrefixStore()
    key = [*OLD[:12], 21, 22, 30, 31, 61, 62, 23]
    store.insert("m", list(OLD), kv_of(len(OLD)), turn=OLD_TURN)
    [(gone, _)] = store.entries()
    assert store.evict_one()
    turn = Turn(16, 16, True)
    store.insert("m", key, kv_of(len(key)), turn=turn, origin=Origin(gone, 12))
    assert len(store) == 1
    store.insert("m", list(OLD), kv_of(len(OLD)), turn=OLD_TURN)
    key = [*key, 7]
    store.insert("m", key, kv_of(len(key)), turn=turn, origin=Origin(gone, 12))
    assert len(store) == 2 and store.evict_one() and store.evict_one()
    assert len(store) == store.nbytes == 0


def test_a_cancelled_turn_takes_the_place_of_the_one_before():
    """Else the entry before it stays for good: the next turn starts from the one
    that was cut short."""
    with Engine(tiny_hybrid()) as engine:
        asked = [1 + i % 50 for i in range(30)]
        prompt, answer, _ = ask(engine, asked)
        asked = [*without_thoughts(prompt, answer), 8, 9]
        stream = engine.submit(
            GenerationRequest(
                [*asked, *FRAME],
                max_tokens=4000,
                boundaries=[len(asked)],
                resume_at=len(asked),
                follows_answer=True,
            )
        )
        for n, _ in enumerate(stream):
            if n == 2:
                stream.cancel()
        # The row goes in a moment after its stream has ended.
        [(first, _)] = engine.prefix_store.entries()
        ends = time.monotonic() + 5
        while first == [*prompt, *answer] and time.monotonic() < ends:
            time.sleep(0.001)
            first = next(engine.prefix_store.entries())[0]
        assert first[: len(asked)] == asked and conversations(engine) == 1


@pytest.mark.parametrize("has_place", [True, False], ids=["as written", "as before"])
def test_a_conversation_from_the_disk_keeps_one_entry(tmp_path, has_place):
    """A file that does not say where its last turn stands, as the versions before
    wrote it, is served, and its entry stays beside the new one."""
    model = tiny_hybrid()
    kw = {"prompt_cache_dir": str(tmp_path), "cache_identity": IDENTITY}
    with Engine(model, **kw) as engine:
        wait_loaded(engine)
        asked = [1 + i % 50 for i in range(30)]
        prompt, answer, _ = ask(engine, asked)
    if not has_place:
        folder = the_namespace(tmp_path)
        written = manifest(folder)
        [record] = written["entries"]
        path = folder / record["file"]
        arrays, metadata = mx.load(str(path), return_metadata=True)
        metadata.pop("turn", None)
        mx.eval(*arrays.values())
        mx.save_safetensors(str(path), arrays, metadata)
        record["bytes"] = path.stat().st_size
        (folder / "manifest.json").write_text(json.dumps(written))
    with Engine(model, **kw) as engine:
        wait_loaded(engine)
        assert conversations(engine) == 1
        told = [*without_thoughts(prompt, answer), 8, 9]
        _, out, cached = ask(engine, told, follows=True)
        assert cached == len(asked)
        assert conversations(engine) == (1 if has_place else 2)
    with Engine(model, prompt_cache_size=1) as cold:
        assert ask(cold, told)[1] == out


def test_chat_boundaries_from_the_template():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {
            "messages": [
                {"role": "system", "content": "w1 w2"},
                {"role": "user", "content": "w3"},
                {"role": "assistant", "content": "w4"},
                {"role": "user", "content": "w5"},
            ]
        },
        "m",
    )
    prompt = chat.build_prompt(tok, req)
    assert prompt == [2, 5, 1, 2, 6, 3, 7, 4, 6, 5, 7]
    bounds, _ = chat.boundaries_and_system_end(tok, req, prompt)
    # The system block ends after the first user header (the header is the
    # same for any next user message); the first user turn ends after the
    # assistant header that follows it; the last user turn ends before
    # the generation prompt, the one point the next round is sure to share.
    assert bounds == [5, 7, 10]


class ThinkOffStubTokenizer(StubTokenizer):
    """A template like Qwen3's with thinking off: the generation prompt
    carries an empty think block, the finished turn in the history does
    not - so the prompt end is no prefix of the next round."""

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=True, tools=None, **kw
    ):
        ids = super().apply_chat_template(
            messages, add_generation_prompt, tokenize=True, tools=tools, **kw
        )
        if add_generation_prompt and kw.get("enable_thinking") is False:
            ids += [THINK_START, THINK_END]
        return ids if tokenize else self.as_text(tools, ids)


def test_the_last_user_turn_is_a_boundary_when_the_prompt_end_is_not():
    tok = ThinkOffStubTokenizer()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w3"}], "enable_thinking": False},
        "m",
    )
    prompt = chat.build_prompt(tok, req)
    assert prompt == [2, 6, 3, 7, THINK_START, THINK_END]
    bounds, _ = chat.boundaries_and_system_end(tok, req, prompt)
    assert bounds == [3]  # the user turn's end, before the assistant header


def test_hybrid_second_turn_resumes_from_the_user_turn_boundary():
    """Round two renders the first answer without the think block the
    prompt had asked for; the entry's checkpoint at the user turn's end is
    the one the recurrent layers can resume from."""
    tok = ThinkOffStubTokenizer()
    model = tiny_hybrid()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w3"}], "enable_thinking": False},
        "m",
    )
    prompt = chat.build_prompt(tok, req)
    bounds, _ = chat.boundaries_and_system_end(tok, req, prompt)
    with Engine(model) as engine:
        out, _ = run(engine, prompt, boundaries=bounds)
        # The history keeps the answer, not the block: [user][assistant]answer
        turn2 = prompt[:4] + out + [6, 5, 7, THINK_START, THINK_END]
        _, cached = run(engine, turn2, boundaries=[3, 4, 4 + len(out) + 2])
        assert cached == 3


@pytest.mark.parametrize("is_cancelled", [False, True])
def test_the_restore_point_that_stays_is_the_one_the_next_turn_goes_back_to(
    is_cancelled,
):
    """With room for one: the one the request names, not the end of its prompt,
    which the next turn renders differently."""
    prompt = [1 + i % 60 for i in range(40)] + [61, 62, 63]
    model = tiny_hybrid()

    def turn(engine):
        request = GenerationRequest(
            prompt, max_tokens=4, boundaries=[20, 40], resume_at=40
        )
        if is_cancelled:
            request.max_tokens = 4000
        stream = engine.submit(request)
        for n, _ in enumerate(stream):
            if is_cancelled and n == 2:
                stream.cancel()
        for _ in range(500):
            if len(engine.prefix_store):  # a cancelled row goes in after its end
                break
            time.sleep(0.01)
        [(_, entry)] = engine.prefix_store.entries()
        return entry

    with Engine(model) as engine:
        entry = turn(engine)
        assert sorted(entry.checkpoints) == [20, 40, 42]
        point = _snapshot_bytes(entry.checkpoints[40])
    # A cancelled row ends a few tokens earlier or later.
    with Engine(model, prompt_cache_bytes=entry.nbytes - 3 * point // 2) as engine:
        assert sorted(turn(engine).checkpoints) == [40]
        assert run(engine, [*prompt[:41], 5, 6, 7], 2)[1] == 40


@pytest.mark.parametrize("ends_with", ["user", "tool"])
def test_a_request_says_where_its_next_turn_goes_back_to(ends_with):
    """With room for one restore point. After a user message its end, for the
    answer loses its empty think block; after the result of a tool the end of the
    prompt, which the next call follows on."""
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": "w9", "arguments": "{}"},
    }
    calls = {"role": "assistant", "content": None, "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "c", "content": "w4 w5 w8"}
    messages = [{"role": "user", "content": "w3"}]
    if ends_with == "user":
        tok, extra = ThinkOffStubTokenizer(), {"enable_thinking": False}
        after = [
            {"role": "assistant", "content": "w4"},
            {"role": "user", "content": "w5"},
        ]
    else:
        tok, extra = StubTokenizer(), {}
        messages += [calls, result]
        after = [calls, result]

    def request(messages):
        req = chat.parse_chat_request({"messages": messages, **extra}, "m")
        built = chat.to_generation_request(tok, req)
        built.max_tokens = 2
        return built

    first, model = request(messages), tiny_hybrid()
    message, prompt = first.boundaries[-1], len(first.tokens) - 1
    assert first.resume_at == (message if ends_with == "user" else None)
    with Engine(model) as engine:
        list(engine.submit(first))
        [(_, entry)] = engine.prefix_store.entries()
    assert set(entry.checkpoints) == {message, prompt}
    room = entry.nbytes - _snapshot_bytes(entry.checkpoints[prompt])
    with Engine(model, prompt_cache_bytes=room) as engine:
        list(engine.submit(first))
        stream = engine.submit(request(messages + after))
        list(stream)
    assert stream.prompt_cached == (message if ends_with == "user" else prompt)


def said(*turns):
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": "w9", "arguments": "{}"},
    }
    made = {
        "user": {"role": "user", "content": "w3"},
        "answer": {"role": "assistant", "content": "w4"},
        "call": {"role": "assistant", "content": "w5", "tool_calls": [call]},
        "result": {"role": "tool", "tool_call_id": "c", "content": "w8"},
        "system": {"role": "system", "content": "w1"},
    }
    return [dict(made[turn]) for turn in turns]


@pytest.mark.parametrize(
    "turns, follows",
    [
        (["user"], False),
        (["system", "user"], False),
        (["user", "answer", "user"], True),
        (["user", "answer", "system", "user"], True),
        (["user", "answer", "user", "system"], True),
        (["user", "answer", "user", "user"], True),
        (["user", "call", "result"], False),
        (["user", "call", "result", "user"], False),
        (["user", "call", "user"], False),
        (["user", "call", "result", "answer", "user"], True),
        (["user", "answer", "user", "call", "result"], False),
        (["user", "answer"], False),
        ([], False),
    ],
)
def test_a_question_follows_an_answer_where_the_turn_before_has_ended(turns, follows):
    assert roles.follows_answer(said(*turns)) is follows


def test_a_request_says_where_its_answer_begins():
    """After a question as after the result of a tool, and whether a turn ended
    before it."""
    tok = StubTokenizer()
    for turns in (["user"], ["user", "answer", "user"], ["user", "call", "result"]):
        req = chat.parse_chat_request({"messages": said(*turns)}, "m")
        built = chat.to_generation_request(tok, req)
        # The stub opens an answer with one token.
        assert built.answer_start == len(built.tokens) - 1
        assert built.follows_answer == (turns == ["user", "answer", "user"])


def test_an_answer_that_the_client_began_stands_behind_its_question():
    turns = [("user", "answer", "user", "answer"), ("user", "call", "result", "answer")]
    for begun, follows in zip(turns, (True, False), strict=True):
        body = {"messages": said(*begun), "continue_final_message": True}
        req = chat.parse_chat_request(body, "m")
        built = chat.to_generation_request(StubTokenizer(), req)
        assert built.follows_answer is follows
        assert built.answer_start == req.assistant_start < len(built.tokens) - 1
        assert built.in_loop is (begun[-2] == "result")


class ForgetfulStubTokenizer(StubTokenizer):
    """Its template writes the reasoning of an answer until the next question comes,
    as many do."""

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=True, tools=None, **kw
    ):
        asked = [i for i, m in enumerate(messages) if m["role"] == "user"]
        ids = [2]
        for i, m in enumerate(messages):
            ids.append({"system": 5, "user": 6, "assistant": 7, "tool": 8}[m["role"]])
            if m["role"] == "assistant" and i > asked[-1]:
                thought = self.encode(m.get("reasoning_content") or "")
                ids += [THINK_START, *thought, THINK_END]
            ids += self.encode(m.get("content") or "")
            ids += [9] * len(m.get("tool_calls") or ())
        ids += [7, THINK_START] * add_generation_prompt
        return ids if tokenize else self.decode(ids)


@pytest.mark.parametrize("make", [tiny_llama, tiny_hybrid])
def test_a_loop_whose_answers_the_client_begins_keeps_one_entry(make):
    tok, asked, seen = ForgetfulStubTokenizer(), said("user"), []
    with Engine(make()) as engine:
        for step in range(4):
            begun = {"role": "assistant", "content": "w12"}
            body = {"messages": [*asked, begun], "max_tokens": 6}
            body["continue_final_message"] = True
            request = chat.parse_chat_request(body, "m")
            list(engine.submit(chat.to_generation_request(tok, request)))
            seen.append(conversations(engine))
            call, result = said("call", "result")
            call["reasoning_content"] = f"w2{step}"
            asked += [call, result]
    assert seen == [1, 1, 1, 1]


def chat_request(tok, turns):
    out = []
    for n, (kind, text) in enumerate(turns):
        call = {"name": "look", "arguments": "{}"}
        call = {"id": f"c{n // 2}", "type": "function", "function": call}
        out.append(
            {
                "user": {"role": "user", "content": text},
                "call": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": text,
                    "tool_calls": [call],
                },
                "result": {
                    "role": "tool",
                    "tool_call_id": f"c{(n - 1) // 2}",
                    "content": text,
                },
                "answer": {
                    "role": "assistant",
                    "content": "w12",
                    "reasoning_content": text,
                },
            }[kind]
        )
    req = chat.parse_chat_request({"messages": out, "max_tokens": 12}, "m")
    return chat.to_generation_request(tok, req)


def messages_request(tok, turns):
    out = []
    for n, (kind, text) in enumerate(turns):
        thought = {"type": "thinking", "thinking": text, "signature": ""}
        call = {"type": "tool_use", "id": f"c{n // 2}", "name": "look", "input": {}}
        result = {"type": "tool_result", "tool_use_id": f"c{(n - 1) // 2}"}
        out.append(
            {
                "user": {"role": "user", "content": text},
                "call": {"role": "assistant", "content": [thought, call]},
                "result": {"role": "user", "content": [{**result, "content": text}]},
                "answer": {
                    "role": "assistant",
                    "content": [thought, {"type": "text", "text": "w12"}],
                },
            }[kind]
        )
    req = messages.parse_messages_request({"messages": out, "max_tokens": 12}, "m")
    return messages.to_generation_request(tok, req)


def responses_request(tok, turns):
    out = []
    for n, (kind, text) in enumerate(turns):
        part = {"type": "reasoning_text", "text": text}
        thought = {"type": "reasoning", "summary": [], "content": [part]}
        call = {"type": "function_call", "call_id": f"c{n // 2}", "name": "look"}
        result = {"type": "function_call_output", "call_id": f"c{(n - 1) // 2}"}
        out += {
            "user": [{"role": "user", "content": text}],
            "call": [thought, {**call, "arguments": "{}"}],
            "result": [{**result, "output": text}],
            "answer": [thought, {"role": "assistant", "content": "w12"}],
        }[kind]
    req = responses.parse_responses_request(
        {"input": out, "max_output_tokens": 12}, "m"
    )
    return responses.to_generation_request(tok, req)


@pytest.mark.parametrize("made", [chat_request, messages_request, responses_request])
def test_a_conversation_through_an_api_takes_one_entry(made):
    """Two questions, each with two calls of a tool and an answer. Then a subagent asks
    in the middle of the loop, and the loop stays beside its entry."""
    tok, model = ForgetfulStubTokenizer(), tiny_hybrid()
    turns, seen = [], []
    with Engine(model) as engine:
        for question in range(2):
            turns.append(("user", f"w1{question}"))
            for n in range(3):
                request = made(tok, turns)
                assert request.follows_answer == (question > 0 and n == 0)
                stream = engine.submit(request)
                list(stream)
                seen.append((conversations(engine), stream.prompt_cached > 0))
                if n < 2:
                    turns += [("call", f"w2{n} w3{n}"), ("result", f"w4{n}")]
            turns.append(("answer", "w22 w32"))
        assert seen == [(1, False)] + [(1, True)] * 5
        # Back to where the second loop waits for its second result.
        helper = made(tok, [*turns[:-1], ("user", "w50")])
        assert not helper.follows_answer
        list(engine.submit(helper))
        assert conversations(engine) == 2


def test_system_entry_outlives_the_conversations():
    model = tiny_llama()
    system = [2, 6, 1, 2]
    with Engine(model, prompt_cache_size=2) as engine:
        for turn in ([7, 3], [5, 4], [3, 3, 6]):
            run(engine, system + turn, 2)
        d = engine.prefix_store.describe()
        # Two conversation entries fit; the third pushed the oldest out, the
        # system entry stayed untouched.
        assert d["by_type"] == {"assistant": 2, "system": 0}
    with Engine(model, prompt_cache_size=2) as engine:
        for turn in ([7, 3], [5, 4], [3, 3, 6]):
            run(engine, system + turn, 2, system_end=len(system))
        d = engine.prefix_store.describe()
        assert d["by_type"]["system"] == 1 and d["by_type"]["assistant"] == 1
        # A fourth conversation still starts from the system block.
        _, cached = run(engine, system + [9, 9], 2, system_end=len(system))
        assert cached == len(system)


def test_hybrid_system_entry_needs_its_checkpoint():
    model = tiny_hybrid()
    system = list(range(1, 9))
    with Engine(model, prompt_cache_size=2) as engine:
        run(engine, system + [20, 21], 2, boundaries=[8], system_end=8)
        assert engine.prefix_store.describe()["by_type"]["system"] == 1
        run(engine, system + [30, 31, 32], 2, boundaries=[8], system_end=8)
        _, cached = run(engine, system + [40], 2, boundaries=[8], system_end=8)
        assert cached == 8


def test_stride_checkpoints_inside_a_long_prefill():
    model = tiny_hybrid()
    prompt = list(range(1, 41))
    with Engine(model, prefill_slice=4) as cold:
        ref, _ = run(cold, prompt[:20] + [50, 51], 2)
    with Engine(
        model, prefill_slice=4, checkpoint_stride=8, checkpoint_stride_max=4
    ) as engine:
        run(engine, prompt, 2)
        entry = engine.prefix_store._trie.get(
            engine.model_key, prompt + entry_tail(engine, prompt)
        )
        assert {8, 16, 24, 32} <= set(entry.checkpoints)
        out, cached = run(engine, prompt[:20] + [50, 51], 2)
        assert cached == 16 and out == ref


def test_stride_checkpoints_are_thinned_to_the_cap():
    model = tiny_hybrid()
    prompt = list(range(1, 41))
    with Engine(
        model, prefill_slice=4, checkpoint_stride=8, checkpoint_stride_max=2
    ) as engine:
        run(engine, prompt, 2)
        entry = engine.prefix_store._trie.get(
            engine.model_key, prompt + entry_tail(engine, prompt)
        )
        # the prompt's own checkpoint (39) is a boundary, not a stride point
        stride_points = [p for p in entry.checkpoints if p < 39]
        assert len(stride_points) == 2 and max(stride_points) == 32


def test_cancel_during_prefill_keeps_the_prefilled_part():
    from mlx_beam.engine.request import PromptProgress

    model = tiny_llama()
    prompt = [2, 6, 1, 2, 7, 3, 5, 4, 3, 3, 6, 7, 1, 2, 6, 5]
    with Engine(model, prefill_slice=4) as engine:
        stream = engine.submit(GenerationRequest(prompt, max_tokens=4))
        while True:
            item = stream._queue.get(timeout=30)
            if isinstance(item, PromptProgress) and item.processed >= 4:
                break
        stream.cancel()
        for _ in stream:
            pass
        # Whatever the worker had computed is in the store now.
        for _ in range(50):
            if engine.prefix_store.describe()["entries"]:
                break
            import time

            time.sleep(0.05)
        _, cached = run(engine, prompt, 2)
        assert cached >= 4


def entry_tail(engine, prompt):
    """The generated tokens of the last run, from the store's own keys."""
    store = engine.prefix_store
    for _model, key in list(store._lru["assistant"]):
        if list(key[: len(prompt)]) == list(prompt):
            return list(key[len(prompt) :])
    raise AssertionError("no entry for the prompt")


def test_system_entries_are_capped_so_conversations_keep_their_place():
    """Many distinct system prompts must not turn the whole store into
    system entries: past a quarter of it the oldest system entry goes, and
    a conversation's second turn still finds its first."""
    model = tiny_llama()
    with Engine(model, prompt_cache_size=4) as engine:
        assert engine.prefix_store.system_cap == 1
        for n in range(5):
            system = [2, 6, 1, n + 10]
            run(engine, system + [7, 3], 2, system_end=len(system))
        d = engine.prefix_store.describe()["by_type"]
        assert d["system"] == 1 and d["assistant"] >= 2
        system = [2, 6, 1, 14]
        _, cached = run(engine, system + [7, 3] + [5, 4], 2, system_end=len(system))
        # The last conversation is still there: more than its system block hit.
        assert cached > len(system)


@pytest.mark.parametrize("build", [tiny_llama, tiny_hybrid])
def test_a_store_with_one_place_keeps_the_conversation(build):
    """Not its system block alone: the conversation holds that too, and another
    one with the same system block still starts from it."""
    model = build()
    system = [2, 6, 1, 14]
    first = system + [7, 3]
    with (
        Engine(model, prompt_cache_size=0) as cold,
        Engine(model, prompt_cache_size=1) as engine,
    ):
        for _ in range(2):
            out, _ = run(engine, first, 8, [len(system)], len(system))
            assert out == run(cold, first, 8)[0]
            assert engine.prefix_store.describe()["by_type"] == {
                "assistant": 1,
                "system": 0,
            }
            turn = first + out + [5, 4]
            bounds = [len(system), len(first)]
            out, cached = run(engine, turn, 8, bounds, len(system))
            assert cached >= len(first) and out == run(cold, turn, 8)[0]
            other = system + [9, 9]
            out, cached = run(engine, other, 8, [len(system)], len(system))
            assert cached == len(system) and out == run(cold, other, 8)[0]


def test_a_store_with_one_place_takes_no_system_block_alone():
    """Not where the budget has no room for the conversation, and not by an insert,
    which leaves the conversation as it is."""
    prompt, system = [2, 6, 1, 14] * 10, 4
    with Engine(tiny_llama()) as engine:
        run(engine, prompt, 2, system_end=system)
        sizes = {e.cache_type: e.nbytes for _, e in engine.prefix_store.entries()}
    assert sizes["system"] < sizes["assistant"]
    budget = (sizes["system"] + sizes["assistant"]) // 2
    kw = {"prompt_cache_size": 1, "prompt_cache_bytes": budget}
    with Engine(tiny_llama(), **kw) as engine:
        run(engine, prompt, 2, system_end=system)
        assert engine.prefix_store.stats.refused_for_size == 1
        assert len(engine.prefix_store) == engine.prefix_store.nbytes == 0
    store = PrefixStore(max_entries=1)
    store.insert("m", [1, 2, 3, 4], kv_of(4))
    before = store.describe()
    assert not store.insert("m", [1, 2, 3, 4], kv_of(4), cache_type="system")
    assert store.describe() == before


def test_a_store_with_one_place_loads_the_conversation(tmp_path):
    """The one that was used last, where a larger store was saved."""
    model = tiny_llama()
    system = [2, 6, 1, 14]
    kw = {"prompt_cache_dir": str(tmp_path), "cache_identity": IDENTITY}
    with Engine(model, **kw) as engine:
        wait_loaded(engine)
        for turn in ([7, 3], [5, 4, 3]):
            run(engine, system + turn, 2, system_end=len(system))
        newest = next(k for k, e in engine.prefix_store.entries() if len(k) > 4)
    with Engine(model, prompt_cache_size=1, **kw) as engine:
        wait_loaded(engine)
        assert [k for k, _ in engine.prefix_store.entries()] == [newest]


def steps(call):
    """The bytecodes that `call` runs: what it costs, on any machine."""
    count = 0

    def trace(frame, event, _arg):
        nonlocal count
        frame.f_trace_opcodes = True
        count += event == "opcode"
        return trace

    before = sys.gettrace()
    # Python 3.12 counts no bytecode before the second `settrace` without this.
    sys._getframe().f_trace_opcodes = True
    sys.settrace(trace)
    try:
        call()
    finally:
        sys.settrace(before)
    return count


def test_a_new_chat_is_looked_up_in_the_same_steps_after_a_long_one():
    """It parts from the long one behind the system block, in the first tokens
    that the template writes for every chat."""
    start = [*range(100, 200), 7, 8]

    def lookup(rest):
        store = PrefixStore()
        for n in range(3):
            talk = start + [n, *range(rest)]
            store.insert("m", talk, kv_of(len(talk)))
        found = []
        taken = steps(lambda: found.append(store.fetch("m", start + [9, 9])))
        assert found[0].covered == len(start)
        return taken

    lookup(1)  # the first copy of a class costs once more
    assert lookup(4000) == lookup(500)


def test_a_turn_of_a_long_conversation_takes_no_step_for_each_token():
    def turn(length):
        store = PrefixStore()
        talk = list(range(length))
        store.insert("m", talk, kv_of(length))
        found = []
        looked_up = steps(lambda: found.append(store.fetch("m", talk + [5, 6])))
        assert found[0].covered == length
        cache = kv_of(length + 3)
        stored = steps(lambda: store.insert("m", talk + [5, 6, 7], cache))
        assert len(store) == 1
        return looked_up, stored

    short, long = turn(1000), turn(9000)
    more = [b - a for a, b in zip(short, long, strict=True)]
    assert max(more) < 8000, f"{more} more steps for 8000 more tokens"


def kv_of(tokens):
    """The cache of `tokens` tokens: 1 KiB each."""
    cache = KVCache()
    cache.keys, cache.values = (mx.zeros((1, 1, tokens, 128)) for _ in range(2))
    cache.offset = tokens
    return [cache]


@pytest.mark.parametrize("cache_type", ["assistant", "system"])
def test_an_entry_larger_than_the_budget_pushes_nothing_out(cache_type, caplog):
    """Neither the other conversations nor the smaller state of its own."""
    store = PrefixStore(max_bytes=64 << 10)
    for n in range(3):
        store.insert("m", [n, 7, 7, 7], kv_of(4))
    store.insert("m", [9, 8], kv_of(2), cache_type="system")
    before = store.describe()
    long = [0, 7, 7, 7, *range(100, 161)]
    is_stored = store.insert("m", long, kv_of(65), cache_type=cache_type)
    assert len(store) == before["entries"] == 4 and store.nbytes == before["bytes"]
    assert not is_stored
    assert store.describe() == before | {"refused_for_size": 1}
    assert store.has("m", [0, 7, 7, 7]) and "65 tokens not kept" in caplog.text
    most = 64
    if cache_type == "assistant":
        # Beside the system entry of 2 KiB there is room for 62.
        most = 62
        assert not store.insert("m", long[:63], kv_of(63))
        assert store.describe() == before | {"refused_for_size": 2}
    # The most that fits still goes in, in place of the others.
    assert store.insert("m", long[:most], kv_of(most), cache_type=cache_type)
    assert store.has("m", long[:most]) and store.nbytes == 64 << 10


@pytest.mark.parametrize("is_fetched", [False, True])
def test_restore_points_that_do_not_fit_the_budget_stay_behind(is_fetched):
    """The next turn takes over the restore points of the one before it, the
    last ones first, as far as the entry stays within the budget: from that
    entry, or with the cache that was fetched from it."""

    def state(kib):
        cache = ArraysCache(1)
        cache[0] = mx.zeros((1, kib, 256))
        return cache

    def turn(tokens):
        return [*kv_of(tokens), state(16)]

    store = PrefixStore(max_bytes=64 << 10)
    first, second = list(range(8)), list(range(24))
    points = {4: {1: [mx.zeros((1, 16, 256))]}}
    store.insert("m", first, turn(8), points)
    came_along = store.fetch("m", second).checkpoints if is_fetched else {}
    assert set(came_along) == ({4, 8} if is_fetched else set())
    # 24 + 16 KiB of its own; one more state of 16 KiB fits, two do not.
    store.insert("m", second, turn(24), came_along)
    entries = list(store.entries())
    assert [list(key) for key, _ in entries] == [second]
    assert set(entries[0][1].checkpoints) == {8}
    assert store.nbytes == entries[0][1].nbytes == 56 << 10


@pytest.mark.parametrize("has_head", [False, True])
def test_a_conversation_keeps_its_last_restore_point_or_is_not_taken_in(has_head):
    """Without any, a turn that goes back a little would find nothing, and the
    other conversations would have gone for it. The history of a draft head at
    the end of the conversation is none: no layer has a state there."""

    def state(kib):
        cache = ArraysCache(1)
        cache[0] = mx.zeros((1, kib, 256))
        return cache

    def points(end):
        history = {end: {HEAD: [mx.zeros((1, 1, 256))]}} if has_head else {}
        return {n: {1: [mx.zeros((1, 16, 256))]} for n in (4, 8)} | history

    store = PrefixStore(max_bytes=(64 + has_head) << 10)
    store.insert("m", [99, 98], [*kv_of(2), state(1)])
    # 40 + 1 KiB of its own: with one state of 16 KiB it fits, with two not.
    assert store.insert("m", list(range(40)), [*kv_of(40), state(1)], points(40))
    [entry] = [e for key, e in store.entries() if len(key) == 40]
    assert set(entry.checkpoints) == {8, *([40] if has_head else [])}
    assert len(store) == 2 and store.fetch("m", [*range(10), 77]).covered == 8
    # 50 + 1: it would fit with none.
    long = list(range(200, 250))
    assert not store.insert("m", long, [*kv_of(50), state(1)], points(50))
    assert len(store) == 2 and store.has("m", [99, 98])


@pytest.mark.parametrize("is_nested", [False, True], ids=["layer", "part of a layer"])
def test_a_row_out_of_a_batch_holds_its_own_recurrent_state_only(is_nested):
    """MLX's own memory: a slice holds the state of all rows, and an entry of the
    prompt cache would count for one of four. Falcon-H1 has the state beside keys
    and values in one layer."""
    gc.collect()
    mx.synchronize()
    held = mx.get_active_memory()
    state = ArraysCache(2)
    for i in range(2):
        state[i] = mx.ones((4, 1 << 18))  # 1 MiB a row
    mx.eval(state.cache)
    batch = CacheList(state) if is_nested else state
    mx.clear_cache()  # a freed buffer that is larger would count with all it has
    row = batch.extract(1)
    mx.eval((row.caches[0] if is_nested else row).cache)
    del state, batch
    gc.collect()
    mx.synchronize()
    assert row.nbytes == 2 << 20
    # A scalar that another test leaves behind can go meanwhile.
    assert abs(mx.get_active_memory() - held - row.nbytes) < 1024


def window_of(tokens, size):
    """A sliding window of `size` tokens after `tokens`: 1 KiB each."""
    cache = RotatingKVCache(max_size=size)
    cache.update_and_fetch(*(mx.zeros((1, 1, tokens, 128)) for _ in range(2)))
    return cache


@pytest.mark.parametrize("last", ["its end", "without the window"])
def test_the_restore_point_that_stays_is_one_a_turn_can_go_back_to(last):
    """The state at the end is the entry itself, and a point inside a long prompt
    lacks the windows: neither may stay in place of the last usable one."""
    state = ArraysCache(1)
    state[0] = mx.zeros((1, 1, 256))
    window = window_of(8, 4)
    kib = lambda n: [mx.zeros((1, n, 256))]  # noqa: E731
    whole = {1: kib(8), 2: prefix_module.snapshot_window(window)}
    points = {3: whole, 5: whole}
    points |= {8: whole} if last == "its end" else {7: {1: kib(8)}}
    # 40 + 1 KiB and the window: with one point of 8 KiB and a window it fits.
    cache = [*kv_of(8), state, window]
    own = sum(c.nbytes for c in cache)
    point = (8 << 10) + sum(a.nbytes for a in whole[2][:2])
    store = PrefixStore(max_bytes=own + point)
    assert store.insert("m", list(range(8)), cache, points)
    [(_, entry)] = store.entries()
    assert set(entry.checkpoints) == {5}
    assert store.nbytes == own + point
    assert store.fetch("m", [*range(6), 77]).covered == 5


def test_a_window_model_resumes_from_a_small_restore_point():
    """A changed question behind a long document, read in calls of 512 tokens with a
    window of 8: the answer is that of a prompt read from its start."""
    document = [1 + i % 62 for i in range(600)]
    first, second = (
        [*document, *question] for question in ([5, 9, 13], [6, 2, 17, 21])
    )
    model = _tiny(gemma4_text, **GEMMA4_SHARED)
    with Engine(model) as engine:
        want, _ = run(engine, second, 8)
    with Engine(model) as engine:
        run(engine, first, 4, boundaries=[len(document)])
        [(_, entry)] = engine.prefix_store.entries()
        point = entry.checkpoints[len(document)]
        assert {snap[0].shape[2] for snap in point.values()} == {8}
        out, cached = run(engine, second, 8, boundaries=[len(document)])
    assert cached == len(document) and out == want


def test_a_cancelled_prompt_leaves_no_more_of_a_window_than_the_window():
    from mlx_beam.engine.request import PromptProgress

    model, prompt = _tiny(gemma4_text, **GEMMA4_SHARED), [
        1 + i % 62 for i in range(20_000)
    ]
    with Engine(model, prefill_slice=64) as engine:
        stream = engine.submit(GenerationRequest(prompt, max_tokens=4))
        while True:
            item = stream._queue.get(timeout=30)
            if isinstance(item, PromptProgress) and item.processed >= 64:
                break
        stream.cancel()
        list(stream)
        engine.stop()
        [(key, entry)] = engine.prefix_store.entries()
        windows = [entry.cache[i] for i in window_layers(entry.cache)]
    assert 64 <= len(key) < len(prompt) - 1
    assert windows and {c.keys.shape[2] for c in windows} == {8}


def test_a_window_that_can_still_be_trimmed_needs_no_restore_point():
    window = window_of(8, 16)
    cache = [*kv_of(8), window]
    store = PrefixStore(max_bytes=sum(c.nbytes for c in cache))
    points = {5: {1: prefix_module.snapshot_window(window)}}
    assert store.insert("m", list(range(8)), cache, points)
    assert store.fetch("m", [*range(6), 77]).covered == 6


def test_the_heads_history_in_the_last_restore_point_goes_first():
    """The caller's restore points stay as they are."""
    state = ArraysCache(1)
    state[0] = mx.zeros((1, 1, 256))
    point = {1: [mx.zeros((1, 8, 256))], HEAD: [mx.zeros((1, 8, 256))]}
    store = PrefixStore(max_bytes=49 << 10)
    points = {30: point}
    assert store.insert("m", list(range(40)), [*kv_of(40), state], points)
    [(_, entry)] = store.entries()
    assert set(entry.checkpoints[30]) == {1} and set(point) == {1, HEAD}
    assert store.nbytes == entry.nbytes == 49 << 10


def test_system_entries_beyond_the_budget_leave_room_on_disk_too():
    """As in RAM: the oldest system entry goes, and the conversation that fits
    beside the others is loaded."""
    sizes = [("system", 60), ("system", 60), ("assistant", 30), ("assistant", 50)]
    records = [{"cache_type": t, "nbytes": n} for t, n in sizes]
    kept = persist._within_caps(records, PrefixStore(max_bytes=100))
    assert kept == records[1:3]


def test_a_conversation_that_can_be_trimmed_goes_in_without_the_heads_history():
    """The head then starts anew, which costs drafts and no token."""
    store = PrefixStore(max_bytes=64 << 10)
    points = {n: {HEAD: [mx.zeros((1, 8, 256))]} for n in (30, 60)}
    assert store.insert("m", list(range(60)), kv_of(60), points)
    assert store.nbytes == 60 << 10 and store.fetch("m", [*range(9), 77]).covered == 9


def test_a_conversation_has_to_fit_beside_its_own_system_block():
    """The first turn with a new system block brings both entries. Together
    they are too large: the conversation is not taken in, the others stay."""
    model = tiny_llama()
    prompt = list(range(1, 41))
    with Engine(model) as engine:
        run(engine, prompt)
        one = engine.prefix_store.nbytes
    with Engine(model, prompt_cache_bytes=int(1.2 * one)) as engine:
        for n in range(3):
            run(engine, [50 + n, 3], 2)
        before = engine.prefix_store.describe()["by_type"]
        run(engine, prompt, system_end=20)
        after = engine.prefix_store.describe()
    assert before == {"assistant": 3, "system": 0}
    assert after["by_type"] == {"assistant": 3, "system": 1}
    assert after["refused_for_size"] == 1


def test_the_bytes_of_an_entry_go_with_it_whichever_way_it_goes():
    """Counted on, they leave the others ever less room, up to an empty store."""
    store = PrefixStore(max_entries=4)
    for _ in range(2):
        store.insert("m", [1, 2, 3], kv_of(3))  # the same tokens again
    assert len(store) == 1 and store.nbytes == 3 << 10
    for tokens in ([4, 5], [6, 7]):  # one system entry more than the store keeps
        store.insert("m", tokens, kv_of(2), cache_type="system")
    assert len(store) == 2 and store.nbytes == 5 << 10
    assert store.evict_one()  # for a prefill without room
    assert len(store) == 1 and store.nbytes == 2 << 10


def test_an_entry_that_was_used_stays_before_one_that_was_not():
    store = PrefixStore(max_entries=2)
    used, unused = [1, 2, 3], [4, 5, 6]
    for tokens in (used, unused):
        store.insert("m", tokens, kv_of(3))
    hit = store.fetch("m", [*used, 10])
    assert hit.covered == 3
    store.took("m", hit)
    store.insert("m", [7, 8, 9], kv_of(3))
    assert store.has("m", used) and not store.has("m", unused)


def test_a_shorter_entry_serves_where_the_longest_match_cannot_be_cut():
    """The state of a recurrent layer goes back only to a restore point, and the
    long entry has none: the system block in front of it still counts."""

    def hybrid(tokens):
        state = ArraysCache(1)
        state[0] = mx.zeros((1, 1, 256))
        return [*kv_of(tokens), state]

    store = PrefixStore()
    tokens = list(range(1, 21))
    store.insert("m", tokens[:5], hybrid(5), cache_type="system")
    store.insert("m", tokens, hybrid(20))
    hit = store.fetch("m", [*tokens[:12], 50, 51])
    assert hit is not None and hit.covered == 5
    assert hit.cache[0].offset == 5


def test_a_hit_brings_the_cache_of_its_own_entry():
    """And not that of the system block, which matches as well."""
    store = PrefixStore()
    tokens = list(range(1, 21))
    store.insert("m", tokens[:5], kv_of(5), cache_type="system")
    store.insert("m", tokens, kv_of(20))
    hit = store.fetch("m", [*tokens[:12], 50, 51])
    assert hit is not None and hit.covered == 12
    assert hit.cache[0].offset == 12


def test_a_prefix_entry_owns_only_its_own_tokens():
    """A system entry cut from a long conversation must not keep the whole
    conversation's KV buffers alive."""
    store = PrefixStore()
    caches = [KVCache()]
    k = mx.zeros((1, 1, 600, 8))
    caches[0].update_and_fetch(k, k)
    mx.eval(caches[0].keys)
    tokens = list(range(600))
    assert store.insert_prefix("m", tokens, caches, {}, 4)
    entry = store._trie.get("m", tokens[:4])
    assert entry.cache[0].offset == 4 and entry.cache[0].keys.shape[2] == 4
    assert entry.nbytes == 2 * 4 * 8 * 4  # keys + values, 4 tokens, 8 dims, fp32
    hit = store.fetch("m", tokens[:4] + [99])
    assert hit is not None and hit.covered == 4


def test_a_second_turn_replaces_the_first_entry():
    # A hybrid cannot trim, so the first turn's entry could only be dropped
    # if the second turn can be cut back to it: the snapshot taken where the
    # restored entry ends makes that possible. One entry per conversation.
    model = tiny_hybrid()
    prompt = list(range(1, 21))
    with Engine(model) as engine:
        out1, _ = run(engine, prompt)
        turn2 = prompt + out1 + [50, 51, 52]
        bounds = [len(prompt), len(prompt) + len(out1)]
        with Engine(model) as cold:
            ref2, _ = run(cold, turn2, boundaries=bounds)
        out2, cached = run(engine, turn2, boundaries=bounds)
        assert cached == len(prompt) + len(out1) and out2 == ref2
        d = engine.prefix_store.describe()
        assert d["entries"] == 1 and d["by_type"]["assistant"] == 1
        entry = engine.prefix_store._trie.get(engine.model_key, turn2 + out2)
        assert len(prompt) + len(out1) in entry.checkpoints
        # and the conversation's first turn is still served from it
        _, cached = run(engine, prompt + out1 + [60])
        assert cached == len(prompt) + len(out1)


def test_two_branches_from_one_entry_replace_it_and_keep_their_own_ends():
    model = tiny_hybrid()
    prompt = list(range(1, 21))
    with Engine(model) as engine:
        out, _ = run(engine, prompt)
        prefix = prompt + out
        a, b = prefix + [50, 51, 52], prefix + [55, 56, 57]
        with Engine(model) as cold:
            ref_a, _ = run(cold, a)
        with Engine(model) as cold:
            ref_b, _ = run(cold, b)
        out_a, cached_a = run(engine, a)
        out_b, cached_b = run(engine, b)
        assert (out_a, out_b) == (ref_a, ref_b)
        assert cached_a == cached_b == len(prefix)
        # the first turn's entry is gone, each branch is its own entry
        assert engine.prefix_store.describe()["entries"] == 2
        assert not engine.prefix_store.has(engine.model_key, prefix)
        again, cached = run(engine, a)
        assert again == ref_a and cached == len(a) - 1


def test_a_divergent_continuation_keeps_the_entry_it_branched_from():
    # Sharing a checkpoint with an entry is not extending it: nothing is
    # inherited, the entry stays, the new one has only its own checkpoints.
    model = tiny_hybrid()
    prompt = list(range(1, 25))
    with Engine(model) as engine:
        run(engine, prompt, boundaries=[12])
        div = prompt[:12] + [40] * 8
        out, cached = run(engine, div, boundaries=[12])
        assert cached == 12
        assert engine.prefix_store.describe()["entries"] == 2
        entry = engine.prefix_store._trie.get(engine.model_key, div + out)
        assert sorted(entry.checkpoints) == [12, len(div) - 1]


def _hybrid_caches(n: int):
    from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache

    kv = KVCache()
    k = mx.zeros((1, 1, n, 8))
    kv.update_and_fetch(k, k)
    rec = ArraysCache(1)
    rec.cache = [mx.full((1, 4), float(n))]
    return [kv, rec]


def _snap(value: float):
    return {1: [mx.full((1, 4), value)]}


def test_a_replaced_entry_leaves_every_restore_point_behind():
    # A longer sequence that never carried the shorter entry's checkpoints
    # (admitted before that entry existed) still inherits them on insert.
    store = PrefixStore()
    store.insert("m", list(range(10)), _hybrid_caches(10), {4: _snap(4.0)})
    store.insert("m", list(range(15)), _hybrid_caches(15), {14: _snap(14.0)})
    assert len(store) == 1
    for shared, want in ((4, 4.0), (10, 10.0)):
        hit = store.fetch("m", list(range(shared)) + [99])
        assert hit is not None and hit.covered == shared
        assert hit.cache[1].cache[0][0, 0].item() == want


def test_two_requests_restored_whole_both_keep_the_end_as_restore_point():
    # Both were admitted on the same entry; the first to finish replaces it,
    # the second must not lose the state it was restored on.
    store = PrefixStore(max_entries=1)
    base = list(range(24))
    store.insert("m", base, _hybrid_caches(24), {19: _snap(19.0)})
    first = store.fetch("m", base + [50, 51, 52])
    second = store.fetch("m", base + [55, 56, 57])
    assert sorted(first.checkpoints) == sorted(second.checkpoints) == [19, 24]
    store.insert(
        "m",
        base + [50, 51, 52, 1],
        _hybrid_caches(28),
        {**first.checkpoints, 26: _snap(26.0)},
    )
    store.insert(
        "m",
        base + [55, 56, 57, 1],
        _hybrid_caches(28),
        {**second.checkpoints, 26: _snap(26.0)},
    )
    assert len(store) == 1
    hit = store.fetch("m", base + [60])
    assert hit.covered == 24 and hit.cache[1].cache[0][0, 0].item() == 24.0


def test_parallel_continuations_of_one_turn_keep_its_end_in_the_engine():
    import threading

    # A finishes first and replaces the turn's entry; B, admitted on the
    # same entry, must still store the restore point at the turn's end.
    admitted, go = threading.Event(), threading.Event()

    class Gated(Engine):
        gate_on = None

        def _admit(self, gen, stream):
            super()._admit(gen, stream)
            if list(stream.request.tokens) == self.gate_on:
                admitted.set()
                assert go.wait(5)

    model = tiny_hybrid()
    prompt = list(range(1, 21))
    with Gated(model, prompt_cache_size=1) as engine:
        out, _ = run(engine, prompt)
        prefix = prompt + out
        a, b = prefix + [50, 51, 52], prefix + [55, 56, 57]
        engine.gate_on = a
        sa = engine.submit(GenerationRequest(a, max_tokens=1))
        assert admitted.wait(5)
        sb = engine.submit(GenerationRequest(b, max_tokens=4))
        go.set()
        list(sa)
        list(sb)
        assert sa.prompt_cached == sb.prompt_cached == len(prefix)
        assert len(engine.prefix_store) == 1  # b's entry evicted a's
        hit = engine.prefix_store.fetch(engine.model_key, prefix + [60])
        assert hit is not None and hit.covered == len(prefix)


def test_a_cancelled_prefill_is_stored_under_the_positions_it_computed():
    """The row is dropped after one prefill slice: the entry the store gets
    is keyed by the four computed positions, not the whole prompt - a
    fetch of the prompt then covers exactly what the caches hold, and a
    retry continues from there instead of skipping positions it never
    computed."""
    from mlx_beam._vendor.mlx_lm.generate import BatchGenerator
    from mlx_beam.engine.request import ResultStream

    model = tiny_llama()
    engine = Engine(model, prefill_slice=4)
    gen = BatchGenerator(
        model, prefill_slice=4, prefill_step_size=4, start_of=engine._start_of
    )
    prompt = [2, 6, 1, 2, 7, 3, 5, 4, 3, 3, 6, 7, 1, 2, 6, 5]
    stream = ResultStream(
        GenerationRequest(prompt, max_tokens=4), engine._request_cancel
    )
    try:
        engine._admit(gen, stream)
        progress, output = gen.next()
        assert not output and progress[0].progress[0] == 4
        stream.cancel()
        engine._drop_cancelled(gen)
    finally:
        gen.close()
    hit = engine.prefix_store.fetch(engine.model_key, prompt)
    assert hit is not None
    offsets = [c.offset for c in hit.cache]
    assert hit.covered == 4 and offsets == [4] * len(offsets), (hit.covered, offsets)


# -- the store on disk --------------------------------------------------------


def kv_entry(n, cache_type="assistant"):
    """An entry of one plain layer over `n` tokens."""
    kv = KVCache()
    k = mx.random.normal((1, 1, n, 8))
    v = mx.random.normal((1, 1, n, 8))
    kv.update_and_fetch(k, v)
    mx.eval(kv.keys, kv.values)
    return Entry([kv], n, {}, cache_type)


def test_an_entry_round_trips_through_the_file(tmp_path):
    """Quantized layers as packed triples, recurrent state, a boundary
    checkpoint and the head's sidecar: every array and scalar comes back
    as it was written."""
    model = tiny_hybrid_q()
    prompt = list(range(1, 25))
    with Engine(model, kv_policy=KVPolicy(bits=8)) as engine:
        out, _ = run(engine, prompt, boundaries=[12])
        entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
    key = prompt + out
    head = [
        mx.full((1, 1, 3, 8), 1.5),
        mx.full((1, 1, 3, 8), -2.0, dtype=mx.float16),
        mx.arange(32, dtype=mx.float32)[None, None],
    ]
    entry.checkpoints[12][HEAD] = head
    entry.nbytes += sum(a.nbytes for a in head)
    assert {type(c).__name__ for c in entry.cache} == {
        "MergeableQuantizedKVCache",
        "ArraysCache",
    }
    path = tmp_path / "e.1.safetensors"
    n = write_entry(str(path), key, entry, head_digest="head-1")
    got_key, got = read_entry(str(path), {"bytes": n, "head_digest": "head-1"})
    assert got_key == key
    assert_same_entry(got, entry)
    assert got.file == "e.1.safetensors"
    assert n == path.stat().st_size > 0


def test_a_damaged_or_partial_file_is_refused(tmp_path):
    entry = kv_entry(10)
    key = list(range(10))
    good = tmp_path / "good.1.safetensors"
    n = write_entry(str(good), key, entry)
    assert n > 0
    arrays, metadata = mx.load(str(good), return_metadata=True)
    for turn in ("[Infinity, null]", "[1]", "[null, 2]"):
        named = tmp_path / "turn.1.safetensors"
        mx.save_safetensors(str(named), arrays, {**metadata, "turn": turn})
        with pytest.raises(CorruptEntry):
            read_entry(str(named), {})
    for position in ('"7"', "-1", "true", "1.5", "[]", "{}"):
        named = tmp_path / "fast.1.safetensors"
        mx.save_safetensors(str(named), arrays, {**metadata, "fast_from": position})
        with pytest.raises(CorruptEntry):
            read_entry(str(named), {})
    half = tmp_path / "half.1.safetensors"
    half.write_bytes(good.read_bytes()[: n // 2])
    with pytest.raises(CorruptEntry):
        read_entry(str(half), {"bytes": n // 2})
    with pytest.raises(CorruptEntry):
        read_entry(str(half), {"bytes": n})
    with pytest.raises(IncompatibleEntry):
        read_entry(
            str(good),
            {"bytes": n, "tensors": {"key": {"shape": [11], "dtype": "int64"}}},
        )
    # A file that was never published: a .new leftover, no manifest names it.
    ns = tmp_path / "ns"
    ns.mkdir()
    stray = ns / "x.1.42.new.safetensors"
    stray.write_bytes(b"not a tensor file")
    report = persist.load_store(
        PrefixStore(), str(tmp_path), "ns", {}, "m", None, logging.getLogger("t")
    )
    assert report.partial == 1 and report.entries == 0
    assert not stray.exists()


def mixed_parts() -> list:
    """One cache of each class the format carries, and a nested CacheList,
    each of another size."""
    kv = KVCache()
    kv.update_and_fetch(mx.random.normal((1, 2, 6, 8)), mx.random.normal((1, 2, 6, 8)))
    window = RotatingKVCache(max_size=4, keep=1)
    for _ in range(6):
        window.update_and_fetch(
            mx.random.normal((1, 2, 1, 8)), mx.random.normal((1, 2, 1, 8))
        )
    state = ArraysCache(3)
    state[0] = mx.random.normal((1, 3, 8)).astype(mx.float16)
    state[2] = mx.array([[5, 6, 7]], dtype=mx.int32)
    packed = MergeableQuantizedKVCache(group_size=32, bits=8)
    packed.update_and_fetch(
        mx.random.normal((1, 2, 5, 32)), mx.random.normal((1, 2, 5, 32))
    )
    inner = KVCache()
    inner.update_and_fetch(
        mx.random.normal((1, 1, 3, 4)), mx.random.normal((1, 1, 3, 4))
    )
    parts = [kv, window, state, packed, CacheList(inner)]
    mx.eval([p.state for p in parts])
    return parts


def test_a_layer_of_several_caches_round_trips_part_by_part(tmp_path):
    """A layer that holds several caches (an attention's keys and values
    and its indexer's) is written part by part and read back bit-equal,
    each part with its own class and arrays; a part the format does not
    carry is named as such and refused at the load."""
    parts = mixed_parts()
    entry = Entry([CacheList(*parts), kv_entry(6).cache[0]], 6, {}, "system")
    assert persist.unsupported(entry.cache) == []
    key = list(range(6))
    path = tmp_path / "pair.1.safetensors"
    n = write_entry(str(path), key, entry)
    got_key, got = read_entry(str(path), {"bytes": n})
    assert got_key == key and isinstance(got.cache[0], CacheList)
    assert [type(c) for c in got.cache[0].caches] == [type(c) for c in parts]
    assert_same_entry(got, entry)

    class Pairs(CacheList):
        pass

    assert persist.unsupported([CacheList(KVCache(), ChunkedKVCache(4))]) == [
        "ChunkedKVCache"
    ]
    assert persist.unsupported([Pairs(KVCache())]) == ["Pairs"]
    arrays, metadata = mx.load(str(path), return_metadata=True)
    metadata["classes"] = metadata["classes"].replace(
        '"KVCache"', '"ChunkedKVCache"', 1
    )
    mx.save_safetensors(str(tmp_path / "foreign.1.safetensors"), arrays, metadata)
    with pytest.raises(IncompatibleEntry):
        read_entry(str(tmp_path / "foreign.1.safetensors"), {})


def saved_cache_lists(tmp_path) -> tuple:
    """A namespace with two entries that each hold a layer of two caches;
    the folder and the manifest."""
    store = PrefixStore()
    for kind, key in (("system", [1, 2, 3, 4]), ("assistant", [1, 2, 3, 4, 5])):
        pair = CacheList(*(kv_entry(len(key)).cache[0] for _ in range(2)))
        store.insert("m", key, [pair, kv_entry(len(key)).cache[0]], {}, kind)
    log = logging.getLogger("t")
    saved = persist.save_store(store, str(tmp_path), "ns", {}, 30.0, 2**30, log)
    assert saved.entries == 2
    ns = tmp_path / "ns"
    return ns, manifest(ns)


def test_a_cache_list_the_model_does_not_build_is_a_corrupt_entry(tmp_path):
    """Well-formed files whose layers differ from the caches the model builds
    for the store are corrupt entries, whatever the depth; files that match
    load."""
    tree = [["KVCache", "KVCache"], "KVCache"]
    log = logging.getLogger("t")
    good = tmp_path / "good"
    saved_cache_lists(good)
    report = persist.load_store(
        PrefixStore(), str(good), "ns", {}, "m", None, log, classes=tree
    )
    assert (report.entries, report.corrupt) == (2, 0)

    def kv(n):
        return kv_entry(n).cache[0]

    store = PrefixStore()
    for key, layer in (
        ([1, 2, 3, 4], CacheList(CacheList(kv(4), kv(4)), kv(4))),
        ([5, 6, 7, 8, 9], CacheList(kv(5))),
    ):
        store.insert("m", key, [layer, kv(len(key))], {}, "system")
    assert (
        persist.save_store(store, str(tmp_path), "ns", {}, 30.0, 2**30, log).entries
        == 2
    )
    report = persist.load_store(
        PrefixStore(), str(tmp_path), "ns", {}, "m", None, log, classes=tree
    )
    assert (report.entries, report.corrupt) == (0, 2)
    assert not list((tmp_path / "ns").glob("*.safetensors"))


def emptied(metadata: dict) -> None:
    scalars = json.loads(metadata["scalars"])
    scalars["0"] = []
    metadata["scalars"] = json.dumps(scalars)
    metadata["classes"] = json.dumps([[], "KVCache"])


def nested(depth: int):
    def damage(metadata: dict) -> None:
        metadata["classes"] = "[" * depth + "]" * depth

    return damage


def not_json(metadata: dict) -> None:
    metadata["classes"] = "[[KVCache"


@pytest.mark.parametrize(
    "classes",
    [None, [["KVCache", "KVCache"], "KVCache"]],
    ids=["without the model's tree", "with the model's tree"],
)
@pytest.mark.parametrize(
    "damage",
    # 5 000 is past the interpreter's recursion limit and inside the JSON
    # decoder's; 100 000 is past both.
    [emptied, nested(5_000), nested(100_000), not_json],
    ids=["empty", "deep", "deeper than the decoder", "not JSON"],
)
def test_a_damaged_cache_list_is_a_corrupt_entry(tmp_path, damage, classes):
    """A file whose layer is an empty or a deeply nested CacheList, or whose
    classes are not JSON, is a corrupt entry: removed and counted, and the
    next entry still loads."""
    ns, written = saved_cache_lists(tmp_path)
    rec = written["entries"][0]
    path = ns / rec["file"]
    arrays, metadata = mx.load(str(path), return_metadata=True)
    damage(metadata)
    mx.save_safetensors(str(path), arrays, metadata)
    rec["bytes"] = path.stat().st_size
    (ns / "manifest.json").write_text(json.dumps(written))
    report = persist.load_store(
        PrefixStore(),
        str(tmp_path),
        "ns",
        {},
        "m",
        None,
        logging.getLogger("t"),
        classes=classes,
    )
    assert (report.corrupt, report.entries, report.failures) == (1, 1, 0)
    assert not path.exists()


def test_a_reader_of_the_format_before_cache_lists_finds_their_file_incompatible(
    tmp_path, monkeypatch
):
    """A file with a layer of several caches is of a format that a reader
    of the format before cannot read: it is a miss of another format, not a
    damaged file."""
    entry = Entry([CacheList(*mixed_parts())], 6, {}, "system")
    path = tmp_path / "pair.1.safetensors"
    write_entry(str(path), list(range(6)), entry)
    monkeypatch.setattr(persist, "FORMAT", 1)
    with pytest.raises(IncompatibleEntry):
        read_entry(str(path), {})


def test_an_image_entry_needs_the_same_vision_identity(tmp_path):
    entry = kv_entry(4)
    image_key = [-5, -6, 3, 7]  # two image ids, as cache_key builds them
    path = tmp_path / "img.1.safetensors"
    n = write_entry(str(path), image_key, entry, vision={"package": "1.0"})
    assert n > 0
    with pytest.raises(IncompatibleEntry):
        read_entry(str(path), {"vision": {"package": "2.0"}})
    got_key, _ = read_entry(str(path), {"vision": {"package": "1.0"}})
    assert got_key == image_key
    text = tmp_path / "text.1.safetensors"
    write_entry(str(text), [3, 7, 9, 11], entry, vision={"package": "1.0"})
    got_key, _ = read_entry(str(text), {"vision": {"package": "2.0"}})
    assert got_key == [3, 7, 9, 11]


def counting_restore(monkeypatch):
    restored = []
    real = prefix_module.restore_window

    def counting(c, snap):
        restored.append(snap)
        real(c, snap)

    monkeypatch.setattr(prefix_module, "restore_window", counting)
    return restored


@pytest.mark.exactness
@pytest.mark.parametrize(
    "name, policy",
    [
        ("muse_glimmer", None),
        ("muse_glimmer", KVPolicy(bits=8, group_size=32)),
        ("gpt_oss", None),
    ],
)
def test_a_rotated_window_round_trips_with_its_checkpoint(
    tmp_path, monkeypatch, name, policy
):
    """A sliding layer that rotated before the boundary: the file carries
    the ring and its scalars, the boundary snapshot restores after the
    restart, and the continuation is the warm engine's."""
    model = tiny(name)
    n = len(SYSTEM)
    kw = {} if policy is None else {"kv_policy": policy}
    with Engine(model, **kw) as ref:
        run(ref, SYSTEM + A, boundaries=[n])
        tokens_r, cached_r = run(ref, SYSTEM + B, boundaries=[n])
    assert cached_r == n
    a = Engine(model, prompt_cache_dir=str(tmp_path), cache_identity=IDENTITY, **kw)
    with a:
        wait_loaded(a)
        out_a, _ = run(a, SYSTEM + A, boundaries=[n])
        kept = a.prefix_store._trie.get(a.model_key, SYSTEM + A + out_a)
    windows = window_layers(kept.cache)
    assert windows and all(not kept.cache[i].is_trimmable() for i in windows)
    ns = the_namespace(tmp_path)
    (rec,) = manifest(ns)["entries"]
    got_key, got = read_entry(str(ns / rec["file"]), rec)
    assert got_key == SYSTEM + A + out_a
    assert_same_entry(got, kept)
    for i in windows:
        assert_same_state(got.checkpoints[n][i], kept.checkpoints[n][i])
    restored = counting_restore(monkeypatch)
    b = Engine(model, prompt_cache_dir=str(tmp_path), cache_identity=IDENTITY, **kw)
    with b:
        wait_loaded(b)
        tokens_b, cached_b = run(b, SYSTEM + B, boundaries=[n])
    assert cached_b == n == cached_r and tokens_b == tokens_r
    assert len(restored) == len(windows)
    for snap, i in zip(restored, windows, strict=True):
        assert_same_state(snap, got.checkpoints[n][i])
    if policy is None:
        assert plain(model, SYSTEM + B, 4) == tokens_b


@pytest.mark.parametrize("name", ["muse_glimmer", "gpt_oss"])
def test_a_system_entry_is_taken_whole_after_a_restart(tmp_path, monkeypatch, name):
    model = tiny(name)
    n = len(SYSTEM)
    with Engine(model) as ref:
        run(ref, SYSTEM + A, boundaries=[n], system_end=n)
        tokens_r, cached_r = run(ref, SYSTEM + B, boundaries=[n], system_end=n)
    assert cached_r == n
    with Engine(model, prompt_cache_dir=str(tmp_path), cache_identity=IDENTITY) as a:
        wait_loaded(a)
        run(a, SYSTEM + A, boundaries=[n], system_end=n)
    assert len(manifest(the_namespace(tmp_path))["entries"]) == 2
    restored = counting_restore(monkeypatch)
    with Engine(model, prompt_cache_dir=str(tmp_path), cache_identity=IDENTITY) as b:
        wait_loaded(b)
        tokens_b, cached_b = run(b, SYSTEM + B, boundaries=[n], system_end=n)
    assert cached_b == n and restored == [] and tokens_b == tokens_r


def test_a_save_without_time_for_one_entry_leaves_the_folder_as_it_is(tmp_path):
    """What an earlier start wrote is worth more than an empty folder."""
    log = logging.getLogger("t")
    saved, late = PrefixStore(), PrefixStore()
    saved.insert("m", [1, 2, 3, 4, 5], kv_entry(5).cache)
    late.insert("m", [7, 8, 9], kv_entry(3).cache)
    persist.save_store(saved, str(tmp_path), "ns", {}, 30.0, 10**12, log)
    before = manifest(tmp_path / "ns")
    report = persist.save_store(late, str(tmp_path), "ns", {}, 0.0, 10**12, log)
    assert (report.entries, report.skipped_entries) == (0, 1)
    assert manifest(tmp_path / "ns") == before and report.disk_bytes > 0
    [file] = (tmp_path / "ns").glob("*.safetensors")
    assert file.name == before["entries"][0]["file"]


def test_entries_are_saved_system_first_then_newest(tmp_path, monkeypatch):
    """Within the budget the system entries go first, then the newest
    conversations; what does not fit is counted, not written."""
    store = PrefixStore()
    store.insert("m", [1, 2, 3], kv_entry(3, "system").cache, cache_type="system")
    store.insert("m", [1, 2, 3, 4, 5], kv_entry(5).cache)
    store.insert("m", [7, 8, 9], kv_entry(3).cache)
    assert [e.cache_type for _, e in store.entries()] == [
        "system",
        "assistant",
        "assistant",
    ]
    assert [k for k, _ in store.entries()] == [[1, 2, 3], [7, 8, 9], [1, 2, 3, 4, 5]]
    clock = fake_clock(monkeypatch)
    real = persist.write_tensors

    def slow(*args, **kwargs):
        n = real(*args, **kwargs)
        clock.now += 5.0
        return n

    monkeypatch.setattr(persist, "write_tensors", slow)
    report = persist.save_store(
        store, str(tmp_path), "ns", {}, 1.0, 10**12, logging.getLogger("t")
    )
    assert report.entries == 1 and report.skipped_entries == 2
    m = manifest(tmp_path / "ns")
    assert [(e["cache_type"], e["length"]) for e in m["entries"]] == [("system", 3)]

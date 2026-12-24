"""When a quantized KV cache becomes quantized: after the prefill (exact,
the default) or as it is written (quantized). The acceptance: the exact
mode computes what mlx-lm's `generate_step` computes with
`quantized_kv_start` at the prompt's end - to the bit, whatever the
prefill chunking - and the store never holds a layer at model precision.
(mlx-lm's default start of 5000 leaves shorter prompts unquantized; a
start of 0 quantizes after every chunk; neither is a reference here.)"""

import copy
import functools
import gc
import threading
import time

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.generate import (
    BatchGenerator,
    _cache_arrays,
    _merge_caches,
    generate_step,
)
from mlx_beam._vendor.mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_beam.engine import Engine, GenerationRequest, KVPolicy
from mlx_beam.engine.kv import (
    DeferredBatchKVCache,
    DeferredQuantizedKVCache,
    for_prefill,
    for_store,
    make_request_cache,
)
from mlx_beam.engine.kv_batch import MergeableQuantizedKVCache
from mlx_beam.engine.request import PromptProgress
from tests.test_quantized_kv import tiny_llama
from tests.test_speculative import submit_together

PROMPT = [3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43] * 35  # 420 tokens


def prefill(model, caches, tokens):
    for i in range(0, len(tokens), 512):
        model(mx.array([tokens[i : i + 512]]), cache=caches)
        mx.eval([c.state for c in caches])


def logprobs(model, caches, last):
    logits = model(mx.array([[last]]), cache=caches)[0, -1].astype(mx.float32)
    return logits - mx.logsumexp(logits)


def mlx_lm_way(model, tokens, bits, chunk=512):
    """mlx-lm's own generate_step, quantizing at the prompt's end: the
    reference the exact mode is held to."""
    gen = generate_step(
        mx.array(tokens),
        model,
        max_tokens=1,
        kv_bits=bits,
        kv_group_size=64,
        prefill_step_size=chunk,
        quantized_kv_start=len(tokens) - 1,
    )
    _, ref = next(gen)
    mx.eval(ref)
    gen.close()
    return ref


def first_event(engine, tokens):
    return next(
        iter(engine.submit(GenerationRequest(tokens, max_tokens=1, top_logprobs=5)))
    )


@pytest.mark.parametrize("chunk", [512, 64])
def test_exact_prefill_matches_generate_step_bit_for_bit_and_quantized_does_not(chunk):
    model = tiny_llama()
    for bits in (8, 4):
        ref = mlx_lm_way(model, PROMPT, bits, chunk)
        gaps = {}
        for mode in ("exact", "quantized"):
            with Engine(
                model,
                kv_policy=KVPolicy(bits=bits, prefill=mode),
                prefill_step_size=chunk,
                prefill_slice=chunk,
            ) as engine:
                ev = first_event(engine, PROMPT)
                gaps[mode] = max(abs(ref[t].item() - lp) for t, lp in ev.top_logprobs)
                # Whatever the prefill did, the store holds quantized layers.
                entry = engine.prefix_store._trie.get(
                    engine.model_key, PROMPT + [ev.token]
                )
                assert all(
                    isinstance(c, MergeableQuantizedKVCache) for c in entry.cache
                )
        assert gaps["exact"] == 0.0, gaps
        assert gaps["quantized"] > 0.001, gaps


def test_generate_step_with_its_default_start_is_not_the_reference():
    # The default quantized_kv_start of 5000 never quantizes a 420-token
    # prompt; a start of 0 quantizes after every chunk. Both differ from
    # the exact mode - the reference is the start at the prompt's end.
    model = tiny_llama()
    exact = mlx_lm_way(model, PROMPT, 8, 64)
    for start in (5000, 0):
        gen = generate_step(
            mx.array(PROMPT),
            model,
            max_tokens=1,
            kv_bits=8,
            kv_group_size=64,
            prefill_step_size=64,
            quantized_kv_start=start,
        )
        _, other = next(gen)
        mx.eval(other)
        gen.close()
        assert mx.abs(exact - other).max().item() > 0.0005, start


def test_default_policy_is_exact_and_the_request_cache_says_so():
    model = tiny_llama()
    policy = KVPolicy(bits=8)
    assert policy.prefill == "exact"
    caches = make_request_cache(model, policy)
    assert all(isinstance(c, DeferredQuantizedKVCache) for c in caches)
    # Not `bits`: that name is what routes attention to the quantized kernels.
    assert not any(hasattr(c, "bits") for c in caches)
    with Engine(model, kv_policy=policy) as engine:
        applied = engine.health()["kv"]["applied"]
        assert {(e["bits"], e["prefill"]) for e in applied} == {(8, "exact")}


def test_a_stored_prefix_comes_back_exact_for_the_next_turn():
    # The hit is dequantized for the prefill and quantized again when
    # stored; the second turn matches a reference that does the same with
    # plain mlx-lm calls.
    model = tiny_llama()
    turn1 = PROMPT[:200]
    bits = 4
    with Engine(model, kv_policy=KVPolicy(bits=bits)) as engine:
        ev = first_event(engine, turn1)
        turn2 = turn1 + [ev.token] + [5, 9, 13]
        ev2 = first_event(engine, turn2)
        assert engine.prefix_store.stats.tokens_restored == len(turn1) + 1
    # Reference with plain calls: turn 1 the mlx-lm way, the generated token
    # written into the quantized cache by the decode step, the prefix back at
    # model precision for the new tokens, quantized again for the last one.
    caches = make_prompt_cache(model)
    prefill(model, caches, turn1[:-1])
    for i, c in enumerate(caches):
        if type(c) is KVCache:
            caches[i] = c.to_quantized(group_size=64, bits=bits)
    model(mx.array([turn1[-1:]]), cache=caches)
    model(mx.array([[ev.token]]), cache=caches)
    for c in caches:
        if hasattr(c, "bits"):
            c.__class__ = MergeableQuantizedKVCache
    caches = for_prefill(caches, KVPolicy(bits=bits))
    prefill(model, caches, turn2[len(turn1) + 1 : -1])
    caches = for_store(caches)
    ref = logprobs(model, caches, turn2[-1])
    assert max(abs(ref[t].item() - lp) for t, lp in ev2.top_logprobs) == 0.0


def test_dequantize_and_requantize_round_trip_keeps_the_data():
    kv = KVCache()
    k = mx.random.normal((1, 2, 300, 64))
    v = mx.random.normal((1, 2, 300, 64))
    kv.update_and_fetch(k, v)
    stored = kv.to_quantized(group_size=64, bits=8)
    stored.__class__ = MergeableQuantizedKVCache
    back = for_prefill([stored], KVPolicy(bits=8))[0]
    assert isinstance(back, DeferredQuantizedKVCache) and back.offset == 300
    again = for_store([back])[0]
    assert isinstance(again, MergeableQuantizedKVCache)
    # The prefix keeps its codes; only tokens added later are quantized fresh.
    for a, b in zip(stored.keys, again.keys, strict=True):
        assert mx.array_equal(a[..., :300, :], b[..., :300, :])
    for a, b in zip(stored.values, again.values, strict=True):
        assert mx.array_equal(a[..., :300, :], b[..., :300, :])
    # The quantized policy keeps the stored form as it is.
    assert for_prefill([stored], KVPolicy(bits=8, prefill="quantized"))[0] is stored


def test_a_cancelled_exact_prefill_is_stored_quantized():
    model = tiny_llama()
    prompt = [2, 6, 1, 2, 7, 3, 5, 4, 3, 3, 6, 7, 1, 2, 6, 5]
    with Engine(model, kv_policy=KVPolicy(bits=8), prefill_slice=4) as engine:
        stream = engine.submit(GenerationRequest(prompt, max_tokens=4))
        while True:
            item = stream._queue.get(timeout=30)
            if isinstance(item, PromptProgress) and item.processed >= 4:
                break
        stream.cancel()
        for _ in stream:
            pass
        for _ in range(50):
            if engine.prefix_store.describe()["entries"]:
                break
            time.sleep(0.05)
        key = next(k for _, k in engine.prefix_store._lru["assistant"])
        entry = engine.prefix_store._trie.get(engine.model_key, list(key))
        assert all(isinstance(c, MergeableQuantizedKVCache) for c in entry.cache)
        again = engine.submit(GenerationRequest(prompt, max_tokens=2))
        list(again)
        assert again.prompt_cached >= 4


def stored_layer(tokens):
    """A quantized layer as the store keeps it, in a buffer longer than its tokens."""
    kv = KVCache()
    kv.update_and_fetch(
        mx.random.normal((1, 2, tokens, 64)), mx.random.normal((1, 2, tokens, 64))
    )
    stored = kv.to_quantized(group_size=64, bits=8)
    stored.__class__ = MergeableQuantizedKVCache
    return stored


def test_a_fully_restored_row_hands_over_without_pinning_its_codes():
    # A prefix shorter than the stored buffer: only then are the restored
    # codes a copy of their own that can be left behind.
    entry = [stored_layer(19), stored_layer(19)]
    mx.eval(*_cache_arrays(entry))
    # What earlier tests left must not come free between two readings.
    gc.collect()
    active = []
    for _ in range(40):
        batch = _merge_caches([for_prefill(copy.deepcopy(entry), KVPolicy(bits=8))])
        batch = [c.quantized() for c in batch]
        mx.eval(*_cache_arrays(batch))
        mx.synchronize()
        active.append(mx.get_active_memory())
    # Equal to the byte: the allocator books small buffers exactly, and a
    # threshold would let a holder of a few 8-byte arrays through.
    assert active[39] == active[9]


def codes(tokens):
    return mx.quantize(
        mx.random.normal((1, 2, tokens, 64)).astype(mx.float16), group_size=64, bits=8
    )


def assert_restored_codes(got, fp, prefix, pad):
    """`got` is `fp` quantized, with the prefix's codes at [pad, pad + n)."""
    fresh = mx.quantize(fp, group_size=64, bits=8)
    n = 0 if prefix is None else prefix[0].shape[2]
    for j in range(3):
        assert got[j].shape == fresh[j].shape and got[j].dtype == fresh[j].dtype
        assert mx.array_equal(got[j][..., :pad, :], fresh[j][..., :pad, :])
        if prefix is not None:
            assert mx.array_equal(got[j][..., pad : pad + n, :], prefix[j])
        assert mx.array_equal(got[j][..., pad + n :, :], fresh[j][..., pad + n :, :])


def handed_over(left_padding, length, used, prefixes):
    batch = DeferredBatchKVCache(left_padding)
    shape = (len(left_padding), 2, length, 64)
    batch.keys = mx.random.normal(shape).astype(mx.float16)
    batch.values = mx.random.normal(shape).astype(mx.float16)
    batch._idx = used
    batch.packed_prefixes = prefixes
    q = batch.quantized()
    assert q._idx == used and (q.bits, q.group_size) == (8, 64)
    for row, (prefix, pad) in enumerate(zip(prefixes, left_padding, strict=True)):
        for part, (got, fp) in enumerate(
            ((q.keys, batch.keys), (q.values, batch.values))
        ):
            assert_restored_codes(
                tuple(a[row : row + 1] for a in got),
                fp[row : row + 1],
                None if prefix is None else prefix[part],
                pad,
            )
    return q


def test_the_handover_keeps_restored_codes_and_quantizes_the_rest():
    mx.random.seed(3)
    # Padding, prefix and a prefilled rest; a row without a prefix between.
    handed_over(
        [5, 12, 0], 40, 20, [(codes(7), codes(7)), None, (codes(12), codes(12))]
    )
    # One row that is its prefix and nothing else.
    handed_over([0], 19, 19, [(codes(19), codes(19))])
    # Two rows, each ending with its prefix.
    handed_over([0, 12], 19, 19, [(codes(19), codes(19)), (codes(7), codes(7))])
    # The store's way: a prefix and a rest of a few tokens, down to one.
    for rest in (3, 1):
        back = for_prefill([stored_layer(19)], KVPolicy(bits=8))[0]
        prefix = back.packed_prefix
        back.keys = mx.concatenate(
            [back.keys, mx.random.normal((1, 2, rest, 64))], axis=2
        )
        back.values = mx.concatenate(
            [back.values, mx.random.normal((1, 2, rest, 64))], axis=2
        )
        back.offset += rest
        stored = back.to_quantized()
        assert isinstance(stored, MergeableQuantizedKVCache)
        assert stored.offset == 19 + rest
        assert_restored_codes(stored.keys, back.keys, prefix[0], 0)
        assert_restored_codes(stored.values, back.values, prefix[1], 0)


def test_a_waiting_prefill_does_not_keep_the_rows_handed_over_beside_it():
    """A restored row joins the prompt batch for one call and leaves for
    decoding. The cache of the rows that still prefill keeps its codes
    alive until their next call, so that call must come while such rows
    arrive."""
    model = tiny_llama()
    model.set_dtype(mx.float16)
    policy = KVPolicy(bits=8)

    def fresh():
        return [DeferredQuantizedKVCache(8, 64) for _ in model.layers]

    prefix = [1 + i % 60 for i in range(256)]
    entry = fresh()
    model(mx.array([prefix]), cache=entry)
    entry = for_store(entry)
    mx.eval(*_cache_arrays(entry))
    one = sum(a.nbytes for a in _cache_arrays(entry))

    def restored():
        cache = copy.deepcopy(entry)
        for c in cache:
            c.trim(1)
        return for_prefill(cache, policy)

    gen = BatchGenerator(
        model, max_tokens=2, stop_tokens=[], prefill_slice=8, prefill_batch_size=2
    )
    # Long enough that it still waits at the last reading.
    (waiting,) = gen.insert([[1 + i % 60 for i in range(4000)]], caches=[fresh()])
    active, sent, answered = {}, 0, False
    while sent < 180:
        if not gen._unprocessed_sequences:
            gen.insert([prefix[-1:]], caches=[restored()])
            sent += 1
            if sent in (20, 180):
                mx.synchronize()
                active[sent] = mx.get_active_memory()
        _, generated = gen.next()
        answered = answered or any(r.uid == waiting for r in generated)
    gen.close()
    assert not answered
    # Bound 40 * one. Measured 160.0 * one when the rows are held for good,
    # 7.1 * one with the guard: the waiting row's own cache (2026-12-06,
    # M4 Pro, mlx 0.32.5).
    assert active[180] - active[20] < 40 * one


# A first turn and what the second adds. Two share their first, another one is as
# long as theirs, and two are new: they have none.
CONVERSATIONS = [
    ([3, 7, 11, 13, 17] * 8, [5, 9, 13, 21] * 3),
    ([2, 6, 1, 2, 8] * 5, [33, 35, 37, 39, 41]),
    ([23, 29, 31, 37, 41, 43] * 10, [50, 52, 54] * 4),
    ([23, 29, 31, 37, 41, 43] * 10, [9, 8, 7, 6] * 3),
    ([], [44, 46, 48, 49] * 4),
    ([43, 41, 37, 31, 29, 23] * 10, [15, 16, 18] * 4),
    ([], [10, 12, 14, 15] * 3),
]


def first_codes(caches, n):
    """The codes of the first `n` tokens in a stored cache list."""
    parts = [part for c in caches for part in (c.keys, c.values)]
    return [a[..., :n, :] for part in parts for a in part]


def assert_same_codes(got, want):
    assert len(got) == len(want) > 0
    assert all(mx.array_equal(g, w).item() for g, w in zip(got, want, strict=True))


def second_turns(model, prefill, rows, order, are_together):
    """The events of each conversation's second turn, by its index; `rows` prompts
    are read at a time."""
    with Engine(
        model,
        kv_policy=KVPolicy(bits=4, prefill=prefill),
        prompt_concurrency=rows,
        prefill_slice=4,
    ) as engine:

        def codes_of(tokens):
            """What the prompt cache holds of `tokens`, by entry."""
            n = len(tokens)
            return [
                first_codes(entry.cache, n)
                for key, entry in engine.prefix_store.entries()
                if list(key[:n]) == tokens
            ]

        firsts = [
            [*prompt, first_event(engine, prompt).token] if prompt else []
            for prompt, _ in CONVERSATIONS
        ]
        kept = [(first, codes_of(first)) for first in firsts if first]
        requests = [
            GenerationRequest(
                firsts[i] + CONVERSATIONS[i][1], max_tokens=3, top_logprobs=64
            )
            for i in order
        ]
        if are_together:
            streams = submit_together(engine, requests)
            events = [list(stream) for stream in streams]
        else:
            streams, events = [], []
            for request in requests:
                streams.append(engine.submit(request))
                events.append(list(streams[-1]))
        assert [s.prompt_cached for s in streams] == [len(firsts[i]) for i in order]
        for first, [before] in kept:
            after = codes_of(first)
            assert after
            for held in after:
                assert_same_codes(held, before)
    return dict(zip(order, events, strict=True))


@functools.cache
def answers_alone(prefill):
    order = range(len(CONVERSATIONS))
    return second_turns(tiny_llama(), prefill, 2, order, are_together=False)


@pytest.mark.parametrize(
    "rows, order",
    [
        (2, (0, 1, 2, 3, 4)),
        (2, (4, 1, 2, 0, 3)),
        (2, (2, 0, 3, 1, 4)),
        (2, (2, 5, 0, 1, 3)),
        (2, (0, 6, 1, 2, 3)),
        (3, (0, 1, 2, 3, 4)),
        (3, (1, 4, 2, 0, 3)),
        (3, (0, 2, 4, 1, 3)),
        (3, (0, 2, 3, 1, 4)),
    ],
)
@pytest.mark.parametrize("prefill", ["exact", "quantized"])
def test_conversations_side_by_side_keep_their_own_content(prefill, rows, order):
    """Each answers as it does alone, and what the prompt cache held of it stays as
    it was, bit for bit. In these orders rows leave the batch from the front, the
    middle, the back or together, and others join behind those that stay, one or
    two at once."""
    alone = answers_alone(prefill)
    together = second_turns(tiny_llama(), prefill, rows, order, are_together=True)
    for i in order:
        for got, want in zip(together[i], alone[i], strict=True):
            # 2e-6 apart here, up to 3e-3 where rounding moves a code by a step;
            # content in a wrong place moves one answer by 0.13 to 5 (2026-12-24,
            # M5 Ultra, on the CPU).
            assert dict(got.top_logprobs) == pytest.approx(
                dict(want.top_logprobs), abs=0.05
            ), f"conversation {i}"


# 2e-6 apart at most, on the CPU and on Metal, and up to 3e-3 where rounding moves a
# code by a step; four tokens with the keys of another row move an answer by 0.08
# (2026-12-24, M5 Ultra).
SAME_ANSWER = 0.01


@pytest.mark.parametrize("cancelled", [0, 1])
@pytest.mark.parametrize("rounds, is_writing", [(1, False), (8, True)])
@pytest.mark.parametrize("prefill", ["exact", "quantized"])
def test_a_cancelled_row_takes_its_own_content_and_no_other(
    prefill, rounds, is_writing, cancelled
):
    """While its prompt is read and while it writes: a retry goes on as behind the
    same row cancelled alone, and the row beside it answers as it does where nobody
    cancels."""
    model, policy = tiny_llama(), KVPolicy(bits=4, prefill=prefill)
    pair = [CONVERSATIONS[0], CONVERSATIONS[2]]
    entries = []
    for prompt, _ in pair:
        entry = make_request_cache(model, policy)
        model(mx.array([prompt]), cache=entry)
        entries.append(for_store(entry))

    def run(rows, is_cancelled=True):
        """The log probabilities by row, and what the cancelled one leaves."""
        gen = BatchGenerator(
            model, max_tokens=12, stop_tokens=[], prefill_slice=4, decode_share=0
        )
        uids = gen.insert(
            [pair[row][1] for row in rows],
            caches=[for_prefill(copy.deepcopy(entries[r]), policy) for r in rows],
            all_tokens=[list(pair[row][0]) for row in rows],
        )
        row_of = dict(zip(uids, rows, strict=True))
        written, taken = {row: [] for row in rows}, None
        for at in range(30):
            if is_cancelled and at == rounds:
                uid = uids[rows.index(cancelled)]
                taken = gen.remove([uid], return_prompt_caches=True)[uid]
            _, generated = gen.next()
            for r in generated:
                written[row_of[r.uid]].append(r.logprobs)
        gen.close()
        return written, taken

    def retried(caches, tokens):
        """The log probabilities behind three more tokens."""
        gen = BatchGenerator(model, max_tokens=1, stop_tokens=[], decode_share=0)
        gen.insert(
            [[7, 5, 3]],
            caches=[for_prefill(copy.deepcopy(caches), policy)],
            all_tokens=[list(tokens)],
        )
        answers = [r.logprobs for _ in range(5) for r in gen.next()[1]]
        gen.close()
        [answer] = answers
        return answer

    stays = 1 - cancelled
    want = run([0, 1], is_cancelled=False)[0][stays]
    written, (caches, tokens) = run([0, 1])
    _, (caches_alone, tokens_alone) = run([cancelled])
    assert tokens == tokens_alone
    assert (len(tokens) > sum(map(len, pair[cancelled]))) == is_writing
    caches, n = for_store(caches), len(pair[cancelled][0])
    assert_same_codes(first_codes(caches, n), first_codes(entries[cancelled], n))
    retries = retried(caches, tokens), retried(for_store(caches_alone), tokens_alone)
    assert len(written[stays]) == len(want) == 12
    for a, b in [retries, *zip(written[stays], want, strict=True)]:
        assert mx.abs(a - b).max().item() < SAME_ANSWER


@pytest.mark.parametrize("prefill", ["exact", "quantized"])
def test_rows_cancelled_at_once_leave_each_its_own_content(prefill, monkeypatch):
    """The worker waits in the middle of the prompts until all cancels are there,
    and takes them in one round."""
    model, policy = tiny_llama(), KVPolicy(bits=4, prefill=prefill)
    prompts = [CONVERSATIONS[0][0], CONVERSATIONS[2][0]]
    step = BatchGenerator.next

    def retries_after_a_cancel(asked):
        """What the retry of each prompt answers from the part that was read."""
        are_read, are_cancelled, rounds = threading.Event(), threading.Event(), []

        def step_and_wait(gen):
            responses = step(gen)
            rounds.append(responses)
            if len(rounds) == 3:
                are_read.set()
                assert are_cancelled.wait(60)
            return responses

        with Engine(model, kv_policy=policy, prefill_slice=4) as engine:
            monkeypatch.setattr(BatchGenerator, "next", step_and_wait)
            requests = [GenerationRequest(p, max_tokens=4) for p in asked]
            streams = submit_together(engine, requests)
            assert are_read.wait(60)
            for stream in streams:
                stream.cancel()
            are_cancelled.set()
            assert [list(stream) for stream in streams] == [[] for _ in asked]
            answers = []
            for prompt in asked:
                request = GenerationRequest(prompt, max_tokens=1, top_logprobs=64)
                stream = engine.submit(request)
                [event] = stream
                assert stream.prompt_cached == 12
                answers.append(dict(event.top_logprobs))
        return answers

    want = [answer for p in prompts for answer in retries_after_a_cancel([p])]
    got = retries_after_a_cancel(prompts)
    for a, b in zip(got, want, strict=True):
        assert a == pytest.approx(b, abs=SAME_ANSWER)

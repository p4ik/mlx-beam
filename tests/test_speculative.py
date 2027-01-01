"""The verify path on a tiny hybrid: whatever the proposer drafts - nothing
right, everything right, or a ragged mix - the committed tokens are the
plain greedy transcript, the caches hold exactly the committed tokens, and
finishes inside a block cut the block short."""

import copy
import itertools
import json
import random
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_beam._vendor.mlx_lm.generate import BatchGenerator
from mlx_beam._vendor.mlx_lm.models import qwen3_5, qwen3_next
from mlx_beam._vendor.mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_beam.engine import Engine, EngineDead, GenerationRequest, KVPolicy
from mlx_beam.engine.kv_batch import BatchQuantizedKVCache, MergeableQuantizedKVCache
from mlx_beam.engine.prefix import HEAD
from mlx_beam.engine.proposer import (
    BundledHeadProposer,
    MTPHead,
    NextNHead,
    load_bundled_head,
    shift_norms,
    trunk,
)
from mlx_beam.engine.regulator import PROBE_EVERY
from mlx_beam.engine.request import SamplingParams
from mlx_beam.engine.speculative import (
    RollbackUnsupported,
    SpeculativeGenerationBatch,
    arm,
    rollback_recurrent,
    rollback_window,
    take_back,
    width_check,
)
from mlx_beam.engine.thinking import ReasoningLimits, ThinkingBudget
from tests.lazy_arrays import Table, computed_in_another_thread, lazy
from tests.test_engine import TINY_QWEN35_WRAPPED
from tests.test_vendor_mlx_lm import TINY_HYBRID

# What a package manifest begins with.
MANIFEST_HEAD = {"format": "beam", "version": 2, "compatible_from": 2}


def tiny_qwen35(seed=0):
    mx.random.seed(seed)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(TINY_QWEN35_WRAPPED))
    mx.eval(model.parameters())
    return model


def collect(stream):
    return [e.token for e in stream]


def plain_transcript(model, prompt, n):
    with Engine(model) as engine:
        return collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))


def submit_together(engine, requests):
    """Every request in the inbox before the worker takes the first. Prompts
    of one length prefill in the same rounds (the prompt concurrency
    allowing) and their rows share every step from the first; a shorter
    prompt starts to decode while a longer one still prefills."""
    inbox, held = engine._inbox, []
    inbox.put = held.append
    try:
        streams = [engine.submit(r) for r in requests]
    finally:
        del inbox.put
    with inbox.mutex:
        inbox.queue.extend(held)
        inbox.unfinished_tasks += len(held)
        inbox.not_empty.notify()
    return streams


def plain_rows(model, requests, **kw):
    """The events of requests that decode together without a proposer: the
    reference for rows that speculate together. A row alone is not - on
    Metal a step over two rows rounds differently from a step over one."""
    with Engine(model, **kw) as engine:
        return [list(s) for s in submit_together(engine, requests)]


def tokens_of(events):
    return [e.token for e in events]


class OracleProposer:
    """Drafts from a script: `start(transcript)` hands it the plain
    continuation, `plan(call)` says how many of a call's drafts are right
    before a wrong one follows. It follows each row's position through the
    script: a plain step feeds one token of the script (`follow`), a cycle
    `1 + accepted` (`commit`); the prompt's last token, fed by the generation
    batch's first step, is followed with no hidden state before it. Rows
    that decode together get a script each: `start` takes a dict from a
    prompt's last token to the scripts of the rows that end on it, in the
    order those rows start, and `row_plans` a plan per such token, called
    with the row's own call count."""

    kind = "oracle"

    def __init__(self, plan, depth=3):
        self.plan = plan
        self.depth = depth
        self.calls = 0
        self.commits = []
        self.dropped = []
        self.followed = []
        # Every `propose`, scripted or not, by uid.
        self.asked = []
        # uid -> the last token of the row's prompt.
        self.born = {}
        # uid -> how many `propose` calls came before the row's prompt ended.
        self.born_at = {}
        self.row_plans = {}
        # (position, scripted, committed): where the engine left the script.
        self.diverged = []
        self._current = []
        self._waiting = {}
        self._script = {}
        self._calls = {}
        self._pos = {}

    def propose(self, uid, hidden, token, choose=None, depth=None):
        self.asked.append(uid)
        seq, pos = self._script.get(uid, self._current), self._pos.get(uid, 0)
        if not seq or pos >= len(seq):
            return mx.array([], dtype=mx.uint32)  # unscripted: decode plainly
        self.calls += 1
        self._calls[uid] = self._calls.get(uid, 0) + 1
        t = int(token.item())
        if seq[pos] != t:
            # The engine committed a token the script does not have. Where
            # the block verify is not bit-equal to plain steps (Metal) that
            # is the kernel's doing, not the bookkeeping's: recorded, the
            # script ends and the row decodes plainly. A test that needs the
            # script to hold asserts `not diverged` - a raise here would end
            # the worker instead of the test.
            self.diverged.append((pos, seq[pos], t))
            if uid in self._script:
                self._script[uid] = []
            else:
                self._current = []
            return mx.array([], dtype=mx.uint32)
        plan = self.row_plans.get(self.born.get(uid))
        right = self.plan(self.calls) if plan is None else plan(self._calls[uid])
        drafts = []
        for i in range(self.depth if depth is None else depth):
            if pos + 1 + i >= len(seq):
                break  # the script ends here: nothing to draft beyond it
            true = seq[pos + 1 + i]
            drafts.append(true if i < right else (true + 1) % 64)
        return mx.array(drafts, dtype=mx.uint32)

    def commit(self, uid, hidden, tokens):
        self.commits.append(list(tokens))
        self._pos[uid] = self._pos.get(uid, 0) + 1 + len(tokens)

    def follow(self, uid, hidden, token):
        self.followed.append(uid)
        if hidden is None:  # the prompt's last token, not the script's
            last = int(token.item())
            self.born[uid] = last
            self.born_at[uid] = len(self.asked)
            if self._waiting.get(last):
                self._script[uid] = self._waiting[last].pop(0)
        else:
            self._pos[uid] = self._pos.get(uid, 0) + 1

    def begin(self, uid, prompt_len, snapshot):
        pass

    def prime(self, uid, hidden, tokens, start):
        pass

    def snapshot(self, uid):
        return None

    def drop(self, uid):
        self.dropped.append(uid)

    def describe(self):
        return {"kind": self.kind}

    def start(self, seq):
        self._pos, self._script, self._calls = {}, {}, {}
        if isinstance(seq, dict):
            self._current = []
            self._waiting = {last: list(rows) for last, rows in seq.items()}
        else:
            self._current, self._waiting = seq, {}

    def uid_of(self, last):
        """The newest row whose prompt ended on `last`."""
        return [uid for uid, token in self.born.items() if token == last][-1]

    def pairs(self, uid):
        """Pairs (hidden, token) the row's history got: one per token fed."""
        return self._pos.get(uid, 0)


def warm_script(model):
    """What the warm-up rows generate, in the order they start: the row
    that only prefills, the row of the one-row cycle, and the two rows of
    the two-row cycle - those from a plain run of two rows, which is what
    they are."""
    with Engine(model) as engine:
        solo = collect(engine.submit(GenerationRequest([1], max_tokens=8)))
        duo = [
            collect(s)
            for s in submit_together(
                engine, [GenerationRequest([1], max_tokens=8) for _ in range(2)]
            )
        ]
    return {1: [solo, solo, *duo]}


def bit_exact(spec: dict) -> bool:
    """Whether this verify commits exactly the plain tokens on this
    machine. Per position it does by construction; the block path only
    where the width probe found the same bytes - on the CPU always, on
    Metal not (the quantized matmul from two rows on, the multi-query
    attention); the kernel path always, because the mode promises it.
    Bit-equality is evidence only where it can fail: the CPU cannot refute
    it, the Mac can."""
    if spec["mode"] == "positions":
        return True
    if spec["mode"] == "kernels":
        return True
    return bool(spec["exact"]["block_equals_positions"])


def assert_plain(engine, out, truth):
    """`out` is the plain transcript wherever the verify is bit-exact on
    this machine (`bit_exact`); elsewhere the row still has to run through
    to its length - the tokens are the kernel's, not the bookkeeping's."""
    assert len(out) == len(truth), (len(out), len(truth))
    if bit_exact(engine.speculator.describe()):
        assert out == truth


def run_speculative(model, proposer, **kw):
    """An engine whose warm-up the oracle can follow; the caller scripts the
    request's transcript after entering the context."""
    engine = Engine(model, proposer=proposer, max_draft_tokens=proposer.depth, **kw)
    engine.warmup_tokens = [1]
    proposer.start(warm_script(model))
    return engine


@pytest.mark.parametrize(
    "name,plan",
    [
        ("nothing", lambda call: 0),
        ("everything", lambda call: 3),
        ("ragged", lambda call: [0, 3, 1, 2, 0, 1][call % 6]),
    ],
)
def test_committed_tokens_equal_plain_greedy(name, plan):
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13, 5]
    n = 24
    truth = plain_transcript(model, prompt, n)
    oracle = OracleProposer(plan)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(truth)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
    spec = engine.speculator.describe()
    assert spec["cycles"] > 0
    assert len(out) == n
    if bit_exact(spec):
        assert out == truth and not oracle.diverged
        if name == "everything":
            # Every draft is right; only those past the length limit stay
            # uncommitted, at most one block's worth.
            assert 0 <= spec["drafted"] - spec["accepted"] <= 3
    if name == "nothing":
        assert spec["accepted"] == 0


def test_health_reports_cycles_by_width():
    model = tiny_qwen35()
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    with engine:
        h = engine.health()["speculative"]
        assert h["proposer"]["kind"] == "oracle" and h["max_depth"] == 3
        assert h["cycles"] >= 1 and h["parked"] is False
        # The warm-up ran a cycle alone and one at two rows.
        widths = h.get("by_width") or {}
        assert widths.get(2, {}).get("cycles", 0) >= 1 and widths[1]["cycles"] >= 1
        assert "batched" not in h
        reg = h["regulator"]
        # After the warm-up the regulator starts over: nothing measured at
        # any width, the priors in place, the cap as the depth to come.
        assert reg["cost_ms"] == {"plain": {}, "cycle": {}, "copies": {}}
        assert len(reg["acceptance_by_position"]) == 3
        assert reg["reason"] == {} and reg["parked"] == {} and h["reason"] is None
        # No prefix of a or b: a stored prefix would let one row start to
        # decode before the other, and run to its end alone on a fast step.
        alone = [2, 6, 4]
        oracle.start(plain_transcript(model, alone, 12))
        collect(engine.submit(GenerationRequest(alone, max_tokens=12)))
        reg = engine.health()["speculative"]["regulator"]
        # One plain step measured first, then cycles at the cap.
        assert set(reg["cost_ms"]["plain"]) == {1} and reg["cost_ms"]["cycle"][1]
        assert 1 <= reg["depth"][1] <= 3
        requests = [GenerationRequest(p, max_tokens=12) for p in (a, b)]
        ta, tb = (tokens_of(e) for e in plain_rows(model, requests))
        oracle.start({a[-1]: [ta], b[-1]: [tb]})
        for stream in submit_together(engine, requests):
            collect(stream)
        h = engine.health()["speculative"]
        # The rows stepped together, or the costs below have no width 2.
        assert h["by_width"][2]["cycles"] > widths[2]["cycles"]
        reg = h["regulator"]
        # Two rows: their own plain step and their own cycles.
        assert set(reg["cost_ms"]["plain"]) == {1, 2}
        assert reg["cost_ms"]["cycle"][2] and reg["rate"][2][0] is not None
        assert reg["parked"] == {1: False, 2: False}
        assert h["by_width"][2]["parked"] is False
        assert h["by_width"][2]["reason"] is None


def test_finish_inside_a_block_trims_the_block():
    """A stop token accepted mid-block: the tokens after it are not emitted,
    and the finishing row's cache holds exactly prompt + emitted tokens."""
    model = tiny_qwen35()
    prompt = [3, 7, 11]
    truth = plain_transcript(model, prompt, 12)
    stop = truth[5]
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(truth)
        events = list(
            engine.submit(
                GenerationRequest(prompt, max_tokens=12, stop_sequences=[[stop]])
            )
        )
    tokens = [e.token for e in events]
    assert events[-1].finish_reason == "stop"
    assert tokens == truth[: truth.index(stop) + 1]
    # the stored entry covers prompt + emitted tokens, nothing past the stop
    entry = engine.prefix_store._trie.get("model", prompt + tokens)
    assert entry is not None and entry.length == len(prompt) + len(tokens)
    attention = [c for c in entry.cache if hasattr(c, "offset")]
    assert attention and all(c.offset == entry.length for c in attention)


def test_length_limit_inside_a_block():
    model = tiny_qwen35()
    prompt = [3, 7, 11]
    truth = plain_transcript(model, prompt, 7)
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(truth)
        events = list(engine.submit(GenerationRequest(prompt, max_tokens=7)))
    assert [e.token for e in events] == truth and events[-1].finish_reason == "length"


def test_a_stop_token_as_the_last_one_allowed_is_a_stop_among_drafts_too():
    """`length` would tell the client that the answer was cut."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13, 5]
    truth = plain_transcript(model, prompt, 8)
    # Inside the second block: a cycle starts on every fourth token.
    end = next(i for i in range(5, 8) if truth[i] not in truth[:i])
    request = GenerationRequest(
        prompt, max_tokens=end + 1, stop_sequences=[[truth[end]]]
    )
    with Engine(model) as plain:
        want = list(plain.submit(request))
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        engine.speculator.regulator.fixed = 3
        accepted = engine.speculator.accepted
        oracle.start(truth)
        got = list(engine.submit(request))
        assert engine.speculator.accepted - accepted >= 3
    assert want[-1].finish_reason == got[-1].finish_reason == "stop"
    assert tokens_of(got) == tokens_of(want) == truth[: end + 1]


@pytest.mark.parametrize("right", [3, 0])
@pytest.mark.parametrize("limit", ["stop", "length"])
def test_a_row_its_limit_ends_counts_the_drafts_it_committed(limit, right):
    """A row that ends on its stop or length limit inside a block, with
    drafts after that token, right ones or wrong ones: health and the
    regulator count the drafts the row committed, and the position after
    its last token gets no verdict - the row never got there."""
    model = tiny_qwen35()
    prompt = [3, 7, 11]
    script = plain_transcript(model, prompt, 32)
    # Depth 3 and every draft right: a cycle starts on every fourth token,
    # and one that ends there leaves three right drafts behind. Every draft
    # wrong: a cycle starts on every token.
    every = 4 if right else 1
    if limit == "stop":
        end = next(s for s in range(every, 24, every) if script[s] not in script[:s])
        request = GenerationRequest(
            prompt, max_tokens=32, stop_sequences=[[script[end]]]
        )
    else:
        end = 2 * every
        request = GenerationRequest(prompt, max_tokens=end + 1)
    oracle = OracleProposer(lambda call: right)
    engine = run_speculative(model, oracle)
    observed = []
    with engine:
        regulator = engine.speculator.regulator
        regulator.fixed = 3
        observe = regulator.observe_cycle

        def spy(width, k, accepted, seconds, rejected, *rest):
            observed.append((list(accepted), list(rejected)))
            observe(width, k, accepted, seconds, rejected, *rest)

        regulator.observe_cycle = spy
        before = engine.speculator.describe()
        oracle.start(script)
        events = list(engine.submit(request))
        after = engine.speculator.describe()
    tokens = tokens_of(events)
    assert tokens == script[: end + 1] and events[-1].finish_reason == limit
    cycles = after["cycles"] - before["cycles"]
    accepted = after["accepted"] - before["accepted"]
    # Every token came out of a cycle: the one it started on and the drafts
    # it committed.
    assert len(observed) == cycles > 0
    assert accepted == len(tokens) - cycles
    assert sum(1 + m for row, _ in observed for m in row) == len(tokens)
    saved = after["regulator"]["tokens_saved"] - before["regulator"]["tokens_saved"]
    assert saved == accepted
    assert observed[-1][1] == [False]


def two_rows(n=16, **kw):
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    return a, b, [GenerationRequest(p, max_tokens=n, **kw) for p in (a, b)]


def test_two_rows_speculate_together_and_match_plain():
    model = tiny_qwen35()
    a, b, requests = two_rows()
    ta, tb = (tokens_of(e) for e in plain_rows(model, requests))
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start({a[-1]: [ta], b[-1]: [tb]})
        asked, cycles = oracle.calls, engine.speculator.cycles
        sa, sb = submit_together(engine, requests)
        oa, ob = collect(sa), collect(sb)
        spec = engine.speculator.describe()
    assert oracle.calls > asked
    assert spec["cycles"] > cycles
    assert (oa, ob) == (ta, tb) and not oracle.diverged
    assert spec["by_width"][2]["cycles"] > 1  # more than the warm-up's
    # Tokens per cycle count per row: a block over two rows is two of them.
    row_cycles = sum(w * c["cycles"] for w, c in spec["by_width"].items())
    assert spec["tokens_per_cycle"] == round(1 + spec["accepted"] / row_cycles, 2)
    assert 1 < spec["tokens_per_cycle"] <= 1 + spec["max_depth"]


def entry_of(engine, prompt, out):
    entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
    assert entry is not None and entry.length == len(prompt) + len(out)
    return entry


def assert_entry_holds_exactly(model, engine, prompt, out):
    """The stored caches of a finished row cover prompt + emitted tokens and
    nothing else: every layer with an offset at that length, a recurrent
    state the one a fresh prefill of the same tokens builds, and the step
    after them the logits that prefill gives (which reads a sliding
    window's content too)."""
    entry = entry_of(engine, prompt, out)
    attention = [c for c in entry.cache if hasattr(c, "offset")]
    assert attention and all(c.offset == entry.length for c in attention)
    fresh = make_prompt_cache(model)
    mx.eval(model(mx.array([prompt + out]), cache=fresh))
    # One prefill against steps and blocks rounds apart: gaps up to 1.2e-6,
    # Metal and CPU (2026-12-06, M4 Pro 64 GB).
    for got, want in zip(entry.cache, fresh, strict=True):
        if isinstance(want, ArraysCache):
            for g, w in zip(got.cache, want.cache, strict=True):
                assert mx.allclose(g, w, atol=1e-4, rtol=1e-3)
    step = mx.array([[out[-1]]])
    stored = model(step, cache=copy.deepcopy(entry.cache))
    assert mx.allclose(stored, model(step, cache=fresh), atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("rows", [2, 4])
@pytest.mark.parametrize("bits", [None, 8], ids=["full", "quantized"])
@pytest.mark.parametrize("form", ["layers", "cache_list", "unfilled_first"])
def test_the_batch_stays_as_long_as_its_longest_row(rows, bits, form):
    """1200 cycles whose rows accept different counts: the padding that every
    row has comes off again, of every layer and of both caches of one, also
    behind a layer that fills no cache, a growth step at a time, and each row
    keeps its own keys and values in order."""
    rng = random.Random(rows)
    single = KVCache if bits is None else partial(MergeableQuantizedKVCache, 64, bits)
    empty = [single() for _ in range(rows)]
    first = mx.zeros((1, 1, 1, 64))
    for cache in empty:
        cache.update_and_fetch(first, first)
    caches = [empty[0].merge(empty) for _ in range(2)]
    unfilled = single().merge([single() for _ in range(rows)])
    layers = {
        "layers": caches,
        "cache_list": [CacheList(*caches)],
        "unfilled_first": [unfilled, *caches],
    }[form]
    written, cuts = [[0] for _ in range(rows)], 0
    for cycle in range(1, 1201):
        tokens = [4 * cycle + at for at in range(4)]
        block = mx.broadcast_to(mx.array(tokens)[None, None, :, None], (rows, 1, 4, 64))
        block = block.astype(mx.float32)
        # Every buffer has values of its own.
        for at, cache in enumerate(caches, 1):
            cache.update_and_fetch(at * block, -at * block)
        kept = [rng.choice((1, 1, 2, 4)) for _ in range(rows)]
        for row, n in enumerate(kept):
            written[row] += tokens[:n]
        before = caches[0]._idx - 4 + max(kept)
        take_back(layers, {}, kept, 4)
        for cache in caches:
            assert cache._idx < max(map(len, written)) + cache.step
            assert cache._idx in (before, caches[0]._idx)
            assert cache.offset.tolist() == [len(w) for w in written]
        cut = before - caches[0]._idx
        assert cut == 0 or cut >= caches[0].step
        cuts += cut > 0
    assert cuts > 0
    for row in range(rows):
        want = mx.array(written[row], dtype=mx.float32)
        for at, cache in enumerate(caches, 1):
            one = cache.extract(row)
            for sign, held in ((at, one.keys), (-at, one.values)):
                if bits is not None:
                    held = mx.dequantize(*held, group_size=64, bits=bits)
                got = held[0, 0, : len(written[row]), 0]
                assert mx.allclose(got, sign * want).item()


def test_only_what_the_block_wrote_is_taken_back():
    """One cache got the block of four, of which the rows keep one and two
    tokens. The others got nothing: a plain one, a window, and the one before it
    in its own layer, which must not hide it."""

    def rows(fresh):
        return fresh().merge([fresh(), fresh()])

    written = rows(KVCache)
    unwritten = [rows(KVCache), rows(partial(RotatingKVCache, 8)), rows(KVCache)]
    layers = [*unwritten[:2], CacheList(unwritten[2], written)]
    _, windows = arm(layers)
    block = mx.ones((2, 1, 4, 8))
    written.update_and_fetch(block, block)
    take_back(layers, windows, [1, 2], 4)
    assert written.offset.tolist() == [1, 2]
    assert all(cache.empty() for cache in unwritten)


def test_rows_go_on_as_before_where_their_shared_padding_comes_off(monkeypatch):
    """Three rows that accept nothing, everything and one of three: with a cut
    at every four tokens they share, each writes what it writes without."""
    monkeypatch.setattr(BatchKVCache, "step", 4)
    cuts, keep = [], BatchKVCache.filter

    def counted(self, rows):
        cuts.append(len(rows) == 3 and min(self.left_padding.tolist()) >= 4)
        return keep(self, rows)

    model = tiny_qwen35()
    prompts = [[3, 7, 11, 13], [5, 9, 13, 17], [2, 6, 4, 8]]
    requests = [GenerationRequest(p, max_tokens=40) for p in prompts]
    truth = [tokens_of(e) for e in plain_rows(model, requests, prompt_concurrency=3)]
    oracle = OracleProposer(lambda call: 3)
    oracle.row_plans = {
        13: lambda call: [0, 3][call % 2],
        17: lambda call: [3, 0][call % 2],
        8: lambda call: 1,
    }
    with run_speculative(model, oracle, prompt_concurrency=3) as engine:
        engine.speculator.regulator.fixed = 3
        oracle.start({p[-1]: [t] for p, t in zip(prompts, truth, strict=True)})
        monkeypatch.setattr(BatchKVCache, "filter", counted)
        outs = [collect(s) for s in submit_together(engine, requests)]
    assert outs == truth and sum(cuts) >= 3


def test_ragged_acceptance_across_rows_keeps_every_cache_exact():
    """Three rows, one never drafted right, one always, one in a ragged
    mix: the rows keep different counts of the same block, and each row's
    caches end up with exactly its own tokens."""
    model = tiny_qwen35()
    prompts = [[3, 7, 11, 13], [5, 9, 13, 17], [2, 6, 4, 8]]
    n = 20
    requests = [GenerationRequest(p, max_tokens=n) for p in prompts]
    truth = [tokens_of(e) for e in plain_rows(model, requests, prompt_concurrency=3)]
    oracle = OracleProposer(lambda call: 3)
    oracle.row_plans = {
        13: lambda call: 0,
        17: lambda call: 3,
        8: lambda call: [0, 3, 1, 2, 0, 1][call % 6],
    }
    engine = run_speculative(model, oracle, prompt_concurrency=3)
    with engine:
        engine.speculator.regulator.fixed = 3
        oracle.start({p[-1]: [t] for p, t in zip(prompts, truth, strict=True)})
        asked = oracle.calls
        outs = [collect(s) for s in submit_together(engine, requests)]
        spec = engine.speculator.describe()
    assert oracle.calls > asked
    assert spec["by_width"][3]["cycles"] > 0
    assert outs == truth and not oracle.diverged
    for prompt, out in zip(prompts, outs, strict=True):
        assert_entry_holds_exactly(model, engine, prompt, out)
    # The rows did keep different counts: one accepted nothing, one a lot.
    assert 0 < spec["accepted"] < spec["drafted"]


def test_a_row_finishing_inside_a_batched_block_leaves_the_others_running():
    """A stop token accepted mid-block ends its row there; the row beside
    it goes on, with the caches of both exactly at their own tokens."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    ta = plain_transcript(model, a, 12)
    stop = ta[5]
    requests = [
        GenerationRequest(a, max_tokens=12, stop_sequences=[[stop]]),
        GenerationRequest(b, max_tokens=24),
    ]
    ea, eb = plain_rows(model, requests)
    assert ea[-1].finish_reason == "stop" and len(ea) < len(eb)
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        oracle.start({a[-1]: [tokens_of(ea)], b[-1]: [tokens_of(eb)]})
        sa, sb = submit_together(engine, requests)
        ga, gb = list(sa), list(sb)
        spec = engine.speculator.describe()
    # The row that stops was asked for drafts beside the other.
    assert oracle.asked.count(oracle.uid_of(a[-1])) > 0
    assert spec["cycles"] > before["cycles"] + 2
    assert ga[-1].finish_reason == "stop" and gb[-1].finish_reason == "length"
    assert tokens_of(ga) == tokens_of(ea) and tokens_of(gb) == tokens_of(eb)
    for width in (1, 2):
        assert spec["by_width"][width]["cycles"] > before["by_width"][width]["cycles"]
    assert_entry_holds_exactly(model, engine, a, tokens_of(ga))
    assert_entry_holds_exactly(model, engine, b, tokens_of(gb))


def test_a_row_joining_a_speculating_batch_gets_its_own_cycles():
    """The longer prompt is still in prefill while the shorter row decodes;
    it joins a row that already speculates. Each row is held to its own
    plain transcript alone: no plain run has this batch's history (one row
    alone, then two in blocks), and none is needed - the two best
    candidates at any position of either transcript lie at least 0.016
    apart in log probability, and the width check finds a block and single
    steps at most 6.6e-7 apart in a logit (2026-12-06, M4 Pro 64 GB):
    rounding cannot change a token here."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17, 21]
    ta, tb = plain_transcript(model, a, 48), plain_transcript(model, b, 12)
    oracle = OracleProposer(lambda call: [3, 1, 0, 2][call % 4])
    # One decode step beside each prefill call: the join comes at the same
    # step whatever a step costs against a prefill on this machine.
    engine = run_speculative(model, oracle, decode_share=0)
    with engine:
        # Where a cycle is dear the regulator takes the plain step instead.
        engine.speculator.regulator.fixed = 3
        oracle.start({a[-1]: [ta], b[-1]: [tb]})
        before = engine.speculator.describe()
        sa, sb = submit_together(
            engine,
            [GenerationRequest(a, max_tokens=48), GenerationRequest(b, max_tokens=12)],
        )
        oa, ob = collect(sa), collect(sb)
        spec = engine.speculator.describe()
        assert engine.alive
    ua, ub = oracle.uid_of(a[-1]), oracle.uid_of(b[-1])
    # The first row drafted before the newcomer's prompt was done, the
    # newcomer beside it after.
    assert oracle.asked[: oracle.born_at[ub]].count(ua) > 0
    assert oracle.asked.count(ub) > 0
    assert spec["by_width"][2]["cycles"] > before["by_width"][2]["cycles"]
    assert (oa, ob) == (ta, tb)
    assert_entry_holds_exactly(model, engine, b, ob)


class FixedDraftProposer:
    """Drafts the same tokens on every call: what the target makes of a
    draft must not depend on what was drafted."""

    kind = "fixed"

    def __init__(self, drafts):
        self.drafts = list(drafts)
        self.depth = len(self.drafts)

    def propose(self, uid, hidden, token, choose=None, depth=None):
        return mx.array(self.drafts[:depth], dtype=mx.uint32)

    def commit(self, uid, hidden, tokens):
        pass

    def follow(self, uid, hidden, token):
        pass

    def begin(self, uid, prompt_len, snapshot):
        pass

    def prime(self, uid, hidden, tokens, start):
        pass

    def snapshot(self, uid):
        return None

    def drop(self, uid):
        pass

    def describe(self):
        return {"kind": self.kind}

    def start(self, seq):
        pass


class UncappedDraftProposer(FixedDraftProposer):
    """Hands out all its drafts, whatever depth the cycle asks for."""

    def propose(self, uid, hidden, token, choose=None, depth=None):
        return mx.array(self.drafts, dtype=mx.uint32)


class AloneOnlyProposer(FixedDraftProposer):
    """Drafts for a row alone and nothing while two rows are alive."""

    def __init__(self, drafts):
        super().__init__(drafts)
        self.live = set()

    def propose(self, uid, hidden, token, choose=None, depth=None):
        if len(self.live) > 1:
            return mx.array([], dtype=mx.uint32)
        return super().propose(uid, hidden, token, choose, depth)

    def follow(self, uid, hidden, token):
        if hidden is None:
            self.live.add(uid)

    def drop(self, uid):
        self.live.discard(uid)


def cycles_at(spec: dict, width: int) -> int:
    return (spec.get("by_width") or {}).get(width, {}).get("cycles", 0)


def test_a_regulated_draft_longer_than_asked_is_cut_to_the_depth_asked():
    """The regulator measures the depth it chose: of eight drafts the three it
    asked for run, and the cycle is booked at three."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    truth = plain_transcript(model, prompt, n)
    proposer = UncappedDraftProposer(truth[1:9])
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        spec = engine.speculator.describe()
    assert out == truth
    cycles = spec["cycles"] - before["cycles"]
    assert cycles > 0 and spec["drafted"] - before["drafted"] == 3 * cycles
    # The first cycle starts on the transcript's first token: all three hold.
    assert spec["accepted"] - before["accepted"] >= 3
    assert set(spec["regulator"]["cost_ms"]["cycle"][1]) == {3}


class ShortDraftProposer(FixedDraftProposer):
    """Asked for three drafts it hands out one."""

    def propose(self, uid, hidden, token, choose=None, depth=None):
        return mx.array(self.drafts[: min(depth, 1)], dtype=mx.uint32)

    def describe(self):
        return {"kind": self.kind, "depth": self.depth}


@pytest.mark.parametrize("proposer_class", [UncappedDraftProposer, ShortDraftProposer])
def test_a_regulated_part_that_drafts_another_length_still_parks(proposer_class):
    """Whatever it hands out, the depth chosen gets a measured price: drafts
    that never hold at twice the price of a plain step go into a pause."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 160
    truth = plain_transcript(model, prompt, n)
    never = next(t for t in range(64) if t not in truth)
    engine = Engine(model, proposer=proposer_class([never] * 8), max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        reg = engine.speculator.regulator
        plain, cycle = reg.observe_plain, reg.observe_cycle
        reg.observe_plain = lambda width, seconds: plain(width, 0.010)
        reg.observe_cycle = lambda width, k, accepted, seconds, *rest: cycle(
            width, k, accepted, 0.020, *rest
        )
        before = engine.speculator.cycles
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        spec = engine.health()["speculative"]
    assert out == truth
    reg = spec["regulator"]
    assert set(reg["cost_ms"]["cycle"][1]) <= {1, 2, 3}
    # The plain step runs, but for the probes and what measures the depths.
    assert spec["cycles"] - before < n // 3


def test_a_regulated_draft_shorter_than_asked_is_a_verdict_on_the_next_position():
    """One of three drafts came and holds: the second position added no token."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    truth = plain_transcript(model, prompt, 12)
    engine = Engine(model, proposer=ShortDraftProposer(truth[1:4]))
    engine.warmup_tokens = [1]
    seen = []
    with engine:
        reg = engine.speculator.regulator
        reg.fixed, observe = 3, reg.observe_cycle

        def watching(*args):
            observe(*args)
            seen.append(list(reg._seen))

        reg.observe_cycle = watching
        collect(engine.submit(GenerationRequest(prompt, max_tokens=12)))
    assert seen[0] == [1, 1, 0]


def test_health_gives_the_depth_that_a_regulated_part_drafts():
    """Not the cap, where the part hands out less than it is asked for."""
    engine = Engine(tiny_qwen35(), proposer=ShortDraftProposer([1, 2, 3]))
    engine.warmup_tokens = [1]
    with engine:
        spec = engine.health()["speculative"]
    assert spec["cap"] == 3 and spec["proposer"]["depth"] == 1


def test_health_gives_the_cap_while_a_part_drafts_what_it_is_asked_for():
    """However deep the regulator asked so far: the warm-up asks for no more
    than five of eight."""

    class Obedient(ShortDraftProposer):
        def propose(self, uid, hidden, token, choose=None, depth=None):
            asked.append(depth)
            return mx.array(self.drafts[:depth], dtype=mx.uint32)

    asked = []
    proposer = Obedient([1] * 8)
    engine = Engine(tiny_qwen35(), proposer=proposer, max_draft_tokens=8)
    engine.warmup_tokens = [1]
    with engine:
        spec = engine.health()["speculative"]
    assert 0 < max(asked) < 8
    assert spec["cap"] == spec["proposer"]["depth"] == 8


def test_health_gives_what_a_part_drafted_at_most_once_it_fell_short():
    """One of five in a single cycle, five of five before and after it: it does
    not always reach what it is asked for, so the cap of eight is no depth of it."""

    class Uneven(ShortDraftProposer):
        def propose(self, uid, hidden, token, choose=None, depth=None):
            n = depth
            if engine._ready.is_set():
                served.append(depth)
                n = 1 if len(served) == 1 else depth
            return mx.array(self.drafts[:n], dtype=mx.uint32)

    served = []
    engine = Engine(tiny_qwen35(), proposer=Uneven([1] * 8), max_draft_tokens=8)
    engine.warmup_tokens = [1]
    with engine:
        engine.speculator.regulator.fixed = 5
        assert engine.health()["speculative"]["proposer"]["depth"] == 8
        collect(engine.submit(GenerationRequest([3, 7, 11], max_tokens=20)))
        spec = engine.health()["speculative"]
    assert set(served) == {5} and len(served) > 1
    assert spec["proposer"]["depth"] == 5


def test_a_chain_of_two_parts_of_one_kind_is_refused():
    """The regulator, the counters and /health tell the parts by their kind."""
    from mlx_beam.engine.lookup import ChainedProposer

    parts = FixedDraftProposer([1, 2, 3]), FixedDraftProposer([4, 5, 6])
    with pytest.raises(ValueError, match="both are of the kind 'fixed'"):
        ChainedProposer(*parts)


class CopyingProposer(UncappedDraftProposer):
    """Drafts all its tokens whatever depth it is asked for, depth 0
    included - the way a lookup does - and counts the tokens each row
    handed it: the target's token per cycle or plain step, the held drafts."""

    free_depth = True

    def __init__(self, drafts):
        super().__init__(drafts)
        self.depths, self.seen, self.begun = [], {}, []

    def propose(self, uid, hidden, token, choose=None, depth=None):
        self.depths.append(depth)
        self.seen[uid] = self.seen.get(uid, 0) + 1
        return super().propose(uid, hidden, token, choose, depth)

    def commit(self, uid, hidden, tokens):
        self.seen[uid] += len(tokens)

    def follow(self, uid, hidden, token):
        if hidden is not None:
            self.seen[uid] = self.seen.get(uid, 0) + 1

    def begin(self, uid, prompt_len, snapshot):
        self.begun.append(uid)


def test_a_draft_longer_than_asked_is_cut_where_a_budget_could_arm():
    """The row was cleared for the depth asked, not for a longer draft: one
    that reaches past the point where its budget could arm is cut to the
    longest block the budget leaves room for, never below the depth asked,
    and the forced close comes where the plain run has it."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    request = budget_that_arms(model, prompt, n)
    with Engine(model) as plain:
        truth = list(plain.submit(request))
    assert any(e.forced for e in truth)
    # What the model writes with no budget: every draft holds until the close.
    proposer = CopyingProposer(plain_transcript(model, prompt, n)[1:9])
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        out = list(engine.submit(request))
        spec = engine.speculator.describe()
    assert spec["cycles"] > before["cycles"]
    assert _flags(out) == _flags(truth)
    # One cycle verified six of the eight drafts, the most the budget left
    # room for: more than the three asked for.
    assert (spec["drafted"] - before["drafted"]) % 8 == 6


@pytest.mark.parametrize("room,blocks", [(8, {7}), (9, {8})])
def test_a_longer_draft_is_cleared_for_every_position_of_its_block(room, blocks):
    """Eight drafts and the token before them are nine positions: a row whose
    processors hold still for nine runs them all, one that holds still for
    eight only (a budget that arms at the ninth) the seven that fit."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    truth = plain_transcript(model, prompt, n)
    proposer = CopyingProposer(truth[1:9])
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        spec = engine.speculator
        spec.regulator.fixed = 3
        cleared = spec.eligible
        spec.eligible = lambda uid, tokens: tokens <= room and cleared(uid, tokens)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        ran = spec.describe()["regulator"]["cost_ms"]["cycle"][1]
    assert out == truth
    # The depths of the blocks that ran.
    assert set(ran) == blocks


@pytest.mark.parametrize("room,blocks", [(1, set()), (5, {4}), (9, {8})])
def test_a_parked_regulator_still_asks_a_proposer_that_drafts_on_its_own(room, blocks):
    """Depth 0 from a park: a proposer that drafts without a depth (a
    lookup) is still asked where the row may take a draft, and its drafts
    are cut to the longest block the row's processors hold still for -
    never to nothing, so the target's token reaches it once."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    truth = plain_transcript(model, prompt, n)
    proposer = CopyingProposer(truth[1:9])
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        spec = engine.speculator
        spec.regulator.plain_cost = {1: 1.0}
        spec.regulator.parked[1], spec.regulator.cooldown[1] = True, 10_000
        cleared = spec.eligible
        spec.eligible = lambda uid, tokens: tokens <= room and cleared(uid, tokens)
        asked = len(proposer.depths)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        described = spec.describe()["regulator"]
        uid = proposer.begun[-1]
    assert out == truth
    assert set(described["cost_ms"]["cycle"].get(1, {})) == blocks
    assert set(proposer.depths[asked:]) <= {0} and described["parked"][1]
    assert proposer.seen[uid] == len(out)


class OwnDepthProposer(CopyingProposer):
    """A library proposer with a kind that drafts on its own depth."""

    def describe(self):
        return {"kind": self.kind, "depth": self.depth}


def test_a_part_on_its_own_depth_gets_no_verdict_where_it_did_not_draft():
    """Two rows, one drafts eight and one two, and all hold: the cycle is booked
    at eight, but nobody asked the second row for as many."""
    model = tiny_qwen35()
    requests = [
        GenerationRequest(p, max_tokens=12) for p in ([3, 7, 11, 13], [5, 9, 13, 17])
    ]
    a, b = (tokens_of(e) for e in plain_rows(model, requests))

    class Uneven(FixedDraftProposer):
        free_depth = True

        def propose(self, uid, hidden, token, choose=None, depth=None):
            return mx.array(rows.get(uid, self.drafts), dtype=mx.uint32)

        def begin(self, uid, prompt_len, snapshot):
            if waiting:
                rows[uid] = waiting.pop(0)

    rows, waiting, blocks, beyond = {}, [], [], []
    engine = Engine(model, proposer=Uneven([1] * 8), max_draft_tokens=8)
    engine.warmup_tokens = [1]
    with engine:
        reg = engine.speculator.regulator
        reg.fixed, observe = 8, reg.observe_cycle

        def watching(*args):
            before, lengths = list(reg._seen), args[6]
            observe(*args)
            blocks.append(lengths)
            for i, (was, now) in enumerate(zip(before, reg._seen, strict=True)):
                beyond.append(now - was - sum(n > i for n in lengths))

        reg.observe_cycle = watching
        # The first cycle starts on the first token of each row.
        waiting[:] = a[1:9], b[1:3]
        for stream in submit_together(engine, requests):
            collect(stream)
    assert blocks[0] == [8, 2] and max(beyond) == 0


def test_a_proposer_on_its_own_depth_keeps_it_in_health():
    """The regulator picks a depth for its kind, and it drafts its own all
    the same: /health gives its own depth, the block that runs, not the cap."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    truth = plain_transcript(model, prompt, n)
    engine = Engine(model, proposer=OwnDepthProposer(truth[1:9]), max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        engine.speculator.regulator.fixed = 3
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        spec = engine.health()["speculative"]
    assert out == truth
    assert spec["cap"] == 3 and spec["regulator"]["applies_to"] == "fixed"
    ran = spec["regulator"]["cost_ms"]["cycle"][1]
    assert spec["proposer"]["depth"] == max(ran) == spec["max_depth"] == 8


@pytest.mark.parametrize("unasked", [{"kind": None}, {"regulated": None}])
def test_a_proposer_no_cycle_would_ask_is_refused_by_name(unasked):
    """A proposer needs a kind for the regulator to pick a depth for, or a
    depth of its own: one with neither is refused by name where it is set."""
    proposer = type("Unasked", (FixedDraftProposer,), unasked)([1, 2, 3])
    with pytest.raises(ValueError, match="Unasked"):
        Engine(tiny_qwen35(), proposer=proposer, max_draft_tokens=3)


@pytest.mark.parametrize("mode", ["positions", "on"])
def test_an_exact_mode_runs_no_block_wider_than_its_depth(mode):
    """A proposer that hands out more than its own depth: under an exact
    mode its drafts are cut to the widest block a cycle asks for."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    truth = plain_transcript(model, prompt, n)
    proposer = UncappedDraftProposer(truth[1:9])
    proposer.depth = 3
    engine = Engine(model, proposer=proposer, max_draft_tokens=3, exact_verify=mode)
    engine.warmup_tokens = [1]
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        spec = engine.speculator.describe()
    assert spec["exact_verify"] == mode and spec["max_depth"] == 3
    assert out == truth
    cycles = spec["cycles"] - before["cycles"]
    assert cycles > 0 and spec["drafted"] - before["drafted"] == 3 * cycles
    assert set(spec["regulator"]["cost_ms"]["cycle"][1]) == {3}


def test_the_block_verify_takes_a_draft_past_the_proposers_depth_whole():
    """A part on its own depth that hands out more than that, under the block
    verify: the width check is evidence there, not a limit, and all eight
    drafts run."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    truth = plain_transcript(model, prompt, n)
    proposer = CopyingProposer(truth[1:9])
    proposer.depth = 3
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        spec = engine.speculator.describe()
    assert spec["mode"] == "block" and out == truth
    cycles = spec["cycles"] - before["cycles"]
    assert cycles > 0 and spec["drafted"] - before["drafted"] == 8 * cycles


class TokensRecorder(OracleProposer):
    """Records what each `begin` hands it."""

    def __init__(self):
        super().__init__(lambda call: 0)
        self.begun = []

    def begin(self, uid, prompt_len, snapshot, tokens=None):
        self.begun.append((prompt_len, tokens))


def test_begin_receives_the_whole_prompt_after_a_prefix_hit():
    """`begin` gets the request's tokens, the prefix the store covered
    included: a proposer that reads the context needs all of it."""
    model = tiny_qwen35()
    recorder = TokensRecorder()
    engine = run_speculative(model, recorder)
    prompt = [3, 7, 11, 13, 5]
    with engine:
        recorder.start([])
        first = collect(engine.submit(GenerationRequest(prompt, max_tokens=4)))
        turn = prompt + first + [21, 22]
        stream = engine.submit(GenerationRequest(turn, max_tokens=3))
        collect(stream)
    assert stream.prompt_cached == len(prompt) + len(first)
    assert recorder.begun[-2:] == [(len(prompt), prompt), (len(turn), turn)]


def test_a_proposer_without_the_tokens_argument_is_still_called():
    """`begin` with its three arguments of old is called as before; one that
    takes keywords gets the tokens."""

    class Old(OracleProposer):
        def __init__(self):
            super().__init__(lambda call: 0)
            self.begun = []

        def begin(self, uid, prompt_len, snapshot):
            self.begun.append(prompt_len)

    class Keywords(Old):
        def begin(self, uid, prompt_len, snapshot, **kw):
            self.begun.append(kw.get("tokens"))

    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    old, keywords = Old(), Keywords()
    for proposer in (old, keywords):
        with run_speculative(model, proposer) as engine:
            proposer.start([])
            collect(engine.submit(GenerationRequest(prompt, max_tokens=3)))
    assert old.begun[-1] == len(prompt)
    assert keywords.begun[-1] == prompt


@pytest.mark.parametrize("settings", [{}, {"prompt_concurrency": 1}])
def test_warm_up_runs_a_two_row_cycle_then_resets(settings):
    """A batch can form (also where prompts prefill one at a time): the
    warm-up runs a cycle over two rows, and the regulator starts over."""
    engine = run_speculative(tiny_qwen35(), OracleProposer(lambda call: 3), **settings)
    with engine:
        spec = engine.speculator.describe()
    assert cycles_at(spec, 2) >= 1
    assert spec["regulator"]["cost_ms"] == {"plain": {}, "cycle": {}, "copies": {}}
    assert set(spec["exact"]["rows"]) == {1, 2}
    assert set(spec["exact"]["rows"][2]) >= {"packed", "masked"}
    assert "reason" not in spec["exact"]


def test_the_two_warm_up_rows_meet_whatever_a_step_costs():
    """Prompts prefilled one at a time and a decode share that lets the
    first warm-up row run to its end while the second prefills (a prefill
    slow against a step does the same): the rows still meet, and the
    scheduler keeps its own settings afterwards. The engine's own warm-up
    prompt: a prompt of one token needs no prefill call to wait on."""
    engine = Engine(
        tiny_qwen35(),
        proposer=FixedDraftProposer([1, 2, 3]),
        max_draft_tokens=3,
        prompt_concurrency=1,
        decode_share=1e6,
    )
    failure = None
    try:
        with engine:
            spec = engine.speculator.describe()
            settings = engine._gen.prefill_batch_size, engine._gen.decode_share
    except EngineDead as dead:
        failure = str(dead)
    assert failure is None
    assert cycles_at(spec, 2) >= 1
    assert settings == (1, 1e6)


def test_a_proposer_silent_at_two_rows_fails_the_warm_up():
    engine = Engine(
        tiny_qwen35(), proposer=AloneOnlyProposer([1, 2, 3]), max_draft_tokens=3
    )
    engine.warmup_tokens = [1]
    with pytest.raises(EngineDead, match="at two rows"):
        engine.start()


@pytest.mark.parametrize(
    "settings,probed,why",
    [
        (dict(decode_concurrency=1, prompt_concurrency=1), {1}, "holds one row"),
        (dict(exact_verify="positions"), {1, 2}, "one row at a time"),
    ],
)
def test_a_start_that_never_cycles_at_two_rows_says_why(settings, probed, why):
    """One row at a time by configuration is a valid start: no two-row
    cycle is asked of the warm-up, and health names the reason."""
    engine = run_speculative(tiny_qwen35(), OracleProposer(lambda call: 3), **settings)
    with engine:
        spec = engine.speculator.describe()
    assert spec["cycles"] >= 1 and cycles_at(spec, 2) == 0
    assert why in (spec["exact"].get("reason") or "")
    assert set(spec["exact"]["rows"]) == probed


def test_positions_mode_decodes_plainly_beside_another_row():
    model = tiny_qwen35()
    a, b, requests = two_rows(12)
    ta, tb = (tokens_of(e) for e in plain_rows(model, requests))
    solo = plain_transcript(model, a, 12)
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle, exact_verify="positions")
    with engine:
        oracle.start({a[-1]: [ta], b[-1]: [tb]})
        sa, sb = submit_together(engine, requests)
        oa, ob = collect(sa), collect(sb)
        spec = engine.speculator.describe()
        widths = spec.get("by_width") or {}
        assert widths.get(2, {}).get("plain_steps", 0) > 0
        assert widths[2]["cycles"] == 0
        assert "one row at a time" in widths[2]["reason"]
        assert oa == ta and ob == tb
        # Alone, the row cycles.
        oracle.start(solo)
        out = collect(engine.submit(GenerationRequest(a, max_tokens=12)))
        after = engine.speculator.describe()
    assert out == solo
    assert cycles_at(after, 1) > cycles_at(spec, 1)


def test_kernels_mode_measures_nothing_and_runs_one_request_at_a_time(monkeypatch):
    """`on` runs the exact path without a check of its own at start:
    no width check runs, /health names the mode and no measurement. Requests that
    come together run one after the other, each with drafts and the tokens that it
    gets alone."""
    from mlx_beam.engine import core

    checked = []
    real = core.width_check

    def counted(*args, **kwargs):
        checked.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "width_check", counted)
    model = tiny_qwen35()
    prompts = [[3, 7, 11, 13], [5, 9, 13, 17], [2, 6, 4, 8]]
    requests = [GenerationRequest(p, max_tokens=12) for p in prompts]
    truth = [plain_transcript(model, p, 12) for p in prompts]
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle, exact_verify="on")
    with engine:
        start = engine.speculator.describe()
        engine.speculator.regulator.fixed = 3
        oracle.start({p[-1]: [t] for p, t in zip(prompts, truth, strict=True)})
        oracle.asked.clear()
        outs = [collect(s) for s in submit_together(engine, requests)]
        drafts = Counter(oracle.asked)
        health = engine.health()
    spec, batching = health["speculative"], health["batching"]
    assert checked == []
    assert start["mode"] == "kernels" and start.get("exact_verify") == "on"
    assert start["exact"]["path"] == "kernels" and "reason" not in start["exact"]
    assert "block_equals_positions" not in start["exact"]
    assert outs == truth and set(spec["by_width"]) == {1}
    assert len(drafts) == 3 and min(drafts.values()) >= 3
    assert (batching["decode_concurrency"], batching["prompt_concurrency"]) == (1, 1)
    assert "one request at a time" in batching["decode_concurrency_source"]


@pytest.mark.parametrize("name", ["decode_concurrency", "prompt_concurrency"])
def test_more_requests_at_a_time_do_not_go_with_the_exact_verify(name):
    model, oracle = tiny_qwen35(), OracleProposer(lambda call: 3)
    flag = f"--{name.replace('_', '-')} 2"
    with pytest.raises(ValueError, match=f"one request at a time, and {flag}"):
        Engine(model, proposer=oracle, exact_verify="on", **{name: 2})
    Engine(model, proposer=oracle, exact_verify="on", **{name: 1})
    Engine(model, proposer=oracle, exact_verify="auto", **{name: 2})


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="the Metal kernels")
def test_kernels_take_a_block_through_the_metal_kernel(monkeypatch):
    """A quantized model the block kernel serves (bf16, 512 wide): under `on` a
    block goes through the Metal kernel, not only token by token."""
    from mlx_beam.engine import exact

    served = []
    real = exact.optimized_affine_linear

    def kernel(linear, x):
        out = real(linear, x)
        if out is not None and exact.AS_SINGLE_TOKENS.get():
            served.append(tuple(x.shape[:2]))
        return out

    monkeypatch.setattr(exact, "optimized_affine_linear", kernel)
    model = quantized_experts(mx.bfloat16, bits=4, group_size=64, width=512)
    prompt = [3, 7, 11, 13]
    truth = plain_transcript(model, prompt, 12)
    oracle = OracleProposer(lambda call: 3)
    with run_speculative(model, oracle, exact_verify="on") as engine:
        oracle.start(truth)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=12)))
        health = engine.health()
    assert health["alive"] and health["error"] is None and out == truth
    assert cycles_at(health["speculative"], 1) > 0
    assert any(t > 1 for _, t in served), served


def test_kernels_cycle_on_the_exact_classes_of_a_quantized_model(monkeypatch):
    """Under `on` a quantized model runs its cycles on the exact classes: a block
    takes the exact path and gives the tokens of plain decoding."""
    from mlx_beam._vendor.mlx_lm.layers.moe import QuantizedSwitchLinear
    from mlx_beam.engine import exact

    entered = []
    kernel, by_token = exact.optimized_affine_linear, exact._token_by_token
    experts = QuantizedSwitchLinear.__call__

    def through_kernel(layer, x):
        out = kernel(layer, x)
        # None where it does not serve the block.
        if out is not None:
            entered.append(("linear", x.shape[1]))
        return out

    def token_by_token(call, axis, x, *more):
        entered.append(("linear", x.shape[1]))
        return by_token(call, axis, x, *more)

    def expert_rows(layer, x, *args, **kwargs):
        if exact.AS_SINGLE_TOKENS.get():
            entered.append(("switch", x.shape[1]))
        return experts(layer, x, *args, **kwargs)

    monkeypatch.setattr(exact, "optimized_affine_linear", through_kernel)
    monkeypatch.setattr(exact, "_token_by_token", token_by_token)
    monkeypatch.setattr(QuantizedSwitchLinear, "__call__", expert_rows)
    model = quantized_experts()
    prompt = [3, 7, 11, 13]
    truth = plain_transcript(model, prompt, 12)
    oracle = OracleProposer(lambda call: 3)
    with run_speculative(model, oracle, exact_verify="on") as engine:
        oracle.start(truth)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=12)))
        spec = engine.health()["speculative"]
    assert spec["exact"]["installed"]["linear"] > 0
    assert spec["exact"]["installed"]["switch"] > 0
    assert cycles_at(spec, 1) > 0
    assert out == truth
    assert any(t > 1 for kind, t in entered if kind == "linear")
    assert {t for kind, t in entered if kind == "switch"} == {1}


class Unread:
    """Drafts that tell who reads them: the class of mx.array cannot be changed."""

    def __init__(self, drafts: mx.array, events: list):
        self.drafts, self.events = drafts, events
        self.ndim = drafts.ndim

    def __len__(self):
        return len(self.drafts)

    def __getitem__(self, part):
        return Unread(self.drafts[part], self.events)

    def astype(self, dtype):
        return self.drafts.astype(dtype)

    def tolist(self):
        self.events.append("read")
        return self.drafts.tolist()


@pytest.mark.parametrize(
    "mode, rows, drafting", [("off", 1, 1), ("on", 1, 1), ("off", 2, 2), ("off", 2, 1)]
)
def test_the_verify_is_built_before_anyone_reads_a_draft(
    mode, rows, drafting, monkeypatch
):
    """The GPU drafts while the verify is built; waiting for the drafts first leaves
    it idle for as long. A row that drafts nothing is told of its token behind it."""
    events, widest = [], []
    real_eval, real_send = mx.eval, mx.async_eval
    forward = SpeculativeGenerationBatch._forward

    def evaluated(*arrays):
        events.append("eval")
        return real_eval(*arrays)

    def sent(*arrays):
        events.append("sent")
        return real_send(*(getattr(a, "drafts", a) for a in arrays))

    def forwarded(self, inputs):
        events.append("verify" if inputs.shape[1] > 1 else "step")
        widest.append(inputs.shape[0])
        return forward(self, inputs)

    class Head(OracleProposer):
        def propose(self, *args, **kwargs):
            drafts = super().propose(*args, **kwargs)
            events.append("draft")
            return Unread(drafts, events)

        def follow(self, *args):
            events.append("follow")
            return super().follow(*args)

    model = tiny_qwen35()
    prompts = [[3, 7, 11, 13], [5, 9, 13, 17]][:rows]
    requests = [GenerationRequest(p, max_tokens=12) for p in prompts]
    truth = [tokens_of(e) for e in plain_rows(model, requests, prompt_concurrency=2)]
    oracle = Head(lambda call: [3, 1][call % 2])
    engine = run_speculative(model, oracle, exact_verify=mode, prompt_concurrency=rows)
    with engine:
        scripts = zip(prompts[:drafting], truth[:drafting], strict=True)
        oracle.start({p[-1]: [t] for p, t in scripts})
        monkeypatch.setattr(mx, "eval", evaluated)
        monkeypatch.setattr(mx, "async_eval", sent)
        monkeypatch.setattr(SpeculativeGenerationBatch, "_forward", forwarded)
        outs = [collect(s) for s in submit_together(engine, requests)]
    assert outs == truth
    checks = [i for i, e in enumerate(events) if e == "verify"]
    assert checks and all(events[i - 2 : i] == ["draft", "sent"] for i in checks)
    assert max(widest) == rows


def budget_that_arms(model, prompt, n):
    """A request whose seeded reasoning block is cut at its budget: for a
    stretch before the forced close the row may not draft."""
    free = plain_transcript(model, prompt, n)
    start, end = [t for t in range(63, 0, -1) if t not in free][:2]
    limits = ReasoningLimits((start,), (end,), (end,), seeded=True, max_tokens=9)
    return GenerationRequest(prompt, max_tokens=n, reasoning=limits)


def test_a_budget_that_could_arm_decodes_plainly_inside_the_block():
    """Two rows, one with a budget about to arm: that row is not asked for
    drafts and commits one token per block, the other speculates on; tokens
    and flags of both are the plain run's."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    inert = ReasoningLimits(start=(40,), end=(41,), close=(41,), max_tokens=64)
    requests = [
        GenerationRequest(a, max_tokens=24, reasoning=inert),
        budget_that_arms(model, b, 24),
    ]
    ea, eb = plain_rows(model, requests)
    assert eb[-1].thinking_truncated
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        oracle.start({a[-1]: [tokens_of(ea)], b[-1]: [tokens_of(eb)]})
        sa, sb = submit_together(engine, requests)
        ga, gb = list(sa), list(sb)
        spec = engine.speculator.describe()
    ua, ub = oracle.uid_of(a[-1]), oracle.uid_of(b[-1])
    assert oracle.asked.count(ua) > 0
    together = cycles_at(spec, 2) - cycles_at(before, 2)
    # The budget row sat out cycles the other row ran, and its pairs came
    # through `follow` there.
    assert 0 < oracle.asked.count(ub) and together > 0
    assert oracle.followed.count(ub) - 1 >= 3
    assert oracle.pairs(ua) == len(ga) and oracle.pairs(ub) == len(gb)
    assert _flags(ga) == _flags(ea) and _flags(gb) == _flags(eb)


def test_an_empty_draft_and_an_ineligible_row_feed_the_history_once():
    """A row that was not asked and a row that drafted nothing both get
    their pair through `follow`: in the block when another row drafted,
    through the plain step when nobody did - never twice, never not."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    requests = [budget_that_arms(model, a, 24), GenerationRequest(b, max_tokens=24)]
    ea, eb = plain_rows(model, requests)
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        # No script for the second row: asked, it drafts nothing.
        oracle.start({a[-1]: [tokens_of(ea)]})
        sa, sb = submit_together(engine, requests)
        ga, gb = list(sa), list(sb)
        spec = engine.speculator.describe()
    ua, ub = oracle.uid_of(a[-1]), oracle.uid_of(b[-1])
    assert cycles_at(spec, 2) > cycles_at(before, 2)
    assert oracle.asked.count(ub) > 0
    # Nobody drafted while the budget row was held back: plain steps, beyond
    # the one that starts the rows.
    plain = spec["by_width"][2]["plain_steps"] - before["by_width"][2]["plain_steps"]
    assert plain > 1
    assert oracle.pairs(ua) == len(ga) and oracle.pairs(ub) == len(gb)
    assert _flags(ga) == _flags(ea) and _flags(gb) == _flags(eb)


def test_sampled_rows_in_a_batch_match_their_seeded_plain_transcripts():
    """Each row draws under its own keys per position: two sampled rows in
    one block commit what a plain run of the two commits, and each row's
    position moves by its own accepted count."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    n = 24
    requests = [
        GenerationRequest(
            p, max_tokens=n, sampling=SamplingParams(temperature=0.9, top_k=16, seed=s)
        )
        for p, s in ((a, 17), (b, 23))
    ]
    ta, tb = (tokens_of(e) for e in plain_rows(model, requests))
    oracle = OracleProposer(lambda call: [0, 3, 1, 2][call % 4])
    engine = run_speculative(model, oracle)
    with engine:
        engine.speculator.regulator.fixed = 3
        samplers, coupling = {}, engine.speculator.coupling
        engine.speculator.coupling = lambda uid: samplers.setdefault(uid, coupling(uid))
        oracle.start({a[-1]: [ta], b[-1]: [tb]})
        asked, accepted = oracle.calls, engine.speculator.accepted
        sa, sb = submit_together(engine, requests)
        oa, ob = collect(sa), collect(sb)
        spec = engine.speculator.describe()
    assert oracle.calls > asked
    assert (oa, ob) == (ta, tb) and not oracle.diverged
    assert spec["accepted"] > accepted
    for prompt, out in ((a, oa), (b, ob)):
        # One draw per token and the one after; a cut inside a block leaves
        # the draws of the dropped drafts counted.
        position = samplers[oracle.uid_of(prompt[-1])].position
        assert len(out) + 1 <= position <= len(out) + 1 + 3


SAMPLED = SamplingParams(temperature=0.9, top_k=16, seed=17)


@pytest.mark.parametrize("mode", ["off", "positions"])
def test_sampled_row_speculates_and_matches_its_plain_seeded_transcript(mode):
    """Keyed by position, the draws inside a verify cycle are the draws a
    plain step would have made: the transcript of a seeded request is the
    same with and without the proposer, however the drafts fall."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    n = 24
    with Engine(model) as plain:
        truth = collect(
            plain.submit(GenerationRequest(prompt, max_tokens=n, sampling=SAMPLED))
        )
        assert truth != collect(plain.submit(GenerationRequest(prompt, max_tokens=n)))
    oracle = OracleProposer(lambda call: [0, 3, 1, 2][call % 4])
    engine = run_speculative(model, oracle, exact_verify=mode)
    with engine:
        oracle.start(truth)
        out = collect(
            engine.submit(GenerationRequest(prompt, max_tokens=n, sampling=SAMPLED))
        )
    assert_plain(engine, out, truth)
    spec = engine.speculator.describe()
    assert spec["cycles"] > 0 and spec["accepted"] > 0


def test_a_drafter_that_knows_the_targets_logits_is_never_refused():
    """It draws through the row's chooser, which stands at the position each draft
    is for: without one, or with the noise of another position, the drafts would
    miss, and the text would be right all the same, only slower."""

    class Mirror(OracleProposer):
        """Hands out what it draws from the target's own logits, not the script."""

        def propose(self, uid, hidden, token, choose=None, depth=None):
            at = len(prompt) + self._pos.get(uid, 0)
            script = super().propose(uid, hidden, token, choose, depth)
            if not script.size:
                return script
            draw = choose or (lambda row, i: mx.argmax(row, axis=-1))
            return mx.concatenate(
                [draw(logits[:, at + i], i) for i in range(script.size)]
            )

    model = tiny_qwen35()
    # No filter that could cut a token by rounding, and with the noise every draw
    # leads the next best one by 0.46 (2026-12-24, M5 Ultra, on the CPU).
    prompt, n = [3, 7, 11, 13], 12
    request = GenerationRequest(
        prompt, max_tokens=n, sampling=SamplingParams(temperature=0.9, seed=21)
    )
    with Engine(model) as plain:
        truth = collect(plain.submit(request))
    logits = model(mx.array([prompt + truth]))
    mx.eval(logits)
    mirror = Mirror(lambda call: 3)
    engine = run_speculative(model, mirror)
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        mirror.start(truth)
        assert collect(engine.submit(request)) == truth
        after = engine.speculator.describe()
    drafted = after["drafted"] - before["drafted"]
    # Only drafts past the length limit stay behind, in the last cycle.
    assert drafted >= 6
    assert drafted - (after["accepted"] - before["accepted"]) <= 3


def test_unseeded_sampled_row_speculates():
    model = tiny_qwen35()
    # Drafts whatever the row: an oracle without a script drafts nothing.
    engine = run_speculative(model, FixedDraftProposer([1, 2, 3]))
    with engine:
        before = engine.speculator.cycles
        out = collect(
            engine.submit(
                GenerationRequest(
                    [3, 7, 11], max_tokens=12, sampling=SamplingParams(temperature=0.8)
                )
            )
        )
        assert len(out) == 12
        assert engine.speculator.cycles > before


def test_unseeded_sampled_rows_get_seeds_of_their_own(monkeypatch):
    """Two rows without a seed couple their draws to seeds of their own: the
    same seed would give them the same noise and often the same text."""
    from mlx_beam.engine import core

    seeds = []

    class Recording(core.SeededSampler):
        def __init__(self, p, seed=None):
            super().__init__(p, seed)
            seeds.append(self.seed)

    monkeypatch.setattr(core, "SeededSampler", Recording)
    model = tiny_qwen35()
    engine = run_speculative(model, FixedDraftProposer([1, 2, 3]))
    sampling = SamplingParams(temperature=0.8)
    with engine:
        for _ in range(2):
            collect(
                engine.submit(
                    GenerationRequest([3, 7, 11], max_tokens=4, sampling=sampling)
                )
            )
    assert len(seeds) == 2 and seeds[0] != seeds[1]
    assert all(0 <= s < 2**62 for s in seeds)


def test_every_draft_leaves_the_sampled_transcript_alone():
    """The enumeration oracle: with the first draft run through the whole
    vocabulary, the committed tokens are the target's own draws every time
    - accepted when the draft hit them, replaced when it did not."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    vocab = TINY_QWEN35_WRAPPED["text_config"]["vocab_size"]
    with Engine(model) as plain:
        truth = collect(
            plain.submit(GenerationRequest(prompt, max_tokens=6, sampling=SAMPLED))
        )
    proposer = FixedDraftProposer([0, truth[2], truth[3]])
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    hits = 0
    with engine:
        engine.speculator.regulator.fixed = 3  # every cycle the full chain
        for draft in range(vocab):
            proposer.drafts[0] = draft
            accepted = engine.speculator.accepted
            out = collect(
                engine.submit(GenerationRequest(prompt, max_tokens=4, sampling=SAMPLED))
            )
            assert_plain(engine, out, truth[:4])
            if draft == truth[1]:
                hits += 1
                assert engine.speculator.accepted - accepted >= 3
    assert hits == 1


def chi_square(counts, expected):
    return sum((c - e) ** 2 / e for c, e in zip(counts, expected, strict=True))


def top_k(model, tokens, k):
    """The target's top-k after `tokens`, from a full forward: token to its
    probability renormalised over the k (what a top-k draw sees)."""
    logits = model(mx.array([tokens]))[0, -1]
    logprobs = logits - mx.logsumexp(logits)
    top = mx.argsort(-logprobs)[:k].tolist()
    return dict(zip(top, mx.softmax(logprobs[mx.array(top)]).tolist(), strict=True))


def adversarial_draft(model, prompt, k, depth, vocab):
    """The smallest token outside the target's top-k at every context the
    verify compares a first draft against in a top-k request of `depth`
    tokens from `prompt`: the prompt extended by one to `depth` top-k
    tokens. Fails when every token is in one of those top-k."""
    taken = set()
    level = {tuple(prompt): top_k(model, prompt, k)}
    for _ in range(depth):
        level = {
            (*c, a): top_k(model, [*c, a], k) for c, top in level.items() for a in top
        }
        for top in level.values():
            taken.update(top)
    free = sorted(set(range(vocab)) - taken)
    if not free:
        pytest.fail(f"every token is in a top-{k} the verify compares against")
    return free[0]


# Chi-square critical values at p = 0.001 by degrees of freedom.
CRITICAL_001 = {
    1: 10.83, 2: 13.82, 3: 16.27, 4: 18.47, 5: 20.52, 6: 22.46, 7: 24.32,
    8: 26.12, 9: 27.88, 10: 29.59, 11: 31.26, 12: 32.91, 13: 34.53,
    14: 36.12, 15: 37.70, 16: 39.25,
}  # fmt: skip


def test_committed_draws_follow_the_target_under_an_adversarial_draft():
    """Chi-square over the first two tokens of 2048 seeds, drafted wrong on
    purpose: a token outside the target's top-k at every position the
    verify compares in these requests, derived from the model because its
    random weights may change with the MLX version. The first token is a
    plain step's draw, the second the verify's; their joint distribution is
    the target's own, top-k-filtered at each position. Every pair falls in
    a bucket, buckets with an expected count under 5 are pooled. The
    counters are read after the warm-up, which compares at contexts of its
    own."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    k, depth = 4, 2
    vocab = TINY_QWEN35_WRAPPED["text_config"]["vocab_size"]
    wrong = adversarial_draft(model, prompt, k, depth, vocab)
    proposer = FixedDraftProposer([wrong] * 3)
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    n = 2048
    pairs = []
    with engine:
        engine.speculator.regulator.fixed = 3  # never parks on the losses
        cycles, accepted = engine.speculator.cycles, engine.speculator.accepted
        for seed in range(n):
            p = SamplingParams(temperature=1.0, top_k=k, seed=seed)
            out = collect(
                engine.submit(GenerationRequest(prompt, max_tokens=depth, sampling=p))
            )
            pairs.append(tuple(out))
        assert engine.speculator.cycles - cycles >= n
        assert engine.speculator.accepted - accepted == 0

    firsts = top_k(model, prompt, k)
    expected = {
        (a, b): n * pa * pb
        for a, pa in firsts.items()
        for b, pb in top_k(model, [*prompt, a], k).items()
    }
    assert set(pairs) <= set(expected)
    counts = {key: pairs.count(key) for key in expected}
    big = [k for k, e in expected.items() if e >= 5]
    small = [k for k in expected if k not in big]
    observed = [counts[k] for k in big]
    wanted = [expected[k] for k in big]
    if small:
        observed.append(sum(counts[k] for k in small))
        wanted.append(sum(expected[k] for k in small))
    assert chi_square(observed, wanted) < CRITICAL_001[len(observed) - 1], (
        observed,
        wanted,
    )


@pytest.mark.parametrize(
    "sampling",
    [
        SamplingParams(repetition_penalty=1.3),
        SamplingParams(presence_penalty=2.0, frequency_penalty=0.5),
    ],
)
def test_penalised_row_speculates_and_matches_plain(sampling):
    """A penalty reads the context: the verify hands every position the
    context a plain step would have, so the transcript is the same."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    with Engine(model) as plain:
        free = collect(plain.submit(GenerationRequest(prompt, max_tokens=16)))
        truth = collect(
            plain.submit(GenerationRequest(prompt, max_tokens=16, sampling=sampling))
        )
    assert truth != free
    oracle = OracleProposer(lambda call: [3, 1, 0, 2][call % 4])
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(truth)
        before = engine.speculator.cycles
        out = collect(
            engine.submit(GenerationRequest(prompt, max_tokens=16, sampling=sampling))
        )
        assert_plain(engine, out, truth)
        assert engine.speculator.cycles > before


def test_logit_bias_row_speculates_and_matches_plain():
    """A bias is stateless: the verify adds it to every position, so a row
    with one still speculates and still equals its plain transcript."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    with Engine(model) as plain:
        first = collect(plain.submit(GenerationRequest(prompt, max_tokens=4)))
        bias = SamplingParams(logit_bias={first[1]: -100.0, first[2]: 3.0})
        truth = collect(
            plain.submit(GenerationRequest(prompt, max_tokens=16, sampling=bias))
        )
    assert truth != first[:4] or first[1] != truth[1]
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(truth)
        before = engine.speculator.cycles
        out = collect(
            engine.submit(GenerationRequest(prompt, max_tokens=16, sampling=bias))
        )
        assert_plain(engine, out, truth)
        assert engine.speculator.cycles > before


def test_thinking_budget_row_speculates_while_inert():
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    limits = ReasoningLimits(start=(40,), end=(41,), close=(41,), max_tokens=64)
    with Engine(model) as plain:
        truth = collect(
            plain.submit(GenerationRequest(prompt, max_tokens=16, reasoning=limits))
        )
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(truth)
        before = engine.speculator.cycles
        out = collect(
            engine.submit(GenerationRequest(prompt, max_tokens=16, reasoning=limits))
        )
        assert_plain(engine, out, truth)
        assert engine.speculator.cycles > before


def _flags(events):
    return [(e.token, e.forced, e.thinking_truncated, e.finish_reason) for e in events]


def test_budget_row_speculates_after_the_forced_close():
    """A seeded block cut at its budget: the close itself is forced in
    plain steps (the processor's state changes there), the answer after
    it speculates although the opener stays masked for its rest - the mask
    is applied per verify position. Tokens and flags equal the plain run."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    with Engine(model) as plain:
        free = collect(plain.submit(GenerationRequest(prompt, max_tokens=32)))
        unused = [t for t in range(63, 0, -1) if t not in free]
        start, end, nl = unused[:3]
        limits = ReasoningLimits((start,), (end,), (nl, end), seeded=True, max_tokens=6)
        req = GenerationRequest(prompt, max_tokens=32, reasoning=limits)
        truth = list(plain.submit(req))
    tokens = [e.token for e in truth]
    assert tokens[5:7] == [nl, end] and len(tokens) == 32
    oracle = OracleProposer(lambda call: [3, 2, 3, 1][call % 4])
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(tokens)
        before = engine.speculator.describe()
        out = list(engine.submit(req))
        after = engine.speculator.describe()
    assert _flags(out) == _flags(truth)
    # Cycles ran in the answer: more than one per plain step would allow.
    assert after["cycles"] - before["cycles"] >= 4
    assert after["accepted"] > before["accepted"]


def test_outside_a_block_only_an_opener_ends_the_run():
    """Nothing counts there: the row drafts at any budget, spent or not, and
    a token that can open a block is the last one of a run. A masked opener
    cannot come, and without a budget there is nothing to see."""
    from dataclasses import replace

    from tests.stub_tokenizer import CHANNEL_CLOSE, CHANNEL_OPEN, NEWLINE

    limits = ReasoningLimits(
        (CHANNEL_OPEN,),
        (CHANNEL_CLOSE,),
        (NEWLINE, CHANNEL_CLOSE, NEWLINE, NEWLINE),
        max_tokens=0,
    )
    masked = ThinkingBudget(limits)
    assert masked.stable_for(30) and not masked.may_open(CHANNEL_OPEN)
    for unmasked in (
        replace(limits, mask_opener=False),
        replace(limits, start=(NEWLINE, CHANNEL_OPEN)),
        replace(limits, max_tokens=500),
    ):
        budget = ThinkingBudget(unmasked)
        assert budget.stable_for(30)
        assert budget.may_open(CHANNEL_OPEN) and not budget.may_open(NEWLINE)
        budget.observe(NEWLINE, None)
        budget.observe(CHANNEL_OPEN, None)
        assert not budget.may_open(CHANNEL_OPEN)
    assert not ThinkingBudget(replace(limits, max_tokens=None)).may_open(CHANNEL_OPEN)


def test_an_opener_behind_a_frame_ends_the_run_only_there():
    """Muse opens a block with ` to`, a word of every text: only behind the
    frame of a message does it end a run, and so does the frame's last token,
    behind which an opener can follow at once."""
    from dataclasses import replace

    from tests.test_thinking import ASST, FS, MUSE, TO

    budget = ThinkingBudget(replace(MUSE, at_frame=False, max_tokens=500))
    assert budget.stable_for(30)
    assert [budget.may_open(token) for token in (TO, FS, ASST)] == [False, False, True]
    for token in (FS, ASST):
        budget.observe(token, None)
    assert budget.may_open(TO)


def test_a_budget_holds_where_the_drafts_run_across_the_end_of_a_head():
    """The prompt ends inside the head of a block. What the model writes of it is
    counted at once, at its end: a cycle across that end would see the budget
    only after its last token, and the block would go over it."""
    model = tiny_qwen35()
    # Every choice up to the last token leads by 0.04 (2026-12-24, M5 Ultra, on the CPU).
    prompt, n = [3, 7, 11, 13, 5], 12
    with Engine(model) as plain:
        free = collect(plain.submit(GenerationRequest(prompt, max_tokens=24)))
        # The head ends on a token the model writes by itself, behind more than
        # a cycle can hold.
        at = next(i for i in range(5, 20) if free[i] not in free[:i])
        start, end, label = [t for t in range(62, 0, -1) if t not in free][:3]
        limits = ReasoningLimits(
            (start,),
            (end,),
            (end,),
            seeded=True,
            max_tokens=at + 3,
            labels=((label,),),
            label_end=(free[at],),
            label_means_reasoning=lambda ids: True,
            head=(label,),
        )
        request = GenerationRequest(prompt, max_tokens=n, reasoning=limits)
        truth = list(plain.submit(request))
    tokens = tokens_of(truth)
    assert truth[tokens.index(end)].forced and truth[-1].thinking_truncated
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        engine.speculator.regulator.fixed = 3
        accepted = engine.speculator.accepted
        oracle.start(tokens)
        out = list(engine.submit(request))
        assert engine.speculator.accepted > accepted
    assert _flags(out) == _flags(truth)


@pytest.mark.parametrize("mode", ["off", "positions"])
@pytest.mark.parametrize("budget", [0, 6])
def test_an_opener_inside_the_drafts_is_closed_as_in_plain_decoding(budget, mode):
    """A family whose opener is never masked: the budget is 0, or a first
    block spent it, and the model opens a block in the middle of an accepted
    run. The run ends there, the block is closed as without a proposer, and
    the row drafts before and behind it."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    with Engine(model) as plain:
        free = collect(plain.submit(GenerationRequest(prompt, max_tokens=40)))
        end = next(t for t in range(63, 0, -1) if t not in free)
        # A token the model writes by itself is the opener: one that comes
        # again behind the first block, which spends a budget of 6.
        for start in dict.fromkeys(free[8:]):
            limits = ReasoningLimits(
                (start,), (end,), (end,), max_tokens=budget, mask_opener=False
            )
            request = GenerationRequest(prompt, max_tokens=40, reasoning=limits)
            truth = list(plain.submit(request))
            tokens = [e.token for e in truth]
            openers = [i for i, token in enumerate(tokens) if token == start]
            if len(openers) >= 2 and end in tokens[openers[1] :]:
                break
    refused = truth[tokens.index(end, openers[1])]
    assert openers[0] >= 8 and refused.forced and refused.suppressed
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle, exact_verify=mode)
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        oracle.start(tokens)
        out = list(engine.submit(request))
        after = engine.speculator.describe()
    assert _flags(out) == _flags(truth)
    # One token a step while the block is closed, up to four in a cycle else.
    cycles = after["cycles"] - before["cycles"]
    assert cycles >= 6 and after["accepted"] - before["accepted"] >= 2 * cycles


@pytest.mark.parametrize("mode", ["off", "positions"])
def test_an_opener_behind_a_frame_inside_the_drafts_is_closed_too(mode):
    """The frame of a message, the opener behind it and more stand in one
    draft, and the budget is 0: the run ends with the frame, the next one with
    the opener, and the block is closed as without a proposer. An end like that
    is no refusal of the draft behind it."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    with Engine(model) as plain:
        free = collect(plain.submit(GenerationRequest(prompt, max_tokens=40)))
        end = next(t for t in range(63, 0, -1) if t not in free)
        limits = ReasoningLimits(
            free[10:11],
            (end,),
            (end,),
            max_tokens=0,
            mask_opener=False,
            frame=free[8:10],
        )
        request = GenerationRequest(prompt, max_tokens=40, reasoning=limits)
        truth = list(plain.submit(request))
    tokens = [e.token for e in truth]
    assert tokens[:11] == free[:11] and truth[tokens.index(end)].forced
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle, exact_verify=mode)
    with engine:
        engine.speculator.regulator.fixed = 3
        engine.speculator.regulator.acceptance = [1.0] * 3
        before = engine.speculator.describe()
        # The script goes on behind the request's end: no draft is a short one.
        oracle.start([*tokens, 1, 1, 1])
        assert _flags(list(engine.submit(request))) == _flags(truth)
        after = engine.speculator.describe()
    cycles = after["cycles"] - before["cycles"]
    assert cycles >= 6 and after["accepted"] - before["accepted"] >= 2 * cycles
    assert engine.speculator.regulator.acceptance == [1.0] * 3


def test_budget_that_arms_inside_a_block_is_left_to_plain_steps():
    """A budget one cycle away from arming holds the row in plain steps for
    that stretch and speculates again once the close is through: the same
    transcript as without a proposer, budget counter included."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    with Engine(model) as plain:
        free = collect(plain.submit(GenerationRequest(prompt, max_tokens=24)))
        unused = [t for t in range(63, 0, -1) if t not in free]
        start, end = unused[:2]
        limits = ReasoningLimits((start,), (end,), (end,), seeded=True, max_tokens=9)
        req = GenerationRequest(prompt, max_tokens=24, reasoning=limits)
        truth = list(plain.submit(req))
    tokens = [e.token for e in truth]
    assert tokens[9] == end and truth[-1].thinking_truncated
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(tokens)
        out = list(engine.submit(req))
    assert _flags(out) == _flags(truth)


@pytest.mark.parametrize("mode", ["off", "positions"])
def test_the_buffers_of_a_window_stay_only_while_cycles_run(mode, monkeypatch):
    """A few plain steps after a cycle keep them, those of a park do not: they do
    not build the window anew. Nor does a cycle that verifies position by
    position. The warm-up ran one of each before."""
    model, kept = quantized_gpt_oss(), []
    prompt = [3, 7, 11, 13]
    truth = plain_transcript(model, prompt, 100)
    oracle = OracleProposer(lambda call: 1)
    with run_speculative(model, oracle, exact_verify=mode) as engine:
        regulator = engine.speculator.regulator
        regulator.fixed = 0
        oracle.start(truth)

        def after_a_step(gen):
            kept.append(gen._generation_batch.rebuilt_bytes() > 0)
            regulator.fixed = int(len(kept) == 50)

        monkeypatch.setattr(BatchGenerator, "_trim_pool", after_a_step)
        cycles = engine.speculator.cycles
        collect(engine.submit(GenerationRequest(prompt, max_tokens=100)))
        assert engine.speculator.cycles == cycles + 1
    kept = kept[:-1]  # the row is gone after the last
    alone, behind_a_cycle = kept[:50], kept[50:]
    stay = PROBE_EVERY + 1 if mode == "off" else 0
    assert behind_a_cycle == [True] * stay + [False] * (len(behind_a_cycle) - stay)
    assert len(behind_a_cycle) > 40 and not any(alone[stay:])


def test_rows_that_cannot_cycle_keep_no_buffers_for_it(monkeypatch):
    """Two rows verify nothing position by position: they take plain steps, and
    the regulator is not asked."""
    kept = []
    oracle = OracleProposer(lambda call: 3)
    with run_speculative(
        quantized_gpt_oss(), oracle, exact_verify="positions", prompt_concurrency=2
    ) as engine:

        def after_a_step(gen):
            batch = gen._generation_batch
            if len(batch) == 2:
                kept.append(batch.rebuilt_bytes() > 0)

        monkeypatch.setattr(BatchGenerator, "_trim_pool", after_a_step)
        requests = [GenerationRequest(p, max_tokens=60) for p in ([3, 7], [5, 9])]
        for stream in submit_together(engine, requests):
            collect(stream)
    assert len(kept) > 40 and not any(kept)


def test_the_regulator_hears_of_the_work_between_two_steps():
    """A row decodes while a longer prompt is read in slices: each slice ends
    the forward that a plain step sent off, so the plain step behind it is no
    price. A measured plain step comes in pairs, the second is the price."""
    model = tiny_qwen35()
    engine = run_speculative(model, OracleProposer(lambda call: 0), prefill_slice=4)
    heard = []
    with engine:
        reg = engine.speculator.regulator
        for name in ("observe_plain", "unmeasured_plain", "observe_cycle", "paused"):

            def spy(real, name, *args, **kwargs):
                before = dict(reg.plain_cost)
                real(*args, **kwargs)
                if args == (False,):
                    name = "sent"
                heard.append((name, reg.plain_cost != before))

            setattr(reg, name, partial(spy, getattr(reg, name), name))
        prompts = ([3, 7, 11], 60), ([5 + i % 40 for i in range(40)], 30)
        both = [GenerationRequest(p, max_tokens=n) for p, n in prompts]
        first, second = submit_together(engine, both)
        assert len(collect(first)) == 60 and len(collect(second)) == 30
    kinds = [name for name, _ in heard]
    assert {"observe_plain", "paused"} <= set(kinds)
    assert kinds.count("sent") == 2  # the first step of each answer
    steps = "observe_plain", "unmeasured_plain"
    for i, (name, is_priced) in enumerate(heard):
        assert not is_priced or name == "observe_plain" and kinds[i - 1] in steps
    assert any(is_priced for _, is_priced in heard)
    assert any(
        pair == ("paused", "observe_plain") for pair in itertools.pairwise(kinds)
    )


def test_the_regulator_hears_of_a_prompt_that_was_cancelled():
    """What was read of it goes into the prompt cache, and the step on its way
    ends meanwhile: the next one is no price."""
    model, heard = tiny_qwen35(), []
    prompts = ([3, 7, 11], 60), ([5 + i % 40 for i in range(200)], 2)
    both = [GenerationRequest(p, max_tokens=n) for p, n in prompts]
    with run_speculative(model, OracleProposer(lambda call: 0), prefill_slice=4) as e:
        reg, insert = e.speculator.regulator, e.prefix_store.insert
        paused = reg.paused
        first, second = submit_together(e, both)
        reg.paused = lambda is_idle=True: heard.append(is_idle) or paused(is_idle)
        e.prefix_store.insert = lambda *a, **k: heard.append("insert") or insert(
            *a, **k
        )
        for n, _ in enumerate(first):
            if n == 3:
                second.cancel()
        assert not collect(second)
    assert heard[heard.index("insert") + 1] is False


def test_the_regulator_hears_of_a_step_it_did_not_choose():
    """Two rows verify nothing position by position, so nobody asks the
    regulator. When one ends, what is left of their last step falls into the
    first of the other: it is behind no step of one row."""
    model, heard = tiny_qwen35(), []
    oracle = OracleProposer(lambda call: 0)
    with run_speculative(
        model, oracle, exact_verify="positions", prompt_concurrency=2
    ) as engine:
        reg = engine.speculator.regulator
        for name in ("observe_plain", "unmeasured_plain"):

            def spy(real, name, width, *args):
                heard.append((name, width, reg._sent_off))
                real(width, *args)

            setattr(reg, name, partial(spy, getattr(reg, name), name))
        requests = [GenerationRequest([3 + n, 7], max_tokens=10 + n) for n in (0, 9)]
        for stream in submit_together(engine, requests):
            collect(stream)
    both = [i for i, (name, width, _) in enumerate(heard) if width == 2]
    assert len(both) > 5 and {heard[i][0] for i in both} == {"unmeasured_plain"}
    assert heard[both[-1] + 1] == ("observe_plain", 1, 2)


def test_a_plain_step_behind_a_search_that_found_nothing_has_its_whole_price(
    monkeypatch,
):
    """The search for drafts waits for the step before, and the plain step then
    no longer does: its price begins with the search."""
    times = []

    def search(self, k, asked):
        time.sleep(0.02)

    model = tiny_qwen35()
    with run_speculative(model, OracleProposer(lambda call: 0)) as engine:
        reg = engine.speculator.regulator
        reg.fixed = 3
        monkeypatch.setattr(SpeculativeGenerationBatch, "_cycle", search)
        real = reg.observe_plain
        monkeypatch.setattr(
            reg, "observe_plain", lambda w, s: times.append(s) or real(w, s)
        )
        collect(engine.submit(GenerationRequest([3, 7, 11], max_tokens=6)))
    assert len(times) >= 4 and min(times) >= 0.02


def test_a_plain_step_hands_its_token_on_without_waiting(tmp_path):
    """A slice of the batch's tokens is an operation behind the step just sent
    off: to read it is to wait for that step."""
    model, behind = tiny_qwen35(), []
    oracle = OracleProposer(lambda call: 0)

    def follow(uid, hidden, token):
        mx.export_to_dot(str(tmp_path / "graph.dot"), token)
        graph = (tmp_path / "graph.dot").read_text()
        behind.append((token.shape, graph.count("shape=rectangle")))
        real(uid, hidden, token)

    real, oracle.follow = oracle.follow, follow
    requests = [GenerationRequest(p, max_tokens=8) for p in ([3, 7, 11], [5, 9, 13])]
    with run_speculative(model, oracle, prompt_concurrency=2) as engine:
        engine.speculator.regulator.fixed = 0
        behind.clear()
        for stream in submit_together(engine, requests):
            collect(stream)
    assert len(behind) >= 12 and set(behind) == {((1,), 0)}


def test_cancel_inside_a_cycle_keeps_the_worker():
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    truth = plain_transcript(model, prompt, 40)
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle)
    with engine:
        oracle.start(truth)
        stream = engine.submit(GenerationRequest(prompt, max_tokens=40))
        got = [stream.next_event().token for _ in range(3)]
        stream.cancel()
        rest = collect(stream)
        assert got == truth[:3] and got + rest == truth[: 3 + len(rest)]
        assert engine.alive
        oracle.start(truth)
        assert (
            collect(engine.submit(GenerationRequest(prompt, max_tokens=6))) == truth[:6]
        )


def test_proposer_that_drafts_nothing_fails_the_warm_up():
    class Silent:
        kind, depth = "silent", 3

        def propose(self, uid, hidden, token, choose=None, depth=None):
            return mx.array([], dtype=mx.uint32)

        def commit(self, *a):
            pass

        follow = begin = prime = commit

        def snapshot(self, uid):
            return None

        def drop(self, uid):
            pass

        def describe(self):
            return {}

    engine = Engine(tiny_qwen35(), proposer=Silent())
    with pytest.raises(EngineDead, match="drafted nothing"):
        engine.start()


def test_a_lazy_array_on_a_headless_proposer_is_evaluated_at_start():
    """The contract asks for no `head`: a proposer's own tables are
    evaluated with the model's before the worker starts, so another
    thread can compute with them."""
    proposer = FixedDraftProposer([1, 2, 3])
    proposer.table = Table(lazy())
    engine = Engine(tiny_qwen35(), proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        assert engine.alive
        assert computed_in_another_thread(proposer.table.values) == [
            1.0,
            3.0,
            5.0,
            7.0,
        ]


def test_a_lazy_array_on_the_proposer_head_is_evaluated_at_start():
    """A head's rotary table lives beside its parameters, the way a rope
    module keeps its frequencies: evaluated with the head."""
    proposer = FixedDraftProposer([1, 2, 3])
    proposer.head = nn.Linear(2, 2)
    proposer.head.table = Table(lazy())
    engine = Engine(tiny_qwen35(), proposer=proposer, max_draft_tokens=3)
    engine.warmup_tokens = [1]
    with engine:
        assert engine.alive
        assert computed_in_another_thread(proposer.head.table.values) == [
            1.0,
            3.0,
            5.0,
            7.0,
        ]


# -- the bundled head ------------------------------------------------------


def synthetic_head_checkpoint(
    tmp_path: Path, model, layout: str, manifest_mtp: dict | None = None
) -> Path:
    """A checkpoint directory with a random MTP head: `layout` 'beam' is the
    package layout (config.json `extras.manifest`, the head under `mtp/` as
    `parts.mtp` with its SHA-256; `manifest_mtp` overrides that entry),
    'mtp_file' names the file in config.json only, 'shards' puts the tensors
    into a shard listed in the index, 'none' ships no head."""
    from mlx_beam.package import sha256_of

    args = model.args.text
    head = MTPHead(args, type(model.layers[1]))
    mx.eval(head.parameters())
    flat = dict(nn.utils.tree_flatten(head.parameters()))
    cfg = dict(TINY_QWEN35_WRAPPED)
    if layout in ("beam", "mtp_file"):
        (tmp_path / "mtp").mkdir()
        head_file = tmp_path / "mtp" / "weights.safetensors"
        mx.save_safetensors(str(head_file), {f"mtp.{k}": v for k, v in flat.items()})
        cfg["mtp_file"] = "mtp/weights.safetensors"
    if layout == "beam":
        (tmp_path / "extras").mkdir()
        cfg["extras"] = {"manifest": "extras/manifest.json"}
        entry = {
            "file": "mtp/weights.safetensors",
            "sha256": sha256_of(head_file),
            "norm_convention": "hf",
        }
        if manifest_mtp is not None:
            entry = manifest_mtp
        (tmp_path / "extras" / "manifest.json").write_text(
            json.dumps({**MANIFEST_HEAD, "parts": {"mtp": entry}})
        )
    elif layout == "shards":
        mx.save_safetensors(
            str(tmp_path / "model-00002-of-00002.safetensors"),
            {f"mtp.{k}": v for k, v in flat.items()},
        )
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        f"mtp.{k}": "model-00002-of-00002.safetensors" for k in flat
                    }
                }
            )
        )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


@pytest.mark.parametrize("layout", ["beam", "mtp_file", "shards"])
def test_bundled_head_loads_quantized_with_shifted_norms(tmp_path, layout):
    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, layout)
    head, info = load_bundled_head(model, path)
    assert info["kind"] == "mtp" and info["bits"] == 4 and info["norms_shifted"]
    assert info["manifest"] == info["verified"] == (layout == "beam")
    assert isinstance(head.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert isinstance(head.fc, nn.Linear) and not isinstance(
        head.fc, nn.QuantizedLinear
    )
    raw = mx.load(
        str(
            path
            / (
                "model-00002-of-00002.safetensors"
                if layout == "shards"
                else "mtp/weights.safetensors"
            )
        )
    )
    assert mx.allclose(head.norm.weight, raw["mtp.norm.weight"] + 1.0)


@pytest.mark.parametrize("layout", ["mtp_file", "shards"])
def test_loading_a_bundled_head_hashes_none_of_its_files(tmp_path, layout, monkeypatch):
    """Without a package manifest to check against, the loader reads the
    head's files once, as weights: no start hashes a head file - in the
    shard layout that would be a whole shard."""
    import mlx_beam.engine.proposer as proposer_module
    import mlx_beam.package as package

    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, layout)
    hashed = []
    original = package.sha256_of

    def counting(file):
        hashed.append(Path(file).name)
        return original(file)

    monkeypatch.setattr(package, "sha256_of", counting)
    monkeypatch.setattr(proposer_module, "sha256_of", counting, raising=False)
    _, info = load_bundled_head(model, path)
    assert info["files"] and hashed == []


def test_manifest_sets_bits_and_norm_convention_and_checks_the_hash(tmp_path):
    """The package manifest is the source for the head's quantization and
    norm convention; a head whose bytes do not match the manifest is refused."""
    model = tiny_qwen35()
    path = synthetic_head_checkpoint(
        tmp_path,
        model,
        "beam",
        manifest_mtp={
            "file": "mtp/weights.safetensors",
            "bits": 8,
            "group_size": 32,
            "norm_convention": "mlx",
        },
    )
    head, info = load_bundled_head(model, path)
    assert (info["bits"], info["group_size"]) == (8, 32)
    assert not info["norms_shifted"] and info["manifest"] and not info["verified"]
    raw = mx.load(str(path / "mtp/weights.safetensors"))
    assert mx.allclose(head.norm.weight, raw["mtp.norm.weight"])

    manifest = path / "extras" / "manifest.json"
    entry = json.loads(manifest.read_text())
    entry["parts"]["mtp"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="sha256"):
        load_bundled_head(model, path)
    # A part without a file cannot be checked; config.json's mtp_file is no
    # substitute, the manifest never vouched for those bytes.
    del entry["parts"]["mtp"]["file"]
    manifest.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="names no file"):
        load_bundled_head(model, path)


def test_shift_norms_touches_all_seven_and_nothing_else():
    w = {
        "norm.weight": mx.zeros(4),
        "layers.0.self_attn.q_norm.weight": mx.ones(4),
        "layers.0.self_attn.q_proj.weight": mx.ones((4, 4)),
    }
    out = shift_norms(w)
    assert mx.array_equal(out["norm.weight"], mx.ones(4))
    assert mx.array_equal(out["layers.0.self_attn.q_norm.weight"], mx.ones(4) * 2)
    assert (
        out["layers.0.self_attn.q_proj.weight"] is w["layers.0.self_attn.q_proj.weight"]
    )


def test_missing_head_is_named(tmp_path):
    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, "none")
    with pytest.raises(FileNotFoundError, match="bundles no draft head"):
        load_bundled_head(model, path)


def test_random_head_keeps_plain_greedy_output(tmp_path):
    """A head that predicts nothing useful: the verify still yields the plain
    transcript, at the cost of cycles that accept little."""
    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    head, info = load_bundled_head(model, path)
    prompt = [3, 7, 11, 13, 5, 9]
    truth = plain_transcript(model, prompt, 32)
    engine = Engine(model, proposer=BundledHeadProposer(model, head, 3, info))
    with engine:
        engine.speculator.regulator.fixed = 3
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=32)))
        h = engine.health()["speculative"]
    assert_plain(engine, out, truth)
    assert h["proposer"]["kind"] == "mtp" and h["cycles"] >= 8
    assert h["proposer"]["rows_with_history"] == 0  # dropped at finish


def test_head_history_holds_exactly_the_confirmed_pairs(tmp_path):
    """The head's KV cache after each cycle: the confirmed pairs and nothing
    else - offset and contents equal a cache fed those pairs alone, whatever
    the chained draft entries the target rejected held in between."""
    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    head, info = load_bundled_head(model, path)
    proposer = BundledHeadProposer(model, head, 3, info)
    reference = [KVCache()]  # fed the confirmed pairs only, one cycle at a time
    hidden = mx.random.normal((1, 1, 32))
    drafts = proposer.propose(7, hidden, mx.array([5], dtype=mx.uint32))
    mx.eval(drafts)
    assert drafts.shape == (3,)
    cache = proposer._cache[7][0]
    assert cache.offset == 3  # the pair (hidden, 5) and two chained entries
    mx.eval(head(hidden, mx.array([[5]]), proposer._embed, reference))
    # two drafts held: the chained entries go, the two pairs wait for the next call
    confirmed = mx.random.normal((1, 2, 32))
    held = [int(drafts[0].item()), int(drafts[1].item())]
    proposer.commit(7, confirmed, held)
    assert cache.offset == 1 == reference[0].offset
    drafts = proposer.propose(7, hidden, mx.array([9], dtype=mx.uint32))
    mx.eval(drafts)
    assert cache.offset == 1 + 2 + 1 + 2  # pairs so far, the new pair, two chained
    mx.eval(
        head(
            mx.concatenate([confirmed, hidden], axis=1),
            mx.array([held + [9]]),
            proposer._embed,
            reference,
        )
    )
    proposer.commit(7, mx.random.normal((1, 0, 32)), [])
    assert cache.offset == 4 == reference[0].offset
    for got, want in (
        (cache.keys, reference[0].keys),
        (cache.values, reference[0].values),
    ):
        assert mx.array_equal(got[..., :4, :], want[..., :4, :])
    proposer.drop(7)
    assert 7 not in proposer._cache and proposer.describe()["rows_with_history"] == 0


def head_engine(tmp_path, model, **kw):
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    head, info = load_bundled_head(model, path)
    proposer = BundledHeadProposer(model, head, 3, info)
    engine = Engine(model, proposer=proposer, **kw)
    engine.warmup_tokens = [1]
    return engine, proposer


def head_pairs(model, tokens):
    """(hidden at every position but the last, the tokens after them): the
    pairs a head primed over `tokens` holds, from one forward."""
    inner, _, _ = trunk(model)
    hidden = inner(mx.array([tokens]))
    return hidden[:, :-1, :], tokens[1:]


def test_prefill_primes_the_head_and_the_store_keeps_its_history(tmp_path):
    """The prompt's pairs go through the head in the prefill; at the end of
    the row the head's history - every position of the transcript but the
    last, whose hidden state waits as the tail - sits in the store entry."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13, 5, 9, 2, 8]
    truth = plain_transcript(model, prompt, 6)
    engine, proposer = head_engine(tmp_path, model)
    with engine:
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=6)))
        assert_plain(engine, out, truth)
        d = proposer.describe()
        # The chunk holds all but the last prompt token: one pair less.
        assert d["primed_pairs"] == len(prompt) - 2
        assert d["rows_with_history"] == 0
        entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
        keys, values, tail = entry.checkpoints[len(prompt) + len(out)][HEAD]
        assert keys.shape[2] == len(prompt) + len(out) - 1
        assert tail is not None and tail.shape == (1, 1, 32)
        assert entry.nbytes >= keys.nbytes + values.nbytes + tail.nbytes
        # The same pairs, fed to a fresh head in one call, give the same cache.
        hidden, nexts = head_pairs(model, prompt + out)
        reference = [KVCache()]
        mx.eval(proposer.head(hidden, mx.array([nexts]), proposer._embed, reference))
        ref_keys, ref_values = reference[0].keys_and_values()
        assert mx.allclose(keys, ref_keys, atol=1e-5, rtol=1e-4)
        assert mx.allclose(values, ref_values, atol=1e-5, rtol=1e-4)


def test_next_turn_resumes_the_head_history_from_the_store(tmp_path):
    """A conversation continued: the store restores the entry whole and the
    head's history with it; the prefill primes only the new tokens. The
    transcript stays the plain one."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13, 5, 9]
    engine, proposer = head_engine(tmp_path, model)
    with engine:
        first = collect(engine.submit(GenerationRequest(prompt, max_tokens=5)))
        primed = proposer.describe()["primed_pairs"]
        turn2 = prompt + first + [21, 22, 23, 24]
        truth = plain_transcript(model, turn2, 5)
        stream = engine.submit(GenerationRequest(turn2, max_tokens=5))
        out = collect(stream)
        assert_plain(engine, out, truth)
        assert stream.prompt_cached == len(prompt) + len(first)
        d = proposer.describe()
        assert d["histories_restored"] == 1
        # Three new tokens in the chunk (the fourth is fed by the first
        # step): the tail's pair plus two pairs inside the chunk.
        assert d["primed_pairs"] - primed == 3
        entry = engine.prefix_store._trie.get(engine.model_key, turn2 + out)
        keys, _, tail = entry.checkpoints[len(turn2) + len(out)][HEAD]
        assert keys.shape[2] == len(turn2) + len(out) - 1 and tail is not None


def test_boundary_checkpoint_carries_the_head_and_a_prefix_hit_resumes_it(tmp_path):
    """A request that shares only the system block resumes the head from
    the boundary's sidecar; one that shares nothing starts the head empty."""
    model = tiny_qwen35()
    system = [3, 7, 11, 13, 5, 9, 2, 8]
    engine, proposer = head_engine(tmp_path, model)
    with engine:
        first = collect(
            engine.submit(
                GenerationRequest(
                    system + [30, 31, 32], max_tokens=4, boundaries=[len(system)]
                )
            )
        )
        entry = engine.prefix_store._trie.get(
            engine.model_key, system + [30, 31, 32] + first
        )
        keys, _, tail = entry.checkpoints[len(system)][HEAD]
        assert keys.shape[2] == len(system) - 1 and tail is not None
        other = system + [40, 41, 42, 43]
        truth = plain_transcript(model, other, 4)
        stream = engine.submit(
            GenerationRequest(other, max_tokens=4, boundaries=[len(system)])
        )
        assert collect(stream) == truth
        assert stream.prompt_cached == len(system)
        assert proposer.describe()["histories_restored"] == 1
        stream = engine.submit(GenerationRequest([50, 51, 52, 53], max_tokens=2))
        collect(stream)
        assert stream.prompt_cached == 0
        assert proposer.describe()["histories_restored"] == 1


# A head fed the pairs cycle by cycle against one call: at most 2.6e-6 apart
# over every caller (tiny model, mlx 0.32.5, M4 Pro 64 GB, 2026-12-06); rtol
# placeholder.
HISTORY_TOLERANCE = dict(atol=1e-5, rtol=1e-4)


def assert_head_histories_whole(engine, rows):
    """Each row's head history in the store: one pair per position but the
    last, as a fresh head holds them fed the transcript's pairs from one
    forward, and the last position's hidden state as the tail."""
    proposer = engine.speculator.proposer
    head = getattr(proposer, "second", proposer)  # a chain's head
    inner, _, _ = trunk(engine.model)
    for prompt, out in rows:
        tokens = prompt + out
        entry = engine.prefix_store._trie.get(engine.model_key, tokens)
        keys, values, tail = entry.checkpoints[len(tokens)][HEAD]
        assert keys.shape[2] == len(tokens) - 1 and tail is not None
        hidden = inner(mx.array([tokens]))
        reference = [KVCache()]
        mx.eval(
            head.head(hidden[:, :-1, :], mx.array([tokens[1:]]), head._embed, reference)
        )
        ref_keys, ref_values = reference[0].keys_and_values()
        assert mx.allclose(keys, ref_keys, **HISTORY_TOLERANCE).item()
        assert mx.allclose(values, ref_values, **HISTORY_TOLERANCE).item()
        assert mx.allclose(tail, hidden[:, -1:, :], **HISTORY_TOLERANCE).item()


def test_head_histories_stay_whole_across_batched_cycles(tmp_path):
    """Two rows speculate together: every cycle hands each row's head the
    pairs that row confirmed, and both histories are whole at the end."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    engine, proposer = head_engine(tmp_path, model)
    with engine:
        before = engine.speculator.describe()
        primed = proposer.describe()["primed_pairs"]
        requests = [GenerationRequest(p, max_tokens=8) for p in (a, b)]
        sa, sb = submit_together(engine, requests)
        oa, ob = collect(sa), collect(sb)
        spec = engine.speculator.describe()
        assert cycles_at(spec, 2) > cycles_at(before, 2)
        # The prefill primes what it primes for a row alone.
        assert proposer.describe()["primed_pairs"] - primed == len(a) + len(b) - 4
        assert_head_histories_whole(engine, ((a, oa), (b, ob)))


def test_head_histories_stay_whole_beside_a_row_that_may_not_draft(tmp_path):
    """A row that is not asked gets its pair through `follow` inside the
    block: its head history has no gap and no pair twice."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    requests = [GenerationRequest(a, max_tokens=24), budget_that_arms(model, b, 24)]
    engine, proposer = head_engine(tmp_path, model)
    with engine:
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        asked, propose = [], proposer.propose
        proposer.propose = lambda uid, *a, **k: asked.append(uid) or propose(
            uid, *a, **k
        )
        sa, sb = submit_together(engine, requests)
        oa, ob = collect(sa), collect(sb)
        spec = engine.speculator.describe()
        assert cycles_at(spec, 2) > cycles_at(before, 2)
        # More rows went through blocks than were asked for drafts.
        blocks = sum(
            width * (spec["by_width"][width]["cycles"] - cycles_at(before, width))
            for width in spec["by_width"]
        )
        assert len(asked) < blocks
        assert_head_histories_whole(engine, ((a, oa), (b, ob)))


def test_history_window_and_queue_cap(tmp_path, monkeypatch):
    """A prompt longer than the window is primed from its last positions
    on, as a fresh head that saw only those; a queue past its cap goes into
    the head as it fills. The queue only grows over plain steps: the second
    part holds the regulator at depth 0."""
    from mlx_beam.engine import proposer as proposer_mod

    monkeypatch.setattr(proposer_mod, "HEAD_HISTORY", 4)
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13, 5, 9, 2, 8, 6, 4]
    engine, proposer = head_engine(tmp_path, model)
    with engine:
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=3)))
        # Window 4 of 10: pairs at positions 6 and 7 from the chunk (8 sits
        # on the prompt's last token, fed by the first step).
        assert proposer.describe()["primed_pairs"] == 2
        entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
        keys, _, _ = entry.checkpoints[len(prompt) + len(out)][HEAD]
        assert keys.shape[2] == 4 + len(out) - 1
    monkeypatch.setattr(proposer_mod, "PENDING_CAP", 3)
    (tmp_path / "second").mkdir()
    engine, proposer = head_engine(tmp_path / "second", model)
    with engine:
        engine.speculator.regulator.fixed = 0
        sa = engine.submit(GenerationRequest([3, 7, 11], max_tokens=8))
        sb = engine.submit(GenerationRequest([5, 9, 13], max_tokens=8))
        oa, _ = collect(sa), collect(sb)
        entry = engine.prefix_store._trie.get(engine.model_key, [3, 7, 11] + oa)
        keys, _, _ = entry.checkpoints[3 + len(oa)][HEAD]
        # The rows decode plainly, the queue fills past the cap and goes
        # into the head as it fills: the history stays whole (the prompt's
        # pairs and every plain step's), nothing pending, nothing dropped.
        assert keys.shape[2] == 3 + len(oa) - 1
        assert not proposer._pending


@pytest.mark.parametrize("new", [4, 6], ids=["at the window", "before the window"])
def test_a_restored_history_that_ends_at_or_before_the_window_is_dropped(
    tmp_path, monkeypatch, new
):
    """A prompt that brings the window or more new tokens after a prefix
    hit: the head holds what a fresh head primed over the window holds, not
    the old pairs before it. A history that ends inside the window is
    resumed."""
    from mlx_beam.engine import proposer as proposer_mod

    monkeypatch.setattr(proposer_mod, "HEAD_HISTORY", 4)
    model = tiny_qwen35()
    first = [3, 7, 11, 13, 5, 9]
    engine, proposer = head_engine(tmp_path, model)

    def turn(prompt):
        restored = proposer.restored
        stream = engine.submit(GenerationRequest(prompt, max_tokens=3))
        out = collect(stream)
        entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
        keys, _, _ = entry.checkpoints[len(prompt) + len(out)][HEAD]
        return out, stream.prompt_cached, proposer.restored - restored, keys.shape[2]

    with engine:
        out, _, _, _ = turn(first)
        far = first + out + [2, 8, 6, 4, 10, 12][:new]
        out, cached, restored, pairs = turn(far)
        assert cached == len(first) + 3 and restored == 0
        # The window's pairs and the steps' pairs, the last one open.
        assert pairs == 4 + len(out) - 1
        near = far + out + [1]
        out, cached, restored, pairs = turn(near)
        assert cached == len(far) + 3 and restored == 1
        # The restored history cut to the window, the new token's pair, the steps'.
        assert pairs == 4 + 1 + len(out)


def window_engine(tmp_path, model, chained):
    """An engine with the head alone or behind the lookup; and the head."""
    if not chained:
        return head_engine(tmp_path, model)
    from tests.test_lookup import chain_engine

    engine, _, head, _ = chain_engine(tmp_path, model)
    return engine, head


@pytest.mark.parametrize("chained", [False, True], ids=["head", "lookup and head"])
@pytest.mark.parametrize("new", [3, 4], ids=["inside by one", "at the window"])
def test_the_window_decides_a_restored_history_through_the_chain(
    tmp_path, monkeypatch, chained, new
):
    """A history that ends one token inside the new prompt's window is
    resumed, one that ends at its start is dropped - also behind the
    lookup, which hands `covered` on to the head."""
    from mlx_beam.engine import proposer as proposer_mod

    monkeypatch.setattr(proposer_mod, "HEAD_HISTORY", 4)
    model = tiny_qwen35()
    first = [3, 7, 11, 13, 5, 9]
    engine, head = window_engine(tmp_path, model, chained)
    with engine:
        out = collect(engine.submit(GenerationRequest(first, max_tokens=3)))
        prompt = first + out + [2, 8, 6, 4][:new]
        before = head.restored
        stream = engine.submit(GenerationRequest(prompt, max_tokens=3))
        out = collect(stream)
        assert stream.prompt_cached == len(first) + 3
        entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
        keys, _, _ = entry.checkpoints[len(prompt) + len(out)][HEAD]
    if new == 3:
        # The restored history cut to the window, the new tokens' pairs, the steps'.
        assert head.restored - before == 1 and keys.shape[2] == 4 + new + len(out)
    else:
        assert head.restored - before == 0 and keys.shape[2] == 4 + len(out) - 1


def test_a_checkpoint_one_token_into_the_window_keeps_the_open_state(
    tmp_path, monkeypatch
):
    """A prefill chunk of one token at the window's start leaves no pair,
    only the open hidden state the next pair starts with: the checkpoint
    after it keeps that state, so a prompt that resumes there holds what a
    fresh head primed over the window holds."""
    from mlx_beam.engine import proposer as proposer_mod

    monkeypatch.setattr(proposer_mod, "HEAD_HISTORY", 4)
    model = tiny_qwen35()
    first = [3, 7, 11, 13, 5, 9]
    engine, head = head_engine(tmp_path, model)
    primed, fed = {}, []
    prime, feed = head.prime, head._feed

    def spy_prime(uid, hidden, tokens, start):
        primed[start] = (hidden, list(tokens))
        prime(uid, hidden, tokens, start)

    def spy_feed(uid, hidden, tokens):
        fed.append((hidden, tokens))
        return feed(uid, hidden, tokens)

    with engine:
        out = collect(engine.submit(GenerationRequest(first, max_tokens=3)))
        # 13 tokens, window 9: the hit covers 9 and the boundary sits at 10.
        far = first + out + [2, 8, 6, 4]
        head.prime = spy_prime
        out_far = collect(
            engine.submit(GenerationRequest(far, max_tokens=3, boundaries=[10]))
        )
        # The checkpoint holds, bit for bit, the state prime got for position 9.
        hidden, tokens = primed[9]
        assert tokens == [far[9]]
        stored = engine.prefix_store._trie.get(engine.model_key, far + out_far)
        assert HEAD in stored.checkpoints[10]
        (tail,) = stored.checkpoints[10][HEAD]
        assert mx.array_equal(tail, hidden).item()
        again = far[:10] + [12, 1, 10]
        head._feed = spy_feed
        before = head.restored
        stream = engine.submit(GenerationRequest(again, max_tokens=3))
        out = collect(stream)
        assert stream.prompt_cached == 10 and head.restored - before == 1
        # The first pair after the hit starts with that state and the token at 10.
        first_hidden, first_tokens = fed[0]
        assert mx.array_equal(first_hidden[:, :1], tail).item()
        assert int(first_tokens[0, 0].item()) == again[10]
        entry = engine.prefix_store._trie.get(engine.model_key, again + out)
        keys, _, _ = entry.checkpoints[len(again) + len(out)][HEAD]
    # The window's pairs and the steps' pairs, the last one open.
    assert keys.shape[2] == 4 + len(out) - 1


def test_a_history_without_covered_is_dropped_only_where_it_can_miss_the_window(
    monkeypatch, caplog
):
    """`begin` without `covered` cannot tell where the history ends: for a
    prompt longer than the window it drops the history and says so; for a
    shorter one each history lies inside the window and is resumed."""
    from mlx_beam.engine import proposer as mod
    from mlx_beam.engine.lookup import ChainedProposer, LookupProposer

    monkeypatch.setattr(mod, "HEAD_HISTORY", 4)
    model = tiny_qwen35()
    head = mod.MTPHead(model.args.text, type(model.layers[1]))
    mx.eval(head.parameters())
    prop = mod.BundledHeadProposer(model, head, 3, {})
    h = mx.random.normal((1, 3, model.args.text.hidden_size))
    mx.eval(prop._feed(0, h, mx.array([[3, 7, 11]]))[0])
    snapshot = prop.snapshot(0)
    with caplog.at_level("WARNING", logger="beam.proposer"):
        prop.begin(1, 5, snapshot)
    assert prop.restored == 0 and 1 not in prop._cache
    assert "head history dropped" in caplog.text
    assert (
        "a begin that takes covered keeps it where it reaches into the window"
        in caplog.text
    )
    prop.begin(2, 4, snapshot)
    assert prop.restored == 1 and prop._cache[2][0].offset == 3
    chain = ChainedProposer(LookupProposer(3, 16), prop)
    caplog.clear()
    with caplog.at_level("WARNING", logger="beam.proposer"):
        chain.begin(3, 5, snapshot, tokens=[1, 2, 3, 4, 5])
    assert prop.restored == 1 and 3 not in prop._cache
    assert "head history dropped" in caplog.text
    chain.begin(4, 4, snapshot, tokens=[1, 2, 3, 4])
    assert prop.restored == 2


def test_covered_goes_only_to_a_begin_that_names_it():
    """A wrapper that hands `**kwargs` on to a proposer written before
    `covered` gets `tokens` as before, never `covered`; nor does a `begin`
    whose `covered` binds by position only."""
    from mlx_beam.engine.lookup import LookupProposer
    from mlx_beam.engine.proposer import begin_takes

    class Wrapper:
        def __init__(self):
            self.inner = LookupProposer(3, 16)

        def begin(self, *args, **kwargs):
            self.inner.begin(*args, **kwargs)

    class Positional:
        def begin(self, uid, prompt_len, snapshot, tokens=None, covered=None, /):
            pass

    class KeywordOnly:
        def begin(self, uid, prompt_len, snapshot, *, tokens=None, covered=None):
            pass

    wrapper = Wrapper()
    assert begin_takes(wrapper, "tokens") and not begin_takes(wrapper, "covered")
    assert not begin_takes(Positional(), "covered")
    assert begin_takes(KeywordOnly(), "covered")
    assert begin_takes(BundledHeadProposer, "covered")


@pytest.mark.parametrize("kind", ["qwen", "qwen_yarn", "mla"])
def test_a_restored_history_past_the_window_keeps_its_relative_positions(
    monkeypatch, kind
):
    """A stored history longer than HEAD_HISTORY is cut to the window on
    restore. The kept rows carry their old rotary positions; the cache
    resumes at the window's length, so they are moved back by the count
    dropped - the next pair then sees them at the distances it would from
    a head that started at the window. Which rows are rotated (MLA keeps
    its rotated `k_pe` in the values) and how (YaRN multiplies an
    amplitude in that must not be applied twice) come from the head."""
    from mlx_beam.engine import proposer as mod
    from tests.test_model_classes import tiny

    monkeypatch.setattr(mod, "HEAD_HISTORY", 4)
    if kind == "mla":
        model = tiny("glm4_moe_lite")
        args = model.args
        head = mod.NextNHead(args, type(model.model.layers[-1]), False, False)
    else:
        model = tiny_qwen35()
        args = model.args.text
        if kind == "qwen_yarn":
            args.rope_scaling = {
                "type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 16,
                "mscale": 1.0,
                "mscale_all_dim": 0.0,
            }
        head = mod.MTPHead(args, type(model.layers[1]))
    mx.eval(head.parameters())
    rope = head.layers[0].self_attn.rope
    if kind == "qwen_yarn":
        assert type(rope).__name__ == "YarnRoPE" and rope.mscale != 1.0
    prop = mod.BundledHeadProposer(model, head, 3, {})
    h = mx.random.normal((1, 8, args.hidden_size))
    ids = mx.array([[3, 7, 11, 13, 5, 9, 2, 8]])
    mx.eval(prop._feed(0, h, ids)[0])
    snapshot = prop.snapshot(0)
    assert snapshot[0].shape[2] == 8
    prop.begin(1, 9, snapshot, covered=9)
    assert prop._cache[1][0].offset == 4
    # A one-layer head's rows depend on each pair alone: a head fed the
    # last four pairs from scratch is the reference.
    prop.begin(2, 9, None)
    mx.eval(prop._feed(2, h[:, -4:], ids[:, -4:])[0])
    next_h = mx.random.normal((1, 1, args.hidden_size))
    next_t = mx.array([[6]])
    got = prop._feed(1, next_h, next_t)[0]
    want = prop._feed(2, next_h, next_t)[0]
    mx.eval(got, want)
    assert mx.allclose(got, want, atol=1e-5, rtol=1e-4).item()


def test_a_history_no_rotation_can_rewind_is_kept_whole(monkeypatch, caplog):
    from mlx_beam.engine import proposer as mod

    monkeypatch.setattr(mod, "HEAD_HISTORY", 4)
    model = tiny_qwen35()
    args = model.args.text
    head = mod.MTPHead(args, type(model.layers[1]))
    mx.eval(head.parameters())
    head.layers[0].self_attn.rope = object()  # a module shift_positions does not know
    prop = mod.BundledHeadProposer(model, head, 3, {})
    keys = mx.zeros((1, 2, 8, 16))
    values = mx.zeros((1, 2, 8, 16))
    with caplog.at_level("WARNING", logger="beam.proposer"):
        kept_k, kept_v = prop._windowed(keys, values)
    assert kept_k.shape[2] == 8 and kept_v.shape[2] == 8
    assert "kept whole" in caplog.text


def nextn_checkpoint(tmp_path, model, form_in_manifest="glm_nextn"):
    """A tiny GLM checkpoint whose NextN layer sits in `mtp/weights.safetensors`
    under the checkpoint's own names (`model.layers.<N>.*`, experts one by
    one, `kv_b_proj` whole), the way a package built from the base ships
    it; the manifest names the form."""
    from mlx_beam.package import sha256_of
    from tests.test_model_classes import CLASSES

    args = model.args
    head = NextNHead(args, type(model.model.layers[-1]), own_embed=True, own_head=True)
    mx.eval(head.parameters())
    flat = dict(nn.utils.tree_flatten(head.parameters()))
    n = args.num_hidden_layers
    hf = {}
    for k, v in flat.items():
        if k.startswith("layers.0."):
            k = k[len("layers.0.") :]
        if k == "norm.weight":
            k = "shared_head.norm.weight"
        elif k == "head.weight":
            k = "shared_head.head.weight"
        hf[f"model.layers.{n}.{k}"] = v
    prefix = f"model.layers.{n}"
    for m in ("gate_proj", "down_proj", "up_proj"):
        stacked = hf.pop(f"{prefix}.mlp.switch_mlp.{m}.weight")
        for e in range(args.n_routed_experts):
            hf[f"{prefix}.mlp.experts.{e}.{m}.weight"] = stacked[e]
    wk = hf.pop(f"{prefix}.self_attn.embed_q.weight")
    wv = hf.pop(f"{prefix}.self_attn.unembed_out.weight")
    kv_b = mx.concatenate([wk.swapaxes(-1, -2), wv], axis=1)
    hf[f"{prefix}.self_attn.kv_b_proj.weight"] = kv_b.reshape(-1, args.kv_lora_rank)
    (tmp_path / "mtp").mkdir()
    (tmp_path / "extras").mkdir()
    head_file = tmp_path / "mtp" / "weights.safetensors"
    mx.save_safetensors(str(head_file), hf)
    cfg = dict(CLASSES["glm4_moe_lite"]["cfg"])
    cfg["extras"] = {"manifest": "extras/manifest.json"}
    entry = {"file": "mtp/weights.safetensors", "sha256": sha256_of(head_file)}
    if form_in_manifest:
        entry["form"] = form_in_manifest
    (tmp_path / "extras" / "manifest.json").write_text(
        json.dumps({**MANIFEST_HEAD, "parts": {"mtp": entry}})
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return head, tmp_path


def test_nextn_head_loads_from_the_checkpoint_names_and_drafts(tmp_path):
    """The second head form: a NextN layer read through the trunk's own
    sanitize (experts stacked, latent projection split), quantized like a
    Qwen head, norms untouched; the engine drafts with it and the
    transcript stays the plain one."""
    from tests.test_model_classes import tiny

    model = tiny("glm4_moe_lite")
    original, path = nextn_checkpoint(tmp_path, model)
    head, info = load_bundled_head(model, path)
    assert isinstance(head, NextNHead)
    assert info["form"] == "glm_nextn" and not info["norms_shifted"]
    assert info["own_embedding"] and info["own_head"] and info["bits"] == 4
    assert isinstance(head.eh_proj, nn.Linear) and not isinstance(
        head.eh_proj, nn.QuantizedLinear
    )
    assert isinstance(head.head, nn.QuantizedLinear)
    assert isinstance(head.embed_tokens, nn.QuantizedEmbedding)
    # The round trip through the checkpoint's names is exact.
    assert mx.array_equal(
        head.layers[0].self_attn.embed_q.weight,
        original.layers[0].self_attn.embed_q.weight,
    )
    assert mx.array_equal(head.enorm.weight, original.enorm.weight)
    prompt = [3, 7, 11, 13, 5, 9]
    truth = plain_transcript(model, prompt, 24)
    proposer = BundledHeadProposer(model, head, 3, info)
    assert proposer._lm_head is head.head
    engine = Engine(model, proposer=proposer)
    with engine:
        engine.speculator.regulator.fixed = 3
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=24)))
        h = engine.health()["speculative"]
    assert_plain(engine, out, truth)
    assert h["cycles"] >= 4 and h["proposer"]["form"] == "glm_nextn"


def test_manifest_form_must_match_the_tensors(tmp_path):
    from tests.test_model_classes import tiny

    model = tiny("glm4_moe_lite")
    _, path = nextn_checkpoint(tmp_path, model, form_in_manifest="qwen_mtp")
    with pytest.raises(ValueError, match="form says 'qwen_mtp'"):
        load_bundled_head(model, path)


def test_cli_resolves_the_proposer_from_the_flag(tmp_path, caplog):
    import logging
    from types import SimpleNamespace

    from mlx_beam.cli import proposer_from_args

    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    log = logging.getLogger("beam-test")
    args = SimpleNamespace(
        model=str(path),
        draft_model=None,
        max_draft_tokens=3,
        lookup=False,
        max_lookup_tokens=16,
        min_lookup_match=3,
    )
    with caplog.at_level(logging.INFO, logger="beam-test"):
        assert proposer_from_args(args, model, path, log) is None
    assert "bundles a draft head" in caplog.text  # a hint, not a default
    args.draft_model = "some/repo"
    with pytest.raises(ValueError, match="only --draft-model bundled"):
        proposer_from_args(args, model, path, log)
    args.draft_model = "bundled"
    proposer = proposer_from_args(args, model, path, log)
    assert proposer.kind == "mtp" and proposer.depth == 3


# -- the recurrent rollback on the real kernels ------------------------------


def gdn_layer(family: str, head_dim: int, dtype):
    """One gated-delta layer of either family with a key width the Metal
    kernel takes (the suite's tiny models use 16, which runs the ops path)."""
    mx.random.seed(91)
    if family == "qwen3_5":
        cfg = dict(TINY_QWEN35_WRAPPED["text_config"])
        cfg.update(linear_key_head_dim=head_dim, linear_value_head_dim=32)
        layer = qwen3_5.layers.GatedDeltaNet(qwen3_5.config.TextModelArgs(**cfg))
    else:
        cfg = dict(TINY_HYBRID)
        cfg.update(linear_key_head_dim=head_dim, linear_value_head_dim=32)
        layer = qwen3_next.layers.Qwen3NextGatedDeltaNet(qwen3_next.ModelArgs(**cfg))
    layer.set_dtype(dtype)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def close_after_rollback(got: mx.array, want: mx.array, dtype: mx.Dtype) -> bool:
    """`got` is `want` within the rounding of a rollback off shared kernels;
    `dtype` is the layer's, the state may be float32 in a bf16 layer."""
    # bf16 off the GPU: gaps up to 7.8e-3, 500 inputs per case (2026-12-18,
    # M5 Ultra CPU); the room for another CPU's rounding is a placeholder.
    atol, rtol = (2e-2, 2e-2) if dtype == mx.bfloat16 else (1e-5, 1e-4)
    g, w = got.astype(mx.float32), want.astype(mx.float32)
    return mx.allclose(g, w, atol=atol, rtol=rtol).item()


@pytest.mark.exactness
@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_next"])
@pytest.mark.parametrize("head_dim", [32, 128])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_rollback_on_metal_matches_a_shorter_forward(family, head_dim, dtype, keep):
    """A four-token verify rolled back to `keep` tokens against a forward of
    just those tokens from the same state. Bit for bit on the GPU: in float32
    from two tokens on, where one kind of kernel takes the projections of both
    sides; in bf16 also at one token, whose own kernel rounds to the same value
    for these inputs. At one token in float32 the projections differ by ~1e-8,
    which the rollback cannot undo - measured 2026-09-24, the contract in
    speculative.py. Off the GPU the same layers run the ops path, close but not
    bit for bit."""
    layer = gdn_layer(family, head_dim, dtype)
    x = mx.random.normal((1, 9, 32)).astype(dtype)
    spec, plain = ArraysCache(2), ArraysCache(2)
    mx.eval(layer(x[:, :5], cache=spec), layer(x[:, :5], cache=plain))
    spec.stash = {}
    mx.eval(layer(x[:, 5:], cache=spec))
    assert spec.stash["use_kernel"] and spec.stash["k"].shape[-1] == head_dim
    rollback_recurrent(spec, keep, 4)
    spec.stash = None
    mx.eval(layer(x[:, 5 : 5 + keep], cache=plain))
    mx.eval(*spec.cache, *plain.cache)
    for got, want in zip(spec.cache, plain.cache, strict=True):
        assert close_after_rollback(got, want, dtype)
        if mx.default_device() == mx.gpu and (keep > 1 or dtype == mx.bfloat16):
            assert mx.array_equal(got, want)


ROW_WISE = (
    "conv_input",
    "state",
    "q",
    "k",
    "v",
    "a",
    "b",
    "mask",
    "hidden",
    "B",
    "C",
    "dt",
)


def stash_of_rows(stash: dict, rows: list[int]) -> dict:
    """The stash a forward over just `rows` of the batch would have left."""
    index = mx.array(rows)
    return {
        name: value[index] if name in ROW_WISE and value is not None else value
        for name, value in stash.items()
    }


def verify_rows(layer, x, keep: list[int], masked: bool):
    """Five tokens of prefill, a four-token verify over one row per entry
    of `keep`, rolled back to that row's count: the cache, the stash it
    rolled back from and the state the verify's forward left. `masked`
    runs the layer with a mask array, all true in the decode, as rows with
    padding have it."""
    rows = len(keep)
    cache = ArraysCache(2, left_padding=[0] * rows) if masked else ArraysCache(2)
    mx.eval(layer(x[:, :5], mask=cache.make_mask(5), cache=cache))
    cache.stash = {}
    mx.eval(layer(x[:, 5:], mask=cache.make_mask(4), cache=cache))
    stash, forward = cache.stash, cache[1][:]
    assert (stash["mask"] is not None) == masked
    rollback_recurrent(cache, keep, 4)
    cache.stash = None
    mx.eval(*cache.cache)
    return cache, stash, forward


def assert_rows_rolled_back(layer, x, keep, masked, cache, stash, forward, exact=False):
    """Every row holds the state after its own count: the padding moved back
    by the tokens taken away, the state bit-equal to the replay a batch of
    only the rows with that count runs from the same stash, a row that kept
    the block with the forward's own state, and each row equal to a forward
    of only its kept tokens where `exact` says that both sides run the same
    kernels, else close to it."""
    if masked:
        assert cache.left_padding.tolist() == [-5 - e for e in keep]
    else:
        assert cache.left_padding is None
    assert cache.lengths is None
    for e in sorted(set(keep)):
        rows = [i for i, n in enumerate(keep) if n == e]
        group = ArraysCache(2)
        group.stash = stash_of_rows(stash, rows)
        rollback_recurrent(group, e, 4)
        for got, want in zip(cache.cache, group.cache, strict=True):
            assert mx.array_equal(got[mx.array(rows)], want), (e, rows)
    for i, e in enumerate(keep):
        if e == 4:
            assert mx.array_equal(cache[1][i], forward[i])
        # 16 copies of the row, as many vectors as four rows of four tokens: MLX has
        # other kernels for 1 and, from the M3 on, for 2 to 12 in float32, 2 to 15 in
        # bf16 (float32: up to 7.2e-7 apart, 2026-12-24, M5 Ultra, mlx 0.33.0).
        own = mx.repeat(x[i : i + 1], 16, axis=0)
        plain = ArraysCache(2)
        mx.eval(layer(own[:, :5], mask=None, cache=plain))
        mx.eval(layer(own[:, 5 : 5 + e], mask=None, cache=plain))
        for got, want in zip(cache.cache, plain.cache, strict=True):
            got, want = got[i : i + 1], want[:1]
            if exact:
                assert mx.array_equal(got, want), (i, e)
            else:
                # float32: gaps up to 4.8e-7, Metal and CPU (2026-12-06, M4 Pro 64 GB).
                assert close_after_rollback(got, want, x.dtype), (i, e)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("keep", [[1, 3, 2], [4, 2, 2]])
def test_recurrent_rollback_rows_with_different_keeps(keep, masked):
    """Rows of one verify that keep different counts: one call of the
    recurrence over the block, each row masked past its count, leaves what
    a call per group of equal counts leaves."""
    layer = gdn_layer("qwen3_5", 32, mx.float32)
    x = mx.random.normal((len(keep), 9, 32))
    rolled = verify_rows(layer, x, keep, masked)
    assert_rows_rolled_back(layer, x, keep, masked, *rolled)


@pytest.mark.exactness
@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_next"])
@pytest.mark.parametrize("head_dim", [32, 128])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("masked", [False, True])
def test_rollback_on_metal_rows_with_different_keeps(family, head_dim, dtype, masked):
    """The per-row rollback through the Metal kernel: single rows, a group
    of two and a row that kept the whole block, in both families. Bit for
    bit against a row's own forward on the GPU, where both sides run the same
    Metal kernels. Off the GPU the ops path, close only."""
    layer = gdn_layer(family, head_dim, dtype)
    keep = [1, 3, 4, 3]
    x = mx.random.normal((len(keep), 9, 32)).astype(dtype)
    cache, stash, forward = verify_rows(layer, x, keep, masked)
    assert stash["use_kernel"] and stash["k"].shape[-1] == head_dim
    on_metal = mx.default_device() == mx.gpu
    assert_rows_rolled_back(
        layer, x, keep, masked, cache, stash, forward, exact=on_metal
    )


def test_the_trunk_head_reproduces_the_model_logits_or_is_refused():
    """The speculative batch decodes every row through the trunk's halves;
    a family that scales or softcaps its logits after the projection must
    come out bit-equal to its own forward, and one the composition does
    not cover is refused at warm-up instead of sampling from the wrong
    distribution."""
    from mlx_beam._vendor.mlx_lm.models import granite
    from mlx_beam.engine.proposer import check_head, trunk

    args = granite.ModelArgs.from_dict(
        dict(
            model_type="granite",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            rms_norm_eps=1e-5,
            vocab_size=64,
            logits_scaling=8.0,
            attention_multiplier=0.25,
            embedding_multiplier=2.0,
            residual_multiplier=0.5,
            max_position_embeddings=512,
            attention_bias=False,
            mlp_bias=False,
            rope_theta=10000.0,
        )
    )
    mx.random.seed(3)
    model = granite.Model(args)
    mx.eval(model.parameters())
    x = mx.array([[3, 7, 11, 13]])
    inner, head, _ = trunk(model)
    assert mx.array_equal(model(x), head(inner(x)))
    check_head(model, [3, 7, 11, 13])
    # A family whose forward does something the trunk does not know.
    own = type(model).__call__
    model.__class__ = type(
        "Odd",
        (type(model),),
        {"__call__": lambda self, *a, **k: own(self, *a, **k) * 2},
    )
    with pytest.raises(ValueError, match="disagree"):
        check_head(model, [3, 7, 11, 13])


# -- the Mamba-2 rollback (Granite 4) ----------------------------------------


def mamba2_layer(dtype=mx.float32):
    from mlx_beam._vendor.mlx_lm.models import granitemoehybrid
    from tests.test_model_classes import CLASSES

    mx.random.seed(93)
    args = granitemoehybrid.ModelArgs.from_dict(CLASSES["granitemoehybrid"]["cfg"])
    layer = granitemoehybrid.layers.GraniteMoeHybridMamba2Mixer(args)
    layer.set_dtype(dtype)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


@pytest.mark.parametrize("keep", [1, 2, 3])
def test_mamba2_rollback_matches_a_shorter_forward(keep):
    """The Mamba-2 replay from the stash: a four-token verify rolled back to
    `keep` tokens equals a forward of just those tokens from the same state
    - conv window and SSM state alike, within 1e-5."""
    layer = mamba2_layer()
    x = mx.random.normal((1, 9, 64))
    spec, plain = ArraysCache(2), ArraysCache(2)
    mx.eval(
        layer(x[:, :5], mask=None, cache=spec), layer(x[:, :5], mask=None, cache=plain)
    )
    spec.stash = {}
    mx.eval(layer(x[:, 5:], mask=None, cache=spec))
    assert spec.stash["kind"] == "mamba2"
    rollback_recurrent(spec, keep, 4)
    spec.stash = None
    mx.eval(layer(x[:, 5 : 5 + keep], mask=None, cache=plain))
    mx.eval(*spec.cache, *plain.cache)
    # Bit-equal only where the layer's four-token forward equals four single
    # steps from the same state: the replay follows the step.
    probe_block, probe_steps = ArraysCache(2), ArraysCache(2)
    mx.eval(
        layer(x[:, :5], mask=None, cache=probe_block),
        layer(x[:, :5], mask=None, cache=probe_steps),
    )
    mx.eval(layer(x[:, 5:9], mask=None, cache=probe_block))
    for i in range(5, 9):
        mx.eval(layer(x[:, i : i + 1], mask=None, cache=probe_steps))
    exact = all(
        mx.array_equal(a, b).item()
        for a, b in zip(probe_block.cache, probe_steps.cache, strict=True)
    )
    for got, want in zip(spec.cache, plain.cache, strict=True):
        assert mx.allclose(got, want, atol=1e-5, rtol=1e-4)
        if exact:
            assert mx.array_equal(got, want)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("keep", [[1, 2], [4, 2, 2]])
def test_mamba2_rollback_rows_with_different_keeps(keep, masked, monkeypatch):
    """The Mamba-2 replay per row: one scan per group of rows with the same
    count, none for a row that kept the whole block."""
    from mlx_beam.engine import speculative

    real, scans = speculative.ssm_update, []

    def counted(*args, **kwargs):
        scans.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(speculative, "ssm_update", counted)
    layer = mamba2_layer()
    x = mx.random.normal((len(keep), 9, 64))
    rolled = verify_rows(layer, x, keep, masked)
    assert rolled[1]["kind"] == "mamba2"
    assert len(scans) == len(set(keep) - {4})
    assert_rows_rolled_back(layer, x, keep, masked, *rolled)


STASH_NAMES = {"hidden_states": "hidden"}


@pytest.mark.parametrize(
    "family", ["qwen3_5", "qwen3_next", "granitemoehybrid", "qwen4_exp"]
)
def test_the_stash_holds_every_argument_the_forward_gave_the_recurrence(
    family, monkeypatch
):
    """The replay repeats the forward's call from the stash, so the stash
    must hold each argument of that call, under the name the replay reads."""
    import inspect

    from mlx_beam._vendor.mlx_lm.models import granitemoehybrid, qwen4_exp
    from tests.test_layout import QWEN4_EXP

    if family == "granitemoehybrid":
        layer, width = mamba2_layer(), 64
        module, name = granitemoehybrid.layers, "ssm_update"
    elif family == "qwen4_exp":
        args = qwen4_exp.config.TextArgs.from_dict(QWEN4_EXP["text_config"])
        layer, width = qwen4_exp.layers.GatedDeltaNet(args), args.hidden_size
        layer.eval()
        mx.eval(layer.parameters())
        module, name = qwen4_exp.layers, "gated_delta_update"
    else:
        layer, width = gdn_layer(family, 32, mx.float32), 32
        module = (qwen3_5 if family == "qwen3_5" else qwen3_next).layers
        name = "gated_delta_update"
    real, calls = getattr(module, name), []

    def spy(*args, **kwargs):
        calls.append(inspect.signature(real).bind(*args, **kwargs).arguments)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    x = mx.random.normal((1, 9, width))
    cache = ArraysCache(2)
    mx.eval(layer(x[:, :5], mask=None, cache=cache))
    cache.stash = {}
    mx.eval(layer(x[:, 5:], mask=None, cache=cache))
    passed = {STASH_NAMES.get(n, n): v for n, v in calls[-1].items()}
    assert sorted(set(passed) - set(cache.stash)) == []
    for n, value in passed.items():
        held = cache.stash[n]
        if isinstance(value, mx.array):
            assert mx.array_equal(held, value), n
        else:
            assert held == value, n


def test_mamba2_rollback_refuses_a_forward_that_ran_with_lengths():
    """`lengths` picks the decay position of each row in the scan, and a kept
    prefix has no value for it: the replay refuses instead of guessing."""
    layer = mamba2_layer()
    x = mx.random.normal((1, 9, 64))
    cache = ArraysCache(2)
    mx.eval(layer(x[:, :5], mask=None, cache=cache))
    cache.prepare(lengths=[4])
    cache.stash = {}
    mx.eval(layer(x[:, 5:], mask=None, cache=cache))
    with pytest.raises(RollbackUnsupported, match="lengths"):
        rollback_recurrent(cache, 2, 4)


# -- the sliding-window rollback -----------------------------------------------


@pytest.mark.parametrize("keep", [1, 2, 3, 4])
@pytest.mark.parametrize("fill", [3, 8, 13])
def test_window_rollback_matches_a_shorter_feed(keep, fill):
    """A rotated ring cannot trim (its stale tail stays), so the verify
    restores the state before the cycle and writes the kept tokens again.
    The window then holds exactly what feeding those tokens alone would
    have left - before the ring is full, at the fill line, and rotated."""
    from mlx_beam._vendor.mlx_lm.models.cache import BatchRotatingKVCache
    from mlx_beam.engine.speculative import rollback_window

    mx.random.seed(7)
    keys = mx.random.normal((1, 1, fill + 4, 4))
    values = mx.random.normal((1, 1, fill + 4, 4))
    spec, plain = (BatchRotatingKVCache(8, [0]) for _ in range(2))
    for i in range(fill):  # one token at a time, the decode path
        for c in (spec, plain):
            c.update_and_fetch(keys[..., i : i + 1, :], values[..., i : i + 1, :])
    before = tuple(v[:] if isinstance(v, mx.array) else v for v in spec.state)
    spec.update_and_fetch(keys[..., fill:, :], values[..., fill:, :])  # the verify
    rollback_window(spec, before, keep, 4)
    plain.update_and_fetch(
        keys[..., fill : fill + keep, :], values[..., fill : fill + keep, :]
    )
    for c in (spec, plain):
        c._temporal_order()
    got_k, got_v = spec.keys_and_values()
    want_k, want_v = plain.keys_and_values()
    assert spec.offset.tolist() == plain.offset.tolist()
    assert mx.array_equal(
        got_k[..., -min(8, fill + keep) :, :], want_k[..., -min(8, fill + keep) :, :]
    )
    assert mx.array_equal(
        got_v[..., -min(8, fill + keep) :, :], want_v[..., -min(8, fill + keep) :, :]
    )


@pytest.mark.parametrize("fill", [3, 8, 13])
def test_window_rollback_rows_with_different_keeps(fill):
    """Two rows of one verify keep one and three tokens: each row's window
    then holds what feeding only its kept tokens would have left - before
    the ring is full, at the fill line, and rotated - and decodes on."""
    mx.random.seed(7)
    keep, window = [1, 3], 8
    keys = mx.random.normal((2, 1, fill + 6, 4))
    values = mx.random.normal((2, 1, fill + 6, 4))

    def feed(cache, rows, lo, hi):
        index = mx.array(rows)
        cache.update_and_fetch(keys[index, :, lo:hi], values[index, :, lo:hi])

    def step(cache, rows, starts):
        """One token per row, each from its own position."""
        cache.update_and_fetch(
            *(
                mx.concatenate(
                    [
                        t[r : r + 1, :, at : at + 1]
                        for r, at in zip(rows, starts, strict=True)
                    ]
                )
                for t in (keys, values)
            )
        )

    spec = BatchRotatingKVCache(window, [0, 0])
    plain = [BatchRotatingKVCache(window, [0]) for _ in range(2)]
    for i in range(fill):  # one token at a time, the decode path
        feed(spec, [0, 1], i, i + 1)
        for r, c in enumerate(plain):
            feed(c, [r], i, i + 1)
    before = tuple(v[:] if isinstance(v, mx.array) else v for v in spec.state)
    feed(spec, [0, 1], fill, fill + 4)  # the verify
    rollback_window(spec, before, keep, 4)
    for r, c in enumerate(plain):
        feed(c, [r], fill, fill + keep[r])

    def assert_windows(fed):
        for r, c in enumerate(plain):
            got, want = spec.extract(r), c.extract(0)
            n = min(window, fill + keep[r] + fed)
            assert got.offset == want.offset == fill + keep[r] + fed
            assert mx.array_equal(got.keys[..., -n:, :], want.keys[..., -n:, :])
            assert mx.array_equal(got.values[..., -n:, :], want.values[..., -n:, :])

    assert_windows(0)
    for fed in (1, 2):
        step(spec, [0, 1], [fill + e + fed - 1 for e in keep])
        for r, c in enumerate(plain):
            step(c, [r], [fill + keep[r] + fed - 1])
        assert_windows(fed)


def same_entries(a, b) -> bool:
    from mlx.utils import tree_flatten

    fa, fb = tree_flatten(a.state), tree_flatten(b.state)
    return (
        a.offset == b.offset
        and len(fa) == len(fb)
        and all(
            mx.array_equal(x, y).item() for (_, x), (_, y) in zip(fa, fb, strict=True)
        )
    )


@pytest.mark.parametrize("quantized", [False, True])
def test_attention_roll_rows_matches_a_trim_per_row(quantized, monkeypatch):
    """An attention cache after a block that two rows keep one and three
    tokens of: trimmed to the longer row, the shorter row moved right, so
    each row holds exactly its kept tokens and the cache grew by the longer
    count, not by the block. Equal counts trim and move nothing."""

    def make(rows):
        if quantized:
            return BatchQuantizedKVCache([0] * rows, group_size=64, bits=8)
        return BatchKVCache([0] * rows)

    def rolled_back(keep):
        cache = make(2)
        cache.update_and_fetch(keys[..., :5, :], values[..., :5, :])
        batch = object.__new__(SpeculativeGenerationBatch)
        batch.prompt_cache, batch._window_states = [cache], {}
        cache.update_and_fetch(keys[..., 5:, :], values[..., 5:, :])
        batch._rollback(keep, 4)
        return cache

    mx.random.seed(11)
    keys = mx.random.normal((2, 2, 9, 64))
    values = mx.random.normal((2, 2, 9, 64))
    keep = [1, 3]
    cache = rolled_back(keep)
    assert cache._idx == 5 + 3
    assert cache.offset.tolist() == [6, 8] and cache.left_padding.tolist() == [2, 0]
    for i, e in enumerate(keep):
        alone = make(1)
        alone.update_and_fetch(
            keys[i : i + 1, :, : 5 + e], values[i : i + 1, :, : 5 + e]
        )
        assert same_entries(cache.extract(i), alone.extract(0))
    moved = []
    monkeypatch.setattr(type(cache), "finalize", lambda self: moved.append(1))
    cache = rolled_back([2, 2])
    assert moved == [] and cache._idx == 5 + 2
    assert cache.offset.tolist() == [7, 7] and cache.left_padding.tolist() == [0, 0]


# -- the exact verify: class swap, context, width check -----------------------


def test_exact_install_swaps_the_quantized_projections_and_back():
    import mlx.nn as nn

    from mlx_beam.engine import exact
    from tests.test_model_classes import tiny

    model = tiny("gpt_oss")
    nn.quantize(model, group_size=32, bits=8)
    mx.eval(model.parameters())
    swapped = exact.install(model)
    counts = exact.counts(model)
    assert counts["linear"] > 0 and counts["switch"] > 0
    kinds = {type(m).__name__ for _, m in model.named_modules()}
    assert "ExactQuantizedLinear" in kinds and "QuantizedLinear" not in kinds
    x = mx.array([[3, 7, 11, 13]])
    # Outside the context the swapped classes run the stock path: same bytes.
    before = model(x)
    exact.uninstall(swapped)
    kinds = {type(m).__name__ for _, m in model.named_modules()}
    assert "ExactQuantizedLinear" not in kinds and "QuantizedLinear" in kinds
    assert mx.array_equal(before, model(x))


@pytest.mark.parametrize("bits", [None, 8], ids=["model precision", "kv bits"])
def test_width_check_at_one_row_with_and_without_kv_bits(bits, monkeypatch):
    """At one row the check runs on the caches a row decodes with: under
    --kv-bits the full-attention layers hold quantized caches on both ways
    a batch comes to them."""
    from mlx_beam.engine import KVPolicy, speculative
    from mlx_beam.engine.kv import BatchQuantizedKVCache
    from tests.test_model_classes import tiny

    model = tiny("mistral3")
    policy = KVPolicy(bits=bits, group_size=32)
    prompt = [3, 7, 11, 13, 17, 19, 23, 29]
    probed, real = [], speculative.probe_caches

    def probe(model, policy, prompt, rows, way):
        caches = real(model, policy, prompt, rows, way)
        attention = [c for c in caches if not isinstance(c, ArraysCache)]
        quantized = [isinstance(c, BatchQuantizedKVCache) for c in attention]
        probed.append((rows, way, quantized))
        return caches

    monkeypatch.setattr(speculative, "probe_caches", probe)
    checked = speculative.width_check(model, policy, prompt, 4, rows=1)
    assert checked["rows"] == 1 and checked["width"] == 4
    assert checked["path"] == "block" and {"packed", "masked"} <= set(checked)
    assert sorted(way for _, way, _ in probed) == ["masked", "packed"]
    for rows, _, quantized in probed:
        assert rows == 1 and quantized == [bits is not None] * len(quantized)
        assert quantized


def test_width_check_reports_the_probe_and_the_kernel_path():
    from mlx_beam.engine import KVPolicy, exact
    from mlx_beam.engine.speculative import width_check
    from tests.test_model_classes import tiny

    model = tiny("mistral3")
    plain = width_check(model, KVPolicy(), [3, 7, 11, 13, 17, 19, 23, 29], 4)
    assert plain["width"] == 4 and plain["path"] == "block"
    assert set(plain) >= {
        "block_equals_positions",
        "max_abs_logit_diff",
        "argmax_equal",
    }
    exact.install(model)
    kernels = width_check(
        model, KVPolicy(), [3, 7, 11, 13, 17, 19, 23, 29], 4, exact=True
    )
    assert kernels["path"] == "kernels"
    # The probe reports, it does not promise: on the CPU the per-position
    # projections and per-query attention are bit-equal by construction, on
    # Metal 0.32.2 they are not (measured 2026-09-25). What must hold is
    # that the two readings agree.
    assert isinstance(kernels["block_equals_positions"], bool)
    assert kernels["block_equals_positions"] == (kernels["max_abs_logit_diff"] == 0.0)


@pytest.mark.parametrize("rows", [1, 2])
def test_width_check_at_one_and_two_rows(rows):
    """At one row and at two the check holds the block to steps of as many
    rows, on both ways a batch comes to its caches: rows that were filled
    alone and rows prefilled together. Neither has padding, so the recurrent
    layers run without a mask."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13, 17, 19, 23, 29]
    checked = width_check(model, KVPolicy(), prompt, 4, rows=rows)
    from mlx_beam.engine.speculative import probe_caches

    fields = {"block_equals_positions", "max_abs_logit_diff", "argmax_equal"}
    assert checked.get("rows") == rows and checked["width"] == 4
    assert checked["path"] == "block"
    ways = [checked["packed"], checked["masked"]]
    for way in ways:
        assert set(way) == fields
        assert way["block_equals_positions"] == (way["max_abs_logit_diff"] == 0.0)
    assert checked["block_equals_positions"] == all(
        w["block_equals_positions"] for w in ways
    )
    assert checked["max_abs_logit_diff"] == max(w["max_abs_logit_diff"] for w in ways)
    assert checked["argmax_equal"]
    # Linux's CPU backend runs the block bit for bit, the Mac's does not.
    if mx.default_device() == mx.cpu and sys.platform == "linux":
        assert checked["block_equals_positions"]

    def recurrent(way):
        caches = probe_caches(model, KVPolicy(), prompt, rows, way)
        return [c for c in caches if isinstance(c, ArraysCache)]

    assert recurrent("packed") and recurrent("masked")
    for way in ("packed", "masked"):
        assert all(c.make_mask(1) is None for c in recurrent(way))


TINY_DSA = dict(
    model_type="deepseek_v32",
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    moe_intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    n_routed_experts=4,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=2,
    n_shared_experts=1,
    kv_lora_rank=4,
    q_lora_rank=4,
    qk_rope_head_dim=32,
    v_head_dim=16,
    qk_nope_head_dim=32,
    index_topk=8,
    index_n_heads=4,
    index_head_dim=32,
    max_position_embeddings=4096,
    sparse_prefill_min_context=0,
)


def tiny_dsa(**changed):
    from mlx_beam._vendor.mlx_lm.models import deepseek_v32

    mx.random.seed(5)
    model = deepseek_v32.Model(deepseek_v32.ModelArgs.from_dict(TINY_DSA | changed))
    mx.eval(model.parameters())
    return model


def test_kernels_stop_the_start_where_a_block_can_leave_the_switch(monkeypatch):
    """Past `index_topk` cached keys a block of a DSA model attends through
    the sparse path, which never calls the function the exact switch sits
    in. A warm-up probe of four cached tokens cannot see that, so the start
    is refused by what the model's configuration says, before the warm-up."""
    from mlx_beam._vendor.mlx_lm.models import deepseek_v32
    from mlx_beam.engine.exact import exact_forward

    model = tiny_dsa()
    real, calls = deepseek_v32.layers.latent_attention, []

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(deepseek_v32.layers, "latent_attention", counted)
    cache = model.make_cache()
    mx.eval(model(mx.array([list(range(3, 27))]), cache=cache))
    calls.clear()
    with exact_forward():
        mx.eval(model(mx.array([[5, 6, 7, 8]]), cache=cache))
    assert calls == []
    mx.eval(model(mx.array([[9]]), cache=cache))
    assert len(calls) == TINY_DSA["num_hidden_layers"]

    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    try:
        with pytest.raises(EngineDead, match="sparse_prefill") as stopped:
            engine.start()
    finally:
        engine.stop()
    assert "positions" not in str(stopped.value)
    assert engine.speculator.cycles == 0 and engine.speculator.mode == "kernels"


@pytest.mark.parametrize("name", ["dsa", "dsa-dense", "qsa", "qwen35"])
def test_the_config_and_the_loaded_model_meet_the_same_coverage(tmp_path, name):
    """The start reads the coverage of the exact kernels from config.json,
    the engine and a batch from the loaded model, with one function: each
    finds what the model's attention does beside the switch, and only that."""
    from types import SimpleNamespace

    from mlx_beam._vendor.mlx_lm.models import qwen4_exp
    from mlx_beam.cli import StartupError, check_kernels_coverage
    from mlx_beam.engine import exact
    from mlx_beam.engine.layout import text_model
    from tests.test_layout import QWEN4_EXP

    config, build = {
        "dsa": (TINY_DSA, tiny_dsa),
        "dsa-dense": (
            {**TINY_DSA, "sparse_prefill": False},
            lambda: tiny_dsa(sparse_prefill=False),
        ),
        "qsa": (
            QWEN4_EXP,
            lambda: qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(QWEN4_EXP)),
        ),
        "qwen35": (TINY_QWEN35_WRAPPED, tiny_qwen35),
    }[name]
    model = build()
    sparse = name == "dsa"
    taken = {
        flag
        for _, module in model.named_modules()
        for flag in ("sparse_prefill", "sparse_attention")
        if getattr(module, flag, None) is True
    }
    assert bool(taken) is (sparse or name == "qsa")
    gap = exact.kernels_gap(text_model(model).args)
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = SimpleNamespace(lookup=True, draft_model=None, exact_verify="on")
    if name in ("qsa", "qwen35"):
        # The sparse attention of QSA takes one query at a time under the switch.
        assert gap is None
        check_kernels_coverage(tmp_path, args)
        return
    # A dense DSA model still has a latent that its heads share.
    assert gap is not None and all(flag in gap for flag in taken)
    assert ("one latent" in gap) is not sparse
    with pytest.raises(StartupError) as refused:
        check_kernels_coverage(tmp_path, args)
    assert gap in str(refused.value) and "positions" not in str(refused.value)


@pytest.mark.parametrize("sparse", [True, False])
def test_kernels_are_granted_where_the_sparse_path_attends_as_its_steps(sparse):
    from mlx_beam._vendor.mlx_lm.models import qwen4_exp
    from tests.test_layout import QWEN4_EXP

    text = dict(QWEN4_EXP["text_config"], sparse_attention=sparse)
    config = dict(QWEN4_EXP, text_config=text)
    with run_speculative(
        qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config)),
        OracleProposer(lambda call: 0),
        exact_verify="on",
    ) as engine:
        spec = engine.health()["speculative"]
    assert spec["mode"] == "kernels" and "fallback" not in spec["exact"]


def test_a_failed_start_takes_the_exact_classes_off_the_model(monkeypatch):
    """The start fails after the exact kernels were put in: the model the
    caller keeps has its own classes again."""
    from mlx_beam.engine import core

    model = quantized_experts()

    def refused(*args, **kwargs):
        raise ValueError("a head this test refuses")

    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    monkeypatch.setattr(core, "check_head", refused)
    try:
        with pytest.raises(EngineDead, match="a head this test refuses"):
            engine.start()
    finally:
        engine.stop()
    kinds = {type(m).__name__ for _, m in model.named_modules()}
    assert "ExactQuantizedLinear" not in kinds and "QuantizedLinear" in kinds


def quantized_gpt_oss(dtype=None, bits=8, group_size=32, **cfg):
    from tests.test_model_classes import CLASSES, gpt_oss

    mx.random.seed(0)
    args = gpt_oss.ModelArgs.from_dict({**CLASSES["gpt_oss"]["cfg"], **cfg})
    model = gpt_oss.Model(args)
    if dtype is not None:
        model.set_dtype(dtype)
    nn.quantize(model, group_size=group_size, bits=bits)
    mx.eval(model.parameters())
    return model


def quantized_experts(dtype=None, bits=8, group_size=32, width=64):
    """A quantized model with experts that an exact forward takes: no sliding window."""
    from mlx_beam._vendor.mlx_lm.models import qwen3_moe

    mx.random.seed(0)
    args = qwen3_moe.ModelArgs(
        model_type="qwen3_moe",
        hidden_size=width,
        num_hidden_layers=2,
        intermediate_size=width,
        num_attention_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        moe_intermediate_size=width,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=1,
        head_dim=32,
        rope_theta=10000,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        norm_topk_prob=True,
    )
    model = qwen3_moe.Model(args)
    if dtype is not None:
        model.set_dtype(dtype)
    nn.quantize(model, group_size=group_size, bits=bits)
    mx.eval(model.parameters())
    return model


def exact_kinds(model) -> set:
    return {
        type(m).__name__
        for _, m in model.named_modules()
        if type(m).__name__.startswith("Exact")
    }


def test_a_stopped_engine_hands_the_exact_classes_back():
    """After a stop the model has its own classes again, and /health says
    that no exact kernel is in place."""
    model = quantized_experts()
    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    with engine:
        assert exact_kinds(model)
        installed = engine.health()["speculative"]["exact"]["installed"]
        assert installed["linear"] > 0 and installed["switch"] > 0
    assert not exact_kinds(model)
    assert engine.health()["speculative"]["exact"]["installed"] == {
        "linear": 0,
        "switch": 0,
        "embedding": 0,
    }


def test_a_second_engine_under_kernels_on_one_model_is_refused():
    """One engine at a time serves a model under `on`: a second one is
    refused at start with the reason, and the first keeps its classes; once
    the first ended, another engine starts."""
    model = quantized_experts()
    first = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    with first:
        second = run_speculative(
            model, OracleProposer(lambda call: 0), exact_verify="on"
        )
        with pytest.raises(EngineDead, match="another engine serves this model"):
            second.start()
        second.stop()
        assert exact_kinds(model) and first.alive
        # The refused engine's end leaves the first one's claim in place.
        again = run_speculative(
            model, OracleProposer(lambda call: 0), exact_verify="on"
        )
        with pytest.raises(EngineDead, match="another engine serves this model"):
            again.start()
        again.stop()
        assert exact_kinds(model) and first.alive
    third = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    with third:
        assert exact_kinds(model)


def test_a_worker_that_dies_after_the_start_hands_the_exact_classes_back():
    """A step that fails after the start ends the worker: the model gets its
    own classes back, and /health says that no exact kernel is in place."""
    model = quantized_experts()
    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    with engine:
        assert exact_kinds(model)

        def broken(*args, **kwargs):
            raise RuntimeError("a step this test breaks")

        engine._gen.next = broken
        with pytest.raises(EngineDead, match="a step this test breaks"):
            list(engine.submit(GenerationRequest([3, 7, 11, 13], max_tokens=4)))
        engine._thread.join(60)
        assert not engine._thread.is_alive()
        assert not exact_kinds(model)
        assert engine.health()["speculative"]["exact"]["installed"] == {
            "linear": 0,
            "switch": 0,
            "embedding": 0,
        }


def test_uninstall_takes_only_the_list_that_install_returned():
    """The model itself in place of the list would swap nothing back."""
    from mlx_beam.engine import exact

    model = quantized_gpt_oss()
    swapped = exact.install(model)
    with pytest.raises(TypeError, match="the list that exact.install returned"):
        exact.uninstall(model)
    assert exact_kinds(model)
    exact.uninstall(swapped)
    assert not exact_kinds(model)


def test_an_ended_engine_reports_no_running_proposer():
    """After the stop /health says that no proposer runs; /metrics keeps the
    counters of the speculation and has no state of the regulator."""
    from mlx_beam.api.metrics import render

    model = tiny_qwen35()
    engine = run_speculative(model, OracleProposer(lambda call: 0))
    with engine:
        assert engine.health()["speculative"]["active"] is True
    health = engine.health()
    assert health["speculative"]["active"] is False
    text = render(health, "m")
    assert f'_speculative_cycles_total{{model="m"}} {engine.speculator.cycles}' in text
    for state in ("depth", "parked", "acceptance"):
        assert f"mlx_beam_speculative_{state}{{" not in text


def test_a_start_that_timed_out_never_turns_ready(monkeypatch):
    """A warm-up the caller stopped waiting for ends the worker: it never
    turns ready, and the model gets its own classes back."""
    import time

    from mlx_beam.engine import core

    warmup = core.Engine._warmup

    def slow(self, gen):
        time.sleep(0.5)
        warmup(self, gen)

    monkeypatch.setattr(core.Engine, "_warmup", slow)
    model = quantized_experts()
    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    with pytest.raises(EngineDead, match="did not finish in time"):
        engine.start(timeout=0.0)
    engine._thread.join(60)
    assert not engine._thread.is_alive() and not engine._ready.is_set()
    assert not exact_kinds(model)


def test_a_failed_start_leaves_the_classes_swapped_before_it(monkeypatch):
    """Classes the caller swapped before the start are not the start's to
    take back."""
    from mlx_beam.engine import core, exact

    model = quantized_experts()
    exact.install(model)
    before = exact_kinds(model)

    def refused(*args, **kwargs):
        raise ValueError("a head this test refuses")

    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    monkeypatch.setattr(core, "check_head", refused)
    try:
        with pytest.raises(EngineDead, match="a head this test refuses"):
            engine.start()
    finally:
        engine.stop()
    assert exact_kinds(model) == before


def test_health_counts_the_exact_classes_the_model_had_before_the_start():
    """`/health.speculative.exact.installed` counts what is on the model,
    also the classes the caller swapped before the start."""
    from mlx_beam.engine import exact

    model = quantized_experts()
    exact.install(model)
    want = exact.counts(model)
    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    with engine:
        installed = engine.health()["speculative"]["exact"]["installed"]
    assert installed == want and want["linear"] > 0


def test_a_model_the_kernels_refuse_closes_the_streamed_parts(monkeypatch):
    """A refusal where the worker puts the kernels in still closes what the
    engine streams from disk."""
    from mlx_beam.engine import exact

    closed = []

    class Part:
        def describe(self):
            return {}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(exact, "kernels_gap", lambda args: "a gap this test makes")
    engine = run_speculative(
        quantized_gpt_oss(),
        OracleProposer(lambda call: 0),
        exact_verify="on",
        streamed={"table": Part()},
    )
    try:
        with pytest.raises(EngineDead, match="a gap this test makes"):
            engine.start()
    finally:
        engine.stop()
    assert closed == [True]


def test_a_batch_bound_under_kernels_meets_the_exact_classes():
    """A batch bound outside the engine under `on` refuses a model whose
    projections are not the exact classes, and takes one whose
    are."""
    from mlx_beam.engine import exact
    from mlx_beam.engine.speculative import SpeculativeGenerationBatch

    model = quantized_experts()
    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    bound = SpeculativeGenerationBatch.bound(engine.speculator)

    def sampler(logprobs):
        return mx.argmax(logprobs, axis=-1)

    with pytest.raises(RuntimeError, match="not the exact classes"):
        bound.empty(model, sampler)
    exact.install(model)
    bound.empty(model, sampler)


def test_a_batch_bound_under_kernels_meets_their_coverage():
    """A batch bound outside the engine refuses a model that the start refuses."""
    from mlx_beam.engine.speculative import SpeculativeGenerationBatch

    model = tiny_dsa()
    engine = run_speculative(model, OracleProposer(lambda call: 0), exact_verify="on")
    bound = SpeculativeGenerationBatch.bound(engine.speculator)
    with pytest.raises(RuntimeError, match="--exact-verify on: .*sparse_prefill"):
        bound.empty(model, lambda logprobs: mx.argmax(logprobs, axis=-1))


def test_a_sparse_flag_of_one_is_a_gap_of_the_kernels(tmp_path):
    """The attention takes its sparse path on any true value of the flag;
    the coverage reads the flag the same way."""
    from types import SimpleNamespace

    from mlx_beam.cli import StartupError, check_kernels_coverage

    (tmp_path / "config.json").write_text(json.dumps({**TINY_DSA, "sparse_prefill": 1}))
    args = SimpleNamespace(lookup=True, draft_model=None, exact_verify="on")
    with pytest.raises(StartupError, match="sparse_prefill"):
        check_kernels_coverage(tmp_path, args)


def test_positions_verify_stops_feeding_at_the_length_limit():
    """The per-position verify checks the row's limits on each token before
    it feeds the next: what the store gets is exactly what was emitted, no
    position beyond the cut (the block path trims for this instead)."""
    model = tiny_qwen35()
    prompt = [3, 7, 11]
    truth = plain_transcript(model, prompt, 12)
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle, exact_verify="positions")
    engine.speculator.regulator.fixed = 3
    with engine:
        oracle.start(truth)
        before = engine.speculator.describe()["accepted"]
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=2)))
        assert engine.speculator.describe()["accepted"] == before + 1
    assert out == truth[:2]
    entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
    assert entry is not None
    offsets = [c.offset for c in entry.cache if hasattr(c, "offset")]
    assert offsets and all(o == entry.length for o in offsets), (entry.length, offsets)


def test_positions_verify_hands_the_penalties_the_cycle_so_far():
    """A presence or frequency penalty at the cycle's later positions sees
    the tokens fed before it in the cycle, as a plain step would: the
    logprobs match plain decoding, not only the tokens."""
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    sampling = SamplingParams(presence_penalty=2.0, frequency_penalty=0.5)
    with Engine(model) as plain:
        truth = list(
            plain.submit(GenerationRequest(prompt, max_tokens=16, sampling=sampling))
        )
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle, exact_verify="positions")
    engine.speculator.regulator.fixed = 3
    with engine:
        oracle.start([e.token for e in truth])
        got = list(
            engine.submit(GenerationRequest(prompt, max_tokens=16, sampling=sampling))
        )
    assert [e.token for e in got] == [e.token for e in truth]
    assert [e.logprob for e in got] == pytest.approx(
        [e.logprob for e in truth], abs=1e-6
    )


def test_a_chain_without_covered_leaves_each_part_its_own_default():
    """A chain called without `covered` does not hand its own None to a part
    that names `covered`; the part keeps its default."""
    from mlx_beam.engine.lookup import ChainedProposer, LookupProposer

    seen = []

    class Part:
        def begin(self, uid, prompt_len, snapshot, covered=0):
            seen.append(covered)

        def __getattr__(self, name):
            return lambda *a, **k: None

    chain = ChainedProposer(LookupProposer(3, 16), Part())
    chain.begin(1, 4, None, tokens=[1, 2, 3, 4])
    chain.begin(2, 4, None, tokens=[1, 2, 3, 4], covered=2)
    assert seen == [0, 2]

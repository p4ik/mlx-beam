"""Prompt lookup: drafts copied from the row's own context, a gate per row,
and the chain that asks the lookup before the draft head. The tiny model's
weights are random: a stateless logits processor forces the transcript, so a
copy holds whatever the weights would say; where only a bias leads it, the
logits decide and tokens and logprobs are compared."""

import json
import random
import time
import tracemalloc

import mlx.core as mx
import numpy as np
import pytest

from mlx_beam.api.metrics import render
from mlx_beam.cli import _head_digest, cache_identity
from mlx_beam.engine import (
    Engine,
    EngineDead,
    GenerationRequest,
    core,
    regulator,
    speculative,
)
from mlx_beam.engine.lookup import (
    GATE_BASE,
    GATE_LONG_MISSES,
    GATE_MIN_CYCLES,
    GATE_PROBE_EVERY,
    ChainedProposer,
    LookupGate,
    LookupProposer,
)
from mlx_beam.engine.proposer import BundledHeadProposer, load_bundled_head
from mlx_beam.engine.request import SamplingParams
from tests import test_model_classes_text as classes
from tests.test_engine import persistent, wait_loaded
from tests.test_qwen4_moe import MOE, serve_until_started
from tests.test_qwen4_moe import tiny as tiny_qwen4
from tests.test_speculative import (
    FixedDraftProposer,
    assert_head_histories_whole,
    collect,
    plain_transcript,
    submit_together,
    synthetic_head_checkpoint,
    tiny_qwen35,
)


def periodic(p, base=1):
    """Forces `base + t % p` at position t, whatever the weights."""

    def processor(context, logits):
        token = base + context.size % p
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    return processor


def stream(start, n, p, base=1):
    """The tokens `periodic(p, base)` forces at positions start .. start+n-1."""
    return [base + t % p for t in range(start, start + n)]


def two_tokens(context, logits):
    """Ids 1 and 2 only: a sampled row draws between them."""
    ids = mx.arange(logits.shape[-1])
    return mx.where((ids == 1) | (ids == 2), logits, -mx.inf)


@pytest.fixture
def forced(monkeypatch):
    """Gives every request of the test `processor` after its own ones."""
    real = core._logits_processors

    def force(processor):
        monkeypatch.setattr(core, "_logits_processors", lambda p: [*real(p), processor])

    return force


def started(engine):
    """The engine after its warm-up; a refused start fails here, with its reason."""
    failure = None
    try:
        engine.start()
    except EngineDead as dead:
        failure = str(dead)
    assert failure is None
    return engine


def drafted(ctx, min_match=3, cap=16):
    """What a lookup over `ctx` drafts when the last token is the one the
    target just sampled; and the lookup."""
    lookup = LookupProposer(min_match, cap)
    lookup.begin(0, len(ctx) - 1, None, tokens=ctx[:-1])
    out = lookup.propose(0, None, mx.array([ctx[-1]], dtype=mx.uint32))
    return out.tolist(), lookup


def chain_engine(tmp_path, model, lookup=16, **kw):
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    module, info = load_bundled_head(model, path)
    head = BundledHeadProposer(model, module, 3, info)
    chain = ChainedProposer(LookupProposer(3, lookup), head)
    return Engine(model, proposer=chain, max_draft_tokens=3, **kw), chain, head, path


def counted(proposer, name):
    """The calls to `proposer.<name>` from here on, by uid."""
    calls, real = [], getattr(proposer, name)

    def call(uid, *args, **kwargs):
        calls.append(uid)
        return real(uid, *args, **kwargs)

    setattr(proposer, name, call)
    return calls


def test_an_engine_starts_where_the_model_alone_fills_the_device():
    """The verify cycles of the warm-up run after its first call gave a guess, and
    nobody would make room for one that the prefill valve holds back."""
    engine = Engine(tiny_qwen35(), proposer=LookupProposer(3, 16), max_draft_tokens=3)
    engine.prefill_valve.recommended = 1
    try:
        engine.start(timeout=60)
        assert engine._gen.stalled_calls == 0
        assert engine._gen.prefill_valve is engine.prefill_valve
    finally:
        engine.stop()


def test_index_finds_the_longest_recent_match():
    # Two earlier [1, 2, 3], both matched over 3: the newer one's sequel.
    assert drafted([1, 2, 3, 4, 5, 6, 1, 2, 3, 7, 8, 1, 2, 3])[0] == [7, 8, 1, 2, 3]
    # The older one matches over 4 (9 before it): the longer match wins.
    ctx = [9, 1, 2, 3, 4, 5, 6, 1, 2, 3, 7, 8, 9, 1, 2, 3]
    assert drafted(ctx)[0] == [4, 5, 6, 1, 2, 3, 7, 8]
    # A needle that overlaps itself, and a copy that runs on into it.
    assert drafted([0, 0, 0, 0])[0] == [0]
    assert drafted([1, 2] * 4)[0] == [1, 2]
    assert drafted([1, 2])[0] == [] and drafted([5, 1, 2])[0] == []
    # Two tokens of match find what three do not.
    ctx = [4, 1, 2, 5, 6, 3, 1, 2]
    assert drafted(ctx)[0] == [] and drafted(ctx, min_match=2)[0] == [5, 6, 3, 1]
    # Only the three newest occurrences compete: the oldest [1, 2], the one
    # that would match over 3, is gone.
    ctx = [7, 1, 2, 30, 1, 2, 31, 1, 2, 32, 1, 2, 33, 7, 1, 2]
    assert drafted(ctx, min_match=2)[0] == [33, 7, 1, 2]


def test_draft_length_scales_with_the_match_and_the_cap():
    ctx = list(range(1, 21)) + [1, 2, 3]
    assert drafted(ctx)[0] == [4, 5, 6, 7, 8, 9]  # a match of 3 drafts 6
    # A match of 8 drafts the cap; the backward comparison stops there,
    # though the two tokens before the match would match too.
    tail = list(range(40, 60))
    ctx = [
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        1,
        2,
        3,
        *tail,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        1,
        2,
        3,
    ]
    out, lookup = drafted(ctx)
    assert out == tail[:16] and lookup.compared == 5
    # Never past the context's end, y included.
    assert drafted([1, 2, 3, 4, 1, 2, 3])[0] == [4, 1, 2, 3]
    # A cap of 4: four drafts, no comparison past the match.
    out, lookup = drafted(list(range(1, 21)) + [1, 2, 3], cap=4)
    assert out == [4, 5, 6, 7] and lookup.compared == 0


def test_lookup_drafts_from_a_periodic_transcript_and_matches_plain(forced):
    forced(periodic(5))
    model = tiny_qwen35()
    prompt = stream(0, 12, 5)
    truth = plain_transcript(model, prompt, 40)
    assert truth == stream(12, 40, 5)
    lookup = LookupProposer(3, 16)
    with started(Engine(model, proposer=lookup, max_draft_tokens=3)) as engine:
        before = engine.speculator.describe()
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=40)))
        health = engine.health()
    spec = health["speculative"]
    assert out == truth
    assert spec["drafted"] > before["drafted"] and spec["accepted"] > before["accepted"]
    assert spec["proposer"]["matches"] > 0 and spec["proposer"]["kind"] == "lookup"
    # No head, no cap: the copies run deeper than 3, and each cycle's cost
    # is booked at the block that ran, apart from a head's prices.
    assert spec["max_depth"] == 16 and spec["cap"] is None
    costs = spec["regulator"]["cost_ms"]
    assert max(costs["copies"][1]) > 3 and costs["cycle"] == {}
    # No head: the regulator picks no depth and holds no acceptance.
    reg = spec["regulator"]
    assert reg.get("applies_to", "mtp") is None and reg["cap"] is None
    assert reg["acceptance_by_position"] is None and reg["rate"] is None
    assert "mlx_beam_speculative_acceptance" not in render(health, "m")


def test_without_a_head_the_widest_block_is_the_lookups():
    """A lookup alone below the head's cap: its own cap is the widest block,
    the one the warm-up checks."""
    lookup = LookupProposer(3, 2)
    with started(Engine(tiny_qwen35(), proposer=lookup, max_draft_tokens=3)) as engine:
        spec = engine.speculator.describe()
    assert spec["max_depth"] == 2 and spec["cap"] is None
    assert spec["exact"]["width"] == 3


def test_without_a_head_the_draft_cap_sizes_nothing():
    """--max-draft-tokens caps a draft head: with the lookup alone the
    warm-up and the regulator are the same at any value, and each warm-up
    row stops after the cycle it needs."""
    seen = []
    for cap in (1, 64):
        engine = Engine(
            tiny_qwen35(), proposer=LookupProposer(3, 4), max_draft_tokens=cap
        )
        with started(engine):
            spec = engine.speculator.describe()
        reg = spec["regulator"]
        seen.append((spec["by_width"], reg["positions_seen"], spec["exact"]["width"]))
    assert seen[0] == seen[1]
    by_width, positions, width = seen[0]
    assert by_width[1]["cycles"] == 1 and by_width[2]["cycles"] == 1
    assert positions == [] and width == 5


def test_without_a_head_no_depth_is_reported_after_the_start():
    """Right after the start with the lookup alone the regulator has chosen
    no depth, and there is no head cap to stand in for one."""
    lookup = LookupProposer(3, 16)
    with started(Engine(tiny_qwen35(), proposer=lookup, max_draft_tokens=3)) as engine:
        health = engine.health()
    spec = health["speculative"]
    assert spec["depth"] == 0 and spec["cap"] is None
    assert 'mlx_beam_speculative_depth{model="m"} 0' in render(health, "m").splitlines()


def test_lookup_sees_the_covered_prefix(forced):
    """A turn whose period lies in the prefix the store covered: the
    lookup finds it at the first cycle. A lookup built from what the
    prefill hands the head - the uncovered tokens only - finds nothing
    there."""
    forced(periodic(5))
    model = tiny_qwen35()

    class PrimedOnly(LookupProposer):
        def begin(self, uid, prompt_len, snapshot):
            self.drop(uid)

        def prime(self, uid, hidden, tokens, start):
            self._row(uid).ctx.extend(tokens)

        def follow(self, uid, hidden, token):
            self._row(uid).ctx.append(int(token.item()))

    found = {}
    for lookup in (LookupProposer(3, 16), PrimedOnly(3, 16)):
        first = {}
        propose = lookup.propose

        def recording(uid, *args, lookup=lookup, first=first, propose=propose):
            matches = lookup.matches
            out = propose(uid, *args)
            first.setdefault(uid, lookup.matches > matches)
            return out

        lookup.propose = recording
        with started(Engine(model, proposer=lookup, max_draft_tokens=3)) as engine:
            prompt = stream(0, 10, 5)
            out = collect(engine.submit(GenerationRequest(prompt, max_tokens=6)))
            turn = prompt + out + stream(16, 2, 5)
            asked = set(first)
            s = engine.submit(GenerationRequest(turn, max_tokens=6))
            assert collect(s) == stream(18, 6, 5)
            assert s.prompt_cached == len(prompt) + len(out)
        (uid,) = set(first) - asked
        found[type(lookup).__name__] = first[uid]
    assert found == {"LookupProposer": True, "PrimedOnly": False}


@pytest.mark.parametrize("seed", [17, 23, 31])
def test_lookup_under_sampling_matches_the_seeded_transcript(forced, seed):
    """Copies under seeded sampling: on a periodic row every copy holds; on
    a row that draws between two ids some hold and some do not. Either way
    the transcript is the seeded plain one."""
    model = tiny_qwen35()
    sampled = SamplingParams(temperature=0.9, top_k=16, seed=seed)
    for processor in (periodic(4), two_tokens):
        forced(processor)
        prompt = stream(0, 8, 4)
        request = GenerationRequest(prompt, max_tokens=32, sampling=sampled)
        with Engine(model) as plain:
            truth = collect(plain.submit(request))
        lookup = LookupProposer(3, 16)
        with started(Engine(model, proposer=lookup, max_draft_tokens=3)) as engine:
            before = engine.speculator.describe()
            out = collect(engine.submit(request))
            spec = engine.speculator.describe()
        assert out == truth
        drafted, accepted = (spec[k] - before[k] for k in ("drafted", "accepted"))
        assert accepted > 0
        if processor is two_tokens:
            assert drafted > accepted


def soft_period(context, logits):
    """Lifts `1 + t % 5` at position t by a bias the weights can outweigh:
    the logits decide, so copies hold and are refused where the model says.
    Where the bias wins, the break `[7, 8, 9]` in the second prompt is what
    refuses a copy."""
    return logits + 6.0 * (mx.arange(logits.shape[-1]) == 1 + context.size % 5)


def watched(lookup):
    """Each draft the proposer makes, as [uid, context with y, draft,
    verified, held]: the cycle fills in how much of it ran and what it kept."""
    cycles = []
    propose, cut, commit = lookup.propose, lookup.cut, lookup.commit

    def proposing(uid, *args, **kwargs):
        draft = propose(uid, *args, **kwargs)
        if draft.size:
            ctx = list(lookup._rows[uid].ctx)
            cycles.append([uid, ctx, draft.tolist(), draft.size, None])
        return draft

    def cutting(uid, n):
        cycle = next(c for c in reversed(cycles) if c[0] == uid)
        cycle[3] = min(cycle[3], n)
        cut(uid, n)

    def committing(uid, hidden, tokens):
        cycle = next(c for c in reversed(cycles) if c[0] == uid)
        cycle[4] = [int(t) for t in tokens]
        commit(uid, hidden, tokens)

    lookup.propose, lookup.cut, lookup.commit = proposing, cutting, committing
    return cycles


def refused_by_the_model(cycles, transcript):
    """Drafts that held the period where the model's token left it: not the
    break in the prompt, not the token limit."""
    refused = []
    for _, ctx, draft, verified, held in cycles:
        if held is None or len(held) >= verified:
            continue
        at = len(ctx) + len(held)
        copy = draft[len(held)]
        if at < len(transcript) and copy == 1 + at % 5 != transcript[at]:
            refused.append(at)
    return refused


UNFORCED = {
    "qwen4_exp": tiny_qwen4,
    "qwen4_moe": lambda: tiny_qwen4(MOE),
    "olmo_hybrid": lambda: classes.tiny("olmo_hybrid"),
    "qwen3_5": tiny_qwen35,
}


@pytest.mark.exactness
@pytest.mark.parametrize("seed", [None, 18], ids=["greedy", "seeded"])
@pytest.mark.parametrize(
    "family,verify",
    [(name, "positions") for name in UNFORCED] + [("qwen3_5", "off")],
)
def test_the_lookup_unforced_equals_plain_decoding(forced, family, verify, seed):
    """No transcript forced: tokens and logprobs are plain decoding's, at a
    fresh prompt and after a prefix hit - bit for bit one position per
    forward, within the block rollback's tolerance under the block verify
    (the start refuses the block verify on the other families)."""
    forced(soft_period)
    model = UNFORCED[family]()
    sampling = SamplingParams(temperature=0.9, top_k=16, seed=seed)
    sampled = {} if seed is None else {"sampling": sampling}

    def turn(engine, prompt):
        stream = engine.submit(GenerationRequest(prompt, max_tokens=48, **sampled))
        events = list(stream)
        return (
            [e.token for e in events],
            [e.logprob for e in events],
            stream.prompt_cached,
        )

    first = [1 + t % 5 for t in range(20)]
    with Engine(model) as plain:
        truth = turn(plain, first)
        second = first + truth[0] + [7, 8, 9]
        truth_hit = turn(plain, second)
    lookup = LookupProposer(3, 16)
    cycles = watched(lookup)
    with Engine(model, proposer=lookup, exact_verify=verify) as engine:
        drafted, accepted = lookup.drafted, lookup.accepted
        cycles.clear()  # the warm-up's
        out = turn(engine, first)
        of_first = list(cycles)
        cycles.clear()
        out_hit = turn(engine, second)
    assert out_hit[2] == truth_hit[2] == len(second) - 3
    assert 0 < lookup.accepted - accepted < lookup.drafted - drafted
    if seed is not None:
        # The model itself refuses a copy: a sampled token leaves the period
        # where the draft held it.
        assert refused_by_the_model(of_first, first + out[0]) + refused_by_the_model(
            cycles, second + out_hit[0]
        )
    assert (out[0], out_hit[0]) == (truth[0], truth_hit[0])
    got, want = out[1] + out_hit[1], truth[1] + truth_hit[1]
    if verify == "positions":
        assert got == want
    else:
        # The block rollback tests' tolerance; 4.8e-7 here (2026-12-07, M4 Pro 64 GB, seed 17).
        assert mx.allclose(mx.array(got), mx.array(want), atol=1e-5, rtol=1e-4).item()


def gate_cycle(lookup, uid, held):
    """One cycle of a row by hand, on a context counting 1 to 20 over and
    over: the next count as the target's token, the lookup's draft for it
    and `held` of the draft committed - or the count handed on through
    `follow` when it drafts nothing. The length of the draft."""
    y = lookup._rows[uid].ctx[-1] % 20 + 1
    draft = lookup.propose(uid, None, mx.array([y], dtype=mx.uint32)).tolist()
    if draft:
        lookup.commit(uid, None, draft[:held])
    else:
        lookup.follow(uid, mx.zeros((1, 1, 1)), mx.array([y], dtype=mx.uint32))
    return len(draft)


def test_gate_unscales_then_parks_a_row_and_probes():
    """Copies that keep failing: after GATE_LONG_MISSES long ones the row's
    drafts are cut to GATE_BASE, after GATE_MIN_CYCLES cycles with nothing
    held the row drafts nothing, and a probe every GATE_PROBE_EVERY calls
    lifts the park once a token holds; a long probe now and then that holds
    half lifts the cut. Per row: a row whose copies hold drafts on beside
    it. Counted in calls, no clock."""
    lookup = LookupProposer(3, 16)
    counting = list(range(1, 21)) * 3
    for uid in (1, 2):
        lookup.begin(uid, len(counting), None, tokens=counting)
    failing = [gate_cycle(lookup, 1, held=0) for _ in range(GATE_MIN_CYCLES)]
    assert failing[:GATE_LONG_MISSES] == [16] * GATE_LONG_MISSES
    assert failing[GATE_LONG_MISSES:] == [GATE_BASE] * (
        GATE_MIN_CYCLES - GATE_LONG_MISSES
    )
    gate = lookup.describe()["gate"]
    assert gate["rows_parked"] == 1 and gate["rows_unscaled"] == 1
    # The other row's copies hold whole: it keeps the long drafts.
    assert [gate_cycle(lookup, 2, held=16) for _ in range(3)] == [16] * 3
    # Parked: nothing for GATE_PROBE_EVERY - 1 calls, then a probe at the
    # base; one that holds nothing keeps the park, one that holds lifts it.
    for held in (0, 1):
        quiet = [gate_cycle(lookup, 1, held) for _ in range(GATE_PROBE_EVERY)]
        assert quiet == [0] * (GATE_PROBE_EVERY - 1) + [GATE_BASE]
    gate = lookup.describe()["gate"]
    assert gate["rows_parked"] == 0 and gate["probes"] == 2 and gate["lifted"] == 1
    # Still cut, with a long probe within GATE_PROBE_EVERY cycles; it holds
    # half, and the row drafts long again.
    cut = [gate_cycle(lookup, 1, held=8)]
    while cut[-1] == GATE_BASE and len(cut) <= GATE_PROBE_EVERY:
        cut.append(gate_cycle(lookup, 1, held=8))
    assert cut[-1] == 16 and set(cut[:-1]) <= {GATE_BASE}
    assert gate_cycle(lookup, 1, held=16) == 16
    assert lookup.describe()["gate"]["rows_unscaled"] == 0


def test_a_long_probe_the_cycle_cut_short_lifts_nothing():
    """A cut row's long probe that the cycle verified at GATE_BASE or less
    tested no long copy: the cut stays, and nothing counts as lifted."""
    gate = LookupGate()
    for _ in range(GATE_LONG_MISSES):
        assert gate.length(1, 16) == 16
        gate.held(1, 16, 0)
    lengths = [gate.length(1, 16)]
    while lengths[-1] == GATE_BASE:
        gate.held(1, GATE_BASE, GATE_BASE)
        lengths.append(gate.length(1, 16))
    assert lengths[-1] == 16 and len(lengths) == GATE_PROBE_EVERY
    gate.held(1, 4, 4)  # four of the probe ran, all held
    assert gate.describe()["rows_unscaled"] == 1 and gate.lifted == 0


@pytest.mark.parametrize("chained", [False, True])
def test_a_cut_copy_is_counted_and_judged_at_the_length_that_ran(
    tmp_path, forced, chained
):
    """A row whose processors hold still for five positions runs four of
    each copy of sixteen, and all four hold: the gate is told four, so it
    never cuts the row, and what the lookup counts as drafted is what the
    verify ran."""
    forced(periodic(20))
    model = tiny_qwen35()
    if chained:
        engine, chain, _, _ = chain_engine(tmp_path, model)
        lookup = chain.first
    else:
        engine = Engine(model, proposer=LookupProposer(3, 16), max_draft_tokens=3)
        lookup = engine.speculator.proposer
    told, proposed = [], []
    held, propose = lookup.gate.held, lookup.propose

    def telling(uid, drafted, accepted):
        told.append(drafted)
        held(uid, drafted, accepted)

    def proposing(uid, *args):
        out = propose(uid, *args)
        proposed.append(out.shape[0])
        return out

    with started(engine):
        lookup.gate.held, lookup.propose = telling, proposing
        spec = engine.speculator
        cleared = spec.eligible
        spec.eligible = lambda uid, tokens: tokens <= 5 and cleared(uid, tokens)
        before, counted_before = spec.describe(), spec.proposer.describe()
        prompt = stream(0, 40, 20)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=64)))
        after, counted_after = spec.describe(), spec.proposer.describe()
    assert out == stream(40, 64, 20)
    assert set(proposed) == {16} and set(told) == {4}
    verified = after["drafted"] - before["drafted"]
    if chained:
        by = counted_after["drafted_by"], counted_before["drafted_by"]
        assert by[0]["lookup"] - by[1]["lookup"] == verified
        assert by[0]["mtp"] == by[1]["mtp"]
    else:
        assert counted_after["drafted"] - counted_before["drafted"] == verified


def test_chain_keeps_the_head_history_whole(tmp_path, forced):
    """The head drafts where the lookup finds nothing, the lookup where it
    finds a copy; either way the head's history is the one it builds alone."""
    model = tiny_qwen35()
    engine, chain, head, _ = chain_engine(tmp_path, model)
    with started(engine):
        # Where a cycle is dear the regulator takes the plain step instead.
        engine.speculator.regulator.fixed = 3
        before = dict(chain.drafted_by)
        prompt = [3, 7, 11, 13, 5]
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=12)))
        assert chain.drafted_by["mtp"] > before["mtp"]
        assert_head_histories_whole(engine, [(prompt, out)])
        forced(periodic(5))
        before = dict(chain.drafted_by)
        prompt = stream(0, 12, 5)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=24)))
        assert out == stream(12, 24, 5)
        assert chain.drafted_by["lookup"] > before["lookup"]
        assert chain.accepted_by["lookup"] > 0
        assert_head_histories_whole(engine, [(prompt, out)])
        # The lookup drafted those cycles at the depth the regulator chose
        # for the head: the depth in health is that choice, not 0.
        health = engine.health()
    depth = health["speculative"]["depth"]
    assert not health["speculative"]["parked"] and depth == 3
    assert f'mlx_beam_speculative_depth{{model="m"}} {depth}' in render(health, "m")


def test_the_head_history_holds_through_a_change_of_the_drafting_part(tmp_path, forced):
    """One row counts up, then repeats a period, then counts up again: the
    head drafts, then the lookup, then the head. Its history equals a head
    fed the transcript's pairs in one call."""

    def phases(context, logits):
        t = context.size
        token = 1 + t % 3 if 10 <= t < 28 else 20 + t
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    forced(phases)
    model = tiny_qwen35()
    engine, chain, head, _ = chain_engine(tmp_path, model)
    sources, propose = [], chain.propose

    def recording(uid, *args, **kwargs):
        out = propose(uid, *args, **kwargs)
        sources.append(chain.source_of(uid))
        return out

    with started(engine):
        # Every cycle at depth 3: no park cuts the head's turns short.
        engine.speculator.regulator.fixed = 3
        chain.propose = recording
        prompt = list(range(20, 24))
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=36)))
        assert_head_histories_whole(engine, [(prompt, out)])
    assert out == [1 + t % 3 if 10 <= t < 28 else 20 + t for t in range(4, 40)]
    drafted = [kind for kind in sources if kind]
    turns = [b for a, b in zip(drafted, drafted[1:], strict=False) if a != b]
    assert drafted[0] == "mtp" and turns[:2] == ["lookup", "mtp"]


@pytest.mark.parametrize("lookup,widest", [(16, 16), (2, 3)])
def test_chain_depth_is_the_lookups_and_the_cap_stays_the_heads(
    tmp_path, lookup, widest
):
    """The chain's own depth is the lookup's, above the head's or below it;
    the widest block is the larger of it and the head's cap."""
    engine, chain, head, _ = chain_engine(tmp_path, tiny_qwen35(), lookup=lookup)
    assert chain.depth == lookup and head.depth == 3
    with started(engine):
        spec = engine.speculator
        assert (spec.cap, spec.max_width, head.depth) == (3, widest, 3)
        described = spec.describe()
    assert len(described["regulator"]["acceptance_by_position"]) == 3
    # The warm-up checked the widest block a cycle can run.
    assert described["exact"]["width"] == widest + 1


@pytest.mark.parametrize("own", [16, 2])
@pytest.mark.parametrize("lookup", [None, 4])
def test_the_widest_block_is_what_runs_under_the_cap(tmp_path, lookup, own):
    """A head is asked for the cap of 3 at most and drafts as deep as asked,
    whatever depth it was built with: /health gives its depth as the cap,
    and the widest block, the one the warm-up checks and /health reports,
    is the cap's, or the lookup's beside it."""
    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    module, info = load_bundled_head(model, path)
    head = BundledHeadProposer(model, module, own, info)
    drafted, propose = [], head.propose

    def proposing(*args, **kwargs):
        drafts = propose(*args, **kwargs)
        drafted.append(drafts.shape[0])
        return drafts

    head.propose = proposing
    proposer = (
        head if lookup is None else ChainedProposer(LookupProposer(3, lookup), head)
    )
    engine = Engine(model, proposer=proposer, max_draft_tokens=3)
    with started(engine):
        h = engine.health()["speculative"]
    widest = 3 if lookup is None else lookup
    assert (h["max_depth"], h["exact"]["width"]) == (widest, widest + 1)
    described = h["proposer"] if lookup is None else h["proposer"]["proposers"][1]
    assert max(drafted) == described["depth"] == 3


def test_a_proposer_is_set_before_the_start_not_after():
    """The warm-up checks widths and takes a draft back for the proposer it
    finds; one set before the start is checked at its own width, one set
    after it is refused."""
    engine = Engine(tiny_qwen35(), proposer=LookupProposer(3, 4), max_draft_tokens=3)
    engine.speculator.proposer = LookupProposer(3, 8)
    with started(engine):
        assert engine.health()["speculative"]["exact"]["width"] == 9
        with pytest.raises(ValueError, match="before the engine starts"):
            engine.speculator.proposer = LookupProposer(3, 16)
        assert engine.speculator.proposer.depth == 8


REFUSED = [
    (type("Unasked", (FixedDraftProposer,), {"kind": None})([1]), ValueError),
    # Drafting on its own depth needs a depth that is an int of 1 or more,
    # not a bool: that depth sizes the widest block the warm-up checks.
    *[
        (
            type(
                name,
                (),
                {"free_depth": True, "begin": lambda self, *a, **k: None, **attrs},
            )(),
            ValueError,
        )
        for name, attrs in (
            ("Depthless", {"kind": None}),
            ("Shallow", {"kind": None, "depth": 0}),
            ("KindShallow", {"kind": "mtp", "depth": 0}),
            ("Negative", {"kind": None, "depth": -1}),
            ("Fractional", {"kind": "mtp", "depth": 1.5}),
            ("Boolean", {"kind": None, "depth": True}),
            ("NumpyInt", {"kind": "mtp", "depth": np.int64(2)}),
        )
    ],
    # A kind but no `begin`: what the setter reads of it fails.
    (type("Beginless", (), {"kind": "bare", "depth": 4})(), AttributeError),
]


@pytest.mark.parametrize(
    "refused,error",
    REFUSED,
    ids=[
        "unasked",
        "depthless",
        "shallow",
        "kind-shallow",
        "negative",
        "fractional",
        "boolean",
        "numpy-int",
        "beginless",
    ],
)
def test_a_refused_proposer_leaves_the_one_before_it(refused, error):
    """A replacement the setter refuses changes nothing: the proposer before
    it stays, and so do its regulator, widths, capped part and `begin` form."""
    earlier = ChainedProposer(LookupProposer(3, 16), FixedDraftProposer([1, 2, 3]))
    spec = speculative.Speculator(earlier, 3, lambda uid, tokens: True)

    def derived():
        return (
            spec.free,
            spec.cap,
            spec.max_width,
            spec.regulator,
            spec.regulator.applies_to,
            spec.isolates,
            spec.begin_takes_tokens,
            spec.begin_takes_covered,
            spec._capped,
        )

    before, described = derived(), spec.describe()
    with pytest.raises(error, match=type(refused).__name__):
        spec.proposer = refused
    assert spec.proposer is earlier
    assert derived() == before and spec.describe() == described


@pytest.mark.parametrize("depth", [1.5, np.int64(2), True, -1])
def test_the_refusal_names_what_a_depth_must_be(depth):
    proposer = type(
        "OwnDepth",
        (),
        {"free_depth": True, "kind": None, "depth": depth, "begin": lambda *a: None},
    )()
    spec = speculative.Speculator(LookupProposer(3, 16), 3, lambda uid, tokens: True)
    with pytest.raises(ValueError, match="an int of 1 or more, not a bool") as refused:
        spec.proposer = proposer
    # numpy before 2 prints an np.int64 like an int: the type tells them apart.
    assert f"({type(depth).__name__})" in str(refused.value)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_lookup_warm_up_runs_a_cycle_for_any_min_match(n):
    lookup = LookupProposer(n, 16)
    engine = Engine(tiny_qwen35(), proposer=lookup, max_draft_tokens=3)
    engine.warmup_tokens = [0] * (n + 1)
    with started(engine):
        assert engine.speculator.cycles >= 1 and lookup.drafted >= 1


def test_the_start_takes_a_draft_back_at_two_rows_too(monkeypatch):
    """The warm-up's copies all hold, at one row and at two: a recurrent
    layer that takes back a row alone but not rows that keep different
    counts is refused at start all the same."""
    real = speculative.rollback_recurrent

    def one_count_only(cache, keep, total):
        if isinstance(keep, list):
            raise speculative.RollbackUnsupported("rows with different counts")
        return real(cache, keep, total)

    monkeypatch.setattr(speculative, "rollback_recurrent", one_count_only)
    engine = Engine(tiny_qwen35(), proposer=LookupProposer(3, 16), max_draft_tokens=3)
    with pytest.raises(EngineDead, match="rows with different counts"):
        engine.start()


@pytest.mark.parametrize("n,cap", [(16, 2), (8, 1)])
def test_serve_sizes_the_warm_up_prompt_for_the_match(tmp_path, monkeypatch, n, cap):
    """`beam serve --lookup` with a match longer than the warm-up row reaches
    under a short cap: the serve path sizes the prompt of zeros for the
    match, and the start runs a lookup cycle."""
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    flags = ("--min-lookup-match", str(n), "--max-lookup-tokens", str(cap))
    engine = serve_until_started(
        monkeypatch, tmp_path, tiny_qwen35(), "--lookup", *flags
    )
    assert isinstance(engine, Engine), f"exit {engine}"
    try:
        spec = engine.health()["speculative"]
    finally:
        engine.stop()
    assert spec["active"] and spec["proposer"]["min_match"] == n
    assert spec["max_depth"] == cap and spec["cycles"] >= 1


def test_a_lookup_that_never_drafts_fails_the_warm_up():
    engine = Engine(tiny_qwen35(), proposer=LookupProposer(64, 16), max_draft_tokens=3)
    with pytest.raises(EngineDead, match="drafted nothing"):
        engine.start()


def test_chain_warm_up_runs_the_head_and_the_lookup(tmp_path, monkeypatch):
    """The warm-up's lookup rows find their copy at once; the head drafts in
    a row of its own, so a head that cannot fails at start, not at the
    first request. Here every warm-up row writes zeros, the head's too: its
    lookup would find a copy there, and only the lookup sitting the row out
    lets the head draft."""
    insert = core.BatchGenerator.insert

    def zeros(self, prompts, *args, logits_processors=None, **kwargs):
        if logits_processors is None:
            logits_processors = [[core._force_zero] for _ in prompts]
        return insert(
            self, prompts, *args, logits_processors=logits_processors, **kwargs
        )

    monkeypatch.setattr(core.BatchGenerator, "insert", zeros)
    engine, chain, head, _ = chain_engine(tmp_path, tiny_qwen35())
    asked = counted(head, "propose")
    with started(engine):
        assert asked
        assert chain.drafted_by["mtp"] >= 1 and chain.drafted_by["lookup"] >= 1


def test_a_chain_whose_lookup_never_drafts_fails_the_warm_up(tmp_path):
    """A lookup that finds no copy in the warm-up: the head drafts its row's
    cycles in its place, and the start is refused for the lookup by name."""
    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    module, info = load_bundled_head(model, path)
    chain = ChainedProposer(
        LookupProposer(64, 16), BundledHeadProposer(model, module, 3, info)
    )
    engine = Engine(model, proposer=chain, max_draft_tokens=3)
    with pytest.raises(EngineDead, match="ran no lookup draft"):
        engine.start()


def test_health_reports_both_proposers(tmp_path):
    model = tiny_qwen35()
    engine, chain, head, path = chain_engine(tmp_path, model)
    with started(engine):
        h = engine.health()["speculative"]
    p = h["proposer"]
    assert p["kind"] == "chain"
    assert [q["kind"] for q in p.get("proposers", [])] == ["lookup", "mtp"]
    assert set(p["drafted_by"]) == set(p["accepted_by"]) == {"lookup", "mtp"}
    gate = p["proposers"][0].get("gate", {})
    assert set(gate) == {"rows_parked", "rows_unscaled", "probes", "lifted"}
    assert h["cap"] == 3 and h["max_depth"] == 16
    assert h["regulator"].get("applies_to") == "mtp"
    # The prefix store's identity reads the head through the chain.
    assert p.get("files") == head.describe()["files"]
    digest = _head_digest(path, head.describe())
    assert digest is not None and _head_digest(path, p) == digest


def test_index_cost_at_long_prompts():
    """A 64k prompt: `begin` keeps the tokens, the row's first draft builds
    one index entry per distinct n-gram. Time and memory are logged, not
    held to a bound."""
    rng = random.Random(0)
    tokens = [rng.randrange(150_000) for _ in range(65_536)]
    lookup = LookupProposer(3, 16)
    tracemalloc.start()
    tic = time.perf_counter()
    lookup.begin(0, len(tokens), None, tokens=tokens)
    begun = time.perf_counter() - tic
    _, at_begin = tracemalloc.get_traced_memory()
    assert lookup.describe()["rows"] == 1 and not lookup._rows[0].index
    tracemalloc.reset_peak()
    tic = time.perf_counter()
    lookup.propose(0, None, mx.array([tokens[0]], dtype=mx.uint32))
    built = time.perf_counter() - tic
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    index = lookup._rows[0].index
    # Random ids from a vocabulary of 150 000: no trigram comes twice.
    assert len(index) == len(tokens) - 2
    assert max(len(starts) for starts in index.values()) == 1
    print(
        f"begin over {len(tokens)} tokens: {begun * 1e3:.1f} ms, "
        f"tracemalloc {at_begin / 2**20:.1f} MiB; first draft builds the index: "
        f"{built * 1e3:.1f} ms, tracemalloc peak {peak / 2**20:.1f} MiB, "
        f"{len(index)} entries"
    )


def test_a_row_holds_no_index_before_it_decodes():
    """Three long prompts at once into a batch of two rows: a row's index is
    built at its first draft, so the one that is read beside another holds its
    tokens and no index, and the one that waits for a slot nothing."""
    rng = random.Random(1)
    prompts = [[rng.randrange(1, 64) for _ in range(480)] for _ in range(3)]
    lookup = LookupProposer(3, 16)
    engine = Engine(
        tiny_qwen35(),
        proposer=lookup,
        max_draft_tokens=3,
        decode_concurrency=2,
        prompt_concurrency=1,
        prefill_slice=64,
    )
    asked, early, read = set(), [], []
    propose = lookup.propose

    def proposing(uid, *args, **kwargs):
        indexed = {u for u, row in lookup._rows.items() if row.index}
        early.append(indexed - asked)
        read.append(len(set(lookup._rows) - asked - {uid}))
        asked.add(uid)
        return propose(uid, *args, **kwargs)

    with started(engine):
        lookup.propose = proposing
        requests = [GenerationRequest(p, max_tokens=8) for p in prompts]
        for s in submit_together(engine, requests):
            collect(s)
    assert len(asked) == 3 and max(read) == 1
    assert not any(early)


def test_regulator_park_keeps_the_lookup_drafting(tmp_path, forced):
    """A parked head: the lookup alone drafts, the head is never asked, a
    miss is a plain step, and every token reaches the head's history and
    the lookup's context once. The prompt of two tokens primes no pair, so
    the head holds no cache when the first copies are confirmed. Each step
    counts the park down."""
    forced(periodic(2))
    model = tiny_qwen35()
    engine, chain, head, _ = chain_engine(tmp_path, model)
    contexts = {}
    drop = chain.first.drop

    def keep(uid):
        row = chain.first._rows.get(uid)
        if row is not None:
            contexts[uid] = list(row.ctx)
        drop(uid)

    chain.first.drop = keep
    with started(engine):
        reg = engine.speculator.regulator
        reg.measure = False
        reg.plain_cost = {1: 1.0}
        reg.parked[1], reg.cooldown[1] = True, 10_000
        before = engine.speculator.describe()["by_width"][1]
        drafts, primed = chain.drafted_by["lookup"], head.primed_pairs
        asked = counted(head, "propose")
        prompt = stream(0, 2, 2)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=24)))
        after = engine.speculator.describe()["by_width"][1]
        assert out == stream(2, 24, 2)
        assert head.primed_pairs == primed  # nothing primed
        assert chain.drafted_by["lookup"] > drafts and not asked
        assert after["plain_steps"] > before["plain_steps"]  # misses stepped plainly
        # Every step counts the park down.
        steps = sum(after[k] - before[k] for k in ("cycles", "plain_steps"))
        assert reg.parked[1] and reg.cooldown[1] == 10_000 - steps
        assert_head_histories_whole(engine, [(prompt, out)])
    assert prompt + out in contexts.values()


def test_a_head_that_loses_beside_a_copying_row_parks_in_a_batch(
    tmp_path, forced, monkeypatch
):
    """Two rows decode together: one repeats a period of 3, which the lookup
    copies; the other counts up, where the lookup finds nothing and the
    random head holds nothing. Every cycle is mixed. The head's row is
    judged on its own: the width parks, the lookup drafts through the
    cooldown, the head is asked again after it - and parks again."""
    monkeypatch.setattr(regulator, "PARK_AFTER", 4)
    monkeypatch.setattr(regulator, "COOLDOWN_MIN", 4)
    monkeypatch.setattr(regulator, "PROBE_EVERY", 4)
    monkeypatch.setattr(regulator, "PROBE_CYCLES", 2)

    def rows(context, logits):
        t = context.size
        token = 1 + t % 3 if context[0].item() == 1 else 20 + t
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    forced(rows)
    model = tiny_qwen35()
    engine, chain, head, _ = chain_engine(tmp_path, model)
    copying, counting = stream(0, 6, 3), list(range(20, 26))
    parked_when_asked, propose = [], head.propose

    def asking(uid, *args, **kwargs):
        parked_when_asked.append(engine.speculator.regulator.parked[2])
        return propose(uid, *args, **kwargs)

    with started(engine):
        reg = engine.speculator.regulator
        reg.measure = False
        reg.plain_cost = {1: 1.0, 2: 1.0}
        reg.cycle_cost = {(2, k): 1.5 for k in range(1, 17)}
        reg.acceptance = [0.0] * reg.cap
        head.propose = asking
        requests = [
            GenerationRequest(copying, max_tokens=120),
            GenerationRequest(counting, max_tokens=30),
        ]
        a, b = (collect(s) for s in submit_together(engine, requests))
        two = engine.speculator.describe()["regulator"]["sources"][2]
    assert a == stream(6, 120, 3) and b == list(range(26, 56))
    assert two["lookup"] > 0 and two["mtp"] > 0
    assert reg.parks[2] >= 2
    # Asked before the first park and again after it, never while parked.
    assert parked_when_asked and not any(parked_when_asked)
    assert len(parked_when_asked) > regulator.PARK_AFTER


def test_the_lookup_sits_out_a_cycle_so_the_head_measures_its_own_price(
    tmp_path, forced
):
    """Two rows decode together, one copying a period of 3, the other
    drafted by the head: now and then every row is left to the head, and
    only those cycles price the head's depth; after them the lookup drafts
    again. The cycles with a copy are booked apart."""

    def rows(context, logits):
        t = context.size
        token = 1 + t % 3 if context[0].item() == 1 else 20 + t
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    forced(rows)
    model = tiny_qwen35()
    engine, chain, head, _ = chain_engine(tmp_path, model)
    copying, counting = stream(0, 6, 3), list(range(20, 26))
    seen = []
    with started(engine):
        reg = engine.speculator.regulator
        observe = reg.observe_cycle

        def recording(width, k, accepted, seconds, rejected, *rest):
            if width == 2:
                seen.append(tuple(rest[0]))
            # A cycle as dear as a plain step: the drafts go on.
            return observe(width, k, accepted, 0.01, rejected, *rest)

        plain = reg.observe_plain
        reg.observe_plain = lambda width, seconds: plain(width, 0.01)
        reg.observe_cycle = recording
        requests = [
            GenerationRequest(copying, max_tokens=120),
            GenerationRequest(counting, max_tokens=30),
        ]
        a, b = (collect(s) for s in submit_together(engine, requests))
        costs = reg.describe()["cost_ms"]
    assert a == stream(6, 120, 3) and b == list(range(26, 56))
    alone = seen.index(("mtp", "mtp"))
    # The lookup comes back after the head ran alone.
    assert ("lookup", "mtp") in seen[alone:] and not chain.regulated_only
    assert costs["cycle"].get(2) and costs.get("copies", {}).get(2)


def test_a_cycle_with_a_copy_in_it_is_booked_at_its_block(tmp_path, forced):
    """Two rows, one copies a period of 7, the other is drafted by the head: the
    block is as long as the copy, which nobody asked for. Alone, the head's row
    is booked at the depth that was chosen."""

    def rows(context, logits):
        t = context.size
        token = 1 + t % 7 if context[0].item() == 1 else 20 + t
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    forced(rows)
    engine, *_ = chain_engine(tmp_path, tiny_qwen35())
    copying, counting = stream(0, 14, 7), list(range(20, 34))
    mixed, alone = [], []
    with started(engine):
        reg = engine.speculator.regulator
        reg.fixed, observe = 3, reg.observe_cycle

        def recording(*args):
            _, k, _, _, _, sources, lengths, is_chosen = args
            cycles = mixed if "lookup" in sources else alone
            cycles.append((k, max(lengths), is_chosen))
            observe(*args)

        reg.observe_cycle = recording
        requests = [
            GenerationRequest(copying, max_tokens=24),
            GenerationRequest(counting, max_tokens=30),
        ]
        a, b = (collect(s) for s in submit_together(engine, requests))
        kinds = engine.speculator.describe()["regulator"]["sources"][2]
    assert a == stream(14, 24, 7) and b == list(range(34, 64))
    assert kinds["lookup"] and kinds["mtp"]
    assert max(k for k, _, _ in mixed) > 3
    assert all(k == block and not is_chosen for k, block, is_chosen in mixed)
    assert alone and all(call == (3, 3, True) for call in alone)


@pytest.mark.parametrize("alone", [0, 1], ids=["nothing", "shallower"])
def test_a_head_that_drafts_nothing_alone_does_not_hold_the_lookup_back(
    tmp_path, forced, alone
):
    """Two rows decode together, one copying a period of 3. The head drafts
    beside the copy, but in the cycles it runs alone it drafts nothing, or
    one draft where three were asked. The first prices nothing and counts as
    measured for PRICE_EVERY steps, the second is a price of the depth asked:
    the lookup drafts again in between."""

    def rows(context, logits):
        t = context.size
        token = 1 + t % 3 if context[0].item() == 1 else 20 + t
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    forced(rows)
    engine, chain, head, _ = chain_engine(tmp_path, tiny_qwen35())
    copying, counting = stream(0, 6, 3), list(range(20, 26))
    seen = []
    with started(engine):
        reg = engine.speculator.regulator
        pick, observe, propose = reg.choose, reg.observe_cycle, head.propose

        def deepest(width):
            # Three drafts whenever the head is asked: the depth one draft misses.
            k, plain = pick(width)
            return (3 if k else 0), plain

        def recording(width, k, accepted, seconds, rejected, *rest):
            if width == 2:
                seen.append(tuple(rest[0]))
            # A cycle as dear as a plain step: the drafts go on.
            return observe(width, k, accepted, 0.01, rejected, *rest)

        plain_step = reg.observe_plain
        reg.observe_plain = lambda width, seconds: plain_step(width, 0.01)

        def shy(uid, hidden, token, choose=None, depth=None):
            if not chain.regulated_only:
                return propose(uid, hidden, token, choose, depth)
            seen.append("alone")
            if alone:
                return propose(uid, hidden, token, choose, alone)
            return mx.array([], dtype=mx.uint32)

        reg.choose, reg.observe_cycle, head.propose = deepest, recording, shy
        requests = [
            GenerationRequest(copying, max_tokens=120),
            GenerationRequest(counting, max_tokens=30),
        ]
        a, b = (collect(s) for s in submit_together(engine, requests))
    assert a == stream(6, 120, 3) and b == list(range(26, 56))
    first = seen.index("alone")
    assert ("lookup", "mtp") in seen[first:] and not chain.regulated_only


def test_chain_head_history_survives_a_restart(tmp_path, forced):
    """With the store on disk the head's history comes back through the
    chain after a restart; a head loaded at another quantization drops it."""
    forced(periodic(5))
    model = tiny_qwen35()
    ckpt, store = tmp_path / "ckpt", tmp_path / "store"
    ckpt.mkdir()
    path = synthetic_head_checkpoint(ckpt, model, "beam")

    def chain_with_store():
        module, info = load_bundled_head(model, path)
        head = BundledHeadProposer(model, module, 3, info)
        chain = ChainedProposer(LookupProposer(3, 16), head)
        engine = Engine(
            model,
            proposer=chain,
            max_draft_tokens=3,
            prompt_cache_dir=str(store),
            cache_identity=cache_identity(path, None, chain),
        )
        return engine, head

    prompt = stream(0, 12, 5)
    engine, head = chain_with_store()
    with started(engine):
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=8)))
    engine, head = chain_with_store()
    with started(engine):
        wait_loaded(engine)
        turn = prompt + out + stream(20, 3, 5)
        s = engine.submit(GenerationRequest(turn, max_tokens=6))
        again = collect(s)
        assert s.prompt_cached == len(prompt) + len(out)
        assert head.describe()["histories_restored"] == 1
        assert persistent(engine)["sidecars_dropped"] == 0
        assert_head_histories_whole(engine, [(turn, again)])
    manifest = path / "extras" / "manifest.json"
    described = json.loads(manifest.read_text())
    described["parts"]["mtp"]["bits"] = 8
    manifest.write_text(json.dumps(described))
    engine, head = chain_with_store()
    assert head.describe()["bits"] == 8
    with started(engine):
        wait_loaded(engine)
        stored = persistent(engine)
        assert stored["loaded_entries"] >= 1 and stored["sidecars_dropped"] >= 1

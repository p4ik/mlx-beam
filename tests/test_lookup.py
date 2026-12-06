"""Prompt lookup: drafts copied from the row's own context, a gate per row,
and the chain that asks the lookup before the draft head. The tiny model's
weights are random: a stateless logits processor forces the transcript, so a
copy holds whatever the weights would say."""

import json
import random
import time
import tracemalloc

import mlx.core as mx
import pytest

from mlx_beam.api.metrics import render
from mlx_beam.cli import _head_digest, cache_identity
from mlx_beam.engine import Engine, EngineDead, GenerationRequest, core
from mlx_beam.engine.lookup import (
    GATE_BASE,
    GATE_LONG_MISSES,
    GATE_MIN_CYCLES,
    GATE_PROBE_EVERY,
    ChainedProposer,
    LookupProposer,
)
from mlx_beam.engine.proposer import BundledHeadProposer, load_bundled_head
from mlx_beam.engine.request import SamplingParams
from tests.test_engine import persistent, wait_loaded
from tests.test_speculative import (
    assert_head_histories_whole,
    collect,
    plain_transcript,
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


def chain_engine(tmp_path, model, **kw):
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    module, info = load_bundled_head(model, path)
    head = BundledHeadProposer(model, module, 3, info)
    chain = ChainedProposer(LookupProposer(3, 16), head)
    return Engine(model, proposer=chain, max_draft_tokens=3, **kw), chain, head, path


def counted(proposer, name):
    """The calls to `proposer.<name>` from here on, by uid."""
    calls, real = [], getattr(proposer, name)

    def call(uid, *args, **kwargs):
        calls.append(uid)
        return real(uid, *args, **kwargs)

    setattr(proposer, name, call)
    return calls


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
    # The cap of 3 is the head's: the copies run deeper, and each cycle's
    # cost is booked at the block that ran.
    assert spec["max_depth"] == 16 and spec["cap"] == 3
    assert max(spec["regulator"]["cost_ms"]["cycle"][1]) > 3
    # No head: the regulator picks no depth and holds no acceptance.
    reg = spec["regulator"]
    assert reg.get("applies_to", "mtp") is None
    assert reg["acceptance_by_position"] is None and reg["rate"] is None
    assert "mlx_beam_speculative_acceptance" not in render(health, "m")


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
            self._extend(self._row(uid), tokens)

        def follow(self, uid, hidden, token):
            self._extend(self._row(uid), [int(token.item())])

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


def test_chain_keeps_the_head_history_whole(tmp_path, forced):
    """The head drafts where the lookup finds nothing, the lookup where it
    finds a copy; either way the head's history holds every pair once."""
    model = tiny_qwen35()
    engine, chain, head, _ = chain_engine(tmp_path, model)
    with started(engine):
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


def test_chain_depth_is_the_maximum_and_the_cap_stays_the_heads(tmp_path):
    engine, chain, head, _ = chain_engine(tmp_path, tiny_qwen35())
    assert chain.depth == 16 and head.depth == 3
    with started(engine):
        spec = engine.speculator
        assert (spec.cap, spec.max_width, head.depth) == (3, 16, 3)
        described = spec.describe()
    assert len(described["regulator"]["acceptance_by_position"]) == 3
    # The warm-up checked the widest block a copy can take.
    assert described["exact"]["width"] == 17


@pytest.mark.parametrize("n", [2, 3, 5])
def test_lookup_warm_up_runs_a_cycle_for_any_min_match(n):
    lookup = LookupProposer(n, 16)
    engine = Engine(tiny_qwen35(), proposer=lookup, max_draft_tokens=3)
    engine.warmup_tokens = [0] * (n + 1)
    with started(engine):
        assert engine.speculator.cycles >= 1 and lookup.drafted >= 1


def test_a_lookup_that_never_drafts_fails_the_warm_up():
    engine = Engine(tiny_qwen35(), proposer=LookupProposer(64, 16), max_draft_tokens=3)
    with pytest.raises(EngineDead, match="drafted nothing"):
        engine.start()


def test_chain_warm_up_runs_the_head_and_the_lookup(tmp_path):
    """The warm-up's lookup rows find their copy at once; the head drafts in
    a row of its own, so a head that cannot fails at start, not at the
    first request."""
    engine, chain, head, _ = chain_engine(tmp_path, tiny_qwen35())
    asked = counted(head, "propose")
    with started(engine):
        assert asked
        assert chain.drafted_by["mtp"] >= 1 and chain.drafted_by["lookup"] >= 1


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
    """A 64k prompt into `begin`: one index entry per distinct n-gram. Time
    and memory are logged, not held to a bound."""
    rng = random.Random(0)
    tokens = [rng.randrange(150_000) for _ in range(65_536)]
    lookup = LookupProposer(3, 16)
    tracemalloc.start()
    tic = time.perf_counter()
    lookup.begin(0, len(tokens), None, tokens=tokens)
    seconds = time.perf_counter() - tic
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert lookup.describe()["rows"] == 1
    index = lookup._rows[0].index
    # Random ids from a vocabulary of 150 000: no trigram comes twice.
    assert len(index) == len(tokens) - 2
    assert max(len(starts) for starts in index.values()) == 1
    print(
        f"begin over {len(tokens)} tokens: {seconds * 1e3:.1f} ms, "
        f"tracemalloc peak {peak / 2**20:.1f} MiB, {len(index)} entries"
    )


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
        # Every step counts the park down but the row's first, which the
        # batch takes when the row joins.
        steps = sum(after[k] - before[k] for k in ("cycles", "plain_steps"))
        assert reg.parked[1] and reg.cooldown[1] == 10_000 - (steps - 1)
        assert_head_histories_whole(engine, [(prompt, out)])
    assert prompt + out in contexts.values()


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

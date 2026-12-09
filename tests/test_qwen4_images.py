"""Images in a Qwen4 MoE prompt, on the trunk's side: the features enter at
the placeholder positions, every token rotates at its multimodal position -
in the attention, the indexer's query and the key block each query picks
from, which takes the position of the block's first token, also when that
token is ahead of the call - and the n-gram layer hashes the placeholder's
own id there. On a tiny random-weight model."""

import copy
import functools

import mlx.core as mx
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm.models import qwen3, qwen4_exp
from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache, make_prompt_cache
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.model import Qwen4ExpModel
from mlx_beam.engine import Engine, GenerationRequest, core
from mlx_beam.engine.core import InvalidRequest
from mlx_beam.engine.lookup import LookupProposer
from mlx_beam.engine.priming import image_capabilities, positions_before
from mlx_beam.engine.proposer import trunk
from mlx_beam.engine.request import ImageSpan
from tests import test_mrope as mrope
from tests.test_lookup import periodic, stream
from tests.test_qwen4_moe import MOE
from tests.test_speculative import FixedDraftProposer, submit_together, tiny_qwen35
from tests.test_vendor_optiq_kv import tiny_llama

# Eight rotary frequencies: time, height, width in turn.
CONFIG = copy.deepcopy(MOE)
CONFIG["text_config"]["rope_parameters"].update(
    partial_rotary_factor=0.5, mrope_section=[3, 3, 2]
)
IMAGE = MOE["image_token_id"]
# Upstream's test prompt: three text tokens, a six-token image (2 x 3 merged
# tokens), 21 text tokens; every id inside the 64-row table.
START, ROWS, COLS = 3, 2, 3
PROMPT = [5, 6, 7] + [IMAGE] * (ROWS * COLS) + list(range(10, 31))
END = START + ROWS * COLS


def positions(n_text_before, rows, cols, n_after):
    """(3, L) and the decode delta, as the reference's get_rope_index gives
    them for one image: text at one running position on all axes, the
    image at its start plus (0, row, column), the text after it from the
    image's largest position plus one."""
    n = n_text_before + rows * cols + n_after
    out = np.zeros((3, n), dtype=np.int32)
    out[:, :n_text_before] = np.arange(n_text_before)
    image = slice(n_text_before, n_text_before + rows * cols)
    out[0, image] = n_text_before
    out[1, image] = n_text_before + np.repeat(np.arange(rows), cols)
    out[2, image] = n_text_before + np.tile(np.arange(cols), rows)
    nxt = n_text_before + max(rows, cols)
    out[:, image.stop :] = np.arange(nxt, nxt + n_after)
    return out, nxt + n_after - n


def largest(a, b) -> float:
    return mx.abs(a - b).max().item()


POSITIONS, DELTA = positions(START, ROWS, COLS, len(PROMPT) - END)
# One float32 computation by two paths: whole or in chunks, with or without
# a cache, the engine or whole forwards.
# 2026-12-06, Mac mini M4 Pro: at most 2.7e-6.
CLOSE = 1e-4
# Positions at the index or none, a trimmed cache or a fed one.
# 2026-12-06, Mac mini M4 Pro: at most 1.2e-7.
EQUAL = 1e-5


def tiny(config=CONFIG, seed=0):
    mx.random.seed(seed)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    return model.eval()


def window(a, b, pos=POSITIONS, before=3):
    """The positions of tokens [a, b) with the `before` ahead of them,
    (3, 1, before + b - a); places before the prompt hold 0."""
    lo = a - before
    cols = pos[:, max(lo, 0) : b]
    return mx.array(np.pad(cols, [(0, 0), (max(-lo, 0), 0)]))[:, None]


def features(model, n, seed=1):
    """Features in place of `n` placeholders: anything but their embedding."""
    mx.random.seed(seed)
    return mx.random.normal((n, model.args.text.hidden_size))


def embedded(model, ids, spans):
    h = model.model.embed_tokens(mx.array([ids]))
    for s in spans:
        h[0, s.start : s.end] = s.features.astype(h.dtype)
    return h


def greedy(model, prompt, spans, pos, delta, n):
    """Tokens and logprobs from whole forwards without a cache: each step
    runs the prompt and what came so far, the image's features at its
    positions, every token after the prompt at its index plus `delta`."""
    ids, out, lps = list(prompt), [], []
    for _ in range(n):
        tail = np.arange(len(prompt), len(ids)) + delta
        p = np.concatenate([pos, np.tile(tail, (3, 1))], axis=1).astype(np.int32)
        logits = model(
            mx.array([ids]),
            input_embeddings=embedded(model, ids, spans),
            position_ids=mx.array(p)[:, None],
        )[0, -1]
        lp = logits - mx.logsumexp(logits)
        token = int(mx.argmax(lp).item())
        out.append(token)
        lps.append(lp[token].item())
        ids.append(token)
    return out, lps


def span(model, start=START, end=END, digest="ab"):
    return ImageSpan(start, end, features(model, end - start), digest * 32)


CHUNKS = {
    "upstream": (5, 25),
    "inside": (4, 7, 25),
    "one after": (8, 10, 25),
    "two after": (6, 11, 25),
    "three after": (9, 12, 25),
    "steps": tuple(range(1, 26)),
}


@pytest.mark.parametrize("borders", CHUNKS.values(), ids=list(CHUNKS))
def test_an_image_prompt_in_chunks_is_the_whole_forward(borders):
    """Chunks of the prompt, each with the positions of the three tokens
    ahead of it, then single steps shifted by the delta, give the whole
    forward's logits: a block the call closes reads the position of its
    first token wherever that token is - in the image, or one to three
    tokens after it."""
    model = tiny()
    s = span(model)
    x = mx.array([PROMPT])
    h = embedded(model, PROMPT, [s])
    whole = model(x, input_embeddings=h, position_ids=mx.array(POSITIONS)[:, None])
    cache = make_prompt_cache(model)
    outs = []
    for a, b in zip((0,) + borders[:-1], borders, strict=True):
        outs.append(
            model(
                x[:, a:b],
                cache=cache,
                input_embeddings=h[:, a:b],
                position_ids=window(a, b),
            )
        )
    shift = mx.array([DELTA])
    for i in range(borders[-1], len(PROMPT)):
        outs.append(model(x[:, i : i + 1], cache=cache, rope_offset=shift))
    got = mx.concatenate(outs, axis=1)
    assert largest(whole, got) < CLOSE
    # The positions matter here; 2026-12-06, Mac mini M4 Pro: 0.11.
    plain = model(x, input_embeddings=h)
    assert largest(whole[0, END:], plain[0, END:]) > 1e-2


def test_positions_at_the_index_are_the_call_without_them():
    model = tiny()
    x = mx.array([PROMPT])
    index = mx.tile(mx.arange(len(PROMPT), dtype=mx.int32)[None, None], (3, 1, 1))
    assert largest(model(x, position_ids=index), model(x)) < EQUAL
    # In chunks, with the cache, and a shift of 0.
    cache, ref = make_prompt_cache(model), make_prompt_cache(model)
    for a, b in ((0, 6), (6, 13), (13, 30)):
        idx = mx.tile(mx.arange(a - 3, b, dtype=mx.int32)[None, None], (3, 1, 1))
        got = model(x[:, a:b], cache=cache, position_ids=mx.maximum(idx, 0))
        assert largest(got, model(x[:, a:b], cache=ref)) < EQUAL
    got = model(mx.array([[3]]), cache=cache, rope_offset=mx.array([0]))
    assert largest(got, model(mx.array([[3]]), cache=ref)) < EQUAL
    can = image_capabilities(model)
    assert can["input_embeddings"] and can["position_ids"]
    assert positions_before(model) == 3


def test_a_call_inside_a_key_block_without_the_positions_ahead_is_refused():
    model = tiny()
    x = mx.array([PROMPT])
    cache = make_prompt_cache(model)
    model(x[:, :4], cache=cache, position_ids=window(0, 4, before=0))
    # At a block's start nothing ahead of the call is read.
    model(x[:, 4:6], cache=cache, position_ids=window(4, 6, before=0))
    with pytest.raises(ValueError, match="starts inside a key block"):
        model(x[:, 6:9], cache=cache, position_ids=window(6, 9, before=0))
    with pytest.raises(ValueError, match="cover 5 tokens for a call of 3"):
        model(x[:, 6:9], cache=cache, position_ids=window(6, 9, before=2))
    text = copy.deepcopy(CONFIG)
    del text["text_config"]["rope_parameters"]["mrope_section"]
    with pytest.raises(ValueError, match="no interleaved MRoPE"):
        tiny(text)(x, position_ids=mx.array(POSITIONS)[:, None])


def test_a_shift_without_a_cache_is_the_call_at_explicit_shifted_positions():
    """`rope_offset` without a cache puts each row's tokens at their index
    plus its shift, the indexer's key blocks too, as the cached path does:
    past the indexer's budget the blocks it picks are those of the explicit
    positions."""
    model = tiny()
    x = mx.array([PROMPT, list(range(31, 61))])
    assert x.shape[1] > model.args.text.indexer_budget
    # Shifts that keep every position at 0 or above: below 0 mlx's fast RoPE
    # kernel does not give the rotation (mlx 0.32.5).
    shift = mx.array([5, 11])
    at = (mx.arange(x.shape[1])[None] + shift[:, None]).astype(mx.int32)
    want = model(x, position_ids=mx.broadcast_to(at[None], (3, *at.shape)))
    got = model(x, rope_offset=shift)
    assert largest(got, want) < CLOSE
    cached = model(x, cache=make_prompt_cache(model), rope_offset=shift)
    assert largest(cached, want) < CLOSE


def _ngram_rows(table, ids):
    """By hand: for each token, the row of every head's table - the hash of
    the token with the one before it, then with the two before it, the
    history starting at EOS and stopping at one."""
    eos = table.eos_token_id
    mults, sizes = table._mults.tolist(), table._sizes.tolist()
    history = [eos] * (table.ngram_size - 1) + list(ids)
    rows = []
    for t in range(table.ngram_size - 1, len(history)):
        grams = [history[t], history[t - 1]]
        for s in range(2, table.ngram_size):
            grams.append(eos if grams[-1] == eos else history[t - s])
        mixed, per_head = grams[0] * mults[0], []
        for s in range(1, table.ngram_size):
            mixed ^= grams[s] * mults[s]
            lo = (s - 1) * table.heads_per_ngram
            per_head += [
                mixed % size for size in sizes[lo : lo + table.heads_per_ngram]
            ]
        rows.append(per_head)
    return rows


def _by_hand(table, ids):
    rows = _ngram_rows(table, ids)
    return mx.concatenate(
        [
            emb.weight[mx.array([r[h] for r in rows])]
            for h, emb in enumerate(table.ngram_embedding)
        ],
        axis=-1,
    )


def test_the_ngram_layer_reads_the_placeholder_id_at_image_positions(monkeypatch):
    """The prefill hands the trunk the prompt's own ids, the placeholder at
    the image's positions; the n-gram rows of those ids are the hand-built
    ones, and rows from a 0 there differ at the image and after it."""
    model = tiny()
    calls = []
    call = Qwen4ExpModel.__call__

    @functools.wraps(call)
    def recording(self, ids, *args, **kwargs):
        if kwargs.get("position_ids") is not None:
            calls.append(ids.tolist()[0])
        return call(self, ids, *args, **kwargs)

    monkeypatch.setattr(Qwen4ExpModel, "__call__", recording)
    s = span(model)
    with Engine(model, prefill_step_size=5, prefill_slice=5) as engine:
        list(
            engine.submit(
                GenerationRequest(
                    PROMPT,
                    max_tokens=2,
                    spans=(s,),
                    positions=mx.array(POSITIONS),
                    rope_delta=DELTA,
                )
            )
        )
    # The prefill's calls hold the prompt but its last token, in order.
    assert [len(c) for c in calls] == [5, 5, 5, 5, 5, 4]
    assert [t for c in calls for t in c] == PROMPT[:-1]
    table = model.model.layers[1].ple.ple_embedding
    got = table(mx.array([PROMPT]))[0]
    assert mx.array_equal(got, _by_hand(table, PROMPT))
    zeros = PROMPT[:START] + [0] * (END - START) + PROMPT[END:]
    other = _by_hand(table, zeros)
    differ = mx.any(got != other, axis=-1).tolist()
    # The 3-gram reaches two tokens past the image.
    assert differ == [False] * START + [True] * (END - START + 2) + [False] * (
        len(PROMPT) - END - 2
    )


def test_an_image_row_beside_a_text_row_decodes_as_each_alone(monkeypatch):
    """Both rows in one batch: prefill chunks with the positions of both and
    decode steps at each row's own shift give each row's tokens and
    logprobs alone."""
    model = tiny()
    s = span(model)
    text = list(range(20, 45))
    want, want_lp = greedy(model, PROMPT, [s], POSITIONS, DELTA, 6)
    index = np.tile(np.arange(len(text), dtype=np.int32), (3, 1))
    want_text, want_text_lp = greedy(model, text, [], index, 0, 6)
    both = []
    call = Qwen4ExpModel.__call__

    @functools.wraps(call)
    def recording(self, ids, *args, **kwargs):
        if ids.shape[0] == 2:
            shift = kwargs.get("rope_offset")
            both.append(
                (
                    kwargs.get("position_ids") is not None,
                    None if shift is None else sorted(shift.tolist()),
                )
            )
        return call(self, ids, *args, **kwargs)

    monkeypatch.setattr(Qwen4ExpModel, "__call__", recording)
    requests = [
        GenerationRequest(
            PROMPT,
            max_tokens=6,
            spans=(s,),
            positions=mx.array(POSITIONS),
            rope_delta=DELTA,
        ),
        GenerationRequest(text, max_tokens=6),
    ]
    # One decode step per next(), no wall clock: the text row cannot finish
    # before the image row joins it.
    with Engine(model, prefill_step_size=5, prefill_slice=5, decode_share=0) as engine:
        events = [list(st) for st in submit_together(engine, requests)]
    assert (True, None) in both and (False, sorted([DELTA, 0])) in both, both
    assert [e.token for e in events[0]] == want
    np.testing.assert_allclose([e.logprob for e in events[0]], want_lp, atol=CLOSE)
    assert [e.token for e in events[1]] == want_text
    np.testing.assert_allclose([e.logprob for e in events[1]], want_text_lp, atol=CLOSE)


def _request(model, prompt, pos, delta, s, **kwargs):
    return GenerationRequest(
        prompt,
        spans=(s,),
        positions=mx.array(pos),
        rope_delta=delta,
        max_tokens=6,
        **kwargs,
    )


def test_a_second_turn_resumes_from_the_store_and_decodes_a_cold_run():
    """The store's entry ends one token after the image: the next prompt's
    first call closes a block that began inside the image, from the
    positions the engine hands for the tokens ahead of it. The answer is
    the cold run's. Then the turn after the answer, from the answer's entry."""
    model = tiny()
    s = span(model)
    first = PROMPT[: END + 1] + [40, 41, 42, 43, 44]
    second = PROMPT[: END + 1] + [50, 51, 52, 53, 54, 55]
    pos1, delta1 = positions(START, ROWS, COLS, len(first) - END)
    pos2, delta2 = positions(START, ROWS, COLS, len(second) - END)
    with Engine(model) as cold:
        cold_events = list(cold.submit(_request(model, second, pos2, delta2, s)))
    with Engine(model) as engine:
        list(
            engine.submit(_request(model, first, pos1, delta1, s, boundaries=[END + 1]))
        )
        stream = engine.submit(_request(model, second, pos2, delta2, s))
        events = list(stream)
        assert stream.prompt_cached == END + 1
        answer = [e.token for e in events]
        third = second + answer + [33, 34]
        pos3, delta3 = positions(START, ROWS, COLS, len(third) - END)
        again = engine.submit(_request(model, third, pos3, delta3, s))
        resumed = [e.token for e in again]
        assert again.prompt_cached == len(second) + len(answer)
    assert answer == [e.token for e in cold_events]
    np.testing.assert_allclose(
        [e.logprob for e in events], [e.logprob for e in cold_events], atol=CLOSE
    )
    want, _ = greedy(model, third, [s], pos3, delta3, 6)
    assert resumed == want


def test_a_verify_block_after_an_image_trims_back_to_its_accepted_tokens():
    """A block of four tokens after an image prompt, trimmed by the two a
    verify rejects, leaves the attention layers - keys, values, the
    indexer's keys and its block keys - as feeding the two accepted tokens
    would have; the next token decodes as on that path."""
    model = tiny()
    s = span(model)
    h = embedded(model, PROMPT, [s])
    shift = mx.array([DELTA])

    def primed():
        cache = make_prompt_cache(model)
        model(
            mx.array([PROMPT]),
            cache=cache,
            input_embeddings=h,
            position_ids=mx.array(POSITIONS)[:, None],
        )
        return cache

    block, accepted = [40, 41, 42, 43], 2
    verified, fed = primed(), primed()
    model(mx.array([block]), cache=verified, rope_offset=shift)
    model(mx.array([block[:accepted]]), cache=fed, rope_offset=shift)
    for v, f in zip(verified, fed, strict=True):
        if isinstance(v, ArraysCache):
            # The recurrent layers' rollback is not this test's.
            v.cache = list(f.cache)
            continue
        assert v.is_trimmable()
        v.trim(len(block) - accepted)
        for vc, fc in zip(v.caches, f.caches, strict=True):
            assert vc.offset == fc.offset == len(PROMPT) + accepted
            for a, b in zip(vc.keys_and_values(), fc.keys_and_values(), strict=True):
                assert largest(a, b) < EQUAL, "a trimmed cache differs"
    nxt = mx.array([[44]])
    got = model(nxt, cache=verified, rope_offset=shift)
    assert largest(got, model(nxt, cache=fed, rope_offset=shift)) < CLOSE


def test_decode_steps_and_a_verify_block_write_the_keys_of_a_prefill_at_their_positions():
    """After an image prompt, single decode steps and a verify block with the
    rope offset write the key rows a prefill of the same tokens writes with
    explicit positions (index plus delta): the attention's keys and the
    indexer's block keys, each at its block's first token."""
    model = tiny()
    h = embedded(model, PROMPT, [span(model)])
    tail = list(range(40, 48))
    n, m = len(PROMPT), len(PROMPT) + len(tail)
    pos, delta = positions(START, ROWS, COLS, m - END)
    assert delta == DELTA

    def primed():
        cache = make_prompt_cache(model)
        model(
            mx.array([PROMPT]),
            cache=cache,
            input_embeddings=h,
            position_ids=mx.array(POSITIONS)[:, None],
        )
        return cache

    decoded, prefilled = primed(), primed()
    shift = mx.array([DELTA])
    for t in tail[:4]:
        model(mx.array([[t]]), cache=decoded, rope_offset=shift)
    model(mx.array([tail[4:]]), cache=decoded, rope_offset=shift)
    model(mx.array([tail]), cache=prefilled, position_ids=window(n, m, pos=pos))
    for d, p in zip(decoded, prefilled, strict=True):
        if isinstance(d, ArraysCache):
            continue
        (attention, indexer), (attention_ref, indexer_ref) = d.caches, p.caches
        assert attention.offset == indexer.offset == m
        rows = slice(n, m)
        keys, keys_ref = attention.keys[..., rows, :], attention_ref.keys[..., rows, :]
        assert largest(keys, keys_ref) < CLOSE, "attention keys"
        blocks = indexer.values[..., rows, :]
        assert largest(blocks, indexer_ref.values[..., rows, :]) < CLOSE, "block keys"


def test_an_image_row_decodes_plainly_beside_a_proposer_a_text_row_drafts():
    """Speculative decoding of an image row of this trunk is not proven:
    the row is never asked for drafts, a text row is, and the health says
    so."""
    model = tiny()
    s = span(model)
    want, _ = greedy(model, PROMPT, [s], POSITIONS, DELTA, 6)
    # Right drafts: a row that may draft would cycle on them.
    proposer = FixedDraftProposer(want[1:4])
    engine = Engine(
        model, proposer=proposer, max_draft_tokens=3, exact_verify="positions"
    )
    engine.speculator.regulator.fixed = 3
    with engine:
        before = engine.speculator.describe()
        image = engine.submit(_request(model, PROMPT, POSITIONS, DELTA, s))
        got = [e.token for e in image]
        after_image = engine.speculator.describe()
        list(engine.submit(GenerationRequest(list(range(20, 45)), max_tokens=6)))
        after_text = engine.speculator.describe()
        health = engine.health()["speculative"]
    assert got == want
    assert after_image["cycles"] == before["cycles"]
    assert after_image["drafted"] == before["drafted"]
    assert after_text["cycles"] > after_image["cycles"]
    assert health["image_rows"]["draft"] is False
    assert "not proven" in health["image_rows"]["reason"]


def test_an_image_row_gets_no_copy_from_the_lookup_either(monkeypatch):
    """The rule holds for any proposer: with the lookup alone, an image row
    whose own transcript repeats is never asked for a copy, a text row is,
    and the reason in /health names no proposer."""
    real = core._logits_processors
    monkeypatch.setattr(core, "_logits_processors", lambda p: [*real(p), periodic(3)])
    model = tiny()
    lookup = LookupProposer(3, 16)
    engine = Engine(
        model, proposer=lookup, max_draft_tokens=3, exact_verify="positions"
    )

    def asked():
        return lookup.matches + lookup.misses

    with engine:
        before = asked()
        image = engine.submit(_request(model, PROMPT, POSITIONS, DELTA, span(model)))
        got = [e.token for e in image]
        after_image = asked()
        list(engine.submit(GenerationRequest(stream(0, 12, 3), max_tokens=6)))
        after_text = asked()
        health = engine.health()["speculative"]
    assert got == stream(len(PROMPT), 6, 3)
    assert after_image == before
    assert after_text > after_image and lookup.drafted > 0
    assert health["image_rows"]["draft"] is False
    reason = health["image_rows"]["reason"]
    assert "not proven" in reason
    assert not any(part in reason for part in ("head", "lookup")), reason


def test_an_image_row_of_a_trunk_that_reads_no_positions_ahead_drafts():
    """The rule is this trunk's: an image row of another positioned trunk
    (Qwen3.5) cycles, and its health says it may draft."""
    model = tiny_qwen35()
    assert image_capabilities(model)["position_ids"] and not positions_before(model)
    _, _, embed = trunk(model)
    s = ImageSpan(2, 6, embed(mx.array(mrope.TOKENS[2:6])), "cd" * 32)
    want, _ = mrope._reference_greedy(model, mrope.TOKENS, mrope.POSITIONS, 6)
    engine = Engine(
        model,
        proposer=FixedDraftProposer(want[1:4]),
        max_draft_tokens=3,
        exact_verify="positions",
    )
    engine.speculator.regulator.fixed = 3
    with engine:
        before = engine.speculator.describe()
        image = engine.submit(
            GenerationRequest(
                mrope.TOKENS,
                max_tokens=6,
                spans=(s,),
                positions=mx.array(mrope.POSITIONS),
                rope_delta=mrope.DELTA,
            )
        )
        got = [e.token for e in image]
        after = engine.speculator.describe()
        health = engine.health()["speculative"]
    assert got == want
    assert after["cycles"] > before["cycles"]
    assert health["image_rows"] == {"draft": True, "reason": None}


def tiny_qwen3_text():
    """A Qwen3 text model: it takes `position_ids`, and its rope parameters
    name no MRoPE section to rotate by them."""
    mx.random.seed(0)
    config = {**mrope.VL_CONFIG, "rope_scaling": None}
    model = qwen3.Model(qwen3.ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize(
    "make", [tiny_llama, tiny_qwen3_text], ids=["llama", "qwen3 text"]
)
def test_a_trunk_that_takes_no_image_positions_has_no_image_rows_field(make):
    with Engine(
        make(), proposer=FixedDraftProposer([1, 2, 3]), max_draft_tokens=3
    ) as engine:
        health = engine.health()["speculative"]
    assert health is not None and "image_rows" not in health


def test_an_image_too_near_the_prompt_end_is_refused():
    """The decode reads the key block of the prompt's last tokens at their
    index plus the delta: an image among the last four is refused, not
    rotated wrongly."""
    model = tiny()
    prompt = PROMPT[: END + 3]
    pos, delta = positions(START, ROWS, COLS, 3)
    with Engine(model) as engine:
        with pytest.raises(InvalidRequest, match="last 4 tokens"):
            engine.submit(_request(model, prompt, pos, delta, span(model)))
        prompt = PROMPT[: END + 4]
        pos, delta = positions(START, ROWS, COLS, 4)
        assert list(engine.submit(_request(model, prompt, pos, delta, span(model))))

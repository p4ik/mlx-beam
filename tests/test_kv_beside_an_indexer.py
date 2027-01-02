"""Quantized keys and values beside an indexer (Qwen4, MiniMax M3): the attention's part
of the cache is packed, the indexer's stays at model precision. The measure: the model
computes as from a full-precision cache whose keys and values went through the bits once,
whatever rows come and go, are taken back, or return from the prompt cache."""

import functools
from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.generate import BatchGenerator, _merge_caches
from mlx_beam._vendor.mlx_lm.layers import attention
from mlx_beam._vendor.mlx_lm.models import minimax_m3_vl
from mlx_beam._vendor.mlx_lm.models.cache import (
    CacheList,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_beam._vendor.mlx_lm.models.qwen4_exp import layers
from mlx_beam.engine import Engine, GenerationRequest, KVPolicy
from mlx_beam.engine.kv import (
    for_prefill,
    for_store,
    keeps_codes,
    kv_exceptions,
    make_request_cache,
)
from mlx_beam.engine.kv_batch import BatchQuantizedKVCache, MergeableQuantizedKVCache
from mlx_beam.engine.speculative import arm, take_back
from mlx_beam.engine.trace import check_caches
from mlx_beam.mlx_kernels import fused_quant_sdpa
from tests import test_model_classes_text as text_classes
from tests.test_engine import persistent, persistent_engine, wait_loaded
from tests.test_model_classes import SYSTEM, A, B
from tests.test_qwen4_moe import METAL, MOE, exact_model, tiny
from tests.test_qwen4_mtp import PLANS, proposer_of
from tests.test_speculative import (
    OracleProposer,
    cycles_at,
    run_speculative,
    submit_together,
    tokens_of,
)

# Past the indexer's budget of 8, so the attention picks its keys.
LONG, SHORT = SYSTEM + A, SYSTEM[:13] + B
POLICY = KVPolicy(bits=8, group_size=32)
ATTENTION = 3  # The layer with attention.


def as_decoded(caches):
    return [c.quantized() if hasattr(c, "quantized") else c for c in caches]


def unpack(part, cache):
    """Keys or values of a quantized cache as arrays, as MLX unpacks them."""
    whole = [mx.contiguous(a) for a in part]
    return mx.dequantize(*whole, group_size=cache.group_size, bits=cache.bits)


@pytest.fixture
def at_full_precision(monkeypatch):
    """A switch: from then on the attention of Qwen4 gets the values that the packed
    cache stands for, and runs as without --kv-bits."""
    of_arrays = layers.Attention._attend

    def attend(self, q, k, v, rows, mask, positions, cache):
        if not isinstance(k, mx.array):
            packed = cache[0]
            k, v = unpack(k, packed), unpack(v, packed)
            keys, values = (unpack(x, packed) for x in (packed.keys, packed.values))
            cache = (SimpleNamespace(keys=keys, values=values), cache[1])
        return of_arrays(self, q, k, v, rows, mask, positions, cache)

    return lambda: monkeypatch.setattr(layers.Attention, "_attend", attend)


def same(got, want) -> bool:
    return len(got) == len(want) > 0 and all(
        mx.array_equal(g, w).item() for g, w in zip(got, want, strict=True)
    )


def rows_that_come_and_go(model, policy):
    """The log probabilities of a short and a long prompt side by side. The short one
    is cancelled while it writes, and goes on behind what it left."""
    gen = BatchGenerator(
        model, max_tokens=10, stop_tokens=[], prefill_slice=4, decode_share=0
    )
    short, _ = gen.insert(
        [SHORT, LONG], caches=[make_request_cache(model, policy) for _ in range(2)]
    )
    seen, left = [], None
    for _ in range(40):
        if left is None and sum(uid == short for uid, _ in seen) == 3:
            left, tokens = gen.remove([short], return_prompt_caches=True)[short]
            stored = for_prefill(for_store(left), policy)
            gen.insert([[7, 5, 3, 9, 2]], caches=[stored], all_tokens=[list(tokens)])
        seen += [(r.uid, r.logprobs) for r in gen.next()[1]]
    gen.close()
    assert sorted(Counter(uid for uid, _ in seen).values()) == [3, 10, 10]
    return [logprobs for _, logprobs in seen]


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("prefill", ["exact", "quantized"])
def test_rows_read_the_values_that_their_codes_stand_for(
    prefill, bits, at_full_precision
):
    model = tiny()
    policy = KVPolicy(bits=bits, group_size=32, prefill=prefill)
    packed = rows_that_come_and_go(model, policy)
    at_full_precision()
    assert same(packed, rows_that_come_and_go(model, policy))


@pytest.mark.parametrize("width", [1, 3, 5])
def test_no_more_rows_are_unpacked_than_the_queries_pick(
    width, monkeypatch, at_full_precision
):
    """Each query picks up to 12 of the 48 tokens, five together more than there are."""
    model, rows = tiny(), []
    # The kernel for blocks asks for no least context; without Metal there is one.
    monkeypatch.setattr(layers.Attention, "_min_context", lambda *_: 0)

    def unpacked(part, head_dim, stock=layers.unpacked):
        rows.append(part[0].shape[2])
        return stock(part, head_dim)

    monkeypatch.setattr(layers, "unpacked", unpacked)
    tokens = mx.array([[3 + (i * 7) % 50 for i in range(48)]])

    def block():
        caches = _merge_caches([make_request_cache(model, POLICY)])
        mx.eval(model(tokens[:, :-width], cache=caches))
        rows.clear()
        out = model(tokens[:, -width:], cache=as_decoded(caches))
        mx.eval(out)
        return out

    got, read = block(), list(rows)
    at_full_precision()
    assert read == [min(12 * width, 48)] * 2 and mx.array_equal(got, block())


@pytest.mark.parametrize("bits", [8, 4])
def test_the_handover_packs_the_attention_s_part_alone(bits):
    """Until then the prompt is computed as without bits, and the indexer's keys stay."""
    model, tokens = tiny(), mx.array([LONG])
    policy = KVPolicy(bits=bits, group_size=32)
    ours, plain = (
        _merge_caches([make_request_cache(model, p)]) for p in (policy, KVPolicy())
    )
    assert mx.array_equal(model(tokens, cache=ours), model(tokens, cache=plain))
    kv, index = as_decoded(ours)[ATTENTION].caches
    want_kv, want_index = plain[ATTENTION].caches
    assert type(kv) is BatchQuantizedKVCache and type(index) is type(want_index)
    for got, want in zip(
        (kv.keys, kv.values), (want_kv.keys, want_kv.values), strict=True
    ):
        assert same(got, mx.quantize(want, group_size=32, bits=bits))
    assert same(index.keys_and_values(), want_index.keys_and_values())


@pytest.mark.parametrize("bits", [8, 4])
def test_rejected_tokens_leave_each_row_its_own_codes(bits):
    """Two rows of unequal length verify a block of four and keep one token and three."""
    model, lengths, keep = tiny(), (13, 22), (1, 3)
    singles = []
    for n in lengths:
        cache = make_request_cache(model, KVPolicy(bits=bits, group_size=32))
        mx.eval(model(mx.array([LONG[:n]]), cache=cache))
        singles.append(for_store(cache))
    batch = _merge_caches(singles)
    _, windows = arm(batch)
    mx.eval(model(mx.array([[5, 6, 7, 8], [9, 10, 11, 12]]), cache=batch))

    def parts(row, n):
        kv, index = batch[ATTENTION].extract(row).caches
        assert kv.offset == index.offset and type(kv) is MergeableQuantizedKVCache
        return [a[:, :, :n] for a in (*kv.keys, *kv.values, index.keys, index.values)]

    written = [
        parts(row, n + k) for row, (n, k) in enumerate(zip(lengths, keep, strict=True))
    ]
    mx.eval(written)
    take_back(batch, windows, list(keep), 4)
    for row, (n, k) in enumerate(zip(lengths, keep, strict=True)):
        assert batch[ATTENTION].extract(row)[0].offset == n + k
        assert same(parts(row, n + k), written[row])


def held(engine, tokens):
    """Keys, values and index keys that the prompt cache has of a conversation."""
    entry = engine.prefix_store._trie.get(engine.model_key, tokens)
    kv, index = entry.cache[ATTENTION].caches
    assert kv.offset == index.offset == entry.length == len(tokens)
    values = [unpack(part, kv) for part in kv.keys_and_values()]
    return [*values, *index.keys_and_values()]


# Two requests that come together, and one alone.
TOGETHER = [SYSTEM[:12] + A, SYSTEM[12:24] + B]


def answers(engine, drafter=None, scripts=None):
    """The tokens of the three, and what the prompt cache has of each."""
    if scripts:
        drafter.start({p[-1]: [t] for p, t in zip(TOGETHER, scripts, strict=False)})
    requests = [GenerationRequest(p, max_tokens=20) for p in (*TOGETHER, LONG)]
    texts = [tokens_of(list(s)) for s in submit_together(engine, requests[:2])]
    if scripts:
        drafter.start(scripts[2])
    texts.append(tokens_of(list(engine.submit(requests[2]))))
    prompts = [*TOGETHER, LONG]
    return texts, [held(engine, p + t) for p, t in zip(prompts, texts, strict=True)]


def drafted(model, policy, plan, texts):
    """The same with drafts, verified in blocks; `head`: by the model's own draft head,
    random and so mostly wrong."""
    if plan == "head":
        drafter, scripts = proposer_of(model), None
        engine = Engine(model, proposer=drafter, exact_verify="off", kv_policy=policy)
    else:
        drafter, scripts = OracleProposer(PLANS[plan]), texts
        engine = run_speculative(model, drafter, exact_verify="off", kv_policy=policy)
    with engine:
        engine.speculator.regulator.fixed = 3
        before = cycles_at(engine.speculator.describe(), 2)
        out = answers(engine, drafter, scripts)
        spec = engine.speculator.describe()
    assert cycles_at(spec, 2) > before
    assert plan == "everything" or spec["accepted"] < spec["drafted"]
    return out


def apart(got, want) -> float:
    """The largest part of one token's values that differ. A block rounds apart from
    steps, which can move a code here and there; another token differs in most."""
    differs = mx.abs(got - want) > 0.05
    return differs.astype(mx.float32).mean(axis=(0, 1, 3)).max().item()


@pytest.mark.parametrize(
    "bits, prefill", [(8, "exact"), (8, "quantized"), (4, "exact")]
)
@pytest.mark.parametrize("plan", [*PLANS, "head"])
def test_drafts_leave_the_text_and_the_cache_of_plain_steps(
    plan, bits, prefill, at_full_precision
):
    model = tiny(MOE)
    policy = KVPolicy(bits=bits, group_size=32, prefill=prefill)
    with Engine(model, kv_policy=policy) as engine:
        texts, want = answers(engine)
    got_texts, got = drafted(model, policy, plan, texts)
    assert got_texts == texts
    for a, b in zip(sum(got, []), sum(want, []), strict=True):
        assert apart(a, b) < 0.25
    at_full_precision()
    _, reference = drafted(model, policy, plan, texts)
    assert same(sum(got, []), sum(reference, []))


@METAL
@pytest.mark.exactness
@pytest.mark.parametrize("width", [1, 3, 30])
def test_the_kernels_get_the_values_that_the_codes_stand_for(width, at_full_precision):
    """A step, a block that unpacks its picks, and one that unpacks the whole cache, in
    the types that the kernel for blocks takes."""
    model = exact_model(mx.bfloat16)
    tokens = mx.array([[3 + (i * 7) % 50 for i in range(48)]])

    def block():
        caches = _merge_caches([make_request_cache(model, KVPolicy(bits=8))])
        mx.eval(model(tokens[:, :-width], cache=caches))
        out = model(tokens[:, -width:], cache=as_decoded(caches))
        mx.eval(out)
        return out

    got = block()
    at_full_precision()
    assert mx.array_equal(got, block())


# The prefill too, for it says what the entries were computed from.
BITS = {
    "off": KVPolicy(),
    "8": POLICY,
    "8, prefill quantized": KVPolicy(bits=8, group_size=32, prefill="quantized"),
    "4": KVPolicy(bits=4, group_size=32),
}


def turn(engine, tokens):
    """The events of an answer, and how many tokens the prompt cache had."""
    stream = engine.submit(GenerationRequest(tokens, max_tokens=8, top_logprobs=64))
    events = [(e.token, e.top_logprobs) for e in stream]
    return events, stream.prompt_cached


@functools.cache
def conversation(bits):
    """The tokens up to the second turn, and its answer without a restart."""
    with Engine(tiny(), kv_policy=BITS[bits]) as engine:
        first, _ = turn(engine, LONG)
        tokens = [*LONG, *(token for token, _ in first), *B]
        return tokens, turn(engine, tokens)


@pytest.mark.parametrize("saved", BITS)
@pytest.mark.parametrize("asked", BITS)
def test_the_store_on_disk_gives_back_what_was_written_with_the_same_bits(
    saved, asked, tmp_path
):
    """A conversation goes on after a restart as without one. Entries of other bits are
    no hit: the prompt is read from its start."""
    tokens, want = conversation(saved)
    if saved != asked:
        with Engine(tiny(), kv_policy=BITS[asked]) as engine:
            want = turn(engine, tokens)
    with persistent_engine(tiny(), tmp_path, kv_policy=BITS[saved]) as engine:
        wait_loaded(engine)
        turn(engine, LONG)
    assert persistent(engine)["saved_entries"] == 1
    with persistent_engine(tiny(), tmp_path, kv_policy=BITS[asked]) as engine:
        wait_loaded(engine)
        assert persistent(engine)["loaded_entries"] == (saved == asked)
        got = turn(engine, tokens)
    assert got == want
    assert got[1] == (len(tokens) - len(B) if saved == asked else 0)


def test_a_restored_prompt_says_that_it_holds_codes_too():
    """The valve gives that memory back where a prompt finds no room."""
    model = tiny()
    cache = make_request_cache(model, POLICY)
    mx.eval(model(mx.array([LONG]), cache=cache))
    fresh, restored = cache, for_prefill(for_store(cache), POLICY)
    assert not keeps_codes(_merge_caches([fresh]))
    assert keeps_codes(_merge_caches([restored]))


def test_health_names_the_part_with_the_bits():
    with Engine(tiny(), kv_policy=POLICY) as engine:
        kv = engine.health()["kv"]
    assert kv["applied"][ATTENTION] == {
        "type": "CacheList",
        "bits": 8,
        "group_size": 32,
        "prefill": "exact",
        "parts": ["DeferredQuantizedKVCache", "KVCache"],
    }
    assert kv["quantizable_layers"] == 1
    assert [e["layer"] for e in kv["exceptions"]] == [0, 1, 2]


def test_the_start_finds_an_attention_that_cannot_read_its_packed_part(monkeypatch):
    """Before the weights are loaded."""

    def attend(self, q, k, *others):
        return q + k.sum()

    monkeypatch.setattr(layers.Attention, "_attend", attend)
    assert check_caches(tiny(), KVPolicy(), drafts=False)
    with pytest.raises(ValueError, match="cannot read a quantized KV cache"):
        check_caches(tiny(), POLICY, drafts=False)


@pytest.mark.parametrize(
    "lacks, reason",
    [
        ("word", "CacheList cache"),
        ("plain part", "sliding window"),
        ("sinks", "attention sinks"),
    ],
)
def test_a_part_that_cannot_be_packed_is_refused_with_the_reason(
    lacks, reason, monkeypatch
):
    """An attention that says nothing of its parts, one whose keys and values stand in a
    window, and one with sinks."""
    model = tiny()
    if lacks == "word":
        monkeypatch.setattr(layers.Attention, "kv_part", None)
    elif lacks == "plain part":
        caches = make_prompt_cache(model)
        caches[ATTENTION] = CacheList(RotatingKVCache(8), KVCache())
        monkeypatch.setattr(type(model), "make_cache", lambda _: list(caches))
    else:
        model.layers[ATTENTION].self_attn.sinks = mx.zeros((1,))
    assert {"layer": ATTENTION, "reason": reason} in kv_exceptions(model)
    with pytest.raises(ValueError, match=reason):
        make_request_cache(model, KVPolicy(layers={ATTENTION: 8}, group_size=32))


# -- MiniMax M3: a mask for each head over all keys ----------------------------


class OnceThroughTheBits(KVCache):
    """The values that 8 bits leave, of each token as it comes, or of all at `settle`."""

    at_once, settled = True, 0

    def update_and_fetch(self, keys, values):
        fetched = super().update_and_fetch(keys, values)
        return self.settle() if self.at_once else fetched

    def settle(self):
        new = slice(self.settled, self.offset)
        for x in (self.keys, self.values) if self.settled < self.offset else ():
            codes = mx.quantize(mx.contiguous(x[:, :, new]), group_size=32, bits=8)
            x[:, :, new] = mx.dequantize(*codes, group_size=32, bits=8)
        self.settled = self.offset
        return self.keys_and_values()


def tiny_m3():
    """The layer with the indexer alone: behind another one its keys and values are
    rounded otherwise in each way to compute them, and a code can be the next one."""
    one = {
        "num_hidden_layers": 1,
        "mlp_layer_types": ["sparse"],
        "layer_types": ["minimax_m3_sparse"],
    }
    config = text_classes.TEXT["minimax_m3_vl"][1]
    config = dict(config, text_config=dict(config["text_config"], head_dim=32, **one))
    mx.random.seed(0)
    model = minimax_m3_vl.Model(minimax_m3_vl.ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    return model.eval()


def once_through_the_bits(model):
    caches = make_prompt_cache(model)
    for c in caches:
        c.caches = (OnceThroughTheBits(), *c.caches[1:])
    return caches


def test_minimax_m3_reads_packed_keys_where_its_indexer_drops_blocks():
    """Past two blocks of four tokens each query head has a mask of its own."""
    model, reference = tiny_m3(), once_through_the_bits(tiny_m3())
    packed = make_request_cache(model, BITS["8, prefill quantized"])
    tokens = mx.array([LONG])
    for a, b in ((0, 15), (15, 19), (19, 20), (20, 21)):
        got = model(tokens[:, a:b], cache=packed)
        want = model(tokens[:, a:b], cache=reference)
        assert mx.allclose(got, want, atol=1e-5, rtol=1e-4)
    assert all(type(c[0]) is MergeableQuantizedKVCache for c in packed)


@pytest.mark.parametrize("prefill", ["exact", "quantized"])
def test_minimax_m3_goes_on_from_the_prompt_cache(prefill):
    """Two turns through the engine, each as from the values that the codes stand for."""
    model, reference = tiny_m3(), once_through_the_bits(tiny_m3())
    kv = [c[0] for c in reference]

    def greedy(new):
        for c in kv:
            c.at_once = prefill == "quantized"
        model(mx.array([new[:-1]]), cache=reference)
        for c in kv:
            c.settle()
            c.at_once = True
        tokens = [new[-1]]
        for _ in range(6):
            logits = model(mx.array([tokens[-1:]]), cache=reference)
            tokens.append(mx.argmax(logits[0, -1]).item())
        model(mx.array([tokens[-1:]]), cache=reference)
        return tokens[1:]

    policy = KVPolicy(bits=8, group_size=32, prefill=prefill)
    with Engine(model, kv_policy=policy) as engine:
        prompt = []
        for new in (LONG, B):
            stream = engine.submit(GenerationRequest(prompt + new, max_tokens=6))
            answer = tokens_of(list(stream))
            assert stream.prompt_cached == len(prompt) and answer == greedy(new)
            prompt += new + answer


TILED = fused_quant_sdpa.fused_quantized_scaled_dot_product_attention


@pytest.mark.parametrize("masks", [1, 2, 8])
@pytest.mark.parametrize(
    "attend",
    [
        attention.quantized_scaled_dot_product_attention,
        TILED,
        functools.partial(TILED, n_chunk=16),
    ],
    ids=["stock", "one tile", "three tiles"],
)
def test_a_quantized_attention_takes_one_mask_or_one_for_each_head(attend, masks):
    """For all heads, for those of each kv head, and for each query head."""
    mx.random.seed(0)
    q = mx.random.normal((2, 8, 5, 32))
    k, v = (mx.random.normal((2, 2, 40, 32)) for _ in range(2))
    packed = [mx.quantize(x, group_size=32, bits=8) for x in (k, v)]
    k, v = (mx.dequantize(*x, group_size=32, bits=8) for x in packed)
    mask = mx.random.uniform(shape=(2, masks, 5, 40)) < 0.5
    of_heads = mx.repeat(mask, 8 // masks, axis=1)
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.2, mask=of_heads)
    got = attend(mx.array(q), *packed, scale=0.2, mask=mask, group_size=32, bits=8)
    assert mx.allclose(got, want, atol=1e-5, rtol=1e-4)


def test_hidden_tiles_add_nothing_in_float16():
    """Their values, all added up, are more than the type holds. One query sees the keys
    of the last tile, one sees none."""
    mx.random.seed(0)
    q = mx.random.normal((1, 8, 2, 32)).astype(mx.float16)
    k, v = (mx.random.normal((1, 2, 1100, 32)) for _ in range(2))
    packed = [mx.quantize(x.astype(mx.float16), 32, 8) for x in (k, 200 + v)]
    mask = mx.stack([mx.arange(1100) >= 1030, mx.zeros(1100, mx.bool_)])
    out = TILED(mx.array(q), *packed, 0.2, mask[None, None], group_size=32, bits=8)
    k, v = (mx.dequantize(*x, group_size=32, bits=8)[:, :, 1030:] for x in packed)
    q, k, v = (x.astype(mx.float32) for x in (q, k, v))
    want = mx.fast.scaled_dot_product_attention(q[:, :, :1], k, v, scale=0.2, mask=None)
    assert mx.allclose(out[:, :, :1], want, rtol=5e-3)
    assert mx.array_equal(out[:, :, 1:], mx.zeros((1, 8, 1, 32)))

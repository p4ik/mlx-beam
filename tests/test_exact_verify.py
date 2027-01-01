"""`--exact-verify on` keeps its promise wherever drafts are verified: every product of
a block is the one of a step, in experts, routers and tied embeddings; a model with
another product does not start; two engines do not switch each other; a batch that no
engine binds decodes plainly where it must; and what a fast verify left on the disk is
not taken over."""

import threading
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_beam._vendor.mlx_lm.generate import BatchGenerator
from mlx_beam._vendor.mlx_lm.layers import attention, moe
from mlx_beam._vendor.mlx_lm.models import (
    deepseek_v41,
    glm4_moe,
    minimax_m3_vl,
    muse_spark,
)
from mlx_beam._vendor.mlx_lm.models.cache import (
    CacheList,
    KVCache,
    RotatingKVCache,
)
from mlx_beam.engine import (
    Engine,
    EngineDead,
    GenerationRequest,
    KVPolicy,
    exact,
)
from mlx_beam.engine.lookup import LookupProposer
from mlx_beam.engine.prefix import PrefixStore, before_the_fast_verify
from mlx_beam.engine.speculative import (
    SpeculativeGenerationBatch,
    Speculator,
    width_check,
)
from mlx_beam.mlx_kernels.fused import AS_SINGLE_TOKENS
from tests import test_model_classes_text as text_class
from tests.test_engine import IDENTITY, persistent, tiny_llama, wait_loaded
from tests.test_model_classes import A, B, collect
from tests.test_model_classes import tiny as tiny_class
from tests.test_qwen4_moe import MOE, packed, packing, tiny
from tests.test_speculative import (
    OracleProposer,
    plain_transcript,
    run_speculative,
)

ON_GPU = mx.default_device() == mx.gpu and mx.metal.is_available()
EXACT_ON_METAL = [
    pytest.mark.exactness,
    pytest.mark.skipif(not ON_GPU, reason="Metal kernels only"),
]
WIDTH, EXPERTS, PICKS = 512, 16, 8


def experts(kind: type, packing: dict | None) -> nn.Module:
    mx.random.seed(3)
    layer = kind(WIDTH, WIDTH, EXPERTS)
    if packing is not None:
        nn.quantize(layer, **packing)
    mx.eval(layer.parameters())
    return layer


def block_of(count: int, *, flat: bool = False) -> tuple[mx.array, mx.array]:
    """`count` tokens and the experts that each picks; `flat`: the tokens as rows."""
    mx.random.seed(5)
    x = mx.random.normal((1, count, WIDTH))
    picks = mx.argsort(mx.random.normal((1, count, EXPERTS)))[..., :PICKS]
    return (x[0], picks[0]) if flat else (x, picks)


def one_by_one(call, *blocks: mx.array) -> mx.array:
    axis = blocks[0].ndim - 2
    count = blocks[0].shape[axis]
    steps = zip(*(mx.split(b, count, axis) for b in blocks), strict=True)
    return mx.concatenate([call(*step) for step in steps], axis)


PACKINGS = {
    "not packed": None,
    "4 bit": dict(bits=4, group_size=64),
    "mxfp4": dict(bits=4, group_size=32, mode="mxfp4"),
    "nvfp4": dict(bits=4, group_size=16, mode="nvfp4"),
}


@pytest.mark.parametrize("flat", [False, True], ids=["in a batch", "as rows"])
@pytest.mark.parametrize("kind", [moe.SwitchGLU, moe.SwitchMLP])
@pytest.mark.parametrize("name", PACKINGS)
def test_the_experts_of_an_exact_block_take_no_tokens_together(
    name, kind, flat, monkeypatch
):
    """From 64 picks on a call sorts its tokens by expert, and MLX adds them up with
    another kernel; a step of one token never does."""
    layer, (x, picks) = experts(kind, PACKINGS[name]), block_of(9, flat=flat)
    sorted_calls, sort = [], moe._gather_sort
    monkeypatch.setattr(
        moe, "_gather_sort", lambda *a: sorted_calls.append(1) or sort(*a)
    )
    mx.eval(layer(x, picks))
    assert sorted_calls == [1]
    exact.install(layer)
    with exact.exact_forward():
        block = layer(x, picks)
    assert sorted_calls == [1]
    assert block.shape == (*x.shape[:-1], PICKS, WIDTH)


def test_experts_of_a_family_s_own_class_are_taken_one_token_at_a_time():
    class Named(moe.SwitchGLU):
        pass

    layer = experts(Named, None)
    assert exact.install(layer)[0] is layer
    assert exact.counts(layer)["switch"] == 1 and exact.modules_gap(layer) is None


@pytest.mark.parametrize("flat", [False, True], ids=["in a batch", "as rows"])
@pytest.mark.parametrize("count", [2, 9, 17])
@pytest.mark.parametrize("kind", [moe.SwitchGLU, moe.SwitchMLP])
@pytest.mark.parametrize("name", PACKINGS)
class TestExperts:
    pytestmark = EXACT_ON_METAL

    def test_an_exact_block_has_the_bytes_of_its_tokens(self, name, kind, count, flat):
        layer, blocks = experts(kind, PACKINGS[name]), block_of(count, flat=flat)
        singles = one_by_one(layer, *blocks)
        exact.install(layer)
        with exact.exact_forward():
            assert mx.array_equal(layer(*blocks), singles)


def product(name: str) -> tuple[nn.Module, str]:
    """A module that multiplies by weights of its own, and the method that does."""
    if name == "embedding":
        return nn.Embedding(4096, WIDTH), "as_linear"
    if name == "packed embedding":
        return nn.QuantizedEmbedding(4096, WIDTH, 64, 8), "as_linear"
    if name == "router":
        args = glm4_moe.ModelArgs.__new__(glm4_moe.ModelArgs)
        vars(args).update(
            num_experts_per_tok=8,
            norm_topk_prob=True,
            n_routed_experts=64,
            routed_scaling_factor=1.0,
            n_group=1,
            topk_group=1,
            hidden_size=WIDTH,
            topk_method="noaux_tc",
        )
        module = glm4_moe.layers.MoEGate(args)
    else:
        module = muse_spark.layers.MoEGate(WIDTH, 64)
    mx.random.seed(7)
    module.weight = mx.random.normal(module.weight.shape)
    return module, "__call__"


PRODUCTS = ["embedding", "packed embedding", "router", "router without a choice"]


def arrays(out) -> list[mx.array]:
    return list(out) if isinstance(out, tuple) else [out]


@pytest.mark.parametrize("name", PRODUCTS)
def test_every_product_of_an_exact_block_is_the_one_of_a_step(name, monkeypatch):
    module, method = product(name)
    stock, seen = type(module), []
    real = getattr(stock, method)

    def watched(self, x):
        seen.append(x.shape)
        return real(self, x)

    monkeypatch.setattr(stock, method, watched)
    monkeypatch.setattr(exact, "_EXACT", dict(exact._EXACT))
    exact._EXACT.pop(stock, None)
    swapped = exact.install(module)
    assert swapped == [module] and isinstance(module, stock)
    x = block_of(5)[0]
    with exact.exact_forward():
        out = arrays(getattr(module, method)(x))
    assert seen == [(1, 1, WIDTH)] * 5
    assert all(part.shape[:2] == (1, 5) for part in out)
    exact.uninstall(swapped)
    assert type(module) is stock


@pytest.mark.parametrize("count", [2, 4, 17])
@pytest.mark.parametrize("name", PRODUCTS)
class TestProducts:
    pytestmark = EXACT_ON_METAL

    def test_an_exact_block_has_the_bytes_of_its_tokens(self, name, count):
        module, method = product(name)
        x = block_of(count)[0]
        steps = [arrays(getattr(module, method)(t)) for t in mx.split(x, count, 1)]
        exact.install(module)
        with exact.exact_forward():
            whole = arrays(getattr(module, method)(x))
        for part, singles in zip(whole, zip(*steps, strict=True), strict=True):
            assert mx.array_equal(part, mx.concatenate(list(singles), axis=1))


def tied_llama(bits: int | None) -> nn.Module:
    model = tiny_llama()
    assert model.args.tie_word_embeddings
    if bits is not None:
        nn.quantize(model, group_size=32, bits=bits)
        mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("bits", [None, 4, 8])
@pytest.mark.parametrize("width", [2, 4, 17])
class TestTiedEmbeddings:
    pytestmark = EXACT_ON_METAL

    def test_an_exact_verify_gives_the_logits_of_single_steps(self, width, bits):
        model = tied_llama(bits)
        exact.install(model)
        prompt = [3 + (i * 7) % 50 for i in range(9)]
        found = width_check(model, KVPolicy(), prompt, width, exact=True)
        assert found["block_equals_positions"], found


@pytest.mark.parametrize("masked", [False, True], ids=["causal", "a mask"])
@pytest.mark.parametrize("quantized", [False, True], ids=["plain", "quantized"])
def test_each_query_of_an_exact_block_is_attended_over_the_keys_of_its_step(
    masked, quantized, monkeypatch
):
    seen, real = [], attention.scaled_dot_product_attention

    def watched(queries, keys, values, cache, scale, mask, sinks=None):
        count = {k.shape[2] for k in (keys if quantized else (keys,))}
        hides = None if mask is None else mask.shape[2:]
        seen.append((queries.shape[2], *count, hides))
        return real(queries, keys, values, cache, scale, mask, sinks)

    queries, keys = mx.ones((1, 2, 3, 32)), mx.ones((1, 2, 10, 32))
    mask = attention.create_causal_mask(3, 7) if masked else "causal"
    if masked:
        mask = mask[None, None]
    if quantized:
        keys = mx.quantize(keys, group_size=32, bits=8)
    monkeypatch.setattr(attention, "scaled_dot_product_attention", watched)
    with exact.exact_forward():
        out = real(queries, keys, keys, None, 1.0, mask)
    assert out.shape == (1, 2, 3, 32)
    steps = [(1, n, (1, n) if masked else None) for n in (8, 9, 10)]
    assert seen == steps


@pytest.mark.parametrize("kv_bits", [None, 8])
@pytest.mark.parametrize("before, width", [(1018, 9), (1021, 4), (1023, 2), (4092, 9)])
class TestManyKeys:
    """MLX sums over 1,024 keys and more in another way than over fewer."""

    pytestmark = EXACT_ON_METAL

    def test_an_exact_verify_crosses_a_number_of_keys_as_single_steps_do(
        self, before, width, kv_bits
    ):
        model = tiny_llama()
        model.set_dtype(mx.bfloat16)
        exact.install(model)
        policy = KVPolicy() if kv_bits is None else KVPolicy(bits=8, group_size=32)
        prompt = [3 + (i * 7) % 50 for i in range(before)]
        found = width_check(model, policy, prompt, width, exact=True)
        assert found["block_equals_positions"], found


class Mixing(nn.Module):
    """Weights that no step-by-step class can stand for."""

    def __init__(self):
        super().__init__()
        self.weight = mx.zeros((2, 4, 4))


class Unasked(nn.Module):
    """Weights that another module multiplies by, past this one's call."""

    def __init__(self):
        super().__init__()
        self.weight = mx.zeros((4, 4))


def test_an_input_that_a_layer_keeps_is_no_weight():
    layer = nn.RMSNorm(4)
    layer._kept = mx.zeros((1, 3, 4))
    assert exact.modules_gap(layer) is None


@pytest.mark.parametrize("part", [Mixing, Unasked])
def test_a_model_with_a_product_that_is_not_reached_does_not_start(part):
    model = tiny_llama()
    model.model.layers[0].mlp.extra = part()
    engine = Engine(model, proposer=LookupProposer(), exact_verify="on")
    with pytest.raises(EngineDead, match=rf"layers\.0\.mlp\.extra \({part.__name__}\)"):
        engine.start()
    # The fast verify takes it, and a batch that no engine binds asks the same.
    with Engine(model, proposer=LookupProposer(), exact_verify="off") as fast:
        assert fast.alive
    bound = SpeculativeGenerationBatch.bound(engine.speculator)
    with pytest.raises(RuntimeError, match="--exact-verify on: .*mlp.extra"):
        bound.empty(model, None)


@pytest.mark.parametrize(
    "name, reason",
    [("gpt_oss", "sliding window"), ("granitemoehybrid", r"layers\.3\.mamba .*closed")],
)
def test_a_model_whose_block_takes_its_states_in_another_way_does_not_start(
    name, reason
):
    model = tiny_class(name)
    engine = Engine(model, proposer=LookupProposer(), exact_verify="on")
    with pytest.raises(EngineDead, match=reason):
        engine.start()
    with Engine(model, proposer=LookupProposer(), exact_verify="auto") as fast:
        assert fast.alive


def test_an_attention_of_its_own_is_told_by_the_configuration_alone():
    """So that the start stops before the weights are fetched."""
    minimax = minimax_m3_vl.ModelArgs.from_dict(text_class.MINIMAX_M3_VL)
    deepseek = deepseek_v41.ModelArgs.from_dict(text_class.DEEPSEEK_V41)
    for args in (minimax, deepseek):
        assert "sparse path" in exact.kernels_gap(args)
    assert exact.kernels_gap(SimpleNamespace(attn_logit_softcapping=None)) is None
    assert "caps" in exact.kernels_gap(SimpleNamespace(attn_logit_softcapping=50.0))


def test_a_window_inside_a_list_of_caches_is_found():
    model = tiny_llama()
    assert exact.states_gap(model) is None
    window = CacheList(KVCache(), RotatingKVCache(max_size=8))
    model.make_cache = lambda: [KVCache(), window]
    assert "sliding window" in exact.states_gap(model)


def test_overlapping_exact_forwards_do_not_switch_each_other():
    """One thread fails inside its exact forward while another is inside its own: that
    one stays exact to its end, and nothing stays switched on."""
    both_inside, first_is_out = threading.Barrier(2, timeout=30), threading.Event()
    seen = {}

    def first():
        try:
            with exact.exact_forward():
                both_inside.wait()
                raise RuntimeError("a forward that this test breaks")
        except RuntimeError:
            seen["first, after its failure"] = AS_SINGLE_TOKENS.get()
        finally:
            first_is_out.set()

    def second():
        with exact.exact_forward():
            both_inside.wait()
            assert first_is_out.wait(30)
            seen["second, inside"] = AS_SINGLE_TOKENS.get()
        seen["second, after"] = AS_SINGLE_TOKENS.get()

    def beside():
        seen["a third thread"] = AS_SINGLE_TOKENS.get()

    threads = [threading.Thread(target=f) for f in (first, second)]
    for thread in threads:
        thread.start()
    both = threading.Thread(target=beside)
    both.start()
    for thread in (*threads, both):
        thread.join(30)
    assert seen == {
        "first, after its failure": False,
        "second, inside": True,
        "second, after": False,
        "a third thread": False,
    }
    assert AS_SINGLE_TOKENS.get() is False


def qwen4() -> nn.Module:
    """A tiny Qwen4 MoE, packed as the converted checkpoints are."""
    return packed(tiny(MOE), class_predicate=packing)


def test_a_batch_that_no_engine_binds_takes_no_second_row():
    """The engine runs one request at a time; nothing else may join two."""
    model = qwen4()
    exact.install(model)
    oracle = OracleProposer(lambda call: 3)
    spec = Speculator(oracle, oracle.depth, lambda uid, n: True)
    spec.mode, spec.regulator.fixed = "kernels", 3
    batch = SpeculativeGenerationBatch.bound(spec)
    gen = BatchGenerator(model, stop_tokens=[], generation_batch=batch)
    gen.insert([A, B[: len(A)]], max_tokens=[6, 6])
    with pytest.raises(RuntimeError, match="a batch of one row at most"):
        for _ in range(32):
            gen.next()


def test_a_request_that_comes_during_an_answer_waits_for_its_end():
    """Both have drafts from their first token to their last, and the tokens that they
    get alone."""
    model = qwen4()
    requests = [
        GenerationRequest(A, max_tokens=60),
        GenerationRequest(B[: len(A)], max_tokens=8),
    ]
    alone = [plain_transcript(model, r.tokens, r.max_tokens) for r in requests]
    is_inside, goes_on, order = threading.Event(), threading.Event(), []

    def plan(call):
        if call == 4:  # in the middle of the first answer
            is_inside.set()
            assert goes_on.wait(60)
        return [3, 0, 2, 1][call % 4]

    oracle = OracleProposer(plan)
    engine = run_speculative(model, oracle, exact_verify="on")
    with engine:
        engine.speculator.regulator.fixed = 3
        oracle.start({A[-1]: [alone[0]], B[len(A) - 1]: [alone[1]]})
        oracle.calls = 0
        oracle.asked.clear()
        first = engine.submit(requests[0])
        assert is_inside.wait(60)
        second = engine.submit(requests[1])
        goes_on.set()
        out = [collect(first), collect(second)]
        order += oracle.asked
        widths = engine.speculator.describe()["by_width"]
    assert out == alone and not oracle.diverged
    # Every draft of the first before one of the second.
    assert order == sorted(order) and len(set(order)) == 2
    assert set(widths) == {1}


# -- what a fast verify left on the disk --------------------------------------

SYSTEM_BLOCK = list(range(2, 14))
QUESTION, NEXT = [20, 21, 22, 23], [30, 31, 32, 33]
FIRST = SYSTEM_BLOCK + QUESTION


def turn(engine, prompt: list[int], boundaries: list[int]) -> tuple[list[int], int]:
    """The answer and how many tokens of the prompt the cache covered."""
    request = GenerationRequest(
        prompt,
        max_tokens=12,
        boundaries=boundaries,
        system_end=len(SYSTEM_BLOCK),
        resume_at=boundaries[-1],
    )
    stream = engine.submit(request)
    return collect(stream), stream.prompt_cached


def served(
    model, folder, verify: str, prompts: list[tuple], drafts: bool = True
) -> list[tuple]:
    """A run of the server over the store in `folder`: its turns."""
    store = dict(prompt_cache_dir=str(folder), cache_identity=IDENTITY)
    if not drafts:
        engine = Engine(model, exact_verify=verify, **store)
    else:
        scripts = {p[-1]: [plain_transcript(model, p, 12)] for p, _ in prompts}
        oracle = OracleProposer(lambda call: [3, 1, 0][call % 3])
        engine = run_speculative(model, oracle, exact_verify=verify, **store)
    with engine:
        wait_loaded(engine)
        if drafts:
            engine.speculator.regulator.fixed = 3
            oracle.start(scripts)
            cycles = engine.speculator.cycles
        loaded = persistent(engine)["loaded_entries"]
        turns = [turn(engine, *p) for p in prompts]
        if drafts:
            assert engine.speculator.cycles > cycles
    return [*turns, loaded]


MODELS = {"attention alone": tiny_llama, "recurrent layers": qwen4}
OPENING = (FIRST, [len(SYSTEM_BLOCK), len(FIRST) - 1])


def follow_up(answer: list[int]) -> tuple[list[int], list[int]]:
    prompt = FIRST + answer + NEXT
    return prompt, [len(SYSTEM_BLOCK), len(FIRST) - 1, len(prompt) - 1]


@pytest.mark.parametrize("drafts", [True, False], ids=["drafts", "no drafts"])
@pytest.mark.parametrize("name", MODELS)
def test_the_exact_verify_takes_no_state_of_a_fast_one_from_the_disk(
    name, drafts, tmp_path
):
    """The prompt was read before the first draft: it stays, the answer goes."""
    model = MODELS[name]()
    (answer, _), _ = served(model, tmp_path, "auto", [OPENING])
    second = follow_up(answer)
    (_, covered), loaded = served(model, tmp_path, "on", [second], drafts)
    assert loaded >= 1
    assert len(SYSTEM_BLOCK) <= covered <= len(FIRST)


@pytest.mark.parametrize("before", [None, "on"], ids=["no drafts", "exact"])
@pytest.mark.parametrize("name", MODELS)
def test_the_exact_verify_takes_every_other_state_whole(name, before, tmp_path):
    model = MODELS[name]()
    opening = before or "off", [OPENING], before is not None
    (answer, _), _ = served(model, tmp_path, *opening)
    (_, covered), _ = served(model, tmp_path, "on", [follow_up(answer)])
    # All but the last token of the answer was read.
    assert covered >= len(FIRST + answer) - 1


@pytest.mark.parametrize("after", [None, "auto"], ids=["no drafts", "fast"])
def test_another_run_takes_the_states_of_a_fast_verify_and_hands_them_on(
    after, tmp_path
):
    """What a run without drafts adds to such an entry does not make it exact."""
    model = qwen4()
    (answer, _), _ = served(model, tmp_path, "auto", [OPENING])
    second = follow_up(answer)
    again = after or "off", [second], after is not None
    (more, covered), _ = served(model, tmp_path, *again)
    assert covered >= len(FIRST + answer) - 1
    prompt = second[0] + more + QUESTION
    third = prompt, [*second[1], len(prompt) - 1]
    (_, covered), _ = served(model, tmp_path, "on", [third])
    assert covered <= len(FIRST)


def kv_entry(store: PrefixStore, tokens: list[int], fast_from: int | None) -> None:
    from tests.test_prefix import kv_of

    store.insert("m", tokens, kv_of(len(tokens)), fast_from=fast_from)


@pytest.mark.parametrize(
    "fast_from, kept", [(None, 10), (10, 10), (6, 6), (1, 1), (0, None)]
)
def test_an_entry_is_cut_before_its_first_fast_state(fast_from, kept):
    store, tokens = PrefixStore(), list(range(10))
    kv_entry(store, tokens, fast_from)
    ((key, entry),) = store.entries()
    part = before_the_fast_verify(list(key), entry)
    if kept is None:
        assert part is None
        return
    key, entry = part
    assert key == tokens[:kept] and entry.length == kept
    assert all(c.offset == kept for c in entry.cache)


def test_a_hit_says_where_the_states_it_gives_are_of_a_fast_verify():
    store, tokens = PrefixStore(), list(range(10))
    kv_entry(store, tokens, 6)
    assert store.fetch("m", [*tokens, 11]).fast_from == 6
    assert store.fetch("m", [*tokens[:6], 11, 12]).fast_from is None

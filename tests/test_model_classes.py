"""One tiny random-weight model per architecture class the engine serves,
each pushed through the same four paths: batched decode, the KV policy, the
prefix store across a boundary, the speculative verify. A class the engine
cannot carry on one of these paths must say so at start, never die on the
first request.

The classes mirror the test-model list: attention sinks (gpt-oss), sliding
window with NoPE full layers and logit softcapping (Muse), MLA (GLM-4.7),
Mamba-2 + attention (Granite 4), plain attention behind a vision wrapper
(Mistral 3), layers that keep nothing (Nemotron NAS, Nemotron-H). Qwen3.5 (gated delta
net), Gemma 4 (KV sharing) and Llama have their own tests elsewhere.
"""

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.generate import BatchGenerator
from mlx_beam._vendor.mlx_lm.models import (
    glm4_moe_lite,
    gpt_oss,
    granitemoehybrid,
    mistral3,
    muse_glimmer,
    nemotron_h,
    nemotron_nas,
)
from mlx_beam._vendor.mlx_lm.models.cache import (
    load_prompt_cache,
    make_prompt_cache,
    save_prompt_cache,
)
from mlx_beam.engine import Engine, EngineDead, GenerationRequest, KVPolicy
from mlx_beam.engine.kv import kv_exceptions
from mlx_beam.engine.speculative import SpeculativeGenerationBatch
from tests.test_engine import persistent_engine, run, wait_loaded
from tests.test_speculative import (
    OracleProposer,
    assert_entry_holds_exactly,
    bit_exact,
    cycles_at,
    entry_of,
    plain_rows,
    run_speculative,
    submit_together,
    tokens_of,
)

WINDOW = 8
# What a block of Nemotron NAS has: attention, a linear layer in its place that
# keeps the place in the cache and nothing in it, or neither.
BLOCKS = {
    "A": {"n_heads_in_group": 1},
    "L": {"replace_with_linear": True},
    "-": {"no_op": True},
}


def nas(blocks):
    ffn = {"ffn_mult": 1.0}
    return dict(
        module=nemotron_nas,
        cfg=dict(
            model_type="nemotron-nas",
            hidden_size=64,
            num_hidden_layers=len(blocks),
            num_attention_heads=2,
            vocab_size=64,
            rope_theta=10000.0,
            max_position_embeddings=512,
            block_configs=[{"attention": BLOCKS[b], "ffn": ffn} for b in blocks],
        ),
        window=False,
        recurrent=False,
        unquantizable=None,
    )


CLASSES = {
    "gpt_oss": dict(
        module=gpt_oss,
        cfg=dict(
            model_type="gpt_oss",
            num_hidden_layers=4,
            num_local_experts=4,
            num_experts_per_tok=2,
            vocab_size=64,
            hidden_size=64,
            intermediate_size=64,
            head_dim=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            sliding_window=WINDOW,
            rope_theta=10000,
        ),
        window=True,
        recurrent=False,
        unquantizable="attention sinks",
    ),
    "muse_glimmer": dict(
        module=muse_glimmer,
        cfg=dict(
            model_type="muse_glimmer",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            vocab_size=64,
            sliding_window=WINDOW,
        ),
        window=True,
        recurrent=False,
        unquantizable=None,
    ),
    "glm4_moe_lite": dict(
        module=glm4_moe_lite,
        cfg=dict(
            model_type="glm4_moe_lite",
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            n_shared_experts=1,
            n_routed_experts=4,
            kv_lora_rank=32,
            q_lora_rank=32,
            qk_rope_head_dim=16,
            qk_nope_head_dim=16,
            v_head_dim=32,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
            num_nextn_predict_layers=1,
        ),
        window=False,
        recurrent=False,
        unquantizable="MLA",
    ),
    "granitemoehybrid": dict(
        module=granitemoehybrid,
        cfg=dict(
            model_type="granitemoehybrid",
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            max_position_embeddings=512,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_bias=False,
            embedding_multiplier=1.0,
            attention_multiplier=0.1,
            logits_scaling=1.0,
            residual_multiplier=1.0,
            layer_types=["mamba", "attention", "mamba", "mamba"],
            rms_norm_eps=1e-5,
            num_local_experts=4,
            num_experts_per_tok=2,
            shared_intermediate_size=64,
            mamba_n_heads=4,
            mamba_d_head=16,
            mamba_proj_bias=False,
            mamba_d_state=32,  # the Metal step kernel splits the state 32 ways
            mamba_d_conv=4,
            mamba_n_groups=1,
            mamba_conv_bias=True,
        ),
        window=False,
        recurrent=True,
        unquantizable=None,
    ),
    "mistral3": dict(
        module=mistral3,
        cfg=dict(
            model_type="mistral3",
            text_config=dict(
                model_type="mistral",
                hidden_size=64,
                num_hidden_layers=3,
                intermediate_size=128,
                num_attention_heads=2,
                num_key_value_heads=1,
                rms_norm_eps=1e-5,
                vocab_size=64,
                head_dim=32,
            ),
        ),
        window=False,
        recurrent=False,
        unquantizable=None,
    ),
    "nemotron_nas": nas("AL-A"),
    "nemotron_nas_linear_first": nas("LAA"),
    "nemotron_h": dict(
        module=nemotron_h,
        cfg=dict(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            max_position_embeddings=512,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_bias=False,
            mamba_num_heads=4,
            mamba_head_dim=32,
            mamba_proj_bias=False,
            ssm_state_size=32,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["-", "M", "-", "*", "M", "-", "*"],
        ),
        window=False,
        recurrent=True,
        unquantizable=None,
    ),
}
LEAVES_EMPTY = ["nemotron_nas", "nemotron_nas_linear_first", "nemotron_h"]
# Its text model has other names than the drafts look for; a start with them stops.
DRAFTS = [name for name in CLASSES if name != "nemotron_h"]
# Why `--exact-verify on` refuses a class: a block cannot have the bytes of its tokens.
NOT_EXACT = {
    "gpt_oss": "sliding window",
    "muse_glimmer": "sliding window",
    "glm4_moe_lite": "one latent",
    "granitemoehybrid": "in closed form",
}
# The 80 blocks of Llama 3.1 Nemotron 51B.
NEMOTRON_51B = (
    "AAAAAAAAAAALAAALAAAAAAAAAAAAAAAAAAAAAAAA"
    "AALAALLLLL-LA-L-AL-LL--L--LLLLAAAAAAAAAA"
)


def tiny(name, seed=0):
    return build(CLASSES[name], seed)


def build(spec, seed=0):
    mx.random.seed(seed)
    module = spec["module"]
    model = module.Model(module.ModelArgs.from_dict(spec["cfg"]))
    mx.eval(model.parameters())
    return model


def collect(stream):
    return [e.token for e in stream]


def plain(model, prompt, n):
    with Engine(model) as engine:
        return collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))


# Prompts longer than the window, so a sliding layer has rotated before the
# path under test runs.
SYSTEM = [
    3,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    5,
    9,
    15,
    21,
    25,
    27,
    33,
    35,
]
A = [2, 4, 6, 8]
B = [10, 12, 14, 16]


@pytest.mark.parametrize("name", list(CLASSES))
def test_two_rows_decode_like_solo_runs(name):
    model = tiny(name)
    a, b = SYSTEM + A, SYSTEM[:10] + B
    ra, rb = plain(model, a, 6), plain(model, b, 6)
    with Engine(model) as both:
        sa = both.submit(GenerationRequest(a, max_tokens=6))
        sb = both.submit(GenerationRequest(b, max_tokens=6))
        assert collect(sa) == ra and collect(sb) == rb


def own_forward(model, prompt, n):
    """Tokens and log probabilities of the model alone, no batch."""
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt]), cache=cache)[0, -1]
    out = []
    for _ in range(n):
        logprobs = logits - mx.logsumexp(logits)
        token = mx.argmax(logits).item()
        out.append((token, logprobs[token].item()))
        logits = model(mx.array([[token]]), cache=cache)[0, -1]
    return out


# How far a log probability of a batch may be from that of the model alone:
# gaps up to 7.2e-7 on the CPU (2026-12-25, M5 Ultra).
LOGPROB_GAP = 1e-4


def assert_alone(events, alone):
    """The events are the tokens and log probabilities of `own_forward`."""
    tokens, logprobs = zip(*alone, strict=True)
    assert tuple(tokens_of(events)) == tokens
    assert [e.logprob for e in events] == pytest.approx(logprobs, abs=LOGPROB_GAP)


@pytest.mark.parametrize("name", LEAVES_EMPTY)
def test_a_layer_that_fills_no_cache_leaves_every_row_its_own(name):
    """Rows of unlike lengths come and go while others decode; each has the
    tokens and log probabilities of the model alone, and so has its entry."""
    model = tiny(name)
    asked = [(SYSTEM + A, 3), (SYSTEM[:10] + B, 14), (SYSTEM[:5], 9), (A + SYSTEM, 6)]
    with Engine(model, decode_concurrency=3, prompt_concurrency=2) as engine:
        requests = [GenerationRequest(p, max_tokens=n) for p, n in asked]
        rows = [list(s) for s in submit_together(engine, requests)]
        for (prompt, n), events in zip(asked, rows, strict=True):
            assert_alone(events, own_forward(model, prompt, n))
            assert_entry_holds_exactly(model, engine, prompt, tokens_of(events))


@pytest.mark.parametrize("drafts", [False, True], ids=["plain", "drafts"])
@pytest.mark.parametrize("name", [n for n in LEAVES_EMPTY if n in DRAFTS])
def test_a_cancelled_row_goes_on_from_the_prompt_cache(name, drafts, monkeypatch):
    """A row is cancelled while another decodes beside it. The prompt cache
    keeps what was written: a request that goes on behind it and one that asks
    anew take it from there, and all have the tokens and log probabilities of
    the model alone."""
    model, n = tiny(name), 24
    prompts = [SYSTEM + A, SYSTEM[:10] + B]
    alone = [own_forward(model, p, n) for p in prompts]
    truth = [[token for token, _ in row] for row in alone]
    requests = [GenerationRequest(p, max_tokens=n) for p in prompts]
    cancelled = requests[0].request_id
    # One decode step a round, so that the cancel comes between two.
    if drafts:
        oracle = OracleProposer(lambda call: [3, 1, 0, 2][call % 4])
        engine = run_speculative(model, oracle, decode_share=0)
    else:
        engine = Engine(model, decode_share=0)
    written, step = [], BatchGenerator.next

    def cancel_on_the_way(gen):
        read, steps = step(gen)
        written.extend(engine._live[r.uid].request.request_id for r in steps)
        if written.count(cancelled) > 5:
            engine._request_cancel(cancelled)
        return read, steps

    def ask(prompt, script):
        if drafts:
            oracle.start({prompt[-1]: [script]})
        stream = engine.submit(GenerationRequest(prompt, max_tokens=len(script)))
        return list(stream), stream.prompt_cached

    with engine:
        if drafts:
            engine.speculator.regulator.fixed = 3
            oracle.start({p[-1]: [t] for p, t in zip(prompts, truth, strict=True)})
            accepted = engine.speculator.describe()["accepted"]
        monkeypatch.setattr(BatchGenerator, "next", cancel_on_the_way)
        cut, whole = [list(s) for s in submit_together(engine, requests)]
        got = len(cut)
        assert 5 < got < n
        assert_alone(cut, alone[0][:got])
        assert_alone(whole, alone[1])
        behind, cached = ask(prompts[0] + truth[0][:got], truth[0][got:])
        assert cached >= len(prompts[0])
        assert_alone(behind, alone[0][got:])
        anew, cached = ask(prompts[0], truth[0])
        assert cached == len(prompts[0]) - 1
        assert_alone(anew, alone[0])
        assert_entry_holds_exactly(model, engine, prompts[0], truth[0])
        if drafts:
            assert engine.speculator.describe()["accepted"] > accepted
            assert not oracle.diverged


def test_the_blocks_of_a_real_checkpoint_answer_as_the_model_alone():
    """18 of the 80 blocks have the linear layer, 8 have neither: two rows
    together, and the next turn from the prompt cache."""
    model = build(nas(NEMOTRON_51B))
    a, b = SYSTEM + A, SYSTEM[:10] + B
    with Engine(model) as engine:
        requests = [GenerationRequest(p, max_tokens=6) for p in (a, b)]
        rows = [list(s) for s in submit_together(engine, requests)]
        for prompt, events in zip((a, b), rows, strict=True):
            assert_alone(events, own_forward(model, prompt, 6))
        turn = a + tokens_of(rows[0]) + B
        stream = engine.submit(GenerationRequest(turn, max_tokens=6))
        assert_alone(list(stream), own_forward(model, turn, 6))
        assert stream.prompt_cached == len(turn) - len(B)
        kv = engine.health()["kv"]
    assert (len(kv["applied"]), kv["quantizable_layers"]) == (80, 54)


@pytest.mark.parametrize(
    "name, layer, reason",
    [
        ("nemotron_nas_linear_first", 0, "no attention"),
        ("nemotron_h", 0, "no attention"),
        ("nemotron_h", 1, "recurrent state"),
        ("granitemoehybrid", 0, "recurrent state"),
    ],
)
@pytest.mark.parametrize("is_alone", [True, False])
def test_bits_for_a_named_layer_that_can_have_none_stop_the_start(
    name, layer, reason, is_alone
):
    """Also beside a layer that takes them. Bits for all layers leave it out."""
    model = tiny(name)
    excepted = {e["layer"]: e["reason"] for e in kv_exceptions(model)}
    free = next(i for i in range(len(model.layers)) if i not in excepted)
    assert excepted[layer] == reason
    named = {layer: 8} if is_alone else {layer: 8, free: 8}
    engine = Engine(model, kv_policy=KVPolicy(layers=named, group_size=32))
    with pytest.raises(EngineDead, match=rf"{reason}; layers \[{layer}\]"):
        engine.start()
    for policy in (
        KVPolicy(bits=8, group_size=32),
        KVPolicy(layers={layer: None, free: 8}, group_size=32),
    ):
        with Engine(model, kv_policy=policy) as engine:
            kv = engine.health()["kv"]
        assert kv["applied"][free]["bits"] == 8 and "bits" not in kv["applied"][layer]
        assert {"layer": layer, "reason": reason} in kv["exceptions"]
        assert kv["notice"] is None


def test_kv_bits_go_only_to_layers_that_keep_something():
    """Health gives bits only to a layer whose stored cache has them."""
    model = tiny("nemotron_nas_linear_first")
    policy = KVPolicy(layers={1: 8}, group_size=32)
    with Engine(model, kv_policy=policy) as engine:
        out, _ = run(engine, SYSTEM)
        kv, entry = engine.health()["kv"], entry_of(engine, SYSTEM, out)
    applied = [c.get("bits") for c in kv["applied"]]
    assert applied == [None, 8, None]
    stored = [None if c.empty() else getattr(c, "bits", None) for c in entry.cache]
    assert stored == applied
    assert kv["exceptions"] == [{"layer": 0, "reason": "no attention"}]
    assert kv["quantizable_layers"] == 2


@pytest.mark.parametrize("name", list(CLASSES))
def test_each_layer_has_its_own_place_in_the_cache(name):
    model = tiny(name)
    assert len(make_prompt_cache(model)) == len(model.layers)


@pytest.mark.parametrize("name", LEAVES_EMPTY)
def test_a_cache_with_a_place_less_is_refused(name):
    """The last layer would be left out without a word."""
    model = tiny(name)
    with pytest.raises(ValueError, match="shorter"):
        model(mx.array([SYSTEM]), cache=make_prompt_cache(model)[:-1])


@pytest.mark.parametrize("name", ["nemotron_nas", "nemotron_h"])
def test_a_cache_file_keeps_the_place_of_an_empty_last_layer(name, tmp_path):
    """The file has the arrays alone, and the last layer has none."""
    cfg = dict(CLASSES["nemotron_h"]["cfg"], hybrid_override_pattern=[*"M*M-"])
    ends_empty = {
        "nemotron_nas": nas("AL-"),
        "nemotron_h": dict(CLASSES["nemotron_h"], cfg=cfg),
    }
    model, path = build(ends_empty[name]), str(tmp_path / "cache.safetensors")
    cache = make_prompt_cache(model)
    model(mx.array([SYSTEM]), cache=cache)
    save_prompt_cache(path, cache)
    loaded, token = load_prompt_cache(path), mx.array([[7]])
    assert [type(c) for c in loaded] == [type(c) for c in cache]
    assert mx.array_equal(model(token, cache=loaded), model(token, cache=cache))


@pytest.mark.parametrize("name, layer", [("nemotron_nas", 3), ("nemotron_h", 6)])
def test_a_kv_profile_names_layers_also_behind_one_without_a_cache(name, layer):
    """As the tools that write a profile count them. The last layer has attention and
    stands behind layers that keep nothing."""
    model = tiny(name)
    policy = KVPolicy(layers={layer: 8}, group_size=32)
    with Engine(model, kv_policy=policy) as engine:
        assert len(run(engine, SYSTEM)[0]) == 4
        kv = engine.health()["kv"]
    applied = [c.get("bits") for c in kv["applied"]]
    assert applied == [None] * layer + [8]
    keeps_nothing = {"nemotron_nas": [1, 2], "nemotron_h": [0, 2, 5]}[name]
    reasons = {e["layer"]: e["reason"] for e in kv["exceptions"]}
    assert [i for i, r in reasons.items() if r == "no attention"] == keeps_nothing


@pytest.mark.parametrize("blocks", ["MM-", "**-"])
def test_nemotron_h_with_one_kind_of_state_answers(blocks):
    """There is no cache of the other kind to make a mask from."""
    cfg = dict(CLASSES["nemotron_h"]["cfg"], hybrid_override_pattern=list(blocks))
    model = build(dict(CLASSES["nemotron_h"], cfg=cfg))
    with Engine(model) as engine:
        assert run(engine, SYSTEM)[0] == [t for t, _ in own_forward(model, SYSTEM, 4)]


@pytest.mark.parametrize("bits", [None, 8])
@pytest.mark.parametrize("name", LEAVES_EMPTY)
def test_a_layer_that_fills_no_cache_comes_back_from_disk(name, bits, tmp_path):
    """The next turn after a restart takes the whole conversation from the file
    and answers as the engine that never stopped, beside a second row too."""
    model = tiny(name)
    policy = KVPolicy(bits=bits, group_size=32)
    first, other = SYSTEM + A, SYSTEM[:7] + B
    with Engine(model, kv_policy=policy) as warm:
        answer, _ = run(warm, first)
        turn = first + answer + B
        want, want_cached = run(warm, turn)
        want_other, _ = run(warm, other)
    with persistent_engine(model, tmp_path, kv_policy=policy) as engine:
        assert run(engine, first)[0] == answer
    with persistent_engine(model, tmp_path, kv_policy=policy) as engine:
        wait_loaded(engine)
        requests = [GenerationRequest(p, max_tokens=4) for p in (turn, other)]
        streams = submit_together(engine, requests)
        assert [collect(s) for s in streams] == [want, want_other]
        assert streams[0].prompt_cached == want_cached == len(first + answer)
    if bits is None:
        assert want == [token for token, _ in own_forward(model, turn, 4)]


@pytest.mark.parametrize("name", list(CLASSES))
def test_kv_policy_applies_or_refuses_at_start(name):
    """A layer the quantized kernels cannot serve (MLA keeps the latent
    projection in the cache and reads it back as an array; attention sinks
    have no quantized SDPA) is refused when the engine starts, with the
    reason - not at the first decode step, which used to kill the worker."""
    spec = CLASSES[name]
    model = tiny(name)
    if spec["unquantizable"]:
        engine = Engine(model, kv_policy=KVPolicy(bits=8, group_size=32))
        with pytest.raises(EngineDead, match=spec["unquantizable"]):
            engine.start()
        with Engine(model) as engine:
            kv = engine.health()["kv"]
        assert kv["quantizable_layers"] == 0
        assert any(spec["unquantizable"] in e["reason"] for e in kv["exceptions"])
        return
    with Engine(model, kv_policy=KVPolicy(bits=8, group_size=32)) as engine:
        out = collect(engine.submit(GenerationRequest(SYSTEM, max_tokens=4)))
        kv = engine.health()["kv"]
    assert len(out) == 4
    assert any(a.get("bits") == 8 for a in kv["applied"]), kv["applied"]
    assert kv["quantizable_layers"] > 0
    # Sliding-window and recurrent layers are excepted by design, with a reason.
    excepted = {e["layer"] for e in kv["exceptions"]}
    caches = model.make_cache() if hasattr(model, "make_cache") else []
    expected = {i for i, c in enumerate(caches) if type(c).__name__ != "KVCache"}
    assert excepted == expected


@pytest.mark.parametrize("name", list(CLASSES))
def test_system_prefix_is_reused_across_the_boundary(name):
    """The system block of the first conversation is stored at its boundary;
    the second conversation, sharing it, prefills only its own turn. A
    sliding layer that has rotated past the boundary restores the boundary
    snapshot, like a recurrent layer does - and the answer stays the plain
    one."""
    model = tiny(name)
    n = len(SYSTEM)
    solo = plain(model, SYSTEM + B, 4)
    with Engine(model) as engine:
        collect(
            engine.submit(
                GenerationRequest(
                    SYSTEM + A, max_tokens=4, boundaries=[n], system_end=n
                )
            )
        )
        before = engine.health()["prompt_cache"]
        out = collect(
            engine.submit(
                GenerationRequest(
                    SYSTEM + B, max_tokens=4, boundaries=[n], system_end=n
                )
            )
        )
        after = engine.health()["prompt_cache"]
    assert after["hits"] == before["hits"] + 1
    assert after["tokens_restored"] - before["tokens_restored"] >= n
    assert out == solo


@pytest.mark.parametrize("mode", ["block", "positions", "kernels"])
@pytest.mark.parametrize("name", DRAFTS)
def test_speculative_verify_matches_plain_greedy(name, mode):
    """Drafts right and wrong across a prompt longer than the window: every
    committed token is the plain greedy token, the rejected drafts are taken
    back from sliding, recurrent and plain layers alike. The `positions`
    mode never feeds a rejected draft and rolls nothing back; it is the
    reference the block mode is measured against."""
    model = tiny(name)
    if mode == "kernels" and name in NOT_EXACT:
        engine = run_speculative(
            model, OracleProposer(lambda call: 0), exact_verify="on"
        )
        with pytest.raises(EngineDead, match=NOT_EXACT[name]):
            engine.start()
        return
    prompt = SYSTEM + A
    n = 12
    truth = plain(model, prompt, n)
    oracle = OracleProposer(lambda call: [0, 3, 1, 2, 0, 1][call % 6])
    setting = {"block": "off", "positions": "positions", "kernels": "on"}[mode]
    engine = run_speculative(model, oracle, exact_verify=setting)
    with engine:
        oracle.start(truth)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        spec = engine.health()["speculative"]
    assert len(out) == n
    if bit_exact(spec):
        assert out == truth and not oracle.diverged
    assert spec["cycles"] > 0
    assert spec["mode"] == mode
    if mode == "kernels":
        # The start measures nothing of it.
        assert spec["exact"]["path"] == "kernels"
        assert "block_equals_positions" not in spec["exact"]
    else:
        assert set(spec["exact"]) >= {
            "width",
            "block_equals_positions",
            "max_abs_logit_diff",
            "argmax_equal",
        }


@pytest.mark.parametrize("name", DRAFTS)
def test_two_rows_speculate_together_like_plain_rows(name, monkeypatch):
    """Two rows in one verify block, each with its own ragged mix of right
    and wrong drafts, so that most cycles keep different counts per row:
    each row commits the tokens of the plain run of the two, and each row's
    stored caches hold exactly its own tokens - sliding, recurrent and plain
    layers took back per row what that row rejected. The caches are read
    directly: a tiny model's argmax can stay the same over a wrong cache."""
    model = tiny(name)
    prompts = [SYSTEM + A, SYSTEM + B]
    requests = [GenerationRequest(p, max_tokens=24) for p in prompts]
    truth = [tokens_of(e) for e in plain_rows(model, requests)]
    oracle = OracleProposer(lambda call: 3)
    oracle.row_plans = {
        A[-1]: lambda call: [3, 1, 0, 2, 1, 0][call % 6],
        B[-1]: lambda call: [0, 3, 1, 2, 0, 1][call % 6],
    }
    keeps = []
    rollback = SpeculativeGenerationBatch._rollback

    def kept(self, keep, total):
        if len(keep) == 2:
            keeps.append(tuple(keep))
        return rollback(self, keep, total)

    engine = run_speculative(model, oracle)
    with engine:
        monkeypatch.setattr(SpeculativeGenerationBatch, "_rollback", kept)
        engine.speculator.regulator.fixed = 3
        before = engine.speculator.describe()
        oracle.start({p[-1]: [t] for p, t in zip(prompts, truth, strict=True)})
        outs = [collect(s) for s in submit_together(engine, requests)]
        spec = engine.speculator.describe()
        assert engine.alive
    assert outs == truth and not oracle.diverged
    # Each row kept fewer than the other in more than one cycle.
    assert sum(a < b for a, b in keeps) > 1 and sum(a > b for a, b in keeps) > 1
    for prompt, out in zip(prompts, outs, strict=True):
        assert_entry_holds_exactly(model, engine, prompt, out)
    assert cycles_at(spec, 2) > cycles_at(before, 2)
    drafted = spec["drafted"] - before["drafted"]
    assert 0 < spec["accepted"] - before["accepted"] < drafted


def test_a_dense_granite_quantized_under_hf_names_loads():
    """A conversion that quantized the checkpoint under the HF names
    (mlx-vlm's) carries `shared_mlp.input_linear.{weight,scales,biases}`
    and a redundant quantized `lm_head`; sanitize maps all three tensors
    of each projection, not only the weight, and drops the head."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    cfg = dict(
        CLASSES["granitemoehybrid"]["cfg"], num_local_experts=0, intermediate_size=64
    )
    mx.random.seed(5)
    dense = granitemoehybrid.Model(granitemoehybrid.ModelArgs.from_dict(cfg))
    nn.quantize(dense, group_size=32, bits=8)
    mx.eval(dense.parameters())
    x = mx.array([[3, 7, 11, 13]])
    expected = dense(x)
    # The same tensors under the HF layout: gate and up stacked into
    # input_linear, down as output_linear, the embedding also as lm_head.
    flat = dict(tree_flatten(dense.parameters()))
    hf = {}
    for k, v in flat.items():
        if ".mlp." not in k:
            hf[k] = v
    for layer in range(cfg["num_hidden_layers"]):
        for suffix in ("weight", "scales", "biases"):
            p = f"model.layers.{layer}.mlp"
            hf[f"model.layers.{layer}.shared_mlp.input_linear.{suffix}"] = (
                mx.concatenate(
                    [flat[f"{p}.gate_proj.{suffix}"], flat[f"{p}.up_proj.{suffix}"]],
                    axis=0,
                )
            )
            hf[f"model.layers.{layer}.shared_mlp.output_linear.{suffix}"] = flat[
                f"{p}.down_proj.{suffix}"
            ]
    for suffix in ("weight", "scales", "biases"):
        hf[f"lm_head.{suffix}"] = flat[f"model.embed_tokens.{suffix}"]
    fresh = granitemoehybrid.Model(granitemoehybrid.ModelArgs.from_dict(cfg))
    nn.quantize(fresh, group_size=32, bits=8)
    fresh.load_weights(list(fresh.sanitize(hf).items()), strict=True)
    mx.eval(fresh.parameters())
    assert mx.array_equal(fresh(x), expected)
    # Mixed layouts: one projection quantized, the other at full precision
    # - each is renamed on its own, whichever tensors it carries.
    for quantized in ("input_linear", "output_linear"):
        mixed = granitemoehybrid.Model(granitemoehybrid.ModelArgs.from_dict(cfg))
        nn.quantize(
            mixed,
            group_size=32,
            bits=8,
            class_predicate=lambda p, m, q=quantized: hasattr(m, "to_quantized")
            and (
                (
                    ("gate_proj" in p or "up_proj" in p)
                    if q == "input_linear"
                    else "down_proj" in p
                )
                or ".mlp." not in p
            ),
        )
        mx.eval(mixed.parameters())
        flat = dict(tree_flatten(mixed.parameters()))
        hf = {k: v for k, v in flat.items() if ".mlp." not in k}
        for layer in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{layer}.mlp"
            for suffix in ("weight", "scales", "biases"):
                if f"{p}.gate_proj.{suffix}" in flat:
                    hf[f"model.layers.{layer}.shared_mlp.input_linear.{suffix}"] = (
                        mx.concatenate(
                            [
                                flat[f"{p}.gate_proj.{suffix}"],
                                flat[f"{p}.up_proj.{suffix}"],
                            ],
                            axis=0,
                        )
                    )
                if f"{p}.down_proj.{suffix}" in flat:
                    hf[f"model.layers.{layer}.shared_mlp.output_linear.{suffix}"] = (
                        flat[f"{p}.down_proj.{suffix}"]
                    )
        again = granitemoehybrid.Model(granitemoehybrid.ModelArgs.from_dict(cfg))
        nn.quantize(
            again,
            group_size=32,
            bits=8,
            class_predicate=lambda p, m, q=quantized: hasattr(m, "to_quantized")
            and (
                (
                    ("gate_proj" in p or "up_proj" in p)
                    if q == "input_linear"
                    else "down_proj" in p
                )
                or ".mlp." not in p
            ),
        )
        again.load_weights(list(again.sanitize(hf).items()), strict=True)
        mx.eval(again.parameters())
        assert mx.array_equal(again(x), mixed(x))

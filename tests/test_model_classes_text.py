"""Text decode of model classes outside the engine's family table: a tiny
random-weight model of each decodes through the engine as through its own
forward, alone and, where the class is the same in a batch, beside a second
row. What the engine cannot carry is refused when it starts, never at the
first request."""

import json

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.models import (
    bailing_hybrid,
    deepseek_v41,
    flint,
    llama4,
    minimax_m3_vl,
    mistral4,
    muse_spark,
    olmo_hybrid,
    phi3small,
    qwen4_exp,
    spark2_5,
)
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache
from mlx_beam.engine import Engine, EngineDead, GenerationRequest, core
from mlx_beam.engine.lookup import LookupProposer
from tests.test_layout import MUSE_SPARK, QWEN4_EXP
from tests.test_model_classes import SYSTEM, A, B, collect
from tests.test_speculative import OracleProposer, run_speculative

MISTRAL4 = dict(
    model_type="mistral4",
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    moe_intermediate_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    n_routed_experts=4,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=2,
    n_shared_experts=1,
    routed_scaling_factor=1.0,
    kv_lora_rank=4,
    q_lora_rank=4,
    qk_rope_head_dim=32,
    v_head_dim=16,
    qk_nope_head_dim=32,
    norm_topk_prob=True,
    max_position_embeddings=4096,
    rms_norm_eps=1e-6,
    first_k_dense_replace=0,
    rope_parameters=dict(
        rope_type="yarn",
        factor=128.0,
        mscale=1.0,
        mscale_all_dim=1.0,
        beta_fast=32,
        beta_slow=1,
        original_max_position_embeddings=4096,
        rope_theta=100000.0,
        llama_4_scaling_beta=0.1,
    ),
)
DEEPSEEK_V41 = dict(
    model_type="deepseek_v41",
    vocab_size=128,
    hidden_size=64,
    num_hidden_layers=6,
    num_attention_heads=4,
    head_dim=32,
    q_lora_rank=32,
    qk_rope_head_dim=8,
    o_groups=2,
    o_lora_rank=16,
    moe_intermediate_size=32,
    n_routed_experts=8,
    num_experts_per_tok=2,
    sliding_window=4,
    compress_ratios=(0, 2, 2, 2, 1, 1),
    kv_source_layer_ids=(1, 4),
    index_source_layer_ids=(1, 2, 4, 5),
    index_n_heads=4,
    index_head_dim=32,
    index_topk=3,
    candidate_source_layer_id=4,
    candidate_topk_blocks=2,
    candidate_block_size=2,
)
LLAMA4 = dict(
    model_type="llama4",
    text_config=dict(
        model_type="llama4",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=64,
        intermediate_size_mlp=64,
        attention_chunk_size=4,
        interleave_moe_layer_step=2,
        num_local_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=1000,
        rope_theta=1000,
        rms_norm_eps=1e-4,
        use_qk_norm=True,
        attention_bias=False,
        rope_scaling=None,
    ),
)
OLMO_HYBRID = dict(
    model_type="olmo_hybrid",
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    rms_norm_eps=1e-4,
    vocab_size=128,
    max_position_embeddings=128,
    linear_num_key_heads=1,
    linear_num_value_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=3,
    linear_allow_neg_eigval=False,
    tie_word_embeddings=False,
    attention_bias=False,
    rope_theta=1000,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
)
FLINT = dict(
    model_type="flint",
    hidden_size=64,
    num_hidden_layers=4,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
    mlp_only_layers=[0],
    layer_types=["full_attention"] + ["sliding_attention"] * 2 + ["full_attention"],
    sliding_window=4,
    rms_norm_eps=1e-6,
    vocab_size=100,
)
SPARK2_5 = dict(
    model_type="spark2_5",
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=4,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=128,
    sliding_window=8,
    rope_parameters=dict(
        sliding_attention=dict(rope_theta=10000.0, partial_rotary_factor=1.0),
        full_attention=dict(rope_theta=5e6, partial_rotary_factor=0.25),
    ),
)
MINIMAX_M3_VL = dict(
    model_type="minimax_m3_vl",
    text_config=dict(
        model_type="minimax_m3_vl",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=32,
        dense_intermediate_size=32,
        shared_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        rms_norm_eps=1e-5,
        rope_theta=1000.0,
        max_position_embeddings=512,
        mlp_layer_types=["dense", "sparse"],
        layer_types=["full_attention", "minimax_m3_sparse"],
        index_n_heads=2,
        index_head_dim=8,
        index_block_size=4,
        index_topk_blocks=2,
        index_local_blocks=1,
    ),
)
BAILING_HYBRID = dict(
    model_type="bailing_hybrid",
    hidden_size=256,
    intermediate_size=512,
    moe_intermediate_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_experts=8,
    num_experts_per_tok=2,
    num_shared_experts=1,
    n_group=2,
    topk_group=1,
    first_k_dense_replace=1,
    layer_group_size=2,
    group_norm_size=4,
    vocab_size=128,
    rms_norm_eps=1e-5,
    rope_theta=1000,
    max_position_embeddings=1000,
    routed_scaling_factor=2.5,
    head_dim=64,
    kv_lora_rank=64,
    q_lora_rank=96,
    qk_rope_head_dim=16,
    qk_nope_head_dim=32,
    v_head_dim=32,
    rope_interleave=True,
    partial_rotary_factor=0.5,
    use_qk_norm=True,
    score_function="sigmoid",
    norm_topk_prob=True,
    moe_router_enable_expert_bias=True,
)
TEXT = {
    "bailing_hybrid": (bailing_hybrid, BAILING_HYBRID),
    "flint": (flint, FLINT),
    "minimax_m3_vl": (minimax_m3_vl, MINIMAX_M3_VL),
    "mistral4": (mistral4, MISTRAL4),
    "muse_spark": (muse_spark, MUSE_SPARK),
    "olmo_hybrid": (olmo_hybrid, OLMO_HYBRID),
    "qwen4_exp": (qwen4_exp, QWEN4_EXP),
    "spark2_5": (spark2_5, SPARK2_5),
}
REFUSED = {"deepseek_v41": (deepseek_v41, DEEPSEEK_V41), "llama4": (llama4, LLAMA4)}
# minimax_m3_vl cuts its key blocks over cache slots: a row padded by a part
# of a block picks other blocks than alone, in the model's own forward too.
PADDED = [name for name in TEXT if name != "minimax_m3_vl"]
# mlx-lm runs muse_spark's attention through Metal kernels, no other path.
METAL = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels only")


def cases(names):
    return [pytest.param(n, marks=METAL) if n == "muse_spark" else n for n in names]


def tiny(name):
    module, cfg = {**TEXT, **REFUSED}[name]
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    return model


def own_forward(model, prompt, n):
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt]), cache=cache)[0, -1]
    out = []
    for _ in range(n):
        out.append(mx.argmax(logits).item())
        logits = model(mx.array([[out[-1]]]), cache=cache)[0, -1]
    return out


@pytest.mark.parametrize("name", cases(TEXT))
def test_the_engine_decodes_as_the_model_s_own_forward(name):
    model = tiny(name)
    prompt = SYSTEM + A
    with Engine(model) as engine:
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=6)))
    assert out == own_forward(model, prompt, 6)


@pytest.mark.parametrize("name", cases(PADDED))
def test_a_padded_row_decodes_as_the_model_s_own_forward(name):
    model = tiny(name)
    a, b = SYSTEM + A, SYSTEM[:10] + B
    want_a, want_b = own_forward(model, a, 6), own_forward(model, b, 6)
    with Engine(model) as engine:
        sa = engine.submit(GenerationRequest(a, max_tokens=6))
        sb = engine.submit(GenerationRequest(b, max_tokens=6))
        assert collect(sa) == want_a and collect(sb) == want_b


@pytest.mark.parametrize("name", REFUSED)
def test_a_cache_with_no_batch_form_is_refused_at_start(name):
    engine = Engine(tiny(name))
    with pytest.raises(EngineDead, match="does not yet support batching"):
        engine.start()


NO_STASH = ["olmo_hybrid"]
# The engine's own concurrency, and a batch of one row: there only the
# start's check at one row takes a draft back.
BATCHES = [{}, {"decode_concurrency": 1, "prompt_concurrency": 1}]
NOT_TAKEN_BACK = "does not support the speculative verify"


# One right draft a call, or all of them: the start refuses either way.
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("right", [1, 3])
@pytest.mark.parametrize("name", NO_STASH)
def test_a_recurrent_layer_with_no_stash_refuses_the_block_verify_at_start(
    name, right, batch
):
    # This class carries gated delta layers of its own, without the record
    # a partial rollback reads.
    engine = run_speculative(tiny(name), OracleProposer(lambda call: right), **batch)
    with pytest.raises(EngineDead, match=NOT_TAKEN_BACK) as refused:
        engine.start()
    assert "positions" not in str(refused.value)


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("mode", ["off", "kernels"])
@pytest.mark.parametrize("name", NO_STASH)
def test_a_lookup_whose_warm_up_copies_all_hold_is_refused_on_these_layers(
    name, mode, batch
):
    """What `--lookup` builds: the warm-up's copies all hold, so its cycles
    take nothing back. The start takes a rejected draft back all the same,
    under the verify that will serve, and refuses."""
    engine = Engine(
        tiny(name), proposer=LookupProposer(3, 16), exact_verify=mode, **batch
    )
    with pytest.raises(EngineDead, match=NOT_TAKEN_BACK) as refused:
        engine.start()
    assert "positions" not in str(refused.value)


@pytest.mark.parametrize("verify", ["auto", "off", "kernels"])
@pytest.mark.parametrize("name", NO_STASH)
def test_the_server_refuses_a_lookup_on_these_layers_under_each_verify(
    tmp_path, name, verify, monkeypatch, caplog
):
    """`beam serve --lookup` on such a model ends with exit code 3 under each
    verify the server offers; the reason names no verify as a way out."""
    from tests.test_qwen4_moe import serve_until_started

    (tmp_path / "config.json").write_text(json.dumps(TEXT[name][1]))
    flags = ["--lookup"] + ([] if verify == "auto" else ["--exact-verify", verify])
    code = serve_until_started(monkeypatch, tmp_path, tiny(name), *flags)
    assert code == 3
    assert "does not support the speculative verify" in caplog.text
    assert "positions" not in caplog.text


@pytest.mark.parametrize("name", [*NO_STASH, "qwen4_exp"])
def test_the_positions_verify_serves_a_lookup_on_these_layers(name, monkeypatch):
    """One token per forward takes nothing back: copies the model keeps and
    copies it refuses are served, every token the plain run's."""

    def broken_period(context, logits):
        t = context.size
        token = 9 if t % 23 == 0 else 1 + t % 5
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    real = core._logits_processors
    monkeypatch.setattr(core, "_logits_processors", lambda p: [*real(p), broken_period])
    model = tiny(name)
    request = GenerationRequest([1 + t % 5 for t in range(20)], max_tokens=40)
    with Engine(model) as plain:
        truth = collect(plain.submit(request))
    lookup = LookupProposer(3, 16)
    engine = Engine(model, proposer=lookup, exact_verify="positions")
    with engine:
        drafted, accepted = lookup.drafted, lookup.accepted
        out = collect(engine.submit(request))
    assert out == truth and 9 in out
    assert 0 < lookup.accepted - accepted < lookup.drafted - drafted


# What the authors' tokenizer lists as `dummy_token_indices`.
UNUSED = {100256, 100258, 100259, 100260, 100264, 100265, *range(100267, 100352)}


@pytest.mark.parametrize("size", [100_352, 100_300])
def test_unused_ids_take_no_logit_but_their_own(size):
    """MLX checks no bounds: with a vocabulary that ends before the last of the
    ids, a write by id goes into the next row, or behind the buffer."""
    args = phi3small.ModelArgs(
        model_type="phi3small",
        vocab_size=size,
        hidden_size=64,
        dense_attention_every_n_layers=2,
        ff_intermediate_size=64,
        gegelu_limit=20.0,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        layer_norm_epsilon=1e-5,
    )
    logits = phi3small.Model(args)(mx.array([[1, 2, 3]]))[0]
    for row in mx.isinf(logits).tolist():
        assert {i for i, out in enumerate(row) if out} == {
            i for i in UNUSED if i < size
        }

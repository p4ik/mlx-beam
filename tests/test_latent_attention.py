"""Attention whose heads share one latent per token as key and value (MLA):
every package that has it computes it with one building block, and the block
gives what the authors' code gives, which expands the latent into keys and
values of each head."""

import ast
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm import models
from mlx_beam._vendor.mlx_lm.generate import _merge_caches
from mlx_beam._vendor.mlx_lm.layers import latent_attention as block
from mlx_beam._vendor.mlx_lm.layers.attention import MultiLinear
from mlx_beam._vendor.mlx_lm.models.cache import (
    BatchKVCache,
    CacheList,
    KVCache,
    make_prompt_cache,
)
from mlx_beam.cli import StartupError, check_kernels_coverage
from mlx_beam.engine.exact import kernels_gap

MOE = dict(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=64,
    moe_intermediate_size=32,
    num_attention_heads=4,
    num_key_value_heads=4,
    first_k_dense_replace=1,
    routed_scaling_factor=1.0,
    max_position_embeddings=512,
    rms_norm_eps=1e-5,
)
LATENT = dict(
    q_lora_rank=16,
    kv_lora_rank=24,
    qk_nope_head_dim=12,
    qk_rope_head_dim=8,
    v_head_dim=20,
)
DEEPSEEK = dict(
    MOE,
    **LATENT,
    num_hidden_layers=2,
    n_shared_experts=1,
    n_routed_experts=4,
    num_experts_per_tok=2,
)
INDEXER = dict(index_topk=6, index_n_heads=2, index_head_dim=16)
KIMI = dict(
    MOE,
    **LATENT,
    num_hidden_layers=2,
    head_dim=16,
    linear_attn_config=dict(
        kda_layers=[1],
        full_attn_layers=[2],
        num_heads=4,
        head_dim=16,
        short_conv_kernel_size=4,
    ),
    num_experts=4,
    num_experts_per_token=2,
    num_shared_experts=1,
)
BAILING = dict(
    MOE,
    **LATENT,
    num_hidden_layers=2,
    layer_group_size=2,
    num_experts=4,
    num_experts_per_tok=2,
    num_shared_experts=1,
    n_group=1,
    topk_group=1,
    head_dim=16,
    rope_theta=1000.0,
    rope_interleave=True,
)
CONFIGS = {
    "bailing_hybrid": dict(
        BAILING,
        group_norm_size=4,
        partial_rotary_factor=0.5,
        use_qk_norm=True,
        score_function="sigmoid",
        norm_topk_prob=True,
        moe_router_enable_expert_bias=True,
    ),
    "bailing_moe_v3": BAILING,
    "deepseek_v3": DEEPSEEK,
    "deepseek_v32": dict(DEEPSEEK, **INDEXER),
    "glm4_moe_lite": DEEPSEEK,
    "glm_moe_dsa": dict(
        DEEPSEEK,
        **INDEXER,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        moe_layer_freq=1,
        attention_bias=False,
        rope_parameters=dict(rope_theta=1000.0, rope_type="default"),
    ),
    "kimi_k3": KIMI,
    "kimi_linear": dict(KIMI, rope_theta=1000.0, model_max_length=512),
    "longcat_flash": dict(
        LATENT,
        attention_method="MLA",
        zero_expert_type="identity",
        hidden_size=64,
        ffn_hidden_size=64,
        moe_topk=2,
        expert_ffn_hidden_size=32,
        n_routed_experts=4,
        zero_expert_num=1,
        num_layers=2,
        vocab_size=64,
        max_position_embeddings=512,
        num_attention_heads=4,
        routed_scaling_factor=1.0,
        rms_norm_eps=1e-5,
        rope_theta=1000.0,
        mla_scale_q_lora=True,
        mla_scale_kv_lora=True,
        attention_bias=False,
    ),
    "mistral4": dict(
        DEEPSEEK,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        rope_parameters=dict(
            rope_type="yarn",
            factor=2.0,
            original_max_position_embeddings=256,
            rope_theta=1000.0,
            llama_4_scaling_beta=0.1,
        ),
    ),
}


def tiny(name):
    module = importlib.import_module(f"{models.__name__}.{name}")
    mx.random.seed(3)
    model = module.Model(
        module.ModelArgs.from_dict(dict(CONFIGS[name], model_type=name))
    )
    mx.eval(model.parameters())
    return model


def expanded(attn, q_nope, q_pe, kv_latent, k_pe, mask):
    """The attention as the authors' code computes it."""
    keys, values = attn.embed_q(kv_latent, transpose=False), attn.unembed_out(kv_latent)
    q = mx.concatenate([q_nope, q_pe], axis=-1)
    k_pe = mx.broadcast_to(k_pe, (*keys.shape[:-1], k_pe.shape[-1]))
    scores = q @ mx.concatenate([keys, k_pe], axis=-1).swapaxes(-1, -2) * attn.scale
    if mask is not None:
        scores = mx.where(mask, scores, -mx.inf)
    return mx.softmax(scores, axis=-1) @ values


def layers_of(name):
    return importlib.import_module(f"{models.__name__}.{name}.layers")


# The second is shorter than `index_topk`: its row picks keys that are padding.
PROMPTS = [list(range(2, 15)), list(range(20, 23)), list(range(30, 39))]


@pytest.mark.parametrize("own_sum", [False, True])
@pytest.mark.parametrize("rows", [0, 1, 3])
@pytest.mark.parametrize("name", CONFIGS)
def test_the_block_gives_what_the_authors_code_gives(name, rows, own_sum, monkeypatch):
    model, errors = tiny(name), {}
    monkeypatch.setattr(block, "KERNEL_WIDTH", 0)
    monkeypatch.setattr(block, "FEW_KEYS", 0 if own_sum else 1000)
    monkeypatch.setattr(block, "FEW_READS", 0)
    # Blocks with and without a rest at these lengths.
    monkeypatch.setattr(block, "SUM_BLOCK", 5)

    def compared(attn, q, q_pe, *rest):
        for sharp in (100, 1):  # large scores need a mask that is low enough
            args = (attn, sharp * q, sharp * q_pe, *rest)
            got, want = block.latent_attention(*args), expanded(*args)
            error = mx.abs(got - want).max() / mx.abs(want).max()
            errors.setdefault(q.shape[2], []).append(error.item())
        return got

    monkeypatch.setattr(layers_of(name), "latent_attention", compared)
    if rows == 0:  # no cache
        model(mx.array([PROMPTS[0]]))
        model(mx.array([PROMPTS[0][:1]]))
    else:
        caches = []
        for prompt in PROMPTS[:rows]:
            caches.append(make_prompt_cache(model))
            model(mx.array([prompt]), cache=caches[-1])
        # A batch pads its shorter rows on the left.
        cache = _merge_caches(caches) if rows > 1 else caches[0]
        for n in [1, 4, 1, 1]:
            tokens = [[7 + i + r for i in range(n)] for r in range(rows)]
            model(mx.array(tokens), cache=cache)
    assert 1 in errors and max(sum(errors.values(), [])) < 0.01, errors


def moved(cache, by):
    """`cache`, empty, with its first token at position `by`."""
    if isinstance(cache, CacheList):
        return CacheList(*(moved(c, by) for c in cache.caches))
    if not isinstance(cache, KVCache):
        return cache
    cache = BatchKVCache([0])
    cache.offset = cache.offset + by
    return cache


@pytest.mark.parametrize("own_sum", [False, True])
@pytest.mark.parametrize("name", CONFIGS)
def test_steps_give_the_logits_of_one_pass_at_any_position(name, own_sum, monkeypatch):
    """The step sees what the pass sees: only the tokens before it, each at its
    distance. Rotary positions are relative, so a shift changes nothing."""
    model = tiny(name)
    monkeypatch.setattr(block, "KERNEL_WIDTH", 0)
    monkeypatch.setattr(block, "FEW_KEYS", 0 if own_sum else 1000)
    monkeypatch.setattr(block, "FEW_READS", 0)
    tokens = mx.array([PROMPTS[0]])
    whole = model(tokens)
    for by in (0, 40):
        cache = [moved(c, by) for c in make_prompt_cache(model)]
        steps = [model(tokens[:, :5], cache=cache)]
        steps += [model(tokens[:, i : i + 1], cache=cache) for i in range(5, 13)]
        error = (
            mx.abs(mx.concatenate(steps, axis=1) - whole).max() / mx.abs(whole).max()
        )
        assert error < 0.01, (by, error)


@pytest.mark.parametrize("own_sum", [False, True])
@pytest.mark.parametrize("name", CONFIGS)
def test_a_padded_row_steps_as_the_row_alone(name, own_sum, monkeypatch):
    model = tiny(name)
    monkeypatch.setattr(block, "KERNEL_WIDTH", 0)
    monkeypatch.setattr(block, "FEW_KEYS", 0 if own_sum else 1000)
    monkeypatch.setattr(block, "FEW_READS", 0)

    def read():
        caches = [make_prompt_cache(model) for _ in PROMPTS]
        for prompt, cache in zip(PROMPTS, caches, strict=True):
            model(mx.array([prompt]), cache=cache)
        return caches

    alone, batch = read(), _merge_caches(read())
    for step in range(4):
        tokens = mx.array([[7 + step + row] for row in range(len(PROMPTS))])
        got = model(tokens, cache=batch)
        want = [model(t[None], cache=c) for t, c in zip(tokens, alone, strict=True)]
        want = mx.concatenate(want)
        error = mx.abs(got - want).max() / mx.abs(want).max()
        assert error < 0.01, (step, error)


@pytest.mark.parametrize(
    "heads, rows, keys, width, own_sum",
    [
        (20, 1, 3000, 512, False),
        (20, 1, 4000, 512, True),
        (20, 4, 1000, 512, True),
        (128, 1, 900, 512, False),
        (128, 4, 300, 512, True),
        (32, 4, 4200, 256, False),
    ],
)
def test_the_keys_that_all_heads_read_decide_who_sums(
    heads, rows, keys, width, own_sum, monkeypatch
):
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return fast(*args, **kwargs)

    fast = block.scaled_dot_product_attention
    monkeypatch.setattr(block, "scaled_dot_product_attention", counted)
    attn = SimpleNamespace(embed_q=mx.array, unembed_out=mx.array, scale=0.1)
    q = mx.random.normal((rows, heads, 1, width))
    kv = mx.random.normal((rows, 1, keys, width))
    out = block.latent_attention(attn, q, q[..., :8], kv, kv[..., :8], None)
    assert out.shape == q.shape
    assert bool(calls) is not own_sum


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("width", [256, 384, 512])
def test_the_block_is_no_further_from_the_exact_attention_than_mlx(width, rows):
    """In half precision, with a sharp query: its scores are large, and what
    they lose by rounding is most of the error."""
    mx.random.seed(0)
    heads, keys = 32, 8192 // rows + 100
    attn = SimpleNamespace(
        embed_q=MultiLinear(64, width, heads),
        unembed_out=MultiLinear(width, 32, heads),
        scale=128**-0.5,
    )
    shapes = [(heads, 1, 64), (heads, 1, 64), (1, keys, width), (1, keys, 64)]
    q, q_pe, kv, k_pe = (mx.random.normal((rows, *s)) for s in shapes)
    arrays = [x.astype(mx.bfloat16) for x in (3 * q, 3 * q_pe, kv, k_pe)]
    mask = mx.arange(keys) >= 5 * mx.arange(rows)[:, None, None, None]
    for m in (attn.embed_q, attn.unembed_out):
        m.set_dtype(mx.bfloat16)
    out = block.latent_attention(attn, *arrays, mask)
    assert out.dtype == mx.bfloat16
    q, q_pe, kv, k_pe = arrays
    scores = block._position_scores(q_pe * attn.scale, k_pe, mask)
    mlx = mx.fast.scaled_dot_product_attention(
        attn.embed_q(q), kv, kv, scale=attn.scale, mask=scores
    )

    def exact(x):
        return np.array(x.astype(mx.float32)).astype(np.float64)

    q, q_pe, kv, k_pe = map(exact, arrays)
    scores = q @ exact(attn.embed_q.weight).swapaxes(-1, -2) @ kv.swapaxes(-1, -2)
    scores = (scores + q_pe @ k_pe.swapaxes(-1, -2)) * attn.scale
    scores = np.where(np.array(mask), scores, -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    want = weights @ kv @ exact(attn.unembed_out.weight).swapaxes(-1, -2)
    own, mlx = (
        np.sqrt(((exact(x) - want) ** 2).mean() / (want**2).mean())
        for x in (out, attn.unembed_out(mlx))
    )
    assert own < 1.2 * mlx, (own, mlx)


def test_the_blocks_are_summed_in_float32():
    """Each block rounds its part; the sum in half precision would round again."""
    weights = mx.zeros((2, 1, 4, 3 * block.SUM_BLOCK), mx.bfloat16)
    values = mx.zeros((2, 1, 3 * block.SUM_BLOCK, 8), mx.bfloat16)
    assert block._weighted_sum(weights, values).dtype == mx.float32


def test_kernels_refuse_a_latent_that_the_heads_share(tmp_path):
    """Read from config.json, for every package: one that makes keys and values of
    each head for its cache is not refused, its attention goes through the switch."""
    folder, refused, granted = Path(models.__file__).parent, [], []
    for file in sorted(folder.glob("*/config.py")):
        if "kv_lora_rank" not in file.read_text():
            continue
        name = file.parent.name
        args = importlib.import_module(f"{models.__name__}.{name}").ModelArgs
        args = SimpleNamespace(caches_latent=getattr(args, "caches_latent", True))
        assert kernels_gap(args) is None  # Kimi K3 without this attention
        args.kv_lora_rank = 16
        (refused if kernels_gap(args) else granted).append(name)
    expands = [
        file.parent.name
        for file in sorted(folder.glob("*/layers.py"))
        if "self.kv_b_proj" in file.read_text()
    ]
    assert granted == expands
    assert set(CONFIGS) < set(refused)
    for name in CONFIGS:
        config = dict(CONFIGS[name], model_type=name)
        if name in ("deepseek_v32", "glm_moe_dsa"):
            config["sparse_prefill"] = False
        (tmp_path / "config.json").write_text(json.dumps(config))
        flags = SimpleNamespace(lookup=True, draft_model=None, exact_verify="kernels")
        with pytest.raises(StartupError, match=f"{name}.*one latent"):
            check_kernels_coverage(tmp_path, flags)


def test_every_package_with_a_latent_shared_by_the_heads_uses_the_block():
    """Also one that the next update of the vendored part brings."""
    found, own = [], []
    for file in sorted(Path(models.__file__).parent.glob("*/layers.py")):
        source = file.read_text()
        # A package with a `kv_b_proj` caches keys and values of each head.
        if "kv_a_proj_with_mqa" not in source or "self.kv_b_proj" in source:
            continue
        found.append(file.parent.name)
        calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
        if not any(getattr(n.func, "id", "") == "latent_attention" for n in calls):
            own.append(file.parent.name)
    assert own == []
    assert found == sorted(CONFIGS)

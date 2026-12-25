"""Attention whose heads share one latent per token as key and value (MLA):
every package that has it computes it with one building block, and the block
gives what the authors' code gives, which expands the latent into keys and
values of each head."""

import ast
import importlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_beam._vendor.mlx_lm import models
from mlx_beam._vendor.mlx_lm.generate import _merge_caches
from mlx_beam._vendor.mlx_lm.layers import latent_attention as block
from mlx_beam._vendor.mlx_lm.layers.attention import MultiLinear, create_causal_mask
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
            # The scale of the attention is not the one of its width.
            mscale=1.0,
            mscale_all_dim=1.0,
        ),
    ),
}


def tiny(name, **changed):
    module = importlib.import_module(f"{models.__name__}.{name}")
    mx.random.seed(3)
    model = module.Model(
        module.ModelArgs.from_dict(dict(CONFIGS[name], model_type=name, **changed))
    )
    mx.eval(model.parameters())
    return model


def as_array(mask, q, kv_latent):
    if isinstance(mask, str):
        return create_causal_mask(q.shape[2], kv_latent.shape[2] - q.shape[2])
    return mask


def expanded(attn, q_nope, q_pe, kv_latent, k_pe, mask):
    """The attention as the authors' code computes it."""
    keys, values = attn.embed_q(kv_latent, transpose=False), attn.unembed_out(kv_latent)
    q = mx.concatenate([q_nope, q_pe], axis=-1)
    k_pe = mx.broadcast_to(k_pe, (*keys.shape[:-1], k_pe.shape[-1]))
    scores = q @ mx.concatenate([keys, k_pe], axis=-1).swapaxes(-1, -2) * attn.scale
    if mask is not None:
        scores = mx.where(as_array(mask, q, kv_latent), scores, -mx.inf)
    return mx.softmax(scores, axis=-1) @ values


def apart(attn, q_nope, q_pe, kv_latent, k_pe, mask):
    """Several tokens as mlx-lm computes them: the scores of the position are a mask."""
    mask = as_array(mask, q_nope, kv_latent)
    return mx.fast.scaled_dot_product_attention(
        q_nope,
        attn.embed_q(kv_latent, transpose=False),
        attn.unembed_out(kv_latent),
        scale=attn.scale,
        mask=block._position_scores(q_pe * attn.scale, k_pe, mask),
    )


def layers_of(name):
    return importlib.import_module(f"{models.__name__}.{name}.layers")


# The second is shorter than `index_topk`: its row picks keys that are padding.
PROMPTS = [list(range(2, 15)), list(range(20, 23)), list(range(30, 39))]

# The products of the block with the shared keys, for one token and for several; and
# MLX's call, for values as wide as content and position (12 + 8) and narrower ones.
WAYS = pytest.mark.parametrize(
    "own_sum, v_head_dim", [(False, 20), (False, 16), (True, 16)]
)


@WAYS
@pytest.mark.parametrize("rows", [0, 1, 3])
@pytest.mark.parametrize("name", CONFIGS)
def test_the_block_gives_what_the_authors_code_gives(
    name, rows, own_sum, v_head_dim, monkeypatch
):
    model, errors = tiny(name, v_head_dim=v_head_dim), {}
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
    assert {1} < errors.keys() and max(sum(errors.values(), [])) < 0.01, errors


def moved(cache, by):
    """`cache`, empty, with its first token at position `by`."""
    if isinstance(cache, CacheList):
        return CacheList(*(moved(c, by) for c in cache.caches))
    if not isinstance(cache, KVCache):
        return cache
    cache = BatchKVCache([0])
    cache.offset = cache.offset + by
    return cache


@WAYS
@pytest.mark.parametrize("name", CONFIGS)
def test_steps_give_the_logits_of_one_pass_at_any_position(
    name, own_sum, v_head_dim, monkeypatch
):
    """The step sees what the pass sees: only the tokens before it, each at its
    distance. Rotary positions are relative, so a shift changes nothing."""
    model = tiny(name, v_head_dim=v_head_dim)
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


@WAYS
@pytest.mark.parametrize("name", CONFIGS)
def test_a_padded_row_steps_as_the_row_alone(name, own_sum, v_head_dim, monkeypatch):
    model = tiny(name, v_head_dim=v_head_dim)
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


@pytest.mark.parametrize("v_head_dim, width", [(20, 20), (16, 12)])
def test_values_as_wide_as_the_keys_need_no_matrix_of_scores(
    v_head_dim, width, monkeypatch
):
    model, seen = tiny("glm4_moe_lite", v_head_dim=v_head_dim), set()

    def spy(q, k, v, mask, **kwargs):
        seen.add((q.shape[-1], k.shape[-1], mask.dtype == mx.bool_))
        return fast(q, k, v, mask=mask, **kwargs)

    fast = mx.fast.scaled_dot_product_attention
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", spy)
    model(mx.array([PROMPTS[0]]))
    assert seen == {(width, width, v_head_dim == width)}


@pytest.mark.parametrize("few_keys", [0, 1000])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("name", CONFIGS)
def test_a_prompt_gets_the_answer_of_separate_scores(name, rows, few_keys, monkeypatch):
    monkeypatch.setattr(block, "FEW_KEYS", few_keys)

    def answer(attention):
        monkeypatch.setattr(layers_of(name), "latent_attention", attention)
        model, caches, last = tiny(name), [], []
        for prompt in PROMPTS[:rows]:
            caches.append(make_prompt_cache(model))
            model(mx.array([prompt[:-1]]), cache=caches[-1])
            last.append(prompt[-1:])
        cache, tokens, out = _merge_caches(caches), mx.array(last), []
        # A block of several tokens in the batch too, then one after the other.
        model(mx.array([[5, 6, 7]] * rows), cache=cache)
        for _ in range(8):
            tokens = mx.argmax(model(tokens, cache=cache)[:, -1:], axis=-1)
            out.append(tokens)
        return mx.concatenate(out, axis=1).tolist()

    def separate(attn, q, *rest):
        return (apart if q.shape[2] > 1 else block.latent_attention)(attn, q, *rest)

    assert answer(block.latent_attention) == answer(separate)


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


@pytest.mark.parametrize(
    "tokens, keys, content, device, way",
    [
        (64, 1024, 128, mx.gpu, "rows"),
        (65, 1024, 128, mx.gpu, "scores"),
        (64, 1023, 128, mx.gpu, "scores"),
        (255, 1024, 192, mx.gpu, "rows"),
        (256, 1024, 192, mx.gpu, "kernel"),
        (64, 1023, 192, mx.gpu, "kernel"),
        # MLX takes the kernel of this width by itself.
        (65, 1024, 64, mx.gpu, "one call"),
        # The kernel is one of the GPU: MLX refuses it on the CPU.
        (64, 1024, 192, mx.cpu, "rows"),
        (65, 1024, 192, mx.cpu, "one call"),
    ],
)
def test_the_tokens_decide_how_a_call_reads_the_keys(
    tokens, keys, content, device, way, monkeypatch
):
    ways = []

    def call(q, k, v, mask, force_fused=False, **kwargs):
        name = "one call" if mask.dtype == mx.bool_ else "scores"
        ways.append("kernel" if force_fused else name)
        return v[..., :tokens, :]

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", call)
    monkeypatch.setattr(mx, "default_device", lambda: device)
    values = {64: 128, 128: 128, 192: 256}[content]
    attn, arrays = random_attention(1, tokens, keys, 2, 8, content, 64, values)
    out = block.latent_attention(attn, *arrays, mx.ones((tokens, keys), mx.bool_))
    assert out.shape[1:3] == (2, tokens)
    assert (ways or ["rows"]) == [way]


def exact(x):
    return np.array(x.astype(mx.float32)).astype(np.float64)


def errors_of(attn, arrays, mask, *outputs):
    """The relative error of each output against the attention in float64."""
    q, q_pe, kv, k_pe = map(exact, arrays)
    scores = q @ exact(attn.embed_q.weight).swapaxes(-1, -2) @ kv.swapaxes(-1, -2)
    scores = (scores + q_pe @ k_pe.swapaxes(-1, -2)) * attn.scale
    scores = np.where(np.array(mask), scores, -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    want = weights @ kv @ exact(attn.unembed_out.weight).swapaxes(-1, -2)
    return [
        np.sqrt(((exact(x) - want) ** 2).mean() / (want**2).mean()) for x in outputs
    ]


def random_attention(
    rows, tokens, keys, heads, latent, content, position, values, dtype=mx.bfloat16
):
    """Projections and arrays in half precision, with a sharp query: its scores are
    large, and what they lose by rounding is most of the error."""
    mx.random.seed(0)
    attn = SimpleNamespace(
        embed_q=MultiLinear(content, latent, heads),
        unembed_out=MultiLinear(latent, values, heads),
        scale=(content + position) ** -0.5,
    )
    for m in (attn.embed_q, attn.unembed_out):
        m.set_dtype(dtype)
    shapes = [(heads, tokens, content), (heads, tokens, position)]
    shapes += [(1, keys, latent), (1, keys, position)]
    q, q_pe, kv, k_pe = (mx.random.normal((rows, *s)) for s in shapes)
    return attn, [x.astype(dtype) for x in (3 * q, 3 * q_pe, kv, k_pe)]


# MLX's own default, 1, shortens the factors of a float32 product on some GPUs.
PRECISION = pytest.mark.parametrize(
    "dtype, tf32", [(d, on) for d in (mx.bfloat16, mx.float16) for on in (0, 1)]
)


@contextmanager
def short_float32_products(on):
    if not hasattr(mx, "config"):
        pytest.skip("mlx 0.32 has no mx.config")
    with mx.config.scoped_update(MLX_ENABLE_TF32=on):
        yield


@PRECISION
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("width", [256, 384, 512])
def test_the_block_is_no_further_from_the_exact_attention_than_mlx(
    width, rows, dtype, tf32
):
    keys = 8192 // rows + 100
    attn, arrays = random_attention(rows, 1, keys, 32, width, 64, 64, 32, dtype)
    mask = mx.arange(keys) >= 5 * mx.arange(rows)[:, None, None, None]
    q, q_pe, kv, k_pe = arrays
    with short_float32_products(tf32):
        out = block.latent_attention(attn, *arrays, mask)
        scores = block._position_scores(q_pe * attn.scale, k_pe, mask)
        mlx = mx.fast.scaled_dot_product_attention(
            attn.embed_q(q), kv, kv, scale=attn.scale, mask=scores
        )
        mlx = attn.unembed_out(mlx)
        mx.eval(out, mlx)
    assert out.dtype == dtype
    own, mlx = errors_of(attn, arrays, mask, out, mlx)
    assert own < 1.2 * mlx, (own, mlx)


@PRECISION
@pytest.mark.parametrize("tokens", [4, 40, 300, 600])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("content, values", [(192, 256), (64, 128), (128, 128)])
def test_several_tokens_are_no_further_from_the_exact_attention_than_separate_scores(
    content, values, rows, tokens, dtype, tf32
):
    keys = 1100  # enough for the products with the shared keys
    shape = (rows, tokens, keys, 8, 512, content, 64, values)
    attn, arrays = random_attention(*shape, dtype)
    pads = 5 * mx.arange(rows)[:, None, None, None]
    mask = create_causal_mask(tokens, keys - tokens) & (mx.arange(keys) >= pads)
    with short_float32_products(tf32):
        out = block.latent_attention(attn, *arrays, mask)
        separate = apart(attn, *arrays, mask)
        mx.eval(out, separate)
    assert out.dtype == dtype
    own, separate = errors_of(attn, arrays, mask, out, separate)
    assert own < 1.2 * separate, (own, separate)


def peak_of(attention, attn, arrays, mask):
    """The bytes that one call takes above what is held."""
    mx.eval(attn.embed_q.weight, attn.unembed_out.weight, arrays, mask)
    mx.synchronize()
    mx.clear_cache()
    held = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(attention(attn, *arrays, mask))
    return mx.get_peak_memory() - held


def test_several_rows_and_tokens_hold_no_sum_for_each_block_of_keys():
    rows, heads, tokens, keys = 4, 8, 64, 1200
    shape = (rows, tokens, keys, heads, 512, 128, 64, 128)
    attn, arrays = random_attention(*shape, mx.float32)
    mask = create_causal_mask(tokens, keys - tokens)
    scores = rows * heads * tokens * keys * mx.float32.size
    # 3.6 with one matrix of scores, the keys and the result; 6.8 with the blocks.
    assert peak_of(block.latent_attention, attn, arrays, mask) < 5 * scores


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="a kernel of the GPU")
def test_more_tokens_need_no_more_room_for_scores():
    def peak(tokens, keys=4000, heads=20):
        attn, arrays = random_attention(1, tokens, keys, heads, 512, 192, 64, 256)
        mask = create_causal_mask(tokens, keys - tokens)
        return peak_of(block.latent_attention, attn, arrays, mask)

    scores = (500 - 256) * 20 * 4000 * mx.bfloat16.size
    assert peak(500) - peak(256) < scores / 2


def test_several_tokens_round_the_weighted_sum_and_not_the_weights():
    """A third of 5 in bfloat16: with a rounded weight it is the next number."""
    attn = SimpleNamespace(scale=1.0, unembed_out=lambda x: x)
    q, kv = mx.zeros((1, 1, 2, 4), mx.bfloat16), mx.zeros((1, 1, 3, 4), mx.bfloat16)
    kv[:, :, 2] = 5
    out = block._few_tokens(attn, q, q, kv, mx.zeros_like(kv), None)
    assert out.dtype == mx.bfloat16
    assert mx.array_equal(out, mx.full(out.shape, 5 / 3, mx.bfloat16)), out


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

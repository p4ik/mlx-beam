"""Qwen4 MoE with an image against transformers' own Qwen4 MoE classes
(torch, CPU, float32) on the same tiny random weights: the tower, the
positions and the trunk together, logits at and after the image - whole,
in chunks whose borders fall inside a key block, and decode steps after
the prompt. Skipped without torch or a transformers that has the family."""

import json
from contextlib import nullcontext

import mlx.core as mx
import numpy as np
import pytest
from mlx_beam_vision.families import qwen3_vl

from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache

torch = pytest.importorskip("torch")
qwen4_moe = pytest.importorskip("transformers.models.qwen4_moe")

IMAGE, START, END, VIDEO = 100, 101, 102, 103
TEXT = dict(
    vocab_size=128,
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    rope_parameters=dict(
        rope_type="default",
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        mrope_section=[3, 3, 2],
        mrope_interleaved=True,
    ),
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=64,
    num_experts=8,
    num_experts_per_tok=2,
    hc_count=4,
    hc_lowrank=16,
    ple_layer_ids=[2],
    ple_embed_dim=64,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=101,
    make_ngram_vocab_size_divisible_by=8,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=8,
    indexer_compress_ratio=4,
    output_gate_type="sigmoid",
    layer_types=["linear_attention"] * 3 + ["indexed_attention"],
    eos_token_id=1,
    tie_word_embeddings=False,
)
VISION = dict(
    depth=2,
    hidden_size=32,
    intermediate_size=64,
    num_heads=2,
    patch_size=16,
    temporal_patch_size=2,
    spatial_merge_size=2,
    out_hidden_size=64,
    num_position_embeddings=64,
    in_channels=3,
)
# 24 patches, 2 x 3 tokens after the merge, starting inside a key block of 4.
GRID = (1, 4, 6)
PROMPT = [5, 6, 7, 8, 9, START] + [IMAGE] * 6 + [END] + list(range(10, 31))
FIRST, LAST = 6, 12
DECODED = [40, 41, 42]
# MLX_ENABLE_TF32 and the gap allowed. Full products: at most 9.6e-7 (2026-12-06,
# M4 Pro). MLX's default: 1.5e-3 (2026-12-24, M5 Ultra); without Neural Accelerators
# it is the same as full.
PRODUCTS = [
    pytest.param((0, 1e-4), id="full products"),
    pytest.param(
        (1, 5e-3),
        id="default products",
        marks=pytest.mark.skipif(
            not hasattr(mx, "config"), reason="mlx 0.32.4 has no mx.config"
        ),
    ),
]
CHUNKS = {
    "whole": (len(PROMPT),),
    "inside the image, then two after it": (9, 14, len(PROMPT)),
    "steps": tuple(range(1, len(PROMPT) + 1)),
}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    config = qwen4_moe.Qwen4MoeConfig(
        text_config=TEXT,
        vision_config=VISION,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=START,
        vision_end_token_id=END,
    )
    for c in (config, config.text_config, config.vision_config):
        c._attn_implementation = "eager"
    torch.manual_seed(0)
    ref = qwen4_moe.Qwen4MoeForConditionalGeneration(config).eval().float()
    # The init leaves norms and gates at 0 or 1, which would hide a wrong fold.
    with torch.no_grad():
        for p in ref.parameters():
            if p.dim() >= 1 and p.dtype.is_floating_point:
                p.add_(torch.randn_like(p) * 0.05)
    folder = tmp_path_factory.mktemp("qwen4_reference")
    weights = {}
    for k, v in ref.state_dict().items():
        # The family's checkpoints store the n-gram table in row shards.
        k = k.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight")
        weights[k] = mx.array(v.detach().numpy())
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    as_dict = config.to_dict()
    (folder / "config.json").write_text(json.dumps(as_dict))
    model, _ = utils.load_model(folder)
    tower = qwen3_vl.Tower(as_dict, folder, dtype=mx.float32)
    return ref, model.eval(), tower


@pytest.fixture(params=PRODUCTS)
def atol(request):
    switch, gap = request.param
    # mlx 0.32.4 keeps what conftest.py sets.
    config = getattr(mx, "config", None)
    with config.scoped_update(MLX_ENABLE_TF32=switch) if config else nullcontext():
        yield gap


def reference(ref, ids, pixels) -> np.ndarray:
    with torch.no_grad():
        out = ref(
            input_ids=torch.tensor([ids]),
            pixel_values=torch.tensor(pixels),
            image_grid_thw=torch.tensor([GRID]),
            mm_token_type_ids=torch.tensor([[int(t == IMAGE) for t in ids]]),
        )
    return out.logits[0].numpy()


@pytest.mark.parametrize("borders", CHUNKS.values(), ids=list(CHUNKS))
def test_the_logits_at_and_after_an_image_are_transformers(pair, borders, atol):
    ref, model, tower = pair
    pixels = np.random.RandomState(1).randn(24, 3 * 2 * 16 * 16).astype(np.float32)
    want = reference(ref, PROMPT + DECODED, pixels)
    (encoded,) = tower.encode(mx.array(pixels), mx.array([GRID]))
    pos, delta = qwen3_vl.positions(PROMPT, IMAGE, [GRID], 2)
    h = model.model.embed_tokens(mx.array([PROMPT]))
    h[0, FIRST:LAST] = encoded.features
    r = TEXT["indexer_compress_ratio"]
    cache = make_prompt_cache(model)
    outs = []
    for a, b in zip((0,) + borders[:-1], borders, strict=True):
        # The positions of the r - 1 tokens ahead of the call first.
        lo = a - (r - 1)
        p = np.pad(pos[:, max(lo, 0) : b], [(0, 0), (max(-lo, 0), 0)])
        outs.append(
            model(
                mx.array([PROMPT[a:b]]),
                cache=cache,
                input_embeddings=h[:, a:b],
                position_ids=mx.array(p)[:, None],
            )
        )
    for t in DECODED:
        outs.append(model(mx.array([[t]]), cache=cache, rope_offset=mx.array([delta])))
    got = np.array(mx.concatenate(outs, axis=1)[0])
    assert got.shape == want.shape
    np.testing.assert_allclose(got[:FIRST], want[:FIRST], atol=atol)
    np.testing.assert_allclose(got[FIRST:LAST], want[FIRST:LAST], atol=atol)
    np.testing.assert_allclose(got[LAST:], want[LAST:], atol=atol)
    assert (got.argmax(-1) == want.argmax(-1)).all()

"""Where the engine finds a checkpoint's text model (`layout.text_model`):
every layout the vendored model classes have gives the same three parts, and
what the engine builds from them - the trunk, the sizes, the KV check - holds
on a tiny random-weight model of each."""

import json
import sys
from functools import partial

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.models import (
    gemma3,
    gemma4,
    granite4_vision,
    mistral3,
    muse_glimmer,
    muse_spark,
    qwen3_5,
    qwen3_vl,
    qwen4_exp,
)
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache
from mlx_beam.engine import Engine, EngineDead, GenerationRequest, KVPolicy
from mlx_beam.engine.core import model_context_length, model_vocab_size
from mlx_beam.engine.layout import text_model
from mlx_beam.engine.priming import image_capabilities
from mlx_beam.engine.proposer import check_head, trunk
from tests.test_engine import GEMMA4_SHARED, TINY_QWEN35_WRAPPED, collect
from tests.test_model_classes import CLASSES
from tests.test_mrope import VL_CONFIG
from tests.test_quantized_kv import tiny_llama

GEMMA3 = dict(
    model_type="gemma3",
    vocab_size=64,
    text_config=dict(
        model_type="gemma3_text",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        sliding_window=8,
        sliding_window_pattern=2,
    ),
)
MUSE_SPARK = dict(
    model_type="muse_spark",
    text_config=dict(
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_hidden_layers=4,
        vocab_size=64,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0},
        layer_rope_theta=[10000.0, 0, 10000.0, 10000.0],
        layer_types=[
            "full_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
        ],
        sliding_window=8,
        final_logit_softcapping=30.0,
        output_multiplier=1.0,
        num_local_experts=4,
        num_experts_per_tok=2,
        moe_hidden_size=32,
        moe_intermediate_size=32,
    ),
)
QWEN4_EXP = dict(
    model_type="qwen4_exp",
    text_config=dict(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25},
        eos_token_id=1,
        full_attention_interval=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=101,
        ple_embed_dim=128,
        ple_layer_ids=[2],
    ),
)
# Three layouts: mlx-lm's wrappers (text model under `model.model`), the
# tree's Granite Vision view (`language_model`), qwen4_exp (no level between).
WRAPPERS = {
    "qwen3_5": (qwen3_5, TINY_QWEN35_WRAPPED),
    "qwen3_vl": (qwen3_vl, dict(model_type="qwen3_vl", text_config=VL_CONFIG)),
    "gemma3": (gemma3, GEMMA3),
    "gemma4": (
        gemma4,
        dict(model_type="gemma4", vocab_size=64, text_config=GEMMA4_SHARED),
    ),
    "mistral3": (mistral3, CLASSES["mistral3"]["cfg"]),
    "muse_glimmer": (muse_glimmer, CLASSES["muse_glimmer"]["cfg"]),
    "muse_spark": (muse_spark, MUSE_SPARK),
    "qwen4_exp": (qwen4_exp, QWEN4_EXP),
    "granite4_vision": (
        granite4_vision,
        dict(
            model_type="granite4_vision",
            text_config=CLASSES["granitemoehybrid"]["cfg"],
        ),
    ),
}
NESTED = ("granite4_vision",)
DIRECT = ("qwen4_exp",)
# mlx-lm runs muse_spark's attention through Metal kernels, no other path.
METAL = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels only")
# gemma4's head and its forward round alike on the GPU and Linux's CPU only.
GEMMA4_ROUNDS_APART = mx.default_device() == mx.cpu and sys.platform == "darwin"
GEMMA4_ROUNDING = pytest.mark.skipif(
    GEMMA4_ROUNDS_APART,
    reason="the Mac's CPU backend rounds gemma4's head and forward apart",
)


def cases(names, **marks):
    return [pytest.param(n, marks=marks[n]) if n in marks else n for n in names]


def wrapped(name, **text):
    module, cfg = WRAPPERS[name]
    cfg = dict(cfg)
    if text:
        cfg["text_config"] = {**cfg["text_config"], **text}
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    return model


def test_a_text_model_is_its_own_owner():
    model = tiny_llama()
    assert text_model(model) == (model, model.model, model.args)


@pytest.mark.parametrize("name", cases(WRAPPERS))
def test_a_wrapper_s_parts_are_found(name):
    model = wrapped(name)
    owner, inner, args = text_model(model)
    if name in NESTED:
        assert owner is model.language_model and inner is owner.model
        assert args is owner.args
    elif name in DIRECT:
        assert owner is model and inner is model.model
        assert args is model.args.text
    else:
        assert owner is model and inner is model.model.language_model
        # Muse Glimmer's wrapper has one args object for both.
        assert args is getattr(model.args, "text", model.args)
    # The parts are the text model's, not the wrapper's: the head would
    # read a hidden state of another width, the sizes would come back None.
    assert args.hidden_size == inner.embed_tokens.weight.shape[1]
    assert model_vocab_size(model) == inner.embed_tokens.weight.shape[0] == 64
    assert image_capabilities(model)["input_embeddings"]


@pytest.mark.parametrize(
    "name", cases(WRAPPERS, muse_spark=METAL, gemma4=GEMMA4_ROUNDING)
)
def test_a_wrapper_s_trunk_gives_its_logits(name):
    check_head(wrapped(name), [3, 7, 11, 13])


def test_a_wrapper_with_tied_embeddings_has_a_trunk():
    # The flag sits on the text args; read off the wrapper's, the trunk
    # looks for an lm_head the class does not build.
    model = wrapped("qwen4_exp", tie_word_embeddings=True)
    assert not hasattr(model, "lm_head")
    assert text_model(model).args is model.args.text
    check_head(model, [3, 7, 11, 13])
    assert image_capabilities(model)["input_embeddings"]


def test_a_class_without_a_text_model_has_no_trunk():
    class Bare:
        pass

    bare = Bare()
    assert text_model(bare) == (bare, None, None)
    with pytest.raises(ValueError, match="does not expose a text model"):
        trunk(bare)


def test_the_context_length_comes_from_the_text_args_of_a_wrapper():
    # Neither the wrapper's args nor its text_config dict carry the default.
    text = {
        k: v
        for k, v in TINY_QWEN35_WRAPPED["text_config"].items()
        if k != "max_position_embeddings"
    }
    model = qwen3_5.Model(
        qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text})
    )
    length = model.args.text.max_position_embeddings
    assert length and model_context_length(model) == length


def test_a_mistral_text_model_that_names_no_length_has_the_family_s(caplog):
    from mlx_beam.engine import ContextTooLong

    cfg = CLASSES["mistral3"]["cfg"]
    assert "max_position_embeddings" not in cfg["text_config"]
    model = mistral3.Model(mistral3.ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    assert model_context_length(model) == 131072
    with caplog.at_level("WARNING", logger="mlx_beam"):
        engine = Engine(model, max_context=200000)
    assert engine.max_context == 131072
    assert "max_context 200000 is above the model's 131072" in caplog.text
    with engine:
        assert engine.health()["max_context"] == 131072
        with pytest.raises(ContextTooLong):
            engine.submit(GenerationRequest([3] * 131072, max_tokens=1))


def test_the_gemma4_wrapper_hands_the_block_ids_to_its_text_model():
    """Who calls the wrapper gets the image-block mask as who calls the text
    model: the trunk's logits with the ids, and others than without them."""
    model = wrapped("gemma4", use_bidirectional_attention="vision")
    inner, head, _ = trunk(model)
    ids = mx.array([[3, 7, 11, 13, 17, 19, 5, 9]])
    blocks = mx.array([[-1, -1, 2, 2, 2, 2, -1, -1]], dtype=mx.int32)
    with_blocks = model(ids, block_ids=blocks)
    trunk_s = head(inner(ids, block_ids=blocks))
    # Gap 2.4e-7 on the Mac's CPU, 2.4 without the ids (2026-12-17, M5 Ultra).
    same = partial(mx.allclose, atol=1e-5) if GEMMA4_ROUNDS_APART else mx.array_equal
    assert with_blocks.shape == trunk_s.shape and same(with_blocks, trunk_s)
    assert not mx.allclose(with_blocks, model(ids), atol=1e-5)


def test_the_group_size_check_reads_a_wrapper_s_head_dim():
    model = wrapped("gemma4", head_dim=96, global_head_dim=96)
    engine = Engine(model, kv_policy=KVPolicy(bits=4, group_size=64))
    with pytest.raises(EngineDead, match="group size 64 does not divide") as exc:
        engine.start()
    assert "the 96 values a head" in str(exc.value)


@pytest.mark.parametrize("name", cases(["muse_spark", "gemma3"], muse_spark=METAL))
def test_a_wrapper_prefilled_through_its_trunk_decodes_as_its_own_forward(name):
    model = wrapped(name)
    prompt = [3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt]), cache=cache)[0, -1]
    want = []
    for _ in range(6):
        want.append(mx.argmax(logits).item())
        logits = model(mx.array([[want[-1]]]), cache=cache)[0, -1]
    with Engine(model, prefill_step_size=4, prefill_slice=4) as engine:
        assert collect(engine.submit(GenerationRequest(prompt, max_tokens=6))) == want


def test_a_checkpoint_under_the_wrapper_s_former_names_loads_as_it_was(tmp_path):
    # A conversion made before mlx-lm's models became packages carries
    # `language_model.*` names, in its per-path quantization map too.
    def predicate(path, module):
        if not hasattr(module, "to_quantized") or "embed_tokens" in path:
            return False
        return {"bits": 8, "group_size": 32} if "layers.0." in path else True

    def former(name):
        inner = "model.language_model."
        if name.startswith(inner):
            return "language_model.model." + name.removeprefix(inner)
        return "language_model." + name

    model, config = utils.quantize_model(
        wrapped("qwen3_5"), dict(TINY_QWEN35_WRAPPED), 32, 4, quant_predicate=predicate
    )
    for key in ("quantization", "quantization_config"):
        config[key] = {
            former(k) if isinstance(v, dict) else k: v for k, v in config[key].items()
        }
    assert any(k.startswith("language_model.model.") for k in config["quantization"])
    weights = {former(k): v for k, v in tree_flatten(model.parameters())}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded, _ = utils.load_model(tmp_path)
    x = mx.array([[3, 7, 11, 13]])
    assert mx.array_equal(loaded(x), model(x)).item()
    # The map's names match no module of the class now; the loader reads
    # each projection's width off its tensors.
    assert loaded.layers[0].linear_attn.in_proj_qkv.bits == 8
    assert loaded.layers[1].self_attn.q_proj.bits == 4


@pytest.mark.parametrize("prefix", ["", "model."])
def test_muse_glimmer_loads_with_its_tower_under_either_layout(tmp_path, prefix):
    # The text model's sanitize drops what the vision package loads itself;
    # a strict load fails on any of it that stays.
    model = wrapped("muse_glimmer")
    weights = dict(tree_flatten(model.parameters()))
    for part in ("vision_tower.blocks.0", "vision_adapter.fc", "vision_projection"):
        weights[f"{prefix}{part}.weight"] = mx.zeros((4, 8))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = CLASSES["muse_glimmer"]["cfg"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded, _ = utils.load_model(tmp_path)
    x = mx.array([[3, 7, 11, 13]])
    assert mx.array_equal(loaded(x), model(x)).item()

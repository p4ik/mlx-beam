"""The checks of the start that ask the model give the verdict of the warm-up,
and read no weight."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_beam._vendor.mlx_lm.models import (
    dbrx,
    flint,
    gemma2,
    llama,
    phi,
    stablelm,
)
from mlx_beam._vendor.mlx_lm.models.cache import KVCache
from mlx_beam.cli import check_model_flags
from mlx_beam.engine import Engine, EngineDead, KVPolicy
from mlx_beam.engine.lookup import LookupProposer
from mlx_beam.engine.trace import check_caches
from tests import test_model_classes_text as text_classes
from tests.test_model_classes import CLASSES
from tests.test_quantized_kv import TINY_LLAMA

ASKED = {
    "plain": (KVPolicy(), False),
    "bits": (KVPolicy(bits=8, group_size=32), False),
    "wide groups": (KVPolicy(bits=8, group_size=128), False),
    "quantized prefill": (KVPolicy(bits=8, group_size=64, prefill="quantized"), False),
    "drafts": (KVPolicy(), True),
}
SIZES = dict(
    hidden_size=128,
    num_hidden_layers=2,
    intermediate_size=256,
    num_attention_heads=2,
    num_key_value_heads=2,
    vocab_size=128,
)
# Attentions of their own, which read the cache another way than the shared one.
OWN = {
    "flint-64": (flint, {**text_classes.FLINT, "head_dim": 64}),
    "gemma2": (
        gemma2,
        {**SIZES, "model_type": "gemma2", "head_dim": 64, "rms_norm_eps": 1e-6},
    ),
    "phi": (phi, {**SIZES, "model_type": "phi", "partial_rotary_factor": 0.5}),
    "stablelm": (
        stablelm,
        {
            **SIZES,
            "model_type": "stablelm",
            "rope_theta": 10000.0,
            "use_qkv_bias": False,
            "partial_rotary_factor": 0.25,
            "layer_norm_eps": 1e-5,
            "use_cache": True,
        },
    ),
    # Its routing asks for a value.
    "dbrx": (
        dbrx,
        dict(
            model_type="dbrx",
            vocab_size=128,
            d_model=128,
            n_layers=2,
            n_heads=2,
            ffn_config=dict(ffn_hidden_size=128, moe_num_experts=4, moe_top_k=2),
            attn_config=dict(kv_n_heads=2, clip_qkv=8, rope_theta=10000.0),
        ),
    ),
}
NAMES = sorted({*CLASSES, *text_classes.TEXT, *text_classes.REFUSED, *OWN})


def tiny(name):
    if name in OWN:
        module, cfg = OWN[name]
        model = module.Model(module.ModelArgs.from_dict(cfg))
        mx.eval(model.parameters())
        return model
    if name not in CLASSES:
        return text_classes.tiny(name)
    module = CLASSES[name]["module"]
    model = module.Model(module.ModelArgs.from_dict(CLASSES[name]["cfg"]))
    mx.eval(model.parameters())
    return model


def refused(call) -> bool:
    try:
        call()
    except (ValueError, EngineDead):
        return True
    return False


@pytest.mark.parametrize("asked", ASKED)
@pytest.mark.parametrize("name", text_classes.cases(NAMES))
def test_the_start_says_what_the_warm_up_says(name, asked):
    policy, drafts = ASKED[asked]
    model = tiny(name)
    proposer = LookupProposer(3, 16) if drafts else None
    engine = Engine(model, kv_policy=policy, proposer=proposer)
    try:
        dies = refused(engine.start)
    finally:
        engine.stop()
    args = SimpleNamespace(prompt_cache_dir=None, draft_model=None, lookup=drafts)
    assert refused(lambda: check_model_flags(args, model, policy)) == dies


def test_an_error_in_the_model_s_own_code_is_a_reason_to_stop():
    """What a forward raises here it raises with weights too."""
    for name, drafts, said in (
        ("gemma2", False, "cannot read a quantized KV cache, leave the KV bits out"),
        ("phi", True, "cannot take drafts"),
    ):
        policy = KVPolicy() if drafts else KVPolicy(bits=8)
        with pytest.raises(ValueError, match=said):
            check_caches(tiny(name), policy, drafts=drafts)


def test_the_trace_reads_no_weight():
    """A model of 26 GB, on any machine."""
    sizes = dict(hidden_size=8192, intermediate_size=32768, vocab_size=128000)
    model = llama.Model(llama.ModelArgs(**{**TINY_LLAMA, **sizes, "head_dim": 2048}))
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    check_caches(model, KVPolicy(bits=8), drafts=True)
    assert mx.get_peak_memory() - before < 2**20


def test_a_forward_that_needs_a_value_is_left_to_the_warm_up(caplog):
    """Its routing reads what the weights gave: no verdict, and no computing."""

    class Routes(nn.Module):
        layers = [nn.Identity()]

        def make_cache(self):
            return [KVCache()]

        def __call__(self, tokens, cache=None):
            if tokens.sum().item() > 0:
                raise AssertionError("the trace computed a value")
            return tokens

    with caplog.at_level("INFO"):
        check_caches(Routes(), KVPolicy(), drafts=False)
    assert "checked at the warm-up only" in caplog.text

"""The Qwen4 MoE family (`model_type` qwen4_moe, package qwen4_exp): its
checkpoint layouts through the model's sanitize, a checkpoint packed per
module, in the layout the converted checkpoints have, through the loader,
and what the engine does with the caches of the class - a pair of caches
on an attention layer, recurrent state on the others."""

import collections
import copy
import json
import math
import re

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from mlx_beam import download
from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.models import qwen4_exp
from mlx_beam._vendor.mlx_lm.models.cache import CacheList, make_prompt_cache
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.checkpoint import _FOLD_ONE
from mlx_beam.engine import Engine, EngineDead, GenerationRequest, KVPolicy, exact
from mlx_beam.engine.core import ONE_AT_A_TIME
from mlx_beam.engine.proposer import bundled_head_files, load_bundled_head
from mlx_beam.engine.speculative import width_check
from tests import test_latent_attention as latent
from tests import test_model_classes_text as classes
from tests.test_engine import IDENTITY, assert_same_entry, persistent, run, wait_loaded
from tests.test_layout import QWEN4_EXP
from tests.test_model_classes import SYSTEM, A, B, collect, plain

TABLE = "layers.1.ple.ple_embedding.ngram_embedding."
# (prefix, norms stored as `w` for a `1 + w` scale, name of a table shard)
LAYOUTS = {
    "hf": ("model.language_model.", True, "shard_"),
    "mlx-vlm": ("language_model.model.", True, "shards."),
    "tensorfold": ("language_model.model.", False, "shard_"),
    "mlx-lm": ("model.", False, "shards."),
}
# The converted checkpoint's config: the family name on top, the text model
# with widths every packing below divides.
MOE = dict(
    model_type="qwen4_moe",
    eos_token_id=[2, 1],
    tie_word_embeddings=False,
    language_model_only=False,
    image_token_id=60,
    vision_config=dict(depth=1, hidden_size=32, patch_size=16),
    text_config=dict(
        model_type="qwen4_moe_text",
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_parameters=dict(
            mrope_interleaved=True,
            mrope_section=[11, 11, 10],
            partial_rotary_factor=0.25,
            rope_theta=10000000,
            type="default",
        ),
        eos_token_id=1,
        full_attention_interval=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        output_gate_type="sigmoid",
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        hc_count=4,
        hc_lowrank=64,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=101,
        ple_embed_dim=256,
        ple_conv_kernel_size=4,
        ple_layer_ids=[2],
        split_ngram_parts=8,
        mtp=dict(num_hidden_layers=1, layer_types=["full_attention"]),
    ),
)
PROMPT = [5, 9, 2, 33, 60, 17, 4, 4, 21, 8, 13, 40]


def tiny(config=QWEN4_EXP, seed=0):
    mx.random.seed(seed)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    # As the loader leaves a model: in training mode the attention reads
    # all keys under a mask, never the picked ones alone.
    return model.eval()


def packed(model, *args, **kwargs):
    ref = copy.deepcopy(model)
    nn.quantize(ref, *args, **kwargs)
    mx.eval(ref.parameters())
    return ref.eval()


def flat(model):
    return dict(tree_flatten(model.parameters()))


def differing(got, want):
    return [k for k, v in want.items() if not mx.array_equal(got[k], v)]


def as_checkpoint(
    model, prefix, folded, shard, *, shards=4, scale=2.0, filler=False
) -> dict:
    """The model's weights under a checkpoint's names: the block inject of
    a layer apart from its mix down, the n-gram tables as equal row shards
    with padding rows, and the table's scale as a tensor of its own."""
    rank = model.args.text.hc_lowrank
    ckpt = {}
    for k, v in flat(model).items():
        if folded and k.endswith(_FOLD_ONE):
            v = v - 1
        ckpt[k.replace("model.", prefix, 1)] = v
    for k in [k for k in ckpt if k.endswith("input_mix_weight_down.weight")]:
        p = k[: -len("weight")]
        inject = p.replace("input_mix_weight_down", "block_inject_weight")
        # The mixer after the last layer has no inject rows.
        if ckpt[k].shape[0] == rank:
            continue
        for name in ("weight", "scales", "biases"):
            if p + name in ckpt:
                v = ckpt.pop(p + name)
                ckpt[p + name], ckpt[inject + name] = v[:rank], v[rank:]
    p = prefix + TABLE
    heads = len(model.model.layers[1].ple.ple_embedding.ngram_embedding)
    ckpt[p + "weight_scale"] = mx.array([scale])
    for name in ("weight", "scales", "biases"):
        if f"{p}0.{name}" not in ckpt:
            continue
        table = mx.concatenate([ckpt.pop(f"{p}{h}.{name}") for h in range(heads)])
        floating = mx.issubdtype(table.dtype, mx.floating)
        if floating:
            table = table / scale
        pad = (math.ceil(table.shape[0] / 128) * 128 - table.shape[0], table.shape[1])
        if not filler:
            rows = mx.zeros(pad, dtype=table.dtype)
        elif floating:
            rows = mx.random.normal(pad).astype(table.dtype)
        else:
            rows = mx.random.randint(1, 1 << 30, pad).astype(table.dtype)
        table = mx.concatenate([table, rows])
        for i, part in enumerate(mx.split(table, shards)):
            ckpt[f"{p}{shard}{i}.{name}"] = part
    return ckpt


@pytest.mark.parametrize("prefix, folded, shard", LAYOUTS.values(), ids=list(LAYOUTS))
def test_each_checkpoint_layout_sanitizes_to_the_model_s_weights(prefix, folded, shard):
    ref = packed(
        tiny(),
        32,
        4,
        class_predicate=lambda _, m: hasattr(m, "to_quantized")
        and m.weight.shape[-1] % 32 == 0,
    )
    weights = flat(ref)
    assert set(ref.sanitize(weights)) == set(weights)
    out = ref.sanitize(as_checkpoint(ref, prefix, folded, shard))
    assert set(out) == set(weights)
    assert differing(out, weights) == []


def test_the_family_name_resolves_to_the_package():
    assert utils.MODEL_REMAPPING.get("qwen4_moe") == "qwen4_exp"
    model_class, args_class = utils._get_classes({"model_type": "qwen4_moe"})
    assert model_class is qwen4_exp.Model and args_class is qwen4_exp.ModelArgs


def test_a_config_as_transformers_saves_it_reads_as_the_package_s():
    kinds = ["linear_attention"] * 3
    text = {**QWEN4_EXP["text_config"], "layer_types": kinds + ["indexed_attention"]}
    moe = qwen4_exp.ModelArgs.from_dict(
        {"model_type": "qwen4_moe", "text_config": text}
    )
    assert moe.text.layer_types == kinds + ["full_attention"]


def test_experts_stored_one_by_one_are_stacked():
    model = tiny()
    weights = flat(model)
    ckpt = as_checkpoint(model, "model.language_model.", True, "shard_")
    for k in [k for k in ckpt if ".switch_mlp." in k]:
        base, proj = k[: -len(".weight")].split(".switch_mlp.")
        for e, w in enumerate(ckpt.pop(k)):
            ckpt[f"{base}.experts.{e}.{proj}.weight"] = w
    out = model.sanitize(ckpt)
    assert set(out) == set(weights)
    assert differing(out, weights) == []


def test_an_fp8_weight_takes_its_block_scales():
    model = tiny()
    weights = flat(model)
    mixer = "model.hyper_connection_mixer.input_mix_weight_"
    ckpt, want = dict(weights), {}
    # 256 x 16 and 16 x 256: two blocks of 128 down, two across.
    for k in (mixer + "up.weight", mixer + "down.weight"):
        m, n = weights[k].shape
        scale = mx.random.uniform(0.5, 2.0, (math.ceil(m / 128), math.ceil(n / 128)))
        ckpt[k] = mx.to_fp8(weights[k])
        ckpt[k + "_scale_inv"] = scale
        each = mx.repeat(mx.repeat(scale, 128, axis=0), 128, axis=1)[:m, :n]
        want[k] = (mx.from_fp8(ckpt[k], dtype=mx.bfloat16) * each).astype(mx.bfloat16)
    out = model.sanitize(ckpt)
    assert set(out) == set(weights)
    assert differing(out, {**weights, **want}) == []
    assert all(out[k].dtype == mx.bfloat16 for k in want)


def test_an_fp8_table_takes_the_table_s_scale():
    model = tiny()
    weights = flat(model)
    ckpt, want = dict(weights), {}
    ckpt[f"model.{TABLE}weight_scale"] = mx.array([0.5])
    for k in [k for k in weights if k.startswith(f"model.{TABLE}")]:
        ckpt[k] = mx.to_fp8(weights[k])
        want[k] = mx.from_fp8(ckpt[k], dtype=mx.float32) * 0.5
    out = model.sanitize(ckpt)
    assert set(out) == set(weights)
    assert len(want) == 4 and differing(out, {**weights, **want}) == []


def test_the_tower_and_the_head_are_dropped_under_either_prefix():
    model = tiny()
    weights = flat(model)
    prefixes = ("vision_tower.", "model.vision_tower.", "visual.", "model.visual.")
    extra = {f"{p}blocks.0.norm1.weight": mx.ones(4) for p in prefixes}
    extra |= {f"{p}fc_hidden.weight": mx.ones((4, 4)) for p in ("mtp.", "model.mtp.")}
    assert set(model.sanitize({**weights, **extra})) == set(weights)


def packing(path, module):
    """Bits and group size by the kind of module, as a mixed-precision
    conversion assigns them; the MoE router stays at model precision."""
    if not hasattr(module, "to_quantized") or path.endswith("mlp.gate"):
        return False
    if ".ngram_embedding." in path:
        return {"bits": 4, "group_size": 32}
    if ".switch_mlp." in path:
        return {"bits": 4, "group_size": 64}
    if path == "lm_head":
        return {"bits": 6, "group_size": 64}
    if ".shared_expert." in path:
        return {"bits": 8, "group_size": 128}
    return {"bits": 8, "group_size": 64}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """(folder, reference model): a converted checkpoint as the family's
    are laid out - text model under `language_model.`, the draft head and
    the tower beside it, two weight files with an index."""
    folder = tmp_path_factory.mktemp("qwen4_moe")
    ref = packed(tiny(MOE), class_predicate=packing)
    ckpt = as_checkpoint(
        ref, "language_model.model.", True, "shards.", shards=8, filler=True
    )
    ckpt = {
        ("language_model." + k if k.startswith("lm_head.") else k): v
        for k, v in ckpt.items()
    }
    table = ref.model.layers[1].ple.ple_embedding
    p = "language_model.model.layers.1.ple.ple_embedding."
    ckpt[p + "layer_multipliers"] = table._mults
    ckpt[p + "ngram_heads_vocab_sizes"] = table._sizes
    ckpt[p + "ngram_heads_offsets"] = table._offsets
    for name in ("mtp.fc_embedding", "mtp.fc_hidden", "mtp.layers.0.mlp.gate"):
        ckpt[name + ".weight"] = mx.random.normal((128, 128))
    ckpt["mtp.pre_fc_norm_hidden.weight"] = mx.zeros(128)
    ckpt["vision_tower.patch_embed.proj.weight"] = mx.random.normal((32, 16))
    ckpt["vision_tower.blocks.0.norm1.weight"] = mx.ones(32)
    # The map is keyed by checkpoint paths and names other packings than
    # the tensors hold: a loader that read it would not load this folder.
    quantization = {"group_size": 64, "bits": 4, "mode": "affine"}
    for k in ckpt:
        if k.endswith(".scales"):
            quantization[k[: -len(".scales")]] = {"bits": 2, "group_size": 16}
    config = {**MOE, "quantization": quantization, "quantization_config": quantization}
    (folder / "config.json").write_text(json.dumps(config))
    keys = sorted(ckpt)
    files = {
        "model-00001-of-00002.safetensors": keys[: len(keys) // 2],
        "model-00002-of-00002.safetensors": keys[len(keys) // 2 :],
    }
    for name, part in files.items():
        mx.save_safetensors(str(folder / name), {k: ckpt[k] for k in part})
    index = {k: name for name, part in files.items() for k in part}
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": index})
    )
    return folder, ref


def test_a_checkpoint_packed_per_module_loads_by_its_tensors(checkpoint):
    folder, ref = checkpoint
    loaded, _ = utils.load_model(folder)
    want, got = flat(ref), flat(loaded)
    assert set(got) == set(want)
    assert differing(got, want) == []
    layer = loaded.model.layers[1]
    found = {
        "table": layer.ple.ple_embedding.ngram_embedding[0],
        "experts": layer.mlp.switch_mlp.down_proj,
        "head": loaded.lm_head,
        "shared expert": layer.mlp.shared_expert.up_proj,
        "embedding": loaded.model.embed_tokens,
        "block inject": layer.mlp_hyper_connection.input_mix_weight_down,
    }
    assert {k: (m.bits, m.group_size) for k, m in found.items()} == {
        "table": (4, 32),
        "experts": (4, 64),
        "head": (6, 64),
        "shared expert": (8, 128),
        "embedding": (8, 64),
        "block inject": (8, 64),
    }
    assert type(layer.mlp.gate) is nn.Linear
    x = mx.array([PROMPT])
    assert mx.array_equal(loaded(x), ref(x))


def test_the_engine_decodes_a_loaded_checkpoint_as_its_own_forward(checkpoint):
    loaded, _ = utils.load_model(checkpoint[0])
    with Engine(loaded) as engine:
        out = collect(engine.submit(GenerationRequest(SYSTEM + A, max_tokens=6)))
    assert out == classes.own_forward(loaded, SYSTEM + A, 6)


def test_the_exact_switch_counts_every_projection(checkpoint):
    loaded, _ = utils.load_model(checkpoint[0])
    kinds = collections.Counter(type(m).__name__ for _, m in loaded.named_modules())
    swapped = exact.install(loaded)
    counts = exact.counts(loaded)
    # A router a layer, which is not packed, and a block of experts.
    assert kinds["QuantizedLinear"] == 57 and kinds["Linear"] == 4
    embeddings = kinds["QuantizedEmbedding"]
    assert counts == {"linear": 57 + 4, "switch": 4, "embedding": embeddings}
    after = {type(m).__name__ for _, m in loaded.named_modules()}
    assert not after & {"Linear", "QuantizedLinear", "SwitchGLU", "QuantizedEmbedding"}
    exact.uninstall(swapped)


def test_the_bundled_head_is_found_and_an_incomplete_one_refused(checkpoint):
    folder, _ = checkpoint
    loaded, _ = utils.load_model(folder)
    files, _ = bundled_head_files(folder, verify=False)
    assert [f.name for f in files] == ["model-00002-of-00002.safetensors"]
    # Four of the head's tensors: its form, but no layer to load.
    with pytest.raises(ValueError, match=r"Missing \d+ parameters"):
        load_bundled_head(loaded, folder)


VERIFY = ("auto", "off", "on")


@pytest.mark.parametrize(
    "model_type,proposing,verify,refused",
    [
        ("deepseek_v32", ["--lookup"], "on", True),
        ("deepseek_v32", ["--draft-model", "bundled"], "on", True),
        ("deepseek_v32", ["--lookup"], "auto", False),
        ("deepseek_v32", ["--lookup"], "off", False),
        ("deepseek_v32", [], "on", False),
        ("qwen4_moe", ["--lookup"], "on", False),
        ("qwen4_exp", ["--lookup"], "on", False),
    ],
)
def test_the_kernels_coverage_is_read_before_the_load(
    tmp_path, model_type, proposing, verify, refused
):
    """Read from config.json by the loader's classes, with the class's default
    where the file names no value: a proposer asked for under `on` stops the
    start with the reason where a sparse attention is not reached; every other
    case passes."""
    from types import SimpleNamespace

    from mlx_beam.cli import StartupError, check_kernels_coverage
    from tests.test_speculative import TINY_DSA

    config = TINY_DSA if model_type == "deepseek_v32" else MOE
    config = {k: v for k, v in config.items() if k != "sparse_prefill"}
    (tmp_path / "config.json").write_text(
        json.dumps(config | {"model_type": model_type})
    )
    args = SimpleNamespace(
        lookup="--lookup" in proposing,
        draft_model="bundled" if "--draft-model" in proposing else None,
        exact_verify=verify,
    )
    if not refused:
        check_kernels_coverage(tmp_path, args)
        return
    with pytest.raises(StartupError) as stopped:
        check_kernels_coverage(tmp_path, args)
    reason = str(stopped.value)
    assert model_type in reason and "sparse_prefill" in reason
    assert "positions" not in reason


def test_a_config_the_kernels_coverage_cannot_read_stops_the_start(tmp_path):
    from types import SimpleNamespace

    from mlx_beam.cli import StartupError, check_kernels_coverage

    config = {k: v for k, v in MOE.items() if k != "model_type"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = SimpleNamespace(lookup=True, draft_model=None, exact_verify="on")
    with pytest.raises(StartupError, match="config.json"):
        check_kernels_coverage(tmp_path, args)


def test_a_config_its_class_refuses_stops_the_start_with_the_reason(tmp_path):
    """A configuration class that refuses what config.json asks for
    (NotImplementedError) stops the start with its reason, not a traceback."""
    from types import SimpleNamespace

    from mlx_beam.cli import StartupError, check_kernels_coverage

    config = {
        "model_type": "nanbeige",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 128,
        "loop_share_kv": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = SimpleNamespace(lookup=True, draft_model=None, exact_verify="on")
    with pytest.raises(StartupError) as refused:
        check_kernels_coverage(tmp_path, args)
    assert "config.json" in str(refused.value)
    assert "NotImplementedError" in str(refused.value)


@pytest.mark.parametrize("model_type", ["qwen4_moe", "a_family_of_its_own"])
def test_a_checkpoint_with_its_own_class_is_left_to_the_engine(tmp_path, model_type):
    """A checkpoint that builds its own class (`model_file`, under
    --trust-remote-code) is not read through a vendored class before the
    load: the engine checks the class it loads."""
    from types import SimpleNamespace

    from mlx_beam.cli import StartupError, check_kernels_coverage

    config = {**MOE, "model_type": model_type, "model_file": "model.py"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = SimpleNamespace(lookup=True, draft_model=None, exact_verify="on")
    try:
        check_kernels_coverage(tmp_path, args)
    except StartupError as e:
        refused = str(e)
    else:
        refused = None
    assert refused is None


class Started(Exception):
    """The engine started; the test holds it."""


def serve_until_started(monkeypatch, folder, model, *flags):
    """`beam serve` on `folder`'s config.json with the load handing `model`:
    the engine it started, or the exit code."""
    import socket
    from types import SimpleNamespace

    from mlx_beam import modalities
    from mlx_beam.cli import main
    from mlx_beam.families import Markers

    tokenizer = SimpleNamespace(
        has_chat_template=True,
        vocabulary_source="test",
        tool_parser_type=None,
        think_markers=Markers(),
    )
    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: tokenizer)
    monkeypatch.setattr(utils, "load_model", lambda *a, **k: (model, {}))
    monkeypatch.setattr(modalities, "load_frontend", lambda *a, **k: (None, None))
    start = Engine.start

    def started(engine):
        start(engine)
        raise Started(engine)

    monkeypatch.setattr(Engine, "start", started)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    argv = ["serve", "--model", str(folder), "--host", "127.0.0.1", "--port", port]
    try:
        return main([*argv, *flags])
    except Started as e:
        return e.args[0]


@pytest.mark.parametrize(
    "flags, rows, source",
    [
        ([], 8, "default"),
        (["--decode-concurrency", "auto"], 8, "default"),
        (["--decode-concurrency", "3"], 3, "flag"),
        (["--prompt-concurrency", "12"], 12, "as --prompt-concurrency"),
        (["--exact-verify", "on"], 1, ONE_AT_A_TIME),
        (["--exact-verify", "on", "--decode-concurrency", "1"], 1, ONE_AT_A_TIME),
    ],
)
def test_the_start_says_how_many_requests_run_and_why(
    checkpoint, flags, rows, source, monkeypatch, caplog
):
    folder, _ = checkpoint
    with caplog.at_level("INFO"):
        engine = serve_until_started(monkeypatch, folder, tiny(MOE), *flags)
    try:
        batching = engine.health()["batching"]
    finally:
        engine.stop()
    told = batching["decode_concurrency"], batching["decode_concurrency_source"]
    assert told == (rows, source)
    line = f"decode concurrency {rows} ({source}; default 8)"
    assert (line in caplog.text) is (rows != 8)


@pytest.mark.parametrize("verify", ["auto", "off"])
def test_this_family_speculates_with_the_block_verify(
    checkpoint, verify, monkeypatch, caplog
):
    """No family is left plain: under `auto`, the default, and under `off`
    the server speculates on this family with the block verify; /health and
    the log name the setting and the verify it chose."""
    import logging

    folder, _ = checkpoint
    loaded, _ = utils.load_model(folder)
    flags = ["--lookup"] + ([] if verify == "auto" else ["--exact-verify", verify])
    with caplog.at_level(logging.INFO):
        engine = serve_until_started(monkeypatch, folder, loaded, *flags)
    assert isinstance(engine, Engine), engine
    try:
        spec = engine.health()["speculative"]
    finally:
        engine.stop()
    assert spec["active"] and spec["cycles"] >= 1
    assert spec.get("exact_verify") == verify and spec["mode"] == "block"
    assert f"exact_verify {verify} runs the block verify" in caplog.text


def test_flash_next_speculates_under_auto(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(QWEN4_EXP))
    engine = serve_until_started(monkeypatch, tmp_path, tiny(), "--lookup")
    assert isinstance(engine, Engine), engine
    try:
        spec = engine.health()["speculative"]
    finally:
        engine.stop()
    assert spec["active"] and spec["cycles"] >= 1
    assert spec.get("exact_verify") == "auto" and spec["mode"] == "block"


def no_download(monkeypatch) -> list:
    """The models the start asked to fetch; each fetch ends the start."""
    fetched = []

    def fetch(model, *args, **kwargs):
        fetched.append(model)
        raise ValueError("this test fetches nothing")

    monkeypatch.setattr(download, "fetch_weights", fetch)
    return fetched


@pytest.mark.parametrize("proposing", [["--lookup"], ["--draft-model", "bundled"]])
def test_the_exact_verify_stops_a_family_before_the_download(
    tmp_path, proposing, monkeypatch, caplog
):
    """The switch does not reach the sparse attention of this family: the start
    ends with exit code 3 and the reason, read from config.json alone, before
    the weights are fetched."""
    from tests.test_speculative import TINY_DSA

    (tmp_path / "config.json").write_text(json.dumps(TINY_DSA))
    fetched = no_download(monkeypatch)
    flags = [*proposing, "--exact-verify", "on"]
    code = serve_until_started(monkeypatch, tmp_path, None, *flags)
    assert code == 3 and fetched == []
    assert "sparse_prefill" in caplog.text and "positions" not in caplog.text


@pytest.mark.parametrize("value", ["positions", "kernels"])
def test_the_server_names_the_verifies_it_has(value, tmp_path, monkeypatch, capsys):
    (tmp_path / "config.json").write_text(json.dumps(MOE))
    no_download(monkeypatch)
    flags = ["--lookup", "--exact-verify", value]
    with pytest.raises(SystemExit) as refused:
        serve_until_started(monkeypatch, tmp_path, None, *flags)
    assert refused.value.code == 2
    err = capsys.readouterr().err
    assert "--exact-verify" in err and f"invalid choice: '{value}'" in err
    assert all(known in err.rpartition("choose from")[2] for known in VERIFY)


@pytest.mark.parametrize("verify", VERIFY)
def test_another_family_runs_the_verify_it_asks_for(tmp_path, verify, monkeypatch):
    """A family whose recurrent layers are taken back: `auto` and `off` are
    the block verify, `on` keeps its kernels; /health names the
    setting beside the verify."""
    from tests.test_engine import TINY_QWEN35_WRAPPED
    from tests.test_speculative import tiny_qwen35

    (tmp_path / "config.json").write_text(json.dumps(TINY_QWEN35_WRAPPED))
    flags = ["--lookup"] + ([] if verify == "auto" else ["--exact-verify", verify])
    engine = serve_until_started(monkeypatch, tmp_path, tiny_qwen35(), *flags)
    assert isinstance(engine, Engine), engine
    try:
        spec = engine.health()["speculative"]
    finally:
        engine.stop()
    assert spec["active"] and spec["cycles"] >= 1
    assert spec.get("exact_verify") == verify
    assert spec["mode"] == ("kernels" if verify == "on" else "block")


def test_the_lookup_serves_this_family_under_the_positions_verify(
    checkpoint, monkeypatch
):
    """One token per forward takes nothing back: copies the model keeps and
    copies it refuses are served, every token the plain run's."""
    from mlx_beam.engine import core
    from mlx_beam.engine.lookup import LookupProposer

    folder, _ = checkpoint
    loaded, _ = utils.load_model(folder)

    def broken_period(context, logits):
        """A period of 5 the model breaks every 23rd token: copies that
        hold and copies it refuses."""
        t = context.size
        token = 9 if t % 23 == 0 else 1 + t % 5
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    real = core._logits_processors
    monkeypatch.setattr(core, "_logits_processors", lambda p: [*real(p), broken_period])
    request = GenerationRequest([1 + t % 5 for t in range(20)], max_tokens=40)
    with Engine(loaded) as engine:
        truth = collect(engine.submit(request))
    lookup = LookupProposer(3, 16)
    engine = Engine(
        loaded, proposer=lookup, max_draft_tokens=3, exact_verify="positions"
    )
    with engine:
        spec = engine.speculator
        cycles, drafted, accepted = spec.cycles, lookup.drafted, lookup.accepted
        out = collect(engine.submit(request))
        assert spec.mode == "positions" and spec.cycles > cycles
    assert out == truth and 9 in out
    assert 0 < lookup.accepted - accepted < lookup.drafted - drafted


METAL = pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="Metal kernels only",
)


def exact_model(dtype, **text):
    """A tiny model, packed as the converted checkpoints are, for an exact forward:
    of widths that the kernels of the projections and of the attention take."""
    sizes = {"hidden_size": 512, "head_dim": 64}
    model = tiny(MOE | {"text_config": MOE["text_config"] | sizes | text})
    model.set_dtype(dtype)
    model = packed(model, class_predicate=packing)
    exact.install(model)
    return model


@METAL
@pytest.mark.exactness
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32], ids=str)
@pytest.mark.parametrize("width", [2, 4, 9, 17])
@pytest.mark.parametrize("context", [3, 7, 30])
@pytest.mark.parametrize("bits", [None, 8])
def test_an_exact_verify_gives_the_bytes_of_single_steps(bits, context, width, dtype):
    """From contexts where all keys fit the indexer's budget of 8, where it runs out
    inside the block, and where every query picks its keys."""
    prompt = [3 + (i * 7) % 50 for i in range(context)]
    model, policy = exact_model(dtype), KVPolicy(bits=bits)
    found = width_check(model, policy, prompt, width, exact=True)
    assert found["block_equals_positions"], found


@METAL
@pytest.mark.exactness
@pytest.mark.parametrize("bits", [None, 8])
def test_an_exact_verify_reads_as_many_keys_as_each_step_did(bits):
    """From 1,024 keys on MLX takes another attention kernel on a Max or an Ultra; the
    steps of this block reach them at its third token."""
    model = exact_model(mx.float32, indexer_budget=4096)
    prompt = [3 + (i * 7) % 50 for i in range(1021)]
    found = width_check(model, KVPolicy(bits=bits), prompt, 4, exact=True)
    assert found["block_equals_positions"], found


def test_prefill_and_steps_equal_a_whole_prefill_past_the_indexer_budget():
    model = tiny()
    a = mx.array([list(range(2, 24))])
    assert a.shape[1] > model.args.text.indexer_budget
    whole = model(a)
    cache = make_prompt_cache(model)
    steps = [model(a[:, :15], cache=cache)]
    steps += [model(a[:, i : i + 1], cache=cache) for i in range(15, 22)]
    assert mx.allclose(whole, mx.concatenate(steps, axis=1), atol=1e-4)


def test_the_engine_s_prefill_in_slices_decodes_as_a_whole_prefill():
    model = tiny()
    prompt = SYSTEM + A
    with Engine(model, prefill_step_size=4, prefill_slice=4) as engine:
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=6)))
    assert out == classes.own_forward(model, prompt, 6)


def test_two_rows_decode_as_each_alone():
    model = tiny()
    prompts = [SYSTEM + A, SYSTEM[:10] + B]
    alone = [classes.own_forward(model, p, 6) for p in prompts]
    with Engine(model) as engine:
        streams = [engine.submit(GenerationRequest(p, max_tokens=6)) for p in prompts]
        assert [collect(s) for s in streams] == alone


def test_a_system_prefix_is_reused_across_the_boundary():
    model = tiny()
    n = len(SYSTEM)
    solo = plain(model, SYSTEM + B, 4)
    with Engine(model) as engine:
        for turn in (A, B):
            before = engine.health()["prompt_cache"]
            request = GenerationRequest(
                SYSTEM + turn, max_tokens=4, boundaries=[n], system_end=n
            )
            out = collect(engine.submit(request))
        after = engine.health()["prompt_cache"]
    assert after["hits"] == before["hits"] + 1
    assert after["tokens_restored"] - before["tokens_restored"] == n
    assert out == solo


@pytest.mark.parametrize("name", ["qwen4_exp", "minimax_m3_vl"])
def test_a_system_entry_owns_the_keys_of_its_own_tokens_only(name):
    model = classes.tiny(name)
    n = len(SYSTEM)
    with Engine(model) as engine:
        request = GenerationRequest(
            SYSTEM + A, max_tokens=4, boundaries=[n], system_end=n
        )
        collect(engine.submit(request))
    (entry,) = [e for _, e in engine.prefix_store.entries() if e.cache_type == "system"]
    pairs = [c for c in entry.cache if isinstance(c, CacheList)]
    assert pairs and {c.caches[0].offset for c in pairs} == {n}
    assert all(k.keys.shape[2] == k.offset for c in pairs for k in c.caches)


def refusal(model, policy):
    """What the start says when it refuses the policy: the count of layers
    and the reasons it names; None when the engine starts."""
    engine = Engine(model, kv_policy=policy)
    try:
        engine.start()
    except EngineDead as dead:
        said = re.findall(
            r"for (\d) bits on (\d+) layer\(s\) the model cannot serve quantized "
            r"\(([^;)]+); layers (\[[^\]]*\])",
            str(dead),
        )
        bits, counts, reasons, layers = zip(*said, strict=True)
        [asked] = set(bits)
        count = sum(map(int, counts))
        return int(asked), count, sorted(reasons), ", ".join(layers)
    finally:
        engine.stop()
    return None


@pytest.mark.parametrize("name", ["deepseek_v32", "glm_moe_dsa"])
def test_kv_bits_no_layer_can_take_are_refused_at_start(name):
    model = latent.tiny(name)
    with Engine(model) as engine:
        kv = engine.health()["kv"]
    by_reason = collections.Counter(e["reason"] for e in kv["exceptions"])
    layers = len(make_prompt_cache(model))
    assert kv["quantizable_layers"] == 0 and sum(by_reason.values()) == layers
    said = refusal(model, KVPolicy(bits=8, group_size=32))
    assert said is not None
    bits, count, reasons, _ = said
    # The refusal names what /health names, for as many layers.
    assert bits == 8 and count == layers == sum(by_reason[r] for r in reasons)
    assert reasons == sorted(by_reason) == ["MLA latent cache"]


def test_kv_bits_for_one_layer_that_cannot_take_them_are_refused_at_start():
    said = refusal(tiny(), KVPolicy(layers={1: 4}, group_size=32))
    assert said == (4, 1, ["recurrent state"], "[1]")


def test_health_shows_the_caches_of_the_class():
    with Engine(tiny()) as engine:
        kv = engine.health()["kv"]
    recurrent = [{"layer": i, "reason": "recurrent state"} for i in range(3)]
    assert kv["exceptions"] == recurrent
    assert kv["applied"] == [{"type": "ArraysCache"}] * 3 + [{"type": "CacheList"}]
    assert kv["quantizable_layers"] == 1


def test_the_store_on_disk_carries_the_class_across_a_restart(tmp_path):
    """The attention pairs are written at the stop and read back bit-equal
    at the next start; the next turn takes the system block from the file
    and decodes as it does without the restart."""
    model = tiny()
    n = len(SYSTEM)
    with Engine(model) as warm:
        for turn in (A, B):
            want, want_cached = run(warm, SYSTEM + turn, boundaries=[n], system_end=n)

    def stored():
        return Engine(model, prompt_cache_dir=str(tmp_path), cache_identity=IDENTITY)

    with stored() as first:
        wait_loaded(first)
        run(first, SYSTEM + A, boundaries=[n], system_end=n)
        (kept,) = [
            e for _, e in first.prefix_store.entries() if e.cache_type == "system"
        ]
    stopped = persistent(first)
    assert stopped["saved_entries"] == 2
    with stored() as second:
        wait_loaded(second)
        assert persistent(second)["loaded_entries"] == 2
        (got,) = [
            e for _, e in second.prefix_store.entries() if e.cache_type == "system"
        ]
        assert_same_entry(got, kept)
        out, cached = run(second, SYSTEM + B, boundaries=[n], system_end=n)
    assert cached == want_cached == n and out == want


def test_the_server_refuses_a_store_that_cannot_carry_a_class(
    checkpoint, tmp_path, monkeypatch, caplog
):
    """`beam serve` with a store on disk that cannot write the model's
    caches ends with exit code 3 and the reason, and writes no cache."""
    from mlx_beam.engine import persist

    monkeypatch.delitem(persist.CLASSES, "KVCache")
    folder, _ = checkpoint
    loaded, _ = utils.load_model(folder)
    cache = tmp_path / "cache"
    flags = ["--prompt-cache-dir", str(cache)]
    assert serve_until_started(monkeypatch, folder, loaded, *flags) == 3
    said = r"store on disk does not carry .*\(KVCache\).*--prompt-cache-dir"
    assert re.search(said, caplog.text)
    assert list(cache.iterdir()) == []

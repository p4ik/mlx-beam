"""Qwen4 MoE's bundled draft head (form `qwen4_mtp`) on tiny random models:
the form, the head read from a checkpoint in the family's layout, the
fuse, the streams the trunk hands out, the prefill, the verify by position
and the block verify with the head, the lookup and both, no block under
`kernels`, the rollback of the trunk's caches, the start under each
verify, and the head's history across cycles and the prefix store."""

import copy
import json
import shutil

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.generate import BatchGenerator
from mlx_beam._vendor.mlx_lm.layers.attention import create_attention_mask
from mlx_beam._vendor.mlx_lm.layers.moe import QuantizedSwitchLinear
from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.config import TextArgs
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.layers import GatedDeltaNet
from mlx_beam.engine import Engine, EngineDead, GenerationRequest, core
from mlx_beam.engine.prefix import HEAD
from mlx_beam.engine.priming import image_capabilities
from mlx_beam.engine.proposer import (
    HEAD_HISTORY,
    BundledHeadProposer,
    HyperConnectionHead,
    check_head,
    head_form,
    load_bundled_head,
    trunk,
)
from mlx_beam.engine.speculative import (
    SpeculativeGenerationBatch,
    Speculator,
    rollback_recurrent,
    width_check,
)
from mlx_beam.mlx_kernels import gated_delta_net
from tests.test_cli import serve_args
from tests.test_engine import IDENTITY, assert_same_entry, run, wait_loaded
from tests.test_model_classes import SYSTEM, A, B
from tests.test_qwen4_moe import (
    MOE,
    as_checkpoint,
    flat,
    packed,
    packing,
    serve_until_started,
    tiny,
)
from tests.test_speculative import (
    MANIFEST_HEAD,
    OracleProposer,
    close_after_rollback,
    collect,
    cycles_at,
    plain_rows,
    plain_transcript,
    run_speculative,
    stash_of_rows,
    submit_together,
    tokens_of,
)

TEXT = MOE["text_config"]
WIDTH = TEXT["hc_count"] * TEXT["hidden_size"]
# Past the indexer's budget of 8: the attention picks its keys.
PROMPT = SYSTEM[:12]


def trunk_model(seed=0):
    return tiny(MOE, seed)


def norm_names(head) -> set:
    """The head's RMSNorm weights, found by their module: the nine a
    checkpoint stores as `w` for a `1 + w` scale."""
    norm = type(head.hyper_connection_mixer.hc_norm)
    return {f"{path}.weight" for path, m in head.named_modules() if isinstance(m, norm)}


def new_head(model, seed=7):
    """A head of the trunk's classes with random weights, its norms away
    from 1 and unequal: a shift left out or done twice shows."""
    inner, args = model.model, model.args.text
    mixer = inner.hyper_connection_mixer
    attention = args.layer_types.index("full_attention")
    mx.random.seed(seed)
    head = HyperConnectionHead(
        args,
        type(inner.layers[attention]),
        type(mixer),
        type(mixer.hc_norm),
    )
    norms = norm_names(head)
    assert len(norms) == 9
    params = {
        k: 1 + 0.2 * mx.random.normal(v.shape) if k in norms else v
        for k, v in tree_flatten(head.parameters())
    }
    head.update(tree_unflatten(list(params.items())))
    mx.eval(head.parameters())
    return head.eval()


def head_packing(path, module):
    """The packings of the family's converted head: the experts at 4 bits,
    the shared expert at 8 bits in groups of 128, the rest at 8 bits in
    groups of 64; the router stays at model precision."""
    if not hasattr(module, "to_quantized") or path.endswith("mlp.gate"):
        return False
    if ".switch_mlp." in path:
        return {"bits": 4, "group_size": 64}
    if ".shared_expert." in path:
        return {"bits": 8, "group_size": 128}
    return {"bits": 8, "group_size": 64}


def as_head_checkpoint(head, rank) -> dict:
    """The head under the checkpoint's names: `mtp.` first, the norms stored
    as `w` for `1 + w`, the block inject of each hyper-connection of the
    layer apart from its mix down."""
    norms = norm_names(head)
    out = {k: v - 1 if k in norms else v for k, v in flat(head).items()}
    for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
        p = f"layers.0.{hc}."
        for name in ("weight", "scales", "biases"):
            down = f"{p}input_mix_weight_down.{name}"
            if down in out:
                v = out.pop(down)
                out[down], out[f"{p}block_inject_weight.{name}"] = v[:rank], v[rank:]
    return {f"mtp.{k}": v for k, v in out.items()}


def dequantized(packed_head, like):
    """A float head holding the values the packed head computes with."""
    ref = copy.deepcopy(like)
    params = {
        k: v
        for k, v in flat(packed_head).items()
        if not k.endswith(("scales", "biases"))
    }
    for path, m in packed_head.named_modules():
        if isinstance(m, (nn.QuantizedLinear, QuantizedSwitchLinear)):
            params[f"{path}.weight"] = mx.dequantize(
                m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits
            )
    ref.load_weights(list(params.items()), strict=True)
    mx.eval(ref.parameters())
    return ref.eval()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """(folder, packed head, float head): a converted checkpoint of the
    family with its draft head - text model under `language_model.`, the
    head's tensors under `mtp.` spread over both weight files beside the
    trunk's, packed module by module, norms as `w`, the block injects apart."""
    folder = tmp_path_factory.mktemp("qwen4_mtp")
    ref = packed(trunk_model(), class_predicate=packing)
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
    float_head = new_head(trunk_model())
    packed_head = packed(float_head, class_predicate=head_packing)
    ckpt.update(as_head_checkpoint(packed_head, TEXT["hc_lowrank"]))
    quantization = {"group_size": 64, "bits": 4, "mode": "affine"}
    for k in ckpt:
        if k.endswith(".scales"):
            quantization[k[: -len(".scales")]] = {"bits": 2, "group_size": 16}
    config = {**MOE, "quantization": quantization, "quantization_config": quantization}
    (folder / "config.json").write_text(json.dumps(config))
    keys = sorted(ckpt)
    files = {
        "model-00001-of-00002.safetensors": keys[0::2],
        "model-00002-of-00002.safetensors": keys[1::2],
    }
    for name, part in files.items():
        mx.save_safetensors(str(folder / name), {k: ckpt[k] for k in part})
    index = {k: name for name, part in files.items() for k in part}
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": index})
    )
    return folder, packed_head, float_head


def head_only(folder, ckpt: dict, manifest_form=None, **said):
    """A folder with the head alone in `mtp/weights.safetensors`, named by
    `mtp_file`, or by a package manifest with `manifest_form` and what else
    the manifest `said` of it."""
    from mlx_beam.package import sha256_of

    (folder / "mtp").mkdir(parents=True)
    file = folder / "mtp" / "weights.safetensors"
    mx.save_safetensors(str(file), ckpt)
    config = {**MOE, "mtp_file": "mtp/weights.safetensors"}
    if manifest_form is not None:
        (folder / "extras").mkdir()
        config["extras"] = {"manifest": "extras/manifest.json"}
        entry = {"file": "mtp/weights.safetensors", "sha256": sha256_of(file)}
        entry.update(form=manifest_form, **said)
        (folder / "extras" / "manifest.json").write_text(
            json.dumps({**MANIFEST_HEAD, "parts": {"mtp": entry}})
        )
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def head_checkpoint_tensors(model):
    head = packed(new_head(model), class_predicate=head_packing)
    return as_head_checkpoint(head, TEXT["hc_lowrank"])


# -- the form and the loader -------------------------------------------------


def test_the_form_is_named_by_the_pair_of_projections():
    pair = {"fc_embedding.weight": 0, "fc_hidden.weight": 0}
    assert head_form(pair) == "qwen4_mtp"
    assert head_form({"fc.weight": 0}) == "qwen_mtp"
    assert head_form({"eh_proj.weight": 0}) == "glm_nextn"
    for half in pair:
        with pytest.raises(ValueError, match="match no form"):
            head_form({half: 0})


def test_a_manifest_that_names_another_form_is_refused(tmp_path):
    model = trunk_model()
    folder = head_only(tmp_path, head_checkpoint_tensors(model), "qwen_mtp")
    with pytest.raises(ValueError, match="form says 'qwen_mtp'"):
        load_bundled_head(model, folder)


def test_the_head_needs_no_weights_of_the_trunk(checkpoint):
    """The start loads it before them."""
    from mlx_beam.cli import model_without_weights

    folder, packed_head, _ = checkpoint
    bare = model_without_weights(folder, trust_remote_code=False)
    head, _ = load_bundled_head(bare, folder)
    got, want = flat(head), flat(packed_head)
    assert got.keys() == want.keys()
    assert all(mx.array_equal(got[k], v).item() for k, v in want.items())


def test_the_head_loads_by_its_tensors_from_the_family_layout(checkpoint):
    """Read strictly from both weight files: every module packed as its
    tensors are, the block injects merged, the nine norms shifted - the
    module is the packed head itself, and its output the float head's of
    the same values."""
    folder, packed_head, float_head = checkpoint
    loaded, _ = utils.load_model(folder)
    head, info = load_bundled_head(loaded, folder)
    assert info["form"] == "qwen4_mtp" and info["norms_shifted"]
    assert sorted(info["files"]) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    # Fourteen modules at 8/64 once the two block injects are merged.
    assert info["packings"] == {"8/64": 14, "8/128": 3, "4/64": 3}
    assert info["unpacked"] == ["layers.0.mlp.gate"]
    assert info["prequantized"]
    # In eval mode the attention reads the picked keys past the budget.
    assert not head.training
    got, want = flat(head), flat(packed_head)
    assert set(got) == set(want)
    assert [k for k, v in want.items() if not mx.array_equal(got[k], v)] == []
    reference = dequantized(packed_head, float_head)
    mx.random.seed(3)
    hidden = mx.random.normal((1, 5, WIDTH))
    ids = mx.array([[3, 9, 27, 17, 40]])
    embed = loaded.model.embed_tokens
    out = head(hidden, ids, embed, head.make_cache())
    ref = reference(hidden, ids, embed, reference.make_cache())
    mx.eval(out, ref)
    assert out.shape == (1, 5, WIDTH)
    # Gaps up to 7.2e-7 here, 3.6e-7 after the mixer (2026-12-06, M4 Pro 64 GB).
    assert mx.allclose(out, ref, atol=1e-4, rtol=1e-4)
    mixed = head.hyper_connection_mixer(out)
    assert mx.allclose(
        mixed, reference.hyper_connection_mixer(ref), atol=1e-4, rtol=1e-4
    )


def test_a_stray_tensor_or_a_missing_one_stops_the_load(tmp_path):
    model = trunk_model()
    ckpt = head_checkpoint_tensors(model)
    stray = {**ckpt, "mtp.layers.0.mlp.extra.weight": mx.zeros((4, 4))}
    with pytest.raises(ValueError, match="extra"):
        load_bundled_head(model, head_only(tmp_path / "stray", stray))
    missing = {k: v for k, v in ckpt.items() if k != "mtp.pre_fc_norm_hidden.weight"}
    with pytest.raises(ValueError, match="pre_fc_norm_hidden"):
        load_bundled_head(model, head_only(tmp_path / "missing", missing))


def test_norms_a_manifest_says_are_folded_are_taken_as_they_are(tmp_path):
    """`norm_convention: mlx` says the norms are stored as `1 + w` already:
    the module holds them unshifted."""
    head = packed(new_head(trunk_model()), class_predicate=head_packing)
    norms = {f"mtp.{k}" for k in norm_names(head)}
    ckpt = as_head_checkpoint(head, TEXT["hc_lowrank"])
    folded = {k: v + 1 if k in norms else v for k, v in ckpt.items()}
    folder = head_only(tmp_path, folded, "qwen4_mtp", norm_convention="mlx")
    loaded, info = load_bundled_head(trunk_model(), folder)
    assert info["norms_shifted"] is False
    got, want = flat(loaded), flat(head)
    assert [k for k, v in want.items() if not mx.array_equal(got[k], v)] == []


def test_a_packing_the_pack_states_must_be_every_module_s(tmp_path):
    """The head is packed module by module; bits and a group size the pack
    states for all of it that some module does not have stop the load."""
    model = trunk_model()
    ckpt = head_checkpoint_tensors(model)
    folder = head_only(tmp_path, ckpt, "qwen4_mtp", bits=8, group_size=64)
    with pytest.raises(ValueError, match="the checkpoint says"):
        load_bundled_head(model, folder)


def with_head_layer(folder, layer):
    config = json.loads((folder / "config.json").read_text())
    mtp = {**config["text_config"]["mtp"], "mtp_use_hidden_state_from_layer": layer}
    config["text_config"] = {**config["text_config"], "mtp": mtp}
    (folder / "config.json").write_text(json.dumps(config))


@pytest.mark.parametrize(
    "layer",
    [
        None,
        0,
        1,
        TEXT["num_hidden_layers"] - 1,
        -1,
        TEXT["num_hidden_layers"],
        "1\nERROR a line of its own",
    ],
    ids=[
        "unset",
        "layer 0",
        "layer 1",
        "the last layer",
        "-1",
        "past the last layer",
        "a line break",
    ],
)
@pytest.mark.parametrize("way", ["mtp_file", "package manifest", "weight files"])
def test_a_head_on_another_layer_s_hidden_state_is_refused(
    tmp_path, checkpoint, way, layer
):
    """The head reads the last layer's streams and takes no setting for
    them: any value but null is refused, the last layer's too. Each way to the head
    reads the setting, and the value stays out of the message."""
    if way != "weight files":
        model = trunk_model()
        form = "qwen4_mtp" if way == "package manifest" else None
        folder = head_only(tmp_path, head_checkpoint_tensors(model), form)
        if form:
            # Only the manifest leads to the head file.
            config = json.loads((folder / "config.json").read_text())
            del config["mtp_file"]
            (folder / "config.json").write_text(json.dumps(config))
    else:
        folder = tmp_path / "checkpoint"
        shutil.copytree(checkpoint[0], folder)
    with_head_layer(folder, layer)
    if way == "weight files":
        model, _ = utils.load_model(folder)
    if layer is None:
        load_bundled_head(model, folder)
        return
    with pytest.raises(ValueError) as refused:
        load_bundled_head(model, folder)
    assert str(refused.value) == (
        "config.json: text_config.mtp.mtp_use_hidden_state_from_layer is set; "
        "this draft head reads only the hidden state of the last layer and takes "
        "no value for this setting. If the head reads the last layer, remove the "
        "setting or set it to null; a head that reads another layer is not "
        "supported"
    )


def test_a_head_section_that_is_not_an_object_is_refused(tmp_path):
    model = trunk_model()
    folder = head_only(tmp_path, head_checkpoint_tensors(model))
    config = json.loads((folder / "config.json").read_text())
    config["text_config"] = {**config["text_config"], "mtp": "layer 1"}
    (folder / "config.json").write_text(json.dumps(config))
    # A ValueError is what the start turns into a refusal with its reason.
    with pytest.raises(Exception) as refused:
        load_bundled_head(model, folder)
    assert type(refused.value) is ValueError
    assert "text_config.mtp is a str, not an object" in str(refused.value)


def test_the_head_norms_each_stream_whatever_the_environment(tmp_path, monkeypatch):
    model = trunk_model()
    folder = head_only(tmp_path, head_checkpoint_tensors(model))
    monkeypatch.setenv("MLX_BEAM_MTP_HIDDEN_NORM", "global")
    head, info = load_bundled_head(model, folder)
    assert head.pre_fc_norm_hidden.group_size == TEXT["hidden_size"]
    assert "hidden_norm" not in info


def rms(x, w, eps=1e-6):
    x32 = x.astype(mx.float32)
    return x32 * mx.rsqrt((x32 * x32).mean(axis=-1, keepdims=True) + eps) * w


def test_the_fuse_against_a_hand_written_expectation():
    """The sum written out: each stream normed alone and through
    `fc_hidden`, the normed embedding through `fc_embedding` added to every
    stream. On streams of unequal scale one norm over all streams differs."""
    model = trunk_model()
    head = new_head(model)
    d, hc = TEXT["hidden_size"], TEXT["hc_count"]
    mx.random.seed(5)
    scales = mx.array([1.0, 10.0, 0.1, 3.0])
    hidden = (mx.random.normal((1, 3, hc, d)) * scales[:, None]).reshape(1, 3, hc * d)
    ids = mx.array([[4, 21, 60]])
    embed = model.model.embed_tokens
    e = rms(embed(ids), head.pre_fc_norm_embedding.weight) @ head.fc_embedding.weight.T
    w = head.pre_fc_norm_hidden.weight

    def fused(h):
        return (h @ head.fc_hidden.weight.T + e[..., None, :]).reshape(1, 3, hc * d)

    got = head.fuse(hidden, ids, embed)
    # Gaps up to 6.0e-7; the other form is 2.0 away (2026-12-06, M4 Pro 64 GB).
    assert mx.allclose(
        got,
        fused(rms(hidden.reshape(1, 3, hc, d), w.reshape(hc, d))),
        atol=1e-5,
        rtol=1e-4,
    )
    assert not mx.allclose(got, fused(rms(hidden, w).reshape(1, 3, hc, d)), atol=1e-3)


# -- the trunk's streams ---------------------------------------------------


def test_the_trunk_hands_out_the_streams_and_its_head_gives_the_model_s_logits():
    model = trunk_model()
    inner, head, _ = trunk(model)
    x = mx.array([PROMPT])
    streams = inner(x)
    assert streams.shape == (1, len(PROMPT), WIDTH)
    mixer = model.model.hyper_connection_mixer
    assert mx.array_equal(mixer(streams), model.model(x))
    assert mx.array_equal(head(streams), model(x))
    check_head(model, PROMPT[:4])
    # The keyword binding keeps what the prefill reads off the trunk.
    assert image_capabilities(model)["input_embeddings"]


def test_the_bound_trunk_reads_its_attributes_from_the_model():
    """What the engine reads off the trunk (the positions ahead of a call,
    how an image's ids are hashed) is the model's own through the keyword
    binding; a name the model lacks still gives the reader's default."""
    model = trunk_model()
    inner = model.model
    inner.positions_before, inner.image_placeholder_ids = 3, True
    bound, _, _ = trunk(model)
    assert getattr(bound, "positions_before", 0) == 3
    assert getattr(bound, "image_placeholder_ids", False) is True
    mixer = getattr(bound, "hyper_connection_mixer", None)
    assert mixer is inner.hyper_connection_mixer
    assert getattr(bound, "embed_inputs", None) is None


def proposer_of(model):
    head = new_head(model)
    return BundledHeadProposer(model, head, 3, {"kind": "mtp", "form": "qwen4_mtp"})


def test_the_prefill_primes_the_head_with_the_streams():
    """The prompt's pairs (streams at t, token at t + 1) go through the head
    in the prefill, past the head's indexer budget and inside the window
    of the other head forms: one decode step later the head holds them all,
    both of its caches in step, as a head fed the trunk's streams in one
    call holds them."""
    model = trunk_model()
    proposer = proposer_of(model)
    engine = Engine(
        model,
        proposer=proposer,
        exact_verify="positions",
        prefill_step_size=5,
        prefill_slice=5,
    )
    with engine:
        primed = proposer.describe()["primed_pairs"]
        out = collect(engine.submit(GenerationRequest(PROMPT, max_tokens=1)))
        d = proposer.describe()
    # Chunks of 5, 5 and 1 of the 11 tokens before the last; the pairs of
    # the last token and of the one emitted go in with the decode steps.
    assert d["primed_pairs"] - primed == len(PROMPT) - 2
    assert d["history_window"] == HEAD_HISTORY
    seen = PROMPT + out
    entry = engine.prefix_store._trie.get(engine.model_key, seen)
    *arrays, tail = entry.checkpoints[len(seen)][HEAD]
    assert len(arrays) == 4 and tail.shape == (1, 1, WIDTH)
    assert {a.shape[2] for a in arrays} == {len(seen) - 1}
    inner, _, embed = trunk(model)
    streams = inner(mx.array([seen]))
    reference = proposer.head.make_cache()
    mx.eval(proposer.head(streams[:, :-1], mx.array([seen[1:]]), embed, reference))
    want = [a for c in reference[0].caches for a in c.keys_and_values()]
    # Gaps up to 9.5e-7, the tail 6.1e-7 (2026-12-06, M4 Pro 64 GB).
    for got, ref in zip(arrays, want, strict=True):
        assert mx.allclose(got, ref, atol=1e-4, rtol=1e-3)
    assert mx.allclose(tail, streams[:, -1:], atol=1e-4, rtol=1e-3)


# -- the verify: the committed tokens are the plain greedy ones ---------------

PLANS = {
    "nothing": lambda call: 0,
    "everything": lambda call: 3,
    "ragged": lambda call: [0, 3, 1, 2, 0, 1][call % 6],
}
# The `--exact-verify` value of each mode.
MODES = {"positions": "positions", "block": "off"}
# Two rows of one length, so they prefill together and meet at the first step.
ROW_A, ROW_B = SYSTEM[:12] + A, SYSTEM[12:24] + B


def assert_caches_hold_exactly(model, engine, prompt, out):
    """The stored caches of a finished row cover prompt + emitted tokens and
    nothing else: both caches of every attention layer at that length, the
    n-gram context exactly the last tokens, the other slots and the step
    after them what a fresh prefill of the same tokens gives."""
    entry = engine.prefix_store._trie.get(engine.model_key, prompt + out)
    assert entry is not None and entry.length == len(prompt) + len(out)
    fresh = model.make_cache()
    mx.eval(model(mx.array([prompt + out]), cache=fresh))
    for got, want in zip(entry.cache, fresh, strict=True):
        if isinstance(want, CacheList):
            assert [c.offset for c in got.caches] == [entry.length] * 2
            continue
        for slot, (g, w) in enumerate(zip(got.cache, want.cache, strict=True)):
            if slot == 3:
                assert mx.array_equal(g, w)
            else:
                # One prefill against steps and blocks rounds apart: gaps up
                # to 1.2e-6, the next step's logits 5.4e-7 (2026-12-06, M4 Pro 64 GB).
                assert mx.allclose(g, w, atol=1e-4, rtol=1e-3), slot
    step = mx.array([[out[-1]]])
    stored = model(step, cache=copy.deepcopy(entry.cache))
    assert mx.allclose(stored, model(step, cache=fresh), atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("plan", list(PLANS))
def test_committed_tokens_equal_plain_greedy_at_one_row(plan, mode):
    """Nothing, everything or a ragged mix of the drafts right, through a
    history past the indexer's budget: the row commits the plain tokens and
    its caches hold exactly them - in block mode after a rollback of every
    kind of the family's cache at each rejected draft."""
    model = trunk_model()
    prompt, n = SYSTEM + A, 24
    truth = plain_transcript(model, prompt, n)
    oracle = OracleProposer(PLANS[plan])
    engine = run_speculative(model, oracle, exact_verify=MODES[mode])
    with engine:
        engine.speculator.regulator.fixed = 3
        oracle.start(truth)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        spec = engine.speculator.describe()
    assert spec["mode"] == mode and spec["cycles"] > 0
    assert out == truth and not oracle.diverged
    if plan == "nothing":
        assert spec["accepted"] == 0
    elif plan == "everything":
        assert 0 <= spec["drafted"] - spec["accepted"] <= 3
    else:
        assert 0 < spec["accepted"] < spec["drafted"] - 3
    assert_caches_hold_exactly(model, engine, prompt, out)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("plan", list(PLANS))
def test_committed_tokens_equal_plain_greedy_at_two_rows(plan, mode):
    """Two rows that step together are held to the plain tokens of the same
    two rows; block mode verifies them in one forward and rolls each back to
    its own count, `positions` decodes the batch plainly."""
    model = trunk_model()
    requests = [GenerationRequest(p, max_tokens=20) for p in (ROW_A, ROW_B)]
    ta, tb = (tokens_of(e) for e in plain_rows(model, requests))
    oracle = OracleProposer(PLANS[plan])
    engine = run_speculative(model, oracle, exact_verify=MODES[mode])
    with engine:
        engine.speculator.regulator.fixed = 3
        oracle.start({ROW_A[-1]: [ta], ROW_B[-1]: [tb]})
        before = cycles_at(engine.speculator.describe(), 2)
        oa, ob = (collect(s) for s in submit_together(engine, requests))
        spec = engine.speculator.describe()
    assert (oa, ob) == (ta, tb) and not oracle.diverged
    cycles = cycles_at(spec, 2) - before
    assert cycles == 0 if mode == "positions" else cycles > 0
    for prompt, out in ((ROW_A, oa), (ROW_B, ob)):
        assert_caches_hold_exactly(model, engine, prompt, out)


@pytest.mark.parametrize("mode", list(MODES))
def test_the_head_drafts_and_every_row_keeps_its_plain_tokens(mode):
    """The head itself as proposer, random and so mostly wrong: one row and
    two rows commit the plain tokens of the same rows, their caches and the
    head's stored history hold exactly those tokens, and the rows leave no
    history behind."""
    model = trunk_model()
    alone = SYSTEM[6:18] + A
    truth = plain_transcript(model, alone, 20)
    requests = [GenerationRequest(p, max_tokens=20) for p in (ROW_A, ROW_B)]
    rows = [tokens_of(e) for e in plain_rows(model, requests)]
    proposer = proposer_of(model)
    with Engine(model, proposer=proposer, exact_verify=MODES[mode]) as engine:
        engine.speculator.regulator.fixed = 3
        out = collect(engine.submit(GenerationRequest(alone, max_tokens=20)))
        both = [collect(s) for s in submit_together(engine, requests)]
        h = engine.health()["speculative"]
    assert out == truth and both == rows
    assert h["mode"] == mode and h["cycles"] >= 8
    assert h["proposer"]["form"] == "qwen4_mtp"
    assert h["proposer"]["rows_with_history"] == 0
    for prompt, o in ((alone, out), (ROW_A, both[0]), (ROW_B, both[1])):
        assert_caches_hold_exactly(model, engine, prompt, o)
        assert_head_history(engine, proposer, model, prompt + o)


# -- `off` serves the block verify; `kernels` runs no block -------------------


def broken_period(context, logits):
    """A period of 5 the model breaks every 23rd token: copies that hold
    and copies it refuses."""
    t = context.size
    token = 9 if t % 23 == 0 else 1 + t % 5
    return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)


def with_broken_period(monkeypatch):
    real = core._logits_processors
    monkeypatch.setattr(core, "_logits_processors", lambda p: [*real(p), broken_period])


def lookup_and(model, kind):
    """The proposer of a kind the server builds: the head, the lookup, or
    both chained, the lookup first."""
    from mlx_beam.engine.lookup import ChainedProposer, LookupProposer

    if kind == "head":
        return proposer_of(model)
    lookup = LookupProposer(3, 16)
    return lookup if kind == "lookup" else ChainedProposer(lookup, proposer_of(model))


def assert_head_history(engine, head, model, seen, fed=None):
    """The head's history the store keeps for `seen` is the one a head fed
    the trunk's streams of `seen` in one call holds: one entry per pair the
    rows committed, none of a rejected draft. A chained draft that held
    keeps the entry the head wrote from its own streams: with `fed` (the
    streams each position was fed) the reference takes those."""
    entry = engine.prefix_store._trie.get(engine.model_key, seen)
    *arrays, _ = entry.checkpoints[len(seen)][HEAD]
    inner, _, embed = trunk(model)
    if fed is None:
        streams = inner(mx.array([seen]))[:, :-1]
    else:
        streams = mx.concatenate([fed[p] for p in range(len(seen) - 1)], axis=1)
    reference = head.head.make_cache()
    mx.eval(head.head(streams, mx.array([seen[1:]]), embed, reference))
    want = [a for c in reference[0].caches for a in c.keys_and_values()]
    # Gaps up to 2.3e-6 over the chain's two rows (2026-12-07, M4 Pro 64 GB).
    for got, ref in zip(arrays, want, strict=True):
        assert got.shape == ref.shape
        assert mx.allclose(got, ref, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("rows", [1, 2])
def test_the_lookup_s_copies_are_taken_back_under_the_block_verify(rows, monkeypatch):
    """Copies of up to 16 tokens, past the indexer's budget, that the model
    keeps and copies it refuses, at one row and at two: every row commits
    the plain tokens and its caches hold exactly them."""
    from mlx_beam.engine.lookup import LookupProposer

    with_broken_period(monkeypatch)
    model = trunk_model()
    prompts = [[1 + (t + r) % 5 for t in range(20)] for r in range(rows)]
    requests = [GenerationRequest(p, max_tokens=40) for p in prompts]
    truth = [tokens_of(e) for e in plain_rows(model, requests)]
    lookup = LookupProposer(3, 16)
    engine = Engine(model, proposer=lookup, max_draft_tokens=3, exact_verify="off")
    engine.warmup_tokens = [0] * 4
    with engine:
        before = engine.speculator.describe()
        drafted, accepted = lookup.drafted, lookup.accepted
        out = [collect(s) for s in submit_together(engine, requests)]
        after = engine.speculator.describe()
    assert out == truth and all(9 in o for o in out)
    assert after["mode"] == "block"
    assert cycles_at(after, rows) > cycles_at(before, rows)
    assert 0 < lookup.accepted - accepted < lookup.drafted - drafted
    for prompt, o in zip(prompts, out, strict=True):
        assert_caches_hold_exactly(model, engine, prompt, o)


def test_the_chain_s_rows_keep_the_head_s_history_to_their_committed_tokens(
    monkeypatch,
):
    """The lookup and the head chained, two rows in one block verify: copies
    the model keeps and refuses, head drafts mostly wrong. Every row commits
    the plain tokens, its caches hold exactly them, and the head's history
    holds each committed pair once - the lookup's cycles included."""
    from mlx_beam.engine.lookup import ChainedProposer, LookupProposer

    with_broken_period(monkeypatch)
    model = trunk_model()
    requests = [GenerationRequest(p, max_tokens=48) for p in (ROW_A, ROW_B)]
    truth = [tokens_of(e) for e in plain_rows(model, requests)]
    head = proposer_of(model)
    chain = ChainedProposer(LookupProposer(3, 16), head)
    engine = Engine(model, proposer=chain, exact_verify="off")
    engine.warmup_tokens = [0] * 4
    with engine:
        cycles = cycles_at(engine.speculator.describe(), 2)
        before = chain.describe()
        out = [collect(s) for s in submit_together(engine, requests)]
        after = chain.describe()
        spec = engine.speculator.describe()
    assert out == truth and cycles_at(spec, 2) > cycles
    drafted, held = (
        {k: after[n][k] - before[n][k] for k in ("lookup", "mtp")}
        for n in ("drafted_by", "accepted_by")
    )
    assert drafted["lookup"] > held["lookup"] > 0
    assert drafted["mtp"] > held["mtp"]
    for prompt, o in zip((ROW_A, ROW_B), out, strict=True):
        assert_caches_hold_exactly(model, engine, prompt, o)
        assert_head_history(engine, head, model, prompt + o)


# Per row, the drafts of each cycle the script gets right before a wrong one.
RIGHT = {0: [3, 1, 0, 2, 3, 3, 1], 1: [0, 3, 2, 1, 3, 0, 2], 2: [2, 2, 3, 0, 1, 3, 3]}


class Recorded:
    """The head, with the streams each call fed and gave at each position of
    a row (`row_of(cache)`, None for a row not watched); the last call wins."""

    def __init__(self, head, row_of):
        self.inner, self.row_of, self.fed, self.gave = head, row_of, {}, {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, hidden, ids, embed, cache):
        first = cache[0].caches[0].offset
        out = self.inner(hidden, ids, embed, cache)
        row = self.row_of(cache)
        if row is not None:
            fed = [hidden[:, j : j + 1] for j in range(hidden.shape[1])]
            gave = [out[:, j : j + 1] for j in range(out.shape[1])]
            # Evaluated here, on the engine's thread: its stream ends with the run.
            mx.eval(fed, gave)
            for j, (h, o) in enumerate(zip(fed, gave, strict=True)):
                self.fed.setdefault(row, {})[first + j] = h
                self.gave.setdefault(row, {})[first + j] = o
        return out


@pytest.mark.parametrize("mode,rows", [("block", 1), ("block", 3), ("positions", 1)])
def test_chained_drafts_that_hold_keep_their_entries_through_the_engine(
    mode, rows, monkeypatch
):
    """The head's own `choose` scripted: per row and cycle the plain tokens
    for the first j drafts and a wrong one after, j differing by row and
    cycle. Every row commits its plain tokens, its caches hold exactly them,
    and its stored history keeps the entries of the chained drafts that held:
    those were fed the head's own streams of the position before, every
    other entry the trunk's."""
    model = trunk_model()
    prompts = [SYSTEM[6:18] + A] if rows == 1 else [ROW_A, ROW_B, SYSTEM[3:20]]
    requests = [GenerationRequest(p, max_tokens=40) for p in prompts]
    truth = [tokens_of(e) for e in plain_rows(model, requests)]
    proposer = proposer_of(model)
    row_of, cycles, kept = {}, {}, {r: set() for r in range(rows)}

    def watched(cache):
        uids = [u for u, c in proposer._cache.items() if c is cache and u in row_of]
        return row_of[uids[0]] if uids else None

    head = Recorded(proposer.head, watched)
    monkeypatch.setattr(proposer, "head", head)
    begin, propose, commit = proposer.begin, proposer.propose, proposer.commit

    def begin_spy(uid, prompt_len, snapshot, tokens=None):
        if tokens in prompts:
            row_of[uid], cycles[uid] = prompts.index(tokens), 0
        begin(uid, prompt_len, snapshot, tokens=tokens)

    def propose_spy(uid, hidden, token, choose=None, depth=None):
        if uid not in row_of:
            return propose(uid, hidden, token, choose, depth)
        r = row_of[uid]
        right = RIGHT[r][cycles[uid] % len(RIGHT[r])]
        cycles[uid] += 1
        seq = prompts[r] + truth[r]

        def script(logits, i):
            # Draft i is the token after the head's newest entry.
            at = proposer._cache[uid][0].caches[0].offset + 1
            want = seq[at] if at < len(seq) else 0
            token = want if i < right else (want + 7) % 60 + 1
            return mx.array([token], dtype=mx.uint32)

        return propose(uid, hidden, token, script, depth)

    def commit_spy(uid, hidden, tokens):
        if uid in row_of:
            chained = proposer._chain.get(uid, 0)
            first = proposer._cache[uid][0].caches[0].offset - chained
            kept[row_of[uid]].update(range(first, first + min(chained, len(tokens))))
        commit(uid, hidden, tokens)

    monkeypatch.setattr(proposer, "begin", begin_spy)
    monkeypatch.setattr(proposer, "propose", propose_spy)
    monkeypatch.setattr(proposer, "commit", commit_spy)
    engine = Engine(model, proposer=proposer, exact_verify=MODES[mode])
    engine.warmup_tokens = [0] * 4
    with engine:
        engine.speculator.regulator.fixed = 3
        out = [collect(s) for s in submit_together(engine, requests)]
        spec = engine.speculator.describe()
    assert out == truth and spec["mode"] == mode and spec["accepted"] > 0
    inner, _, _ = trunk(model)
    for r, (prompt, o) in enumerate(zip(prompts, out, strict=True)):
        seen = prompt + o
        streams = inner(mx.array([seen]))
        fed, gave = head.fed[r], head.gave[r]
        assert kept[r] and set(range(len(seen) - 1)) <= set(fed)
        for p in range(len(seen) - 1):
            if p in kept[r]:
                assert mx.array_equal(fed[p], gave[p - 1]), p
            else:
                # Gaps up to 1.8e-6 over the three cases (2026-12-07, M4 Pro 64 GB).
                assert mx.allclose(
                    fed[p], streams[:, p : p + 1], atol=1e-4, rtol=1e-3
                ), p
        assert_caches_hold_exactly(model, engine, prompt, o)
        assert_head_history(engine, proposer, model, seen, fed)


@pytest.mark.parametrize("kind", ["head", "chain"])
def test_an_image_row_gets_no_draft_inside_a_text_row_s_verify_block(kind, monkeypatch):
    """The head alone and chained after the lookup, the block verify: an
    image row beside a text row that drafts is never asked for a draft and
    decodes its plain tokens inside the text row's blocks; the text row
    keeps its own."""
    from tests import test_qwen4_images as images

    model = images.tiny()
    s = images.span(model)
    want, _ = images.greedy(
        model, images.PROMPT, [s], images.POSITIONS, images.DELTA, 6
    )
    text = list(range(20, 45))
    index = np.tile(np.arange(len(text), dtype=np.int32), (3, 1))
    want_text, _ = images.greedy(model, text, [], index, 0, 12)
    proposer = lookup_and(model, kind)
    engine = Engine(model, proposer=proposer, exact_verify="off")
    engine.warmup_tokens = [0] * 4
    asked = []
    propose = proposer.propose

    def spy(uid, *args, **kwargs):
        asked.append(uid in engine._positions)
        return propose(uid, *args, **kwargs)

    monkeypatch.setattr(proposer, "propose", spy)
    requests = [
        images._request(model, images.PROMPT, images.POSITIONS, images.DELTA, s),
        GenerationRequest(text, max_tokens=12),
    ]
    with engine:
        engine.speculator.regulator.fixed = 3
        cycles = cycles_at(engine.speculator.describe(), 2)
        asked.clear()
        image, plain = (collect(st) for st in submit_together(engine, requests))
        spec = engine.speculator.describe()
    assert image == want and plain == want_text
    assert cycles_at(spec, 2) > cycles
    assert asked and not any(asked)


def test_an_image_row_gets_no_copy_inside_a_text_row_s_verify_block(monkeypatch):
    """The lookup alone, the block verify: the rule at an image row is the
    engine's, whatever the proposer. A text row whose transcript repeats
    gets copies in blocks the image row sits in; the image row is never
    asked and decodes its plain tokens."""
    from mlx_beam.engine.lookup import LookupProposer
    from tests import test_qwen4_images as images

    def text_period(context, logits):
        # Only the text row, whose prompt starts with 20, repeats 20, 21, 22.
        if context[0].item() != 20:
            return logits
        token = 20 + context.size % 3
        return mx.where(mx.arange(logits.shape[-1]) == token, logits, -mx.inf)

    real = core._logits_processors
    monkeypatch.setattr(core, "_logits_processors", lambda p: [*real(p), text_period])
    model = images.tiny()
    s = images.span(model)
    want, _ = images.greedy(
        model, images.PROMPT, [s], images.POSITIONS, images.DELTA, 6
    )
    # As long as the image prompt: the rows prefill together and meet at once.
    n = len(images.PROMPT)
    text = [20 + t % 3 for t in range(n)]
    lookup = LookupProposer(3, 16)
    engine = Engine(model, proposer=lookup, exact_verify="off")
    engine.warmup_tokens = [0] * 4
    asked = []
    propose = lookup.propose

    def spy(uid, *args, **kwargs):
        asked.append(uid in engine._positions)
        return propose(uid, *args, **kwargs)

    monkeypatch.setattr(lookup, "propose", spy)
    requests = [
        images._request(model, images.PROMPT, images.POSITIONS, images.DELTA, s),
        GenerationRequest(text, max_tokens=24),
    ]
    with engine:
        cycles = cycles_at(engine.speculator.describe(), 2)
        drafted = lookup.drafted
        asked.clear()
        image, plain = (collect(st) for st in submit_together(engine, requests))
        spec = engine.speculator.describe()
    assert image == want and plain == [20 + t % 3 for t in range(n, n + 24)]
    assert cycles_at(spec, 2) > cycles and lookup.drafted > drafted
    assert asked and not any(asked)


def test_an_image_row_feeds_the_head_nothing_and_stores_no_copy():
    """An image row of this family never drafts: the head is not fed for it
    and its entry keeps no head copy. A text row beside it primes the head
    with its prompt, commits its plain tokens and keeps its history."""
    from tests import test_qwen4_images as images

    model = images.tiny()
    s = images.span(model)
    want, _ = images.greedy(
        model, images.PROMPT, [s], images.POSITIONS, images.DELTA, 6
    )
    text = list(range(20, 45))
    index = np.tile(np.arange(len(text), dtype=np.int32), (3, 1))
    want_text, _ = images.greedy(model, text, [], index, 0, 12)
    proposer = proposer_of(model)
    engine = Engine(model, proposer=proposer, exact_verify="off")
    engine.warmup_tokens = [0] * 4
    requests = [
        images._request(model, images.PROMPT, images.POSITIONS, images.DELTA, s),
        GenerationRequest(text, max_tokens=12),
    ]
    with engine:
        primed = proposer.describe()["primed_pairs"]
        image, plain = (collect(st) for st in submit_together(engine, requests))
        primed = proposer.describe()["primed_pairs"] - primed
    assert image == want and plain == want_text
    assert primed == len(text) - 2
    store = engine.prefix_store
    entries = {
        tuple(t): store._trie.get(m, t) for keys in store._lru.values() for m, t in keys
    }
    text_key = tuple(text + plain)
    assert len(entries) == 2 and text_key in entries
    for key, entry in entries.items():
        assert any(HEAD in cp for cp in entry.checkpoints.values()) == (key == text_key)
    assert_head_history(engine, proposer, model, text + plain)


def test_off_reports_the_width_check_the_warm_up_measured():
    """Under `off` /health carries this server's own width check, whatever
    it found."""
    model = trunk_model()
    with Engine(model, proposer=proposer_of(model), exact_verify="off") as engine:
        h = engine.health()["speculative"]
        probe = (list(engine.warmup_tokens), engine.speculator.max_width + 1)
        again = width_check(model, engine.kv_policy, *probe)
    assert h["mode"] == "block" and h["cycles"] >= 1
    measured = h["exact"]["rows"][1]
    for key in ("block_equals_positions", "max_abs_logit_diff", "argmax_equal"):
        assert measured[key] == again[key], key
    assert measured["block_equals_positions"] == (measured["max_abs_logit_diff"] == 0)


@pytest.mark.parametrize("kind", ["head", "lookup", "chain"])
def test_kernels_stop_the_start_before_the_warm_up(kind, monkeypatch):
    """A library caller that asks this family for the exact kernels: the
    start stops before the warm-up and names the sparse attention they do
    not reach; no verify cycle runs, none falls back to the block verify."""
    model = trunk_model()
    ran = []
    monkeypatch.setattr(Engine, "_warmup_cycle", lambda self, *a, **k: ran.append(1))
    engine = Engine(model, proposer=lookup_and(model, kind), exact_verify="kernels")
    engine.warmup_tokens = [0] * 4
    try:
        with pytest.raises(EngineDead) as stopped:
            engine.start()
    finally:
        engine.stop()
    assert "sparse_attention" in str(stopped.value)
    assert "positions" not in str(stopped.value)
    assert ran == [] and engine.speculator.cycles == 0
    assert engine.speculator.mode == "kernels"


@pytest.mark.parametrize("mode", ["block", "kernels"])
def test_a_batch_driven_directly_runs_a_block_only_outside_kernels(mode):
    """A generation batch bound to a speculator outside the engine: the
    block verify runs and holds its drafts; under `kernels` the batch meets
    the start's coverage check when it is built."""
    model = trunk_model()
    oracle = OracleProposer(lambda call: 3)
    oracle.start(plain_transcript(model, PROMPT, 8))
    spec = Speculator(oracle, oracle.depth, lambda uid, n: True)
    spec.mode, spec.regulator.fixed = mode, 3

    def build():
        return BatchGenerator(
            model,
            stop_tokens=[],
            generation_batch=SpeculativeGenerationBatch.bound(spec),
        )

    if mode == "kernels":
        with pytest.raises(RuntimeError, match="sparse_attention") as stopped:
            build()
        assert "positions" not in str(stopped.value) and spec.cycles == 0
        return
    gen = build()
    gen.insert([PROMPT], max_tokens=[8])
    for _ in range(16):
        _, generated = gen.next()
        if any(r.finish_reason for r in generated):
            break
    assert spec.cycles > 0 and spec.accepted == spec.drafted > 0


# -- the rollback of the trunk's caches, on the Metal kernels -----------------


def text_args(**changed):
    return TextArgs.from_dict({**TEXT, **changed})


# The CPU's GatherMM takes float32 only.
BF16 = pytest.param(
    mx.bfloat16,
    marks=pytest.mark.skipif(
        mx.default_device() == mx.cpu, reason="the CPU's GatherMM takes float32 only"
    ),
)


def same_kernels(keep: int, dtype) -> bool:
    """Whether a block and a shorter forward round alike: float32 from two
    tokens on, where one kind of kernel takes both; bf16 also at one token,
    whose own kernel rounds to the same value for these inputs. Off the GPU
    the ops path runs, close only."""
    return mx.default_device() == mx.gpu and (keep > 1 or dtype == mx.bfloat16)


@pytest.fixture
def steps_alone(monkeypatch):
    """The linear attention as a verify runs it that is too long for its kernel,
    whose own rollback is in test_gated_delta_net.py."""
    monkeypatch.setattr(gated_delta_net, "MAX_TOKENS", 0)


@pytest.mark.exactness
@pytest.mark.usefixtures("steps_alone")
@pytest.mark.parametrize("head_dim", [32, 128])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_the_gated_delta_rollback_on_metal_matches_a_shorter_forward(
    head_dim, dtype, keep
):
    mx.random.seed(91)
    layer = GatedDeltaNet(
        text_args(linear_key_head_dim=head_dim, linear_value_head_dim=32)
    )
    layer.set_dtype(dtype)
    layer.eval()
    mx.eval(layer.parameters())
    x = mx.random.normal((1, 9, TEXT["hidden_size"])).astype(dtype)
    spec, plain = ArraysCache(2), ArraysCache(2)
    mx.eval(layer(x[:, :5], cache=spec), layer(x[:, :5], cache=plain))
    spec.stash = {}
    mx.eval(layer(x[:, 5:], cache=spec))
    assert spec.stash["use_kernel"] and spec.stash["k"].shape[-1] == head_dim
    rollback_recurrent(spec, keep, 4)
    spec.stash = None
    mx.eval(layer(x[:, 5 : 5 + keep], cache=plain))
    for got, want in zip(spec.cache, plain.cache, strict=True):
        # float32: gaps up to 7.2e-7 at one token (2026-12-06, M4 Pro 64 GB).
        assert close_after_rollback(got, want, dtype)
        if same_kernels(keep, dtype):
            assert mx.array_equal(got, want)


def ple_layer(dtype):
    model = trunk_model()
    layer = model.model.layers[1]
    assert layer.ple is not None and layer.layer_type == "linear_attention"
    layer.set_dtype(dtype)
    return layer


def ple_run(layer, rows, dtype):
    """A five-token prefill and a four-token verify of the layer over
    `rows` rows, the stash armed for the verify: (run, cache, the slots the
    verify's forward left)."""
    mx.random.seed(17)
    h = mx.random.normal((rows, 9, WIDTH)).astype(dtype)
    ids = mx.random.randint(0, 64, (rows, 9))

    def run(cache, lo, hi, i=None):
        sel = slice(None) if i is None else slice(i, i + 1)
        call = dict(mask=None, conv_mask=None, cache=cache, ids=ids[sel, lo:hi])
        return layer(h[sel, lo:hi], **call)

    cache = ArraysCache(4)
    mx.eval(run(cache, 0, 5))
    cache.stash = {}
    mx.eval(run(cache, 5, 9))
    assert sorted(cache.stash["windows"]) == [2, 3]
    return run, cache, list(cache.cache)


@pytest.mark.exactness
@pytest.mark.usefixtures("steps_alone")
@pytest.mark.parametrize("dtype", [BF16, mx.float32])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_the_n_gram_layer_rolls_back_all_four_slots_on_metal(dtype, keep):
    """The layer with the n-gram embedding keeps four slots: the deltanet's
    conv window and state, the short conv window and the n-gram context.
    A four-token verify rolled back to `keep` against a forward of only the
    kept tokens: the context exactly, the rest bit for bit where both sides
    run the same kernels."""
    layer = ple_layer(dtype)
    run, spec, _ = ple_run(layer, 1, dtype)
    rollback_recurrent(spec, keep, 4)
    spec.stash = None
    plain = ArraysCache(4)
    mx.eval(run(plain, 0, 5), *spec.cache)
    mx.eval(run(plain, 5, 5 + keep))
    for slot, (got, want) in enumerate(zip(spec.cache, plain.cache, strict=True)):
        if slot == 3 or same_kernels(keep, dtype):
            assert mx.array_equal(got, want), slot
        else:
            g, w = got.astype(mx.float32), want.astype(mx.float32)
            # Gaps up to 7.2e-7 (2026-12-06, M4 Pro 64 GB).
            assert mx.allclose(g, w, atol=1e-5, rtol=1e-4), slot


def stash_rows(stash: dict, rows: list[int]) -> dict:
    """The stash a verify over just `rows` of the batch would have left."""
    index = mx.array(rows)
    out = stash_of_rows(stash, rows)
    out["windows"] = {slot: w[index] for slot, w in stash["windows"].items()}
    return out


@pytest.mark.exactness
@pytest.mark.usefixtures("steps_alone")
@pytest.mark.parametrize("dtype", [BF16, mx.float32])
def test_rows_of_the_n_gram_layer_roll_back_to_their_own_counts_on_metal(dtype):
    """Four rows of one verify keep 1, 3, 4 and 2 tokens: every row holds,
    bit for bit, what the rollback of a batch of only the rows with its
    count leaves, the row that kept the block the forward's own slots, and
    each row is close to a forward of its own kept tokens - its n-gram
    context exactly."""
    keep = [1, 3, 4, 2]
    layer = ple_layer(dtype)
    run, spec, forward = ple_run(layer, len(keep), dtype)
    stash = spec.stash
    rollback_recurrent(spec, keep, 4)
    spec.stash = None
    mx.eval(*spec.cache)
    for e in sorted(set(keep)):
        rows = [i for i, n in enumerate(keep) if n == e]
        group = ArraysCache(4)
        group.stash = stash_rows(stash, rows)
        rollback_recurrent(group, e, 4)
        for got, want in zip(spec.cache, group.cache, strict=True):
            assert mx.array_equal(got[mx.array(rows)], want), (e, rows)
    # Gaps up to 2.9e-11 in bf16, 7.2e-7 in float32 (2026-12-06, M4 Pro 64 GB); the
    # bf16 room for another chip's rounding is a placeholder.
    tolerance = 2e-2 if dtype == mx.bfloat16 else 1e-4
    for i, e in enumerate(keep):
        if e == 4:
            for got, want in zip(spec.cache, forward, strict=True):
                assert mx.array_equal(got[i], want[i])
        plain = ArraysCache(4)
        mx.eval(run(plain, 0, 5, i))
        mx.eval(run(plain, 5, 5 + e, i))
        for slot, (got, want) in enumerate(zip(spec.cache, plain.cache, strict=True)):
            got = got[i : i + 1]
            if slot == 3:
                assert mx.array_equal(got, want)
            else:
                g, w = got.astype(mx.float32), want.astype(mx.float32)
                assert mx.allclose(g, w, atol=tolerance, rtol=tolerance), (slot, i, e)


@pytest.mark.exactness
@pytest.mark.parametrize("dtype", [BF16, mx.float32])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_the_attention_pair_trims_past_the_indexer_budget_on_metal(dtype, keep):
    """An attention layer's two caches after a 16-token history (twice the
    indexer's budget): a four-token verify trimmed to `keep` holds what a
    forward of the kept tokens leaves - keys, values, the indexer's keys and
    its block keys - and the steps after it read the same picked keys."""
    model = trunk_model()
    layer = model.model.layers[3]
    assert layer.layer_type == "full_attention"
    layer.set_dtype(dtype)
    assert 16 > TEXT["indexer_budget"]
    mx.random.seed(23)
    h = mx.random.normal((1, 23, WIDTH)).astype(dtype)

    def run(cache, lo, hi):
        x = h[:, lo:hi]
        mask = create_attention_mask(x, cache[0])
        return layer(x, mask=mask, conv_mask=None, cache=cache, ids=None)

    spec, plain = (CacheList(KVCache(), KVCache()) for _ in range(2))
    mx.eval(run(spec, 0, 16), run(plain, 0, 16))
    mx.eval(run(spec, 16, 20))
    spec.trim(4 - keep)
    mx.eval(run(plain, 16, 16 + keep))
    exact = same_kernels(keep, dtype)

    def check(a, b):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        # Gaps up to 4.8e-7 where the kernels differ (2026-12-06, M4 Pro 64 GB).
        assert mx.array_equal(a, b) if exact else mx.allclose(a, b, atol=1e-4)

    for s, p in zip(spec.caches, plain.caches, strict=True):
        assert s.offset == p.offset == 16 + keep
        for a, b in zip(s.keys_and_values(), p.keys_and_values(), strict=True):
            check(a, b)
    for t in range(16 + keep, 16 + keep + 3):
        check(run(spec, t, t + 1), run(plain, t, t + 1))


# -- the head's history -----------------------------------------------------


def offsets(cache):
    return [c.offset for c in cache.caches]


def test_a_chained_draft_that_held_keeps_its_entry():
    """Three drafts: the head writes the pair it was handed and two chained
    entries from its own streams, in both of its caches. A chained draft
    that held keeps its entry and is not fed again; the entry of a rejected
    draft goes; a draft that held beyond the chain waits with the target's
    streams for the next call."""
    model = trunk_model()
    proposer = proposer_of(model)
    mx.random.seed(29)
    hidden = mx.random.normal((1, 1, WIDTH))
    drafts = proposer.propose(7, hidden, mx.array([5], dtype=mx.uint32))
    mx.eval(drafts)
    cache = proposer._cache[7][0]
    assert offsets(cache) == [3, 3]
    before = [a for c in cache.caches for a in c.keys_and_values()]
    mx.eval(*before)
    proposer.commit(7, mx.random.normal((1, 2, WIDTH)), drafts.tolist()[:2])
    assert offsets(cache) == [3, 3] and 7 not in proposer._pending
    after = [a for c in cache.caches for a in c.keys_and_values()]
    assert all(mx.array_equal(x, y) for x, y in zip(before, after, strict=True))
    drafts = proposer.propose(7, hidden, mx.array([9], dtype=mx.uint32))
    mx.eval(drafts)
    assert offsets(cache) == [6, 6]
    proposer.commit(7, mx.random.normal((1, 1, WIDTH)), drafts.tolist()[:1])
    assert offsets(cache) == [5, 5] and 7 not in proposer._pending
    drafts = proposer.propose(7, hidden, mx.array([11], dtype=mx.uint32))
    mx.eval(drafts)
    confirmed = mx.random.normal((1, 3, WIDTH))
    proposer.commit(7, confirmed, drafts.tolist())
    assert offsets(cache) == [8, 8]
    hs, ts = proposer._pending[7]
    assert ts == drafts.tolist()[2:] and mx.array_equal(hs[0], confirmed[:, 2:])


def test_drafts_two_and_three_read_the_head_s_own_streams():
    """A chained draft feeds the head the streams of its own call before:
    the drafts equal that chain written out, which on these inputs parts
    from a chain fed the trunk's streams again at draft two or three."""
    model = trunk_model()
    proposer = proposer_of(model)
    head, embed = proposer.head, model.model.embed_tokens

    def chain(hidden, token, own: bool) -> list[int]:
        cache = head.make_cache()
        out = head(hidden, token[None], embed, cache)
        drafts = []
        while True:
            logits = model.lm_head(head.hyper_connection_mixer(out))[:, -1, :]
            draft = mx.argmax(logits, axis=-1)
            drafts.append(draft.item())
            if len(drafts) == 3:
                return drafts
            out = head(out if own else hidden, draft[None], embed, cache)

    parted = 0
    for seed in range(8):
        mx.random.seed(100 + seed)
        hidden = 3 * mx.random.normal((1, 1, WIDTH))
        token = mx.random.randint(3, 64, (1,)).astype(mx.uint32)
        own = chain(hidden, token, own=True)
        assert proposer.propose(seed, hidden, token).tolist() == own
        parted += own[1:] != chain(hidden, token, own=False)[1:]
    # 6 of the 8 part (2026-12-06, M4 Pro 64 GB).
    assert parted >= 4


def test_the_drafts_read_the_head_s_own_mixer():
    """The head's streams reach the trunk's lm_head through the head's own
    mixer, not the trunk's: one draft is the argmax of those logits."""
    model = trunk_model()
    proposer = proposer_of(model)
    head, embed = proposer.head, model.model.embed_tokens
    mx.random.seed(37)
    hidden = mx.random.normal((1, 1, WIDTH))
    token = mx.array([5], dtype=mx.uint32)
    streams = head(hidden, token[None], embed, head.make_cache())
    want = model.lm_head(head.hyper_connection_mixer(streams))[:, -1, :]
    trunk_mixed = model.lm_head(model.model.hyper_connection_mixer(streams))
    # 0.076 apart here (2026-12-06, M4 Pro 64 GB).
    assert not mx.allclose(want, trunk_mixed[:, -1, :], atol=1e-3)
    assert mx.array_equal(proposer._lm_head(streams)[:, -1, :], want)
    draft = proposer.propose(1, hidden, token, depth=1)
    assert draft.tolist() == mx.argmax(want, axis=-1).tolist()


def test_the_history_keeps_the_window_of_the_other_forms(monkeypatch):
    """The window every head form keeps: a prompt past HEAD_HISTORY is
    primed from its last HEAD_HISTORY positions on, and a restored history
    longer than it is cut to it, both caches in step."""
    from mlx_beam.engine import proposer as proposer_module

    monkeypatch.setattr(proposer_module, "HEAD_HISTORY", 4)
    model = trunk_model()
    proposer = proposer_of(model)
    with Engine(model, proposer=proposer, exact_verify="positions") as engine:
        primed = proposer.describe()["primed_pairs"]
        out = collect(engine.submit(GenerationRequest(PROMPT, max_tokens=6)))
        assert proposer.describe()["primed_pairs"] - primed == 4 - 2
        seen = PROMPT + out
        snapshot = engine.prefix_store._trie.get(engine.model_key, seen).checkpoints[
            len(seen)
        ][HEAD]
    window = len(PROMPT) - 4
    assert {a.shape[2] for a in snapshot[:-1]} == {len(seen) - 1 - window}
    proposer.begin(3, len(seen) + 2, snapshot, covered=len(seen))
    assert offsets(proposer._cache[3][0]) == [4, 4]
    assert proposer.describe()["history_window"] == 4


def test_a_cut_history_is_the_one_a_head_started_at_the_window_holds(monkeypatch):
    """Both caches are cut by the same count, not at a block of the indexer:
    each row of the indexer's values holds the key of the block that ends
    there, so every row it reads keeps its block. The attention's keys and
    those block keys move back by the count dropped; past the indexer's
    budget both caches then hold what a head fed the kept pairs from
    scratch holds, after a second cut too, and so does the next output."""
    from mlx_beam.engine import proposer as proposer_module

    monkeypatch.setattr(proposer_module, "HEAD_HISTORY", 14)
    model = trunk_model()
    proposer = proposer_of(model)
    _, _, embed = trunk(model)
    r = TEXT["indexer_compress_ratio"]
    mx.random.seed(37)
    hidden = mx.random.normal((1, 32, WIDTH))
    ids = mx.random.randint(0, 64, (1, 32))

    def from_scratch(uid, lo, hi):
        fresh = proposer.head.make_cache()
        mx.eval(proposer.head(hidden[:, lo:hi], ids[:, lo:hi], embed, fresh))
        got = [a for c in proposer._cache[uid][0].caches for a in c.keys_and_values()]
        want = [a for c in fresh[0].caches for a in c.keys_and_values()]
        # Rows of the indexer's values before its first block end are never read.
        got[3], want[3] = got[3][:, :, r - 1 :], want[3][:, :, r - 1 :]
        # Gaps up to 1.4e-6 over 48 cuts (2026-12-07, M4 Pro 64 GB).
        for g, w in zip(got, want, strict=True):
            assert g.shape == w.shape and mx.allclose(g, w, atol=1e-5, rtol=1e-4)
        return fresh

    mx.eval(proposer._feed(0, hidden[:, :23], ids[:, :23])[0])
    proposer.begin(1, 24, proposer.snapshot(0), covered=24)
    # 9 dropped, not a whole block of the indexer.
    assert offsets(proposer._cache[1][0]) == [14, 14]
    from_scratch(1, 9, 23)
    mx.eval(proposer._feed(1, hidden[:, 23:31], ids[:, 23:31])[0])
    proposer.begin(2, 32, proposer.snapshot(1), covered=32)
    fresh = from_scratch(2, 17, 31)
    got = proposer._feed(2, hidden[:, 31:], ids[:, 31:])[0]
    want = proposer.head(hidden[:, 31:], ids[:, 31:], embed, fresh)
    # Gaps up to 2.4e-7 after a cut (2026-12-07, M4 Pro 64 GB).
    assert mx.allclose(got, want, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("mode", list(MODES))
def test_the_head_copies_of_a_conversation_grow_linearly(mode, monkeypatch):
    """Turns of one conversation, each prompt the last turn's prompt and
    answer plus a user turn, with the boundaries a chat sets. Each turn
    resumes the last one's history cut to the window and commits what a
    plain engine driven the same way commits; each head copy the entry
    keeps holds at most the window and one turn, and every turn adds three
    copies of one size: the store's head bytes grow linearly."""
    from mlx_beam.engine import proposer as proposer_module

    window, user_len, n, turns = 16, 14, 6, 8
    monkeypatch.setattr(proposer_module, "HEAD_HISTORY", window)
    model = trunk_model()
    rng = np.random.default_rng(5)
    users = [[int(t) for t in rng.integers(3, 64, user_len)] for _ in range(turns)]
    copies, rows, held = [], [], []

    def converse(engine, proposer=None):
        history, outs = list(SYSTEM[:10]), []
        for user in users:
            prompt = history + user
            request = GenerationRequest(
                prompt,
                max_tokens=n,
                boundaries=sorted({10, len(history), len(prompt) - 3}),
                system_end=10,
            )
            outs.append(collect(engine.submit(request)))
            history = prompt + outs[-1]
            if proposer is None:
                continue
            entry = engine.prefix_store._trie.get(engine.model_key, history)
            heads = [cp[HEAD] for cp in entry.checkpoints.values() if HEAD in cp]
            copies.append(len(heads))
            rows.append(max(h[0].shape[2] for h in heads))
            held.append(sum(a.nbytes for h in heads for a in h if a is not None))
        return outs

    with Engine(model) as engine:
        truth = converse(engine)
    proposer = proposer_of(model)
    with Engine(model, proposer=proposer, exact_verify=MODES[mode]) as engine:
        out = converse(engine, proposer)
        restored = proposer.describe()["histories_restored"]
    assert out == truth and restored == turns - 1
    assert copies == [1 + 3 * t for t in range(1, turns + 1)]
    assert max(rows) <= window + user_len + n
    assert len(set(np.diff(held)[1:].tolist())) == 1


def test_the_head_history_grows_by_its_shapes():
    """What the head's two caches hold per token of history: the attention's
    keys and values and the indexer's raw and block keys, a row each; the
    buffers grow in steps of 256 tokens."""
    model = trunk_model()
    proposer = proposer_of(model)
    n = 1000
    mx.random.seed(31)
    hidden = mx.random.normal((1, n, WIDTH))
    ids = mx.random.randint(0, 64, (1, n))
    out, cache = proposer._feed(0, hidden, ids)
    mx.eval(out, *cache[0].state)
    attention = 2 * TEXT["num_key_value_heads"] * TEXT["head_dim"]
    per_token = (attention + 2 * TEXT["indexer_head_dim"]) * 4  # float32
    held = sum(a.nbytes for c in cache[0].caches for a in c.keys_and_values())
    assert held == n * per_token == 640_000
    assert cache[0].nbytes == 1024 * per_token


# -- the head across the prefix store ------------------------------------------


def test_the_head_resumes_across_a_prefix_cache_hit():
    """The boundary checkpoint carries both caches of the head; a request
    that shares the system block resumes them as stored."""
    model = trunk_model()
    proposer = proposer_of(model)
    system = SYSTEM[:12]
    restored, real = [], proposer.begin

    def spy(uid, prompt_len, snapshot):
        real(uid, prompt_len, snapshot)
        if snapshot is not None:
            restored.append(
                [a for c in proposer._cache[uid][0].caches for a in c.keys_and_values()]
            )

    proposer.begin = spy
    with Engine(model, proposer=proposer, exact_verify="positions") as engine:
        first = collect(
            engine.submit(
                GenerationRequest(
                    system + [30, 31, 32], max_tokens=4, boundaries=[len(system)]
                )
            )
        )
        entry = engine.prefix_store._trie.get(
            engine.model_key, system + [30, 31, 32] + first
        )
        *stored, tail = entry.checkpoints[len(system)][HEAD]
        assert len(stored) == 4 and {a.shape[2] for a in stored} == {len(system) - 1}
        other = system + [40, 41, 42, 43]
        truth = plain_transcript(model, other, 4)
        stream = engine.submit(
            GenerationRequest(other, max_tokens=4, boundaries=[len(system)])
        )
        assert collect(stream) == truth
        assert stream.prompt_cached == len(system)
        assert proposer.describe()["histories_restored"] == 1
    assert len(restored) == 1
    assert all(mx.array_equal(a, b) for a, b in zip(restored[0], stored, strict=True))


@pytest.mark.parametrize("kind", ["head", "lookup", "chain"])
def test_a_resumed_row_under_the_block_verify_keeps_its_history(kind, monkeypatch):
    """The block verify across a prefix-cache hit, with the head, the lookup
    and both: a row that resumes at a stored boundary, alone and then beside
    a fresh row, commits what a plain engine driven the same way commits;
    its caches hold exactly its tokens, the head's history one entry per
    committed pair."""
    with_broken_period(monkeypatch)
    system = [1 + t % 5 for t in range(15)]
    first = system + [1, 2, 3]
    hit = system + [1 + (t + 2) % 5 for t in range(7)]
    hit2 = system + [1 + (t + 4) % 5 for t in range(7)]
    fresh = [1 + (t + 3) % 5 for t in range(len(hit2))]
    at = {"boundaries": [len(system)]}

    def flow(model, proposer=None):
        """(engine, the three rows' tokens, their cached counts, blocks of two)"""
        kw = {} if proposer is None else {"proposer": proposer, "exact_verify": "off"}
        engine = Engine(model, **kw)
        engine.warmup_tokens = [0] * 4
        with engine:
            collect(engine.submit(GenerationRequest(first, max_tokens=6, **at)))
            alone = engine.submit(GenerationRequest(hit, max_tokens=30, **at))
            outs = [collect(alone)]
            spec = engine.speculator
            before = 0 if spec is None else cycles_at(spec.describe(), 2)
            pair = [
                GenerationRequest(hit2, max_tokens=30, **at),
                GenerationRequest(fresh, max_tokens=30),
            ]
            pair = submit_together(engine, pair)
            outs += [collect(st) for st in pair]
            blocks = 0 if spec is None else cycles_at(spec.describe(), 2) - before
        cached = [alone.prompt_cached, *(st.prompt_cached for st in pair)]
        return engine, outs, cached, blocks

    model = trunk_model()
    _, truth, _, _ = flow(model)
    proposer = lookup_and(model, kind)
    head = None if kind == "lookup" else getattr(proposer, "second", proposer)
    engine, out, cached, blocks = flow(model, proposer)
    assert out == truth and cached == [len(system), len(system), 0] and blocks > 0
    for prompt, o in zip((hit, hit2, fresh), out, strict=True):
        assert_caches_hold_exactly(model, engine, prompt, o)
        if head is not None:
            assert_head_history(engine, head, model, prompt + o)
    if head is not None:
        assert head.describe()["histories_restored"] == 2


def test_the_store_on_disk_writes_the_family_and_the_head_s_sidecar(tmp_path):
    """The family's attention pairs go to the store on disk, and the head's
    history with them, under the head's digest."""
    model = trunk_model()
    proposer = proposer_of(model)
    identity = {**IDENTITY, "head_digest": "head"}
    engine = Engine(
        model,
        proposer=proposer,
        exact_verify="positions",
        prompt_cache_dir=str(tmp_path),
        cache_identity=identity,
    )
    n = len(SYSTEM)
    with engine:
        wait_loaded(engine)
        request = GenerationRequest(
            SYSTEM + A, max_tokens=4, boundaries=[n], system_end=n
        )
        collect(engine.submit(request))
    stopped = engine.health()["prompt_cache"]["persistent"]
    assert stopped["saved_entries"] >= 1
    digests = [
        mx.load(str(f), return_metadata=True)[1].get("head_digest")
        for f in tmp_path.rglob("*.safetensors")
    ]
    assert "head" in digests


def test_the_head_s_history_comes_back_from_the_store_on_disk(tmp_path):
    """After a restart every entry comes back bit-equal, the head's history
    in its sidecar with it, and the next turn resumes the head from it."""
    model = trunk_model()
    identity = {**IDENTITY, "head_digest": "head"}
    n = len(SYSTEM)

    def stored():
        return Engine(
            model,
            proposer=proposer_of(model),
            exact_verify="positions",
            prompt_cache_dir=str(tmp_path),
            cache_identity=identity,
        )

    with stored() as first:
        wait_loaded(first)
        out, _ = run(first, SYSTEM + A, boundaries=[n], system_end=n)
        kept = {tuple(k): e for k, e in first.prefix_store.entries()}
    assert any(HEAD in snap for e in kept.values() for snap in e.checkpoints.values())
    turn = SYSTEM + A + out
    with stored() as second:
        wait_loaded(second)
        got = {tuple(k): e for k, e in second.prefix_store.entries()}
        assert got.keys() == kept.keys()
        for key, entry in kept.items():
            assert_same_entry(got[key], entry)
        _, cached = run(second, turn + B, boundaries=[n, len(turn)], system_end=n)
        head = second.speculator.proposer
        assert cached > n and head.describe()["histories_restored"] == 1


# -- the start ---------------------------------------------------------------


def test_the_start_offers_the_head_and_health_names_its_form(checkpoint, caplog):
    import logging

    from mlx_beam.cli import proposer_from_args

    folder, _, _ = checkpoint
    loaded, _ = utils.load_model(folder)
    log = logging.getLogger("beam-test")
    # The parser's own defaults: every flag the proposer reads is there.
    args = serve_args()
    args.model = str(folder)
    with caplog.at_level(logging.INFO, logger="beam-test"):
        assert proposer_from_args(args, loaded, folder, log) is None
    assert (
        "bundles a draft head (model-00001-of-00002.safetensors, "
        "model-00002-of-00002.safetensors); pass --draft-model bundled to "
        "use it" in caplog.text
    )
    args.draft_model = "bundled"
    proposer = proposer_from_args(args, loaded, folder, log)
    with Engine(loaded, proposer=proposer, exact_verify="positions") as engine:
        h = engine.health()["speculative"]
    assert h["mode"] == "positions" and h["cycles"] >= 1
    p = h["proposer"]
    assert p["form"] == "qwen4_mtp"
    assert p["packings"] == {"8/64": 14, "8/128": 3, "4/64": 3}
    assert p["unpacked"] == ["layers.0.mlp.gate"]
    assert p["history_window"] == HEAD_HISTORY


PROPOSING = {
    "head": ["--draft-model", "bundled"],
    "lookup": ["--lookup"],
    "both": ["--draft-model", "bundled", "--lookup"],
}


@pytest.mark.parametrize("verify", ["auto", "kernels", "off"])
@pytest.mark.parametrize("proposing", list(PROPOSING))
def test_each_verify_starts_with_the_head_the_lookup_and_both(
    checkpoint, proposing, verify, monkeypatch, caplog
):
    """`auto` and `off` speculate with each proposer through the block
    verify; `kernels` ends the start with exit code 3, the reason the sparse
    attention the kernels do not reach."""
    folder, _, _ = checkpoint
    loaded, _ = utils.load_model(folder)
    flags = [*PROPOSING[proposing], "--exact-verify", verify]
    engine = serve_until_started(monkeypatch, folder, loaded, *flags)
    if verify == "kernels":
        assert engine == 3
        assert "sparse_attention" in caplog.text and "positions" not in caplog.text
        return
    assert isinstance(engine, Engine), engine
    try:
        h = engine.health()["speculative"]
    finally:
        engine.stop()
    assert h["active"] and h["cycles"] >= 1
    assert h.get("exact_verify") == verify and h["mode"] == "block"
    kind = {"head": "mtp", "lookup": "lookup", "both": "chain"}[proposing]
    assert h["proposer"]["kind"] == kind


class Described:
    """A proposer part that only describes itself."""

    kind = "mtp"

    def __init__(self, info):
        self.info = info

    def begin(self, uid, prompt_len, snapshot):
        pass

    def describe(self):
        return dict(self.info)


def test_the_head_digest_names_the_packings(tmp_path):
    """A stored head history is only taken back by a head of the same
    packings, alone and behind the lookup; the digest of the other forms
    stays as it was."""
    import hashlib

    from mlx_beam.cli import _head_digest
    from mlx_beam.engine.lookup import ChainedProposer, LookupProposer

    (tmp_path / "w.safetensors").write_bytes(b"x")
    base = {"files": ["w.safetensors"], "form": "qwen4_mtp", "norms_shifted": True}
    heads = [{**base, "packings": {p: 14}} for p in ("8/64", "4/64")]
    chained = [
        _head_digest(
            tmp_path, ChainedProposer(LookupProposer(3, 16), Described(h)).describe()
        )
        for h in heads
    ]
    assert len(set(chained)) == 2
    assert chained == [_head_digest(tmp_path, h) for h in heads]
    old = {"files": ["w.safetensors"], "form": "qwen_mtp", "bits": 4, "group_size": 64}
    st = (tmp_path / "w.safetensors").stat()
    parts = {
        "files": [["w.safetensors", st.st_size, st.st_mtime_ns]],
        "sha256": None,
        "form": "qwen_mtp",
        "bits": 4,
        "group_size": 64,
        "norms_shifted": None,
    }
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    want = hashlib.sha256(canonical.encode()).hexdigest()
    assert _head_digest(tmp_path, old) == want
    chain = ChainedProposer(LookupProposer(3, 16), Described(old))
    assert _head_digest(tmp_path, chain.describe()) == want

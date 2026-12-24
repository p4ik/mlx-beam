"""Qwen4 MoE with its n-gram table read from the checkpoint's files: the
model computes the resident table's bits on every device, the table is
never held, a table the reader cannot stream stops the swap, and the
engine decodes, reports the reads, fails on a read error and closes the
files."""

import copy
import errno
import fnmatch
import glob
import json
import os
import re
import shutil
import socket
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from mlx_beam import cli, modalities
from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.models import qwen4_exp
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.layers import NGramEmbedding
from mlx_beam.engine import Engine, EngineDead, GenerationRequest
from mlx_beam.engine import ngram_table as ngram
from mlx_beam.engine.arrays import materialize
from tests import test_model_classes_text as classes
from tests.test_model_classes import SYSTEM, A, B, collect
from tests.test_qwen4_moe import MOE, PROMPT, TABLE, as_checkpoint, packing
from tests.test_speculative import FixedDraftProposer

# The CPU always; Metal where there is one. Nothing here is skipped on a
# machine without Metal.
DEVICES = ["cpu"] + (["gpu"] if mx.metal.is_available() else [])
LAYOUTS = (ngram.ROW_SHARDS, ngram.PER_HEAD)
SHARDS = "language_model.model." + TABLE


def model_with_table(config=MOE, *, seed=0, table=None):
    """A bf16 model packed as the converted checkpoints are, its n-gram
    table random codes and scales: no float table is ever built."""
    mx.random.seed(seed)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, class_predicate=table or packing)
    for m in model.model.layers[1].ple.ple_embedding.ngram_embedding:
        if isinstance(m, nn.QuantizedEmbedding) and m.mode == "affine":
            hi = mx.random.randint(0, 1 << 16, m.weight.shape).astype(mx.uint32)
            lo = mx.random.randint(0, 1 << 16, m.weight.shape).astype(mx.uint32)
            m.weight = (hi << 16) | lo
            m.scales = (0.05 * mx.random.normal(m.scales.shape)).astype(mx.bfloat16)
            m.biases = (0.05 * mx.random.normal(m.biases.shape)).astype(mx.bfloat16)
    mx.eval(model.parameters())
    return model.eval()


def write_checkpoint(folder, layout, config=MOE, *, model=None, scale=None):
    """The model's weights as a converted checkpoint stores them: row shards
    with non-zero padding rows under mlx-vlm's names, the table's scale and
    the hash constants beside them; or one tensor triple per head under
    mlx-lm's names. Two files, the table spread over both."""
    folder.mkdir(parents=True, exist_ok=True)
    model = model or model_with_table(config)
    if layout == ngram.ROW_SHARDS:
        ckpt = as_checkpoint(
            model,
            "language_model.model.",
            True,
            "shards.",
            shards=8,
            scale=1.0 if scale is None else scale.item(),
            filler=True,
        )
        ckpt = {
            ("language_model." + k if k.startswith("lm_head.") else k): v
            for k, v in ckpt.items()
        }
        ckpt[SHARDS + "weight_scale"] = (
            mx.array([1.0], dtype=mx.bfloat16) if scale is None else scale
        )
        table = model.model.layers[1].ple.ple_embedding
        p = "language_model.model.layers.1.ple.ple_embedding."
        ckpt[p + "layer_multipliers"] = table._mults
        ckpt[p + "ngram_heads_vocab_sizes"] = table._sizes
        ckpt[p + "ngram_heads_offsets"] = table._offsets
    else:
        weights = dict(tree_flatten(model.parameters()))
        ckpt = as_checkpoint(model, "model.", False, "shards.")
        ckpt = {k: v for k, v in ckpt.items() if ".ngram_embedding." not in k}
        ckpt |= {k: v for k, v in weights.items() if ".ngram_embedding." in k}
    quantization = {"group_size": 64, "bits": 4, "mode": "affine"}
    for k in ckpt:
        # Keyed by checkpoint paths, as the family's conversions write it.
        if k.endswith(".scales") and k.startswith(SHARDS):
            quantization[k[: -len(".scales")]] = {
                "group_size": 32,
                "bits": 4,
                "mode": "affine",
            }
    (folder / "config.json").write_text(
        json.dumps({**config, "quantization": quantization})
    )
    keys = sorted(ckpt)
    for i, part in enumerate((keys[::2], keys[1::2]), 1):
        name = f"model-0000{i}-of-00002.safetensors"
        mx.save_safetensors(str(folder / name), {k: ckpt[k] for k in part})
    return folder


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4_ngram")
    return {
        layout: write_checkpoint(root / layout.replace(" ", "_"), layout)
        for layout in LAYOUTS
    }


def streamed(folder):
    """The model loaded as the server loads it with the table on disk."""
    model, _ = utils.load_model(folder, lazy=True)
    stream = ngram.stream_tables(model, folder)
    mx.eval(model.parameters())
    return model, stream


def hash_constants(model) -> list[mx.array]:
    """What the model's own hashing reads: all a streamed table may hold."""
    h = model.model.layers[1].ple.ple_embedding._hash
    return [h._mults, h._sizes, h._offsets]


def bits(a: mx.array) -> mx.array:
    return a.view({1: mx.uint8, 2: mx.uint16, 4: mx.uint32}[a.dtype.size])


def same_bits(a: mx.array, b: mx.array) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and mx.array_equal(bits(a), bits(b)).item()
    )


@pytest.mark.exactness
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_streamed_table_gives_the_resident_bits(checkpoints, layout, device):
    folder = checkpoints[layout]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    ids = mx.array([PROMPT, [3, 1, 63, 0, 2, 2, 2, 8, 9, 10, 1, 7]])
    with mx.stream(getattr(mx, device)):
        tables = [m.model.layers[1].ple.ple_embedding for m in (resident, model)]
        # The layer turns a padded position into this id before the lookup.
        assert tables[1].eos_token_id == tables[0].eos_token_id
        want, got = (t(ids) for t in tables)
        assert want.dtype == mx.bfloat16 and same_bits(got, want)
        # A prefill in chunks and single steps, two rows at once.
        calls = [(0, 5), (5, 9), (9, 10), (10, 11), (11, 12)]
        logits = []
        for m in (resident, model):
            cache = make_prompt_cache(m)
            logits.append([m(ids[:, a:b], cache=cache) for a, b in calls])
        for want, got in zip(*logits, strict=True):
            assert same_bits(got, want)
    stats = stream.describe()
    assert stats["layout"] == layout and stats["read_errors"] == 0
    # The table alone and the model's calls each ask 4 heads at 12 positions
    # of two rows; a wave reads each of its rows once.
    assert stats["rows_asked"] == 2 * 12 * 4 * 2
    assert 0 < stats["rows_read"] < stats["rows_asked"]
    stream.close()


def test_the_table_is_never_resident(tmp_path):
    """A table four times the backbone: loading lazily, swapping and then
    evaluating everything the engine evaluates leaves the backbone alone in
    memory, and the peak shows the table was not evaluated on the way."""
    config = copy.deepcopy(MOE)
    config["text_config"]["ngram_vocab_size_base"] = 50_000
    folder = write_checkpoint(tmp_path, ngram.ROW_SHARDS, config)
    mx.clear_cache()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    model, stream = streamed(folder)
    materialize(model)
    grown = mx.get_active_memory() - before
    peak = mx.get_peak_memory() - before
    held = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    table = stream.describe()["bytes"]
    assert table > 4 * held
    assert [
        k for k, _ in tree_flatten(model.parameters()) if "ngram_embedding" in k
    ] == []
    constants = hash_constants(model)
    stats = stream.describe()
    assert (stats.get("held_arrays"), stats.get("held_bytes")) == (
        len(constants),
        sum(a.nbytes for a in constants),
    )
    # 2026-12-06, Mac mini M4 Pro, 64 GB: over the 1.80 MB backbone, active
    # +0.11 MB and peak +0.41 MB; the table evaluated on the way: peak +14.6 MB.
    assert grown <= peak < held + table // 4, (grown, peak, held, table)
    stream.close()


def test_a_table_kept_out_of_the_parameters_stops_the_swap(checkpoints, monkeypatch):
    """A private attribute is no parameter, but the engine's walk evaluates
    what it holds: the swap counts what that walk reaches."""

    class Keeping(ngram.StreamedNGramEmbedding):
        def __init__(self, resident, table):
            head = resident.ngram_embedding[0]
            super().__init__(resident, table)
            self._keep = head

    monkeypatch.setattr(ngram, "StreamedNGramEmbedding", Keeping)
    folder = checkpoints[ngram.ROW_SHARDS]
    model, _ = utils.load_model(folder, lazy=True)
    with pytest.raises(ValueError, match="the n-gram table is still held: 3 arrays"):
        ngram.stream_tables(model, folder)


def test_an_array_of_its_own_under_the_placeholder_stops_the_swap(
    checkpoints, monkeypatch
):
    """Under the streamed embedding only the hash's constants may stay; the
    engine's walk evaluates any other array, also one the table never had."""

    class Copying(ngram.StreamedNGramEmbedding):
        def __init__(self, resident, table):
            super().__init__(resident, table)
            self._rows = mx.zeros((4,), dtype=mx.float32)

    monkeypatch.setattr(ngram, "StreamedNGramEmbedding", Copying)
    folder = checkpoints[ngram.ROW_SHARDS]
    model, _ = utils.load_model(folder, lazy=True)
    with pytest.raises(
        ValueError, match="the n-gram table is still held: 1 arrays, 16 bytes"
    ):
        ngram.stream_tables(model, folder)


def test_a_table_kept_elsewhere_in_the_model_stops_the_swap(checkpoints):
    """The engine's walk starts at the model: an old head kept on another
    module is evaluated with it."""
    folder = checkpoints[ngram.ROW_SHARDS]
    model, _ = utils.load_model(folder, lazy=True)
    ple = model.model.layers[1].ple
    ple.__dict__["old_heads"] = list(ple.ple_embedding.ngram_embedding)
    with pytest.raises(ValueError, match="the n-gram table is still held: 12 arrays"):
        ngram.stream_tables(model, folder)


def refusal(model, folder) -> str:
    """What stream_tables says when it refuses; the model keeps its tables."""
    with pytest.raises(ValueError) as refused:
        ngram.stream_tables(model, folder)
    ples = ngram._ple_layers(model)
    assert all(type(p.ple_embedding) is NGramEmbedding for p in ples.values())
    return str(refused.value)


@pytest.mark.parametrize(
    "scale, said",
    [
        (mx.array([2.0], dtype=mx.bfloat16), "weight_scale is 2.0, not 1.0"),
        # The next bfloat16 above 1.0.
        (
            mx.array([1.0078125], dtype=mx.bfloat16),
            "weight_scale is 1.0078125, not 1.0",
        ),
        # Resident, a float32 scale turns the table float32: another dtype.
        (mx.array([1.0], dtype=mx.float32), "BF16; the resident table holds .*float32"),
    ],
)
def test_a_table_scale_the_stored_rows_do_not_carry_is_refused(tmp_path, scale, said):
    folder = write_checkpoint(tmp_path, ngram.ROW_SHARDS, scale=scale)
    model, _ = utils.load_model(folder, lazy=True)
    assert re.search(said, refusal(model, folder))


def test_a_table_that_is_not_affine_packed_is_refused(tmp_path):
    def floats(path, m):
        return False if ".ngram_embedding." in path else packing(path, m)

    folder = write_checkpoint(
        tmp_path / "float", ngram.PER_HEAD, model=model_with_table(table=floats)
    )
    model, _ = utils.load_model(folder, lazy=True)
    assert "is Embedding, not a quantized table" in refusal(model, folder)

    def mxfp4(path, m):
        if ".ngram_embedding." in path:
            return {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        return packing(path, m)

    folder = write_checkpoint(
        tmp_path / "mxfp4", ngram.PER_HEAD, model=model_with_table(table=mxfp4)
    )
    model, _ = utils.load_model(folder, lazy=True)
    assert "is mxfp4, not affine" in refusal(model, folder)


def test_a_quantization_map_that_disagrees_is_refused(checkpoints, tmp_path):
    folder = shutil.copytree(checkpoints[ngram.ROW_SHARDS], tmp_path / "ck")
    config = json.loads((folder / "config.json").read_text())
    config["quantization"][SHARDS + "shards.3"] = {"bits": 8, "group_size": 32}
    (folder / "config.json").write_text(json.dumps(config))
    model, _ = utils.load_model(folder, lazy=True)
    assert "shards.3.weight: the quantization map says" in refusal(model, folder)


def rewrite(folder, edit):
    """The checkpoint's tensors through `edit`, saved again as one file."""
    tensors = {}
    for path in sorted(folder.glob("model*.safetensors")):
        tensors |= mx.load(str(path))
    mx.eval(tensors)
    for path in folder.glob("model*.safetensors"):
        path.unlink()
    mx.save_safetensors(str(folder / "model.safetensors"), edit(tensors))


@pytest.mark.parametrize(
    "edit, said",
    [
        (
            lambda t: {k: v for k, v in t.items() if ".shards.2." not in k},
            r"n-gram table row shards \[2\] are missing",
        ),
        (
            lambda t: {k: v for k, v in t.items() if k != SHARDS + "shards.5.biases"},
            "part 5 has .'scales', 'weight'., not the codes, scales and biases",
        ),
        (
            lambda t: {**t, SHARDS + "0.weight": t[SHARDS + "shards.0.weight"]},
            "stored in more than one layout",
        ),
        (
            lambda t: {**t, SHARDS + "rows.weight": t[SHARDS + "shards.0.weight"]},
            "rows.weight: a part of the n-gram table the reader does not know",
        ),
        (
            lambda t: {
                k: v for k, v in t.items() if ".ngram_embedding.shards." not in k
            },
            "layer 1 has no n-gram table in the checkpoint's files",
        ),
        (
            lambda t: {
                k: v[:2] if ".ngram_embedding.shards." in k else v for k, v in t.items()
            },
            r"the table holds 16 rows, its heads address 420",
        ),
        (
            lambda t: {
                **t,
                SHARDS + "shards.0.weight": t[SHARDS + "shards.0.weight"][:, 1:],
            },
            r"shards\.0\.weight is U32 \[\d+, 7\], not U32 \[\d+, 8\]",
        ),
        (
            lambda t: {
                **t,
                SHARDS
                + "shards.0.weight": t[SHARDS + "shards.0.weight"].astype(mx.int32),
            },
            r"shards\.0\.weight is I32 \[\d+, 8\], not U32 \[\d+, 8\]",
        ),
        (
            lambda t: {
                **t,
                SHARDS + "shards.0.scales": t[SHARDS + "shards.0.scales"][:, 1:],
            },
            r"shards\.0\.scales has shape \[\d+, 1\], not \[\d+, 2\]",
        ),
        (
            lambda t: {
                **t,
                SHARDS + "shards.0.biases": t[SHARDS + "shards.0.biases"][:, 1:],
            },
            r"shards\.0\.biases has shape \[\d+, 1\], not \[\d+, 2\]",
        ),
        (
            lambda t: {
                **t,
                SHARDS + "weight_scale": mx.array([1.0, 1.0], dtype=mx.bfloat16),
            },
            r"weight_scale is BF16 \[2\], not one float",
        ),
        (
            lambda t: {
                **t,
                **{
                    f"model.{TABLE}shards.8.{p}": t[f"{SHARDS}shards.0.{p}"]
                    for p in ("weight", "scales", "biases")
                },
            },
            "stored in more than one layout",
        ),
    ],
    ids=[
        "missing shard",
        "missing part",
        "two layouts",
        "unknown part",
        "no table",
        "rows short",
        "code tensor",
        "code dtype",
        "scales shape",
        "biases shape",
        "scale shape",
        "two prefixes",
    ],
)
def test_a_table_layout_the_reader_does_not_know_is_refused(
    checkpoints, tmp_path, edit, said
):
    """The reader's own checks, on a model from the intact files. A start
    loads the altered files themselves: there the loader stops first on all
    of these but the two layouts, the two prefixes, the scale shape and the
    code dtype."""
    model, _ = utils.load_model(checkpoints[ngram.ROW_SHARDS], lazy=True)
    folder = shutil.copytree(checkpoints[ngram.ROW_SHARDS], tmp_path / "ck")
    rewrite(folder, edit)
    assert re.search(said, refusal(model, folder))


def test_a_head_table_missing_from_the_files_is_refused(checkpoints, tmp_path):
    model, _ = utils.load_model(checkpoints[ngram.PER_HEAD], lazy=True)
    folder = shutil.copytree(checkpoints[ngram.PER_HEAD], tmp_path / "ck")
    rewrite(
        folder, lambda t: {k: v for k, v in t.items() if f".{TABLE}3." not in f".{k}"}
    )
    assert "layer 1: 3 head tables for 4 heads" in refusal(model, folder)


def test_a_quantization_map_of_another_mode_is_refused(checkpoints, tmp_path):
    folder = shutil.copytree(checkpoints[ngram.ROW_SHARDS], tmp_path / "ck")
    config = json.loads((folder / "config.json").read_text())
    config["quantization"][SHARDS + "shards.3"] = {
        "bits": 4,
        "group_size": 32,
        "mode": "mxfp4",
    }
    (folder / "config.json").write_text(json.dumps(config))
    model, _ = utils.load_model(folder, lazy=True)
    assert "shards.3.weight: the quantization map says" in refusal(model, folder)


@pytest.mark.parametrize(
    "edit, said",
    [
        (
            lambda heads: setattr(heads[0], "weight", heads[0].weight[:-1]),
            "head 0's table is not 101 packed rows",
        ),
        (
            lambda heads: setattr(heads[0], "weight", heads[0].weight.astype(mx.int32)),
            "head 0's table is not 101 packed rows",
        ),
        (
            lambda heads: setattr(heads[0], "bits", 8),
            "the heads' tables are packed differently",
        ),
        (
            lambda heads: [setattr(h, "group_size", 64) for h in heads],
            "rows of 64 are not whole groups of 64",
        ),
        (
            lambda heads: [setattr(h, "group_size", 30) for h in heads],
            "rows of 64 are not whole groups of 30",
        ),
        (
            lambda heads: [setattr(h, "bits", 8) for h in heads],
            "rows of 64 are not whole groups of 32",
        ),
    ],
    ids=[
        "head rows",
        "head type",
        "mixed packing",
        "whole groups",
        "partial group",
        "packed width",
    ],
)
def test_a_loaded_table_the_files_do_not_match_is_refused(checkpoints, edit, said):
    """The loader builds the heads from the files' own shapes; a model it
    left otherwise is changed here in memory."""
    folder = checkpoints[ngram.ROW_SHARDS]
    model, _ = utils.load_model(folder, lazy=True)
    edit(model.model.layers[1].ple.ple_embedding.ngram_embedding)
    assert said in refusal(model, folder)


def test_row_shards_of_unequal_length_are_refused(checkpoints, tmp_path):
    """The loader reads every shard with the first one's length and leaves
    the rows past it out; read end to end, they would move every later row."""
    original = checkpoints[ngram.ROW_SHARDS]
    folder = shutil.copytree(original, tmp_path / "ck")

    def longer(tensors):
        for part in ("weight", "scales", "biases"):
            k = f"{SHARDS}shards.3.{part}"
            tensors[k] = mx.concatenate([tensors[k], tensors[k][:1]])
        return tensors

    rewrite(folder, longer)
    resident = [utils.load_model(f)[0] for f in (original, folder)]
    heads = [m.model.layers[1].ple.ple_embedding.ngram_embedding for m in resident]
    for a, b in zip(*heads, strict=True):
        for part in ("weight", "scales", "biases"):
            assert same_bits(a[part], b[part])
    model, _ = utils.load_model(folder, lazy=True)
    assert "the row shards differ in length" in refusal(model, folder)


def test_two_names_for_one_part_of_the_table_are_refused(
    checkpoints, tmp_path, monkeypatch
):
    """`shard_0` and `shards.0` both name shard 0. The loader keeps the one of
    the file it reads last, in the order the file system lists the files; the
    index reads the files sorted."""
    original = checkpoints[ngram.ROW_SHARDS]
    folder = shutil.copytree(original, tmp_path / "ck")
    tensors = {}
    for path in sorted(folder.glob("model*.safetensors")):
        tensors |= mx.load(str(path))
    other = {
        f"{SHARDS}shard_0.{part}": tensors[f"{SHARDS}shards.1.{part}"]
        for part in ("weight", "scales", "biases")
    }
    mx.save_safetensors(str(folder / "model-00003-of-00003.safetensors"), other)
    listed = glob.glob
    monkeypatch.setattr(
        utils, "glob", SimpleNamespace(glob=lambda p: sorted(listed(p), reverse=True))
    )
    # Listed in reverse, the loader reads the original shard 0 last.
    resident = [utils.load_model(f)[0] for f in (original, folder)]
    heads = [m.model.layers[1].ple.ple_embedding.ngram_embedding for m in resident]
    for a, b in zip(*heads, strict=True):
        for part in ("weight", "scales", "biases"):
            assert same_bits(a[part], b[part])
    model, _ = utils.load_model(folder, lazy=True)
    assert "name the same part of the n-gram table" in refusal(model, folder)


def test_a_model_without_an_n_gram_table_is_refused(checkpoints):
    model = classes.tiny("flint")
    with pytest.raises(ValueError, match="has no n-gram table to stream"):
        ngram.stream_tables(model, checkpoints[ngram.ROW_SHARDS])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_two_rows_decode_as_each_alone_with_the_table_on_disk(checkpoints, layout):
    folder = checkpoints[layout]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    prompts = [SYSTEM + A, SYSTEM[:10] + B]
    alone = [classes.own_forward(resident, p, 6) for p in prompts]
    with Engine(model, streamed={"ngram_table": stream}) as engine:
        rows = [engine.submit(GenerationRequest(p, max_tokens=6)) for p in prompts]
        assert [collect(s) for s in rows] == alone
        health = engine.health()["streamed"]["ngram_table"]
        fds = list(stream.reader._fds.values())
    assert health["layout"] == layout
    assert health.get("held_bytes") == sum(a.nbytes for a in hash_constants(model))
    assert health["rows"] >= sum(
        model.model.layers[1].ple.ple_embedding._hash.head_vocab_sizes
    )
    for counter in (
        "waves",
        "rows_asked",
        "rows_read",
        "reads",
        "bytes_read",
        "open_files",
    ):
        assert health[counter] > 0, counter
    assert health["read_errors"] == 0
    # The worker gave the files back when it ended.
    assert fds and stream.reader.open_files == 0
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("verify", ["positions", "off"])
def test_speculative_rows_commit_the_resident_tokens(checkpoints, verify):
    """A verify forward feeds drafts through the table like any other ids,
    one position per forward or the block, which this family's recurrent
    layers take back."""
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    out = []
    for m, parts in ((resident, None), (model, {"ngram_table": stream})):
        with Engine(
            m,
            proposer=FixedDraftProposer([2, 4, 6]),
            exact_verify=verify,
            streamed=parts,
        ) as engine:
            # The warm-up runs a cycle of its own.
            warm = engine.speculator.describe()["cycles"]
            out.append(
                collect(engine.submit(GenerationRequest(SYSTEM + A, max_tokens=12)))
            )
            spec = engine.speculator.describe()
            assert spec["cycles"] > warm
            assert spec["mode"] == {"positions": "positions", "off": "block"}[verify]
    with Engine(resident) as engine:
        plain = collect(engine.submit(GenerationRequest(SYSTEM + A, max_tokens=12)))
    assert out[0] == out[1] == plain and len(plain) == 12


def test_a_read_error_fails_the_request_and_is_counted(checkpoints, tmp_path):
    folder = shutil.copytree(checkpoints[ngram.ROW_SHARDS], tmp_path / "ck")
    model, stream = streamed(folder)
    with Engine(model, streamed={"ngram_table": stream}) as engine:
        collect(engine.submit(GenerationRequest(SYSTEM + A, max_tokens=2)))
        for path in folder.glob("model*.safetensors"):
            os.truncate(path, path.stat().st_size - 40)
        with pytest.raises(
            EngineDead, match="changed its size since the index read it"
        ):
            collect(engine.submit(GenerationRequest(SYSTEM + B, max_tokens=2)))
        health = engine.health()
    assert not health["alive"] and "ReadError" in health["error"]
    assert health["streamed"]["ngram_table"]["read_errors"] == 1


def free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


class Past(Exception):
    """The start went on beyond the load."""


def served_checkpoint(folder):
    """A checkpoint the server starts on: the tiny model with a vocabulary
    in the family's files."""
    from tests import qwen4_stub as stub
    from tests.test_qwen4_serving import END_OF_TEXT, IM_END, TOKENS, write_format_files

    config = copy.deepcopy(MOE)
    config["eos_token_id"] = [IM_END, END_OF_TEXT]
    config["text_config"]["vocab_size"] = len(TOKENS) + stub.CONTROL_SLOTS
    config["text_config"]["eos_token_id"] = IM_END
    return write_checkpoint(write_format_files(folder), ngram.ROW_SHARDS, config)


def test_the_flag_streams_the_table_at_start(tmp_path, monkeypatch, caplog):
    folder = served_checkpoint(tmp_path / "ck")
    started = {}

    def past(model, *a, **k):
        started["model"] = model
        raise Past

    monkeypatch.setattr(modalities, "load_frontend", past)
    argv = ["serve", "--model", str(folder), "--port", free_port()]
    with caplog.at_level("INFO"), pytest.raises(Past):
        cli.main([*argv, "--stream-ngram-table"])
    table = started["model"].model.layers[1].ple.ple_embedding
    assert type(table) is ngram.StreamedNGramEmbedding
    assert re.search(r"n-gram table on disk: \d+ rows, .* in 8 row shards", caplog.text)
    with pytest.raises(Past):
        cli.main(argv)
    assert type(started["model"].model.layers[1].ple.ple_embedding) is NGramEmbedding


def test_the_start_hands_the_engine_the_streamed_table(tmp_path, monkeypatch):
    """The engine gets the stream the start swapped in: /health reports the
    table on disk from it, and the stop closes its files."""
    import mlx_beam.engine

    folder = served_checkpoint(tmp_path / "ck")
    swapped, built = [], {}
    real_stream = ngram.stream_tables

    def stream(model, path):
        swapped.append(real_stream(model, path))
        return swapped[-1]

    real_engine = mlx_beam.engine.Engine

    def engine(*a, **k):
        if "streamed" not in k:
            return real_engine(*a, **k)  # The checks before the load ask one.
        built.update(k)
        raise Past

    monkeypatch.setattr(ngram, "stream_tables", stream)
    monkeypatch.setattr(modalities, "load_frontend", lambda *a, **k: (None, None))
    monkeypatch.setattr(mlx_beam.engine, "Engine", engine)
    argv = ["serve", "--model", str(folder), "--port", free_port()]
    try:
        with pytest.raises(Past):
            cli.main([*argv, "--stream-ngram-table"])
        assert built["streamed"] == {"ngram_table": swapped[0]}
    finally:
        for part in swapped:
            part.close()


def test_a_read_error_at_start_stops_the_start(tmp_path, monkeypatch, caplog):
    """The table's scale is read when the table is swapped in; a failed read
    is the start's error, not a traceback."""
    folder = served_checkpoint(tmp_path / "ck")

    def failing(fd, buffers, offset):
        raise OSError(errno.EIO, "Input/output error")

    def past(*a, **k):
        raise Past

    monkeypatch.setattr(os, "preadv", failing)
    monkeypatch.setattr(modalities, "load_frontend", past)
    argv = ["serve", "--model", str(folder), "--port", free_port()]
    assert cli.main([*argv, "--stream-ngram-table"]) == 3
    assert re.search(r"--stream-ngram-table: .*read at \d+ failed", caplog.text)


@pytest.mark.parametrize(
    "flags, steps",
    [
        ((), ["render", "load"]),
        (("--stream-ngram-table",), ["render", "load", "stream"]),
    ],
    ids=["resident", "streamed"],
)
def test_the_format_weights_and_table_come_from_one_download(
    tmp_path, monkeypatch, flags, steps
):
    """A remote that moves gives each resolution of a branch another commit,
    with the files that call asked for: the renderer, the weights, the
    streamed table if asked for and the draft head the checkpoint names come
    from the commit of the `config.json` the start checked."""
    from mlx_beam import renderer

    folder = served_checkpoint(tmp_path / "ck")
    config = json.loads((folder / "config.json").read_text())
    config["mtp_file"] = "mtp/weights.safetensors"
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "mtp").mkdir()
    (folder / "mtp" / "weights.safetensors").write_bytes(b"head")
    asked, used = {}, []

    def resolve(repo, revision=None, allow_patterns=None, **k):
        # As the Hub cache: a commit names its snapshot folder.
        commit = revision if revision in asked else f"{len(asked):040x}"
        snapshot = tmp_path / "snapshots" / commit
        snapshot.mkdir(parents=True, exist_ok=True)
        for f in folder.rglob("*"):
            name = f.relative_to(folder).as_posix()
            if f.is_file() and any(fnmatch.fnmatch(name, p) for p in allow_patterns):
                if not (snapshot / name).exists():
                    (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
                    (snapshot / name).symlink_to(f)
        asked.setdefault(commit, []).append(list(allow_patterns))
        return str(snapshot)

    def noting(name, real):
        def call(first, *a, **k):
            used.append((name, Path(first)))
            return real(first, *a, **k)

        return call

    def stream(model, path):
        used.append(("stream", Path(path)))
        return real_stream(model, path)

    def past(*a, **k):
        raise Past

    real_stream = ngram.stream_tables
    monkeypatch.setattr(utils, "snapshot_download", resolve)
    monkeypatch.setattr(utils, "load_model", noting("load", utils.load_model))
    monkeypatch.setattr(renderer, "choose", noting("render", renderer.choose))
    monkeypatch.setattr(ngram, "stream_tables", stream)
    monkeypatch.setattr(modalities, "load_frontend", past)
    argv = ["serve", "--model", "tiny-org/qwen4-ngram", "--port", free_port()]
    # A load from a snapshot without the weights fails; the folders say which.
    with pytest.raises((Past, FileNotFoundError)) as ended:
        cli.main([*argv, *flags])
    assert [name for name, _ in used] == steps
    loaded = used[1][1]
    assert {path for _, path in used} == {loaded}, [(n, p.name) for n, p in used]
    # `--draft-model bundled` reads the head from the folder of the weights.
    assert (loaded / "mtp" / "weights.safetensors").is_file(), asked
    # The check of the format reads its config alone, the others every file but
    # the weights; those come once.
    without_weights = [p for p in utils.DEFAULT_ALLOW_PATTERNS if "model*" not in p]
    expected = [
        ["config.json"],
        without_weights,
        utils.DEFAULT_ALLOW_PATTERNS,
        ["mtp/weights.safetensors"],
    ]
    assert asked[loaded.name] == expected
    assert ended.type is Past
    calls = [patterns for each in asked.values() for patterns in each]
    assert calls == expected, asked


def test_the_flag_follows_the_package_the_loader_builds(tmp_path, monkeypatch):
    """config.json may name the package itself, `qwen4_exp`: the loader
    builds the same model from it, with the same table."""
    from tests import qwen4_stub as stub
    from tests.test_qwen4_serving import END_OF_TEXT, IM_END, TOKENS, write_format_files

    folder = write_format_files(tmp_path / "ck", model_type="qwen4_exp")
    stub.write_checkpoint(folder, TOKENS, with_tokenizer_json=True)
    (folder / "chat_template.jinja").write_text("{{ messages }}")
    config = copy.deepcopy(MOE)
    config["model_type"] = "qwen4_exp"
    config["eos_token_id"] = [IM_END, END_OF_TEXT]
    config["text_config"]["vocab_size"] = len(TOKENS) + stub.CONTROL_SLOTS
    config["text_config"]["eos_token_id"] = IM_END
    write_checkpoint(folder, ngram.ROW_SHARDS, config)
    started = {}

    def past(model, *a, **k):
        started["model"] = model
        raise Past

    monkeypatch.setattr(modalities, "load_frontend", past)
    argv = ["serve", "--model", str(folder), "--port", free_port()]
    with pytest.raises(Past):
        cli.main([*argv, "--stream-ngram-table"])
    table = started["model"].model.layers[1].ple.ple_embedding
    assert type(table) is ngram.StreamedNGramEmbedding


def start_with_the_flag(folder, monkeypatch) -> tuple[int, list, list]:
    """(exit code, folders fetched, `lazy` of each load) of a start whose
    load gives a model without the table."""
    tokenizer = SimpleNamespace(
        has_chat_template=True, vocabulary_source="test", tool_parser_type=None
    )
    fetched, asked = [], []

    def download(model, *a, **k):
        fetched.append(model)
        return Path(model)

    def load(*a, **k):
        asked.append(k.get("lazy"))
        return classes.tiny("flint"), {}

    def past(*a, **k):
        raise Past

    monkeypatch.setattr(utils, "_download", download)
    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: tokenizer)
    monkeypatch.setattr(utils, "load_model", load)
    monkeypatch.setattr(modalities, "load_frontend", past)
    argv = ["serve", "--model", str(folder), "--port", free_port()]
    return cli.main([*argv, "--stream-ngram-table"]), fetched, asked


def test_the_flag_for_another_family_stops_the_start_before_the_weights(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    code, fetched, asked = start_with_the_flag(tmp_path, monkeypatch)
    assert (code, fetched, asked) == (3, [], [])
    assert "--stream-ngram-table: a llama checkpoint has no n-gram table" in caplog.text


def test_the_flag_on_a_model_without_the_table_stops_the_start(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "config.json").write_text(json.dumps(MOE))
    code, fetched, asked = start_with_the_flag(tmp_path, monkeypatch)
    assert (code, asked) == (3, [True])
    assert "--stream-ngram-table: the model has no n-gram table" in caplog.text

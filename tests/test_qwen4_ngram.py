"""Qwen4 MoE with its n-gram table read from the checkpoint's files: the
model computes the resident table's bits on every device, the table is
never held, a table the reader cannot stream stops the swap, and the
engine decodes, reports the reads, fails on a read error and closes the
files."""

import contextlib
import copy
import errno
import functools
import glob
import json
import math
import os
import queue
import random
import re
import shutil
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_beam import cli, download, modalities
from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.generate import PromptProcessingBatch
from mlx_beam._vendor.mlx_lm.models import qwen4_exp
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.layers import NGramEmbedding
from mlx_beam.choice import Choices
from mlx_beam.engine import ContextTooLong, Engine, EngineDead, GenerationRequest
from mlx_beam.engine import ngram_table as ngram
from mlx_beam.engine import records
from mlx_beam.engine.arrays import materialize
from mlx_beam.engine.records import ReadError
from mlx_beam.families import Markers
from tests import test_model_classes_text as classes
from tests import test_qwen4_images as images
from tests.hub import FIRST, SECOND, Hub, serving
from tests.test_model_classes import SYSTEM, A, B, collect
from tests.test_qwen4_moe import MOE, PROMPT, TABLE, as_checkpoint, packing
from tests.test_speculative import FixedDraftProposer, submit_together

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


# A slice of the prefill in these tests, and prompts of several slices with EOS
# (1 and 2) inside.
SLICE = 64


def prompt_of(n: int, seed: int) -> list[int]:
    return random.Random(seed).choices(range(64), k=n)


def small_calls(model, stream=None, **kwargs) -> Engine:
    parts = {} if stream is None else {"streamed": {"ngram_table": stream}}
    return Engine(model, prefill_slice=SLICE, **parts, **kwargs)


def events(stream) -> list[tuple[int, float]]:
    return [(e.token, e.logprob) for e in stream if hasattr(e, "token")]


def test_a_prompt_is_read_from_disk_beside_the_worker(checkpoints, monkeypatch):
    """The worker itself reads for decode steps alone: the rows of a prompt are
    read on another thread, those of the next call while this one runs."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    readers = []
    real = os.preadv

    def reading(fd, buffers, offset):
        readers.append(threading.current_thread().name)
        return real(fd, buffers, offset)

    with small_calls(model, stream) as engine:
        monkeypatch.setattr(os, "preadv", reading)
        assert len(events(engine.submit(GenerationRequest(prompt_of(300, 1), 1)))) == 1
        monkeypatch.setattr(os, "preadv", real)
    # A step reads 3 parts of the rows of 4 heads; one more is on its way.
    of_two_steps = 2 * 4 * 3
    assert readers.count("beam-engine") <= of_two_steps < len(readers)


@pytest.mark.exactness
@pytest.mark.parametrize("device", DEVICES)
def test_a_call_with_its_rows_read_ahead_gives_the_resident_logits(checkpoints, device):
    """Two rows with different tokens before them, in calls that follow the
    announcement and in one that is cut short."""
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    prompts = [prompt_of(40, 2), prompt_of(40, 3)]
    calls = [(0, 16), (16, 32), (32, 34), (34, 40)]
    with mx.stream(getattr(mx, device)):
        logits = []
        for m in (resident, model):
            cache, out = make_prompt_cache(m), []
            for a, b in calls:
                rows = [(p[:a], p[a:b], p[b : b + 16]) for p in prompts]
                ids = mx.array([p[a:b] for p in prompts])
                if m is resident:
                    out.append(m(ids, cache=cache))
                else:
                    with stream.prefill(rows):
                        out.append(m(ids, cache=cache))
                        mx.eval(out[-1], [c.state for c in cache])
            logits.append(out)
        for want, got in zip(*logits, strict=True):
            assert same_bits(got, want)
    # Two waves for the first call and one for the next: from then on each call
    # finds its rows and those that follow.
    stats = stream.describe()
    assert stats["waves"] == stats["ahead_waves"] == 3
    stream.close()


def test_a_padded_row_has_the_rows_of_its_padding(checkpoints):
    """The scheduler pads the shorter rows of a call over an image block."""
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    calls = [[prompt_of(20, 15), prompt_of(13, 16)], [prompt_of(8, 17)] * 2]
    states = []
    for m in (resident, model):
        caches = [make_prompt_cache(m) for _ in range(2)]
        batch = PromptProcessingBatch(m, [0, 1], caches)
        for prompts in calls:
            rows = [(t, p, []) for t, p in zip(batch.tokens, prompts, strict=True)]
            with contextlib.nullcontext() if m is resident else stream.prefill(rows):
                batch.prompt(prompts)
        states.append(
            [a for _, a in tree_flatten([c.state for c in batch.prompt_cache])]
        )
    for want, got in zip(*states, strict=True):
        assert not isinstance(want, mx.array) or same_bits(got, want)
    stats = stream.describe()
    assert stats["waves"] == stats["ahead_waves"] > 0
    stream.close()


def test_a_call_with_other_tokens_than_announced_is_an_error(checkpoints):
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    tokens = prompt_of(16, 4)
    with pytest.raises(RuntimeError, match="are not those of its tokens"):
        with stream.prefill([([], tokens, [])]):
            mx.eval(model(mx.array([[*tokens[:-1], tokens[-1] ^ 1]])))
    for other in (tokens[:-1], [*tokens, 5]):
        with pytest.raises(RuntimeError, match="are not those of its tokens"):
            with stream.prefill([([], tokens, [])]):
                model(mx.array([other]))
    # The error ends with its call.
    with stream.prefill([([], tokens, [])]):
        mx.eval(model(mx.array([tokens])))
    stream.close()


def test_a_call_that_cannot_begin_leaves_nothing_announced(checkpoints, monkeypatch):
    """With two such layers: the first has its rows when the second fails."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])

    class Failing:
        _call = None

        def begin(self, rows):
            raise RuntimeError("the second layer that this test makes fail")

        def end(self):
            pass

    (first,) = stream.embeddings.values()
    monkeypatch.setitem(stream.embeddings, 99, Failing())
    with pytest.raises(RuntimeError, match="this test makes fail"):
        with stream.prefill([([], prompt_of(16, 4), [])]):
            pass
    assert first._call is None
    monkeypatch.undo()
    stream.close()


def test_the_next_rows_are_read_while_a_call_runs(checkpoints):
    """The first call has its rows and stands still until the read for the next one
    has begun."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    has_rows, next_begins = threading.Event(), threading.Event()
    begun, in_time = [], []
    with small_calls(model, stream) as engine:
        ahead = stream.embeddings[1]._ahead
        take, fill = ahead.take, ahead._fill

        def filling(wave):
            begun.append(wave)
            # The second is not read before the first call has its rows.
            if len(begun) == 2 and has_rows.wait(30):
                next_begins.set()
            fill(wave)

        def taking(wave):
            parts = take(wave)
            if not in_time:
                has_rows.set()
                in_time.append(next_begins.wait(30))
            return parts

        ahead._fill, ahead.take = filling, taking
        events(engine.submit(GenerationRequest(prompt_of(300, 27), max_tokens=1)))
    assert in_time == [True]


@pytest.mark.parametrize("width", [16, 4])
@pytest.mark.parametrize("repeats", [False, True])
def test_a_narrow_call_works_with_its_own_rows_alone(
    checkpoints, monkeypatch, width, repeats
):
    """The wave has the rows of the widest call: the others are not dequantized, also
    where a call has more tokens than the wave has rows."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    tokens, seen, real = prompt_of(65, 28), [], ngram.NGramTable.embed
    if repeats:
        tokens = [token for token in (5, 9, 3, 7) for _ in range(16)] + [7]

    def embed(self, parts, inverse, shape):
        seen.append((len(parts[0]), len(np.unique(inverse))))
        return real(self, parts, inverse, shape)

    monkeypatch.setattr(ngram.NGramTable, "embed", embed)
    cache = make_prompt_cache(model)
    for a in range(0, 64, width):
        b = a + width
        with stream.prefill([(tokens[:a], tokens[a:b], tokens[b : b + 64])]):
            mx.eval(model(mx.array([tokens[a:b]]), cache=cache))
    stream.close()
    assert len(seen) == 64 // width and all(rows == used for rows, used in seen)


def test_the_token_of_the_first_step_is_not_read_ahead(checkpoints):
    """The last token of a prompt goes to a decode step, not to a prefill call."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    told, real = [], ngram.NGramStream.prefill

    def listening(self, rows):
        told.extend((len(own), len(after)) for _, own, after in rows)
        return real(self, rows)

    with small_calls(model, stream) as engine:
        engine._gen.prefill_scope = functools.partial(listening, stream)
        events(engine.submit(GenerationRequest(prompt_of(100, 22), max_tokens=1)))
    assert told == [(SLICE, 99 - SLICE), (99 - SLICE, 0)]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_prompts_read_ahead_give_the_resident_answers(checkpoints, layout):
    """Alone, together at different lengths, cut at boundaries, joined by a third
    while they are read, and again from the prompt cache."""
    folder = checkpoints[layout]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    long, other = prompt_of(500, 5), prompt_of(333, 6)
    answers = []
    for m, part in ((resident, None), (model, stream)):
        with small_calls(m, part, prompt_concurrency=3) as engine:

            def ask(tokens, **kwargs):
                return engine.submit(GenerationRequest(tokens, max_tokens=6, **kwargs))

            alone = events(ask(long, boundaries=[70, 73, 200]))
            again = events(ask(long))
            follow_up = events(ask([*long, *[t for t, _ in alone], *prompt_of(90, 7)]))
            rows = [ask(other[k:]) for k in (0, 100, 50)]
            together = [[e.token for e in row if hasattr(e, "token")] for row in rows]
            answers.append((alone, again, follow_up, together))
    assert answers[0] == answers[1]
    assert stream.describe()["ahead_waves"] > 0


def test_an_image_prompt_read_ahead_gives_the_resident_answer(tmp_path):
    """The model hashes the placeholder's id at an image's positions; the next
    turn starts behind them, from the prompt cache."""
    folder = write_checkpoint(tmp_path, ngram.ROW_SHARDS, images.CONFIG)
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    text = [t for t in prompt_of(300, 20) if t != images.IMAGE]
    prompt, answers = [*images.PROMPT, *text], []
    for m, part in ((resident, None), (model, stream)):
        with small_calls(m, part) as engine:

            def ask(tokens, engine=engine, m=m):
                n = len(tokens) - images.END
                at, delta = images.positions(images.START, images.ROWS, images.COLS, n)
                kwargs = dict(spans=[images.span(m)], positions=at, rope_delta=delta)
                return events(
                    engine.submit(GenerationRequest(tokens, max_tokens=6, **kwargs))
                )

            first = ask(prompt)
            after = ask([*prompt, *[t for t, _ in first], *text[:100]])
            assert engine.health()["prompt_cache"]["hits"] > 0
            answers.append((first, after))
    assert answers[0] == answers[1]
    assert stream.describe()["ahead_waves"] > 0


def test_a_prompt_that_starts_again_gets_its_rows(checkpoints):
    """As when memory runs short: it goes back to the queue while it is read."""
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    prompts, answers = [prompt_of(400, 18), prompt_of(300, 19)], []
    for m, part in ((resident, None), (model, stream)):
        with small_calls(m, part) as engine:
            gen, again = engine._gen, []
            next_ = gen.next

            def next_and_start_again(gen=gen, next_=next_, engine=engine, again=again):
                out, batch = next_(), gen._prompt_batch
                if not again and batch.uids and len(batch.tokens[0]) >= 2 * SLICE:
                    again.append(batch.uids[0])
                    engine._read_again(gen, batch.uids[0])
                return out

            gen.next = next_and_start_again
            asked = [engine.submit(GenerationRequest(p, max_tokens=6)) for p in prompts]
            answers.append([collect(row) for row in asked])
            assert again
    assert answers[0] == answers[1]


@pytest.mark.parametrize("slots", [1, 3])
def test_prompts_that_waited_get_the_rows_from_where_they_start(checkpoints, slots):
    """They learn where that is as they come in, from what the others left in the
    prompt cache, and some come in beside a prompt that is read."""
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    start = prompt_of(150, 30)
    requests = [
        GenerationRequest(
            [*start, *prompt_of(40 + 37 * i, 31 + i)],
            max_tokens=4,
            boundaries=[len(start)],
            system_end=len(start),
        )
        for i in range(8)
    ]
    answers = []
    for m, part in ((resident, None), (model, stream)):
        kw = dict(decode_concurrency=slots, prompt_concurrency=min(slots, 2))
        with small_calls(m, part, **kw) as engine:
            waited = submit_together(engine, requests)
            answers.append([collect(row) for row in waited])
        cached = [row.prompt_cached for row in waited]
        assert set(cached) == {0, len(start)} and cached.count(0) <= slots
    assert answers[0] == answers[1]
    assert stream.describe()["ahead_waves"] > 0 and stream.ahead_bytes == 0


def test_rejected_drafts_leave_the_next_prompt_its_rows(checkpoints):
    """The drafts are wrong most of the time and are taken back; the turn after
    that starts behind them, from the prompt cache."""
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    first, answers = prompt_of(150, 8), []
    for m, part in ((resident, None), (model, stream)):
        with small_calls(m, part, proposer=FixedDraftProposer([2, 4, 6])) as engine:
            turn = collect(engine.submit(GenerationRequest(first, max_tokens=12)))
            beside = engine.submit(GenerationRequest(prompt_of(9, 9), max_tokens=40))
            after = [*first, *turn, *prompt_of(140, 10)]
            stream_after = engine.submit(GenerationRequest(after, max_tokens=12))
            answers.append((turn, collect(stream_after), collect(beside)))
            assert engine.speculator.describe()["cycles"] > 0
    assert answers[0] == answers[1]


def freed(stream) -> bool:
    """Whether nothing that was read ahead stays in memory, once the thread knows."""
    deadline = time.monotonic() + 30
    while stream.ahead_bytes and time.monotonic() < deadline:
        time.sleep(0.01)
    return stream.ahead_bytes == 0


def slowed_reads(monkeypatch, thread: str) -> tuple[threading.Event, threading.Event]:
    """The reads of `thread` wait: (set once one waits, set to let them go)."""
    waits, go = threading.Event(), threading.Event()
    real = os.preadv

    def slow(fd, buffers, offset):
        if threading.current_thread().name.startswith(thread):
            waits.set()
            assert go.wait(30)
        return real(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", slow)
    return waits, go


@pytest.mark.skipif(not mx.metal.is_available(), reason="the kernel runs on Metal")
def test_a_step_is_sent_off_before_its_rows_are_read(checkpoints, monkeypatch):
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([prompt_of(40, 21)]), cache=cache))
    is_sent, came_after = threading.Event(), []
    # No page to keep the disk awake.
    monkeypatch.setattr(records, "PAUSE_S", math.inf, raising=False)
    monkeypatch.setattr(stream.reader, "_disk_at", 0.0, raising=False)

    def after_the_step(read):
        def reading(*args):
            came_after.append(is_sent.wait(2))
            is_sent.set()  # one wait in vain is enough
            return read(*args)

        return reading

    monkeypatch.setattr(os, "preadv", after_the_step(os.preadv))
    if (libc := getattr(records, "_LIBC", None)) is not None:
        monkeypatch.setattr(libc, "pread", after_the_step(libc.pread))
    logits = model(mx.array([[5]]), cache=cache)
    mx.async_eval(logits)
    is_sent.set()
    mx.eval(logits)
    stream.close()
    assert came_after and all(came_after)


def test_a_client_that_leaves_while_its_rows_are_read_harms_nobody(
    checkpoints, monkeypatch
):
    folder = checkpoints[ngram.ROW_SHARDS]
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    kept = prompt_of(200, 12)
    with small_calls(resident) as engine:
        want = events(engine.submit(GenerationRequest(kept, max_tokens=6)))
    with small_calls(model, stream) as engine:
        waits, go = slowed_reads(monkeypatch, "beam-read-ahead")
        gone = engine.submit(GenerationRequest(prompt_of(500, 11), max_tokens=6))
        assert waits.wait(30)
        gone.cancel()
        after = engine.submit(GenerationRequest(kept, max_tokens=6))
        go.set()
        assert events(gone) == [] and events(after) == want
        health = engine.health()["streamed"]["ngram_table"]
        assert health["ahead_bytes"] == 0 and health["read_errors"] == 0
    assert [t for t in threading.enumerate() if "read-ahead" in t.name] == []


def test_the_rows_of_a_client_that_left_go(checkpoints, monkeypatch):
    """Nobody asks after it: the reads end, and nothing stays in memory."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    with small_calls(model, stream) as engine:
        waits, go = slowed_reads(monkeypatch, "beam-read-ahead")
        gone = engine.submit(GenerationRequest(prompt_of(500, 11), max_tokens=6))
        assert waits.wait(30)
        gone.cancel()
        go.set()
        assert events(gone) == []
        assert freed(stream) and engine.alive


def test_the_rows_of_a_refused_prompt_go(checkpoints):
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    with small_calls(model, stream) as engine:
        valve = engine.prefill_valve
        real, held = valve.width, []

        def width(wanted):
            """Room for two calls, and then for none."""
            held.append(stream.ahead_bytes)
            return real(wanted) if len(held) <= 2 else None

        valve.width = width
        with pytest.raises(ContextTooLong):
            events(engine.submit(GenerationRequest(prompt_of(500, 23), max_tokens=2)))
        assert max(held) > 0
        assert freed(stream) and engine.alive


def little_room(engine, stream) -> list[int]:
    """From now on a narrow call fits beside what MLX holds, and 100 bytes. Returns
    what was held ahead each time the valve looked."""
    valve, price, held = engine.prefill_valve, 1000.0, []

    def ceiling(anew=False):
        held.append(stream.ahead_bytes)
        return valve._held() - held[-1] + valve.takes(SLICE) + 100

    valve._ceiling, valve.observe = ceiling, lambda tokens: None
    valve.bytes_per_token, valve._is_guess = price, False
    return held


def test_rows_read_ahead_take_no_prompt_its_room(checkpoints):
    """A limit under which the next call fits, but not beside the rows that are held:
    they go, and the prompt is read to its end."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    prompt = prompt_of(500, 26)
    with small_calls(model, stream) as engine:
        want = events(engine.submit(GenerationRequest(prompt, max_tokens=2)))
        engine.prefix_store.evict_one()
        held = little_room(engine, stream)
        got = events(engine.submit(GenerationRequest(prompt, max_tokens=2)))
        assert engine.stalls_refused == 0
    assert got == want and max(held) > 100


def test_a_read_error_is_not_lost_with_rows_that_make_room(checkpoints, monkeypatch):
    """The read for the next call fails once, and the limit holds that call up."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    with small_calls(model, stream) as engine:
        little_room(engine, stream)
        ahead, begun = stream.embeddings[1]._ahead, []
        real = ahead._parts

        def parts(wave):
            begun.append(wave)
            if len(begun) == 2:
                raise records.ReadError("a read that this test makes fail")
            return real(wave)

        ahead._parts = parts
        request = GenerationRequest(prompt_of(500, 26), max_tokens=2)
        with pytest.raises(EngineDead, match="this test makes fail"):
            events(engine.submit(request))
    assert len(begun) == 2


def hanging_read(monkeypatch, stream) -> tuple[list, threading.Event, threading.Event]:
    """The second wave from now on, the one behind the first call of a prompt, does not
    come back: (the waves begun, set once it hangs, set to let it go)."""
    ahead, begun = stream.embeddings[1]._ahead, []
    hangs, go = threading.Event(), threading.Event()
    real, read = ahead._parts, os.preadv

    def parts(wave):
        begun.append(wave)
        return real(wave)

    def reading(fd, buffers, offset):
        if len(begun) == 2 and "read-ahead" in threading.current_thread().name:
            hangs.set()
            assert go.wait(60)
        return read(fd, buffers, offset)

    ahead._parts = parts
    monkeypatch.setattr(os, "preadv", reading)
    return begun, hangs, go


def test_answers_run_on_while_a_read_ahead_hangs(checkpoints, monkeypatch):
    """There is no room beside the rows read ahead, and the disk does not answer."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    with small_calls(model, stream) as engine:
        answer = engine.submit(GenerationRequest(prompt_of(40, 3), max_tokens=1000))
        assert answer.next_event(30) is not None
        little_room(engine, stream)
        _, hangs, go = hanging_read(monkeypatch, stream)
        prompt = engine.submit(GenerationRequest(prompt_of(500, 26), max_tokens=2))
        assert hangs.wait(30)
        while answer.ready:
            answer.next_event()
        came = 0
        with contextlib.suppress(queue.Empty):
            while came < 100 and answer.next_event(5) is not None:
                came += 1
        go.set()
        # More than run between two calls of the prompt.
        assert came == 100
        answer.cancel()
        assert len(events(prompt)) == 2


def test_clients_hear_of_the_end_while_a_read_hangs(checkpoints, monkeypatch):
    """The worker dies, and the disk does not answer."""
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    with small_calls(model, stream) as engine:
        begun, hangs, go = hanging_read(monkeypatch, stream)
        next_, got = engine._gen.next, []

        def dying():
            out = next_()
            if begun:
                assert hangs.wait(30)
                raise RuntimeError("this test ends the worker")
            return out

        engine._gen.next = dying
        request = engine.submit(GenerationRequest(prompt_of(500, 26), max_tokens=2))
        try:
            while request.next_event(10) is not None:
                pass
        except (EngineDead, queue.Empty) as e:
            got.append(str(e))
        # What the thread reads with is still that of the table.
        still_open = stream.reader.open_files
        go.set()
        assert len(got) == 1 and "this test ends the worker" in got[0]
        assert still_open > 0
        deadline = time.monotonic() + 30
        while stream.reader.open_files and time.monotonic() < deadline:
            time.sleep(0.01)
    assert stream.reader.open_files == 0
    assert [t for t in threading.enumerate() if "read-ahead" in t.name] == []


def test_the_rows_of_a_prompt_stay_when_another_one_leaves(checkpoints):
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    with small_calls(model, stream) as engine:
        gen, seen = engine._gen, []
        next_ = gen.next
        leaves, stays = prompt_of(600, 24), prompt_of(500, 25)

        def next_and_leave():
            out = next_()
            if len(gen._prompt_batch) == 2 and not seen:
                uid = gen._prompt_batch.uids[0]
                before = stream.embeddings[1]._ahead._held
                engine._live[uid].cancel()
                engine._drop_cancelled(gen)
                seen.append((before, stream.embeddings[1]._ahead._held))
            return out

        gen.next = next_and_leave
        running = [
            engine.submit(GenerationRequest(prompt, max_tokens=2))
            for prompt in (leaves, stays)
        ]
        assert len(collect(running[1])) == 2 and collect(running[0]) == []
    ((before, after),) = seen
    assert before and after == before


def test_a_file_cut_while_a_prompt_is_read_fails_the_request(
    checkpoints, tmp_path, monkeypatch
):
    """The error names the file, and nothing of the reading stays behind."""
    folder = shutil.copytree(checkpoints[ngram.ROW_SHARDS], tmp_path / "ck")
    model, stream = streamed(folder)
    with small_calls(model, stream) as engine:
        waits, go = slowed_reads(monkeypatch, "beam-read-ahead")
        request = engine.submit(GenerationRequest(prompt_of(500, 13), max_tokens=6))
        assert waits.wait(30)
        for path in folder.glob("model*.safetensors"):
            os.truncate(path, 64)
        go.set()
        with pytest.raises(EngineDead, match=r"ReadError.*model-0000\d"):
            events(request)
        deadline = time.monotonic() + 30
        while stream.reader.open_files and time.monotonic() < deadline:
            time.sleep(0.01)
        health = engine.health()
    assert not health["alive"]
    assert health["streamed"]["ngram_table"]["read_errors"] == 1
    assert health["streamed"]["ngram_table"]["ahead_bytes"] == 0
    assert stream.reader.open_files == 0
    assert [t for t in threading.enumerate() if "read-ahead" in t.name] == []


def test_the_valve_counts_what_is_read_ahead(checkpoints, monkeypatch):
    model, stream = streamed(checkpoints[ngram.ROW_SHARDS])
    engine = small_calls(model, stream)
    valve = engine.prefill_valve
    seen = []
    real = ngram.NGramStream.prefill

    def looking(self, rows):
        for embedding in self.embeddings.values():
            for wave in embedding._ahead._held:
                # What it takes changes when its read ends.
                wave.read.exception()
        with monkeypatch.context() as still:
            # The GPU frees memory between two readings.
            still.setattr(valve, "_active", lambda: 1000)
            seen.append((self.ahead_bytes, valve._in_use() - 1000))
        return real(self, rows)

    monkeypatch.setattr(ngram.NGramStream, "prefill", looking)
    with small_calls(model, stream) as engine:
        valve = engine.prefill_valve
        events(engine.submit(GenerationRequest(prompt_of(400, 14), max_tokens=1)))
    assert all(held == counted for held, counted in seen)
    # Between two calls the rows of the next one are held.
    assert max(held for held, _ in seen) > 0


def test_an_engine_without_a_table_on_disk_reads_nothing_ahead(checkpoints):
    resident, _ = utils.load_model(checkpoints[ngram.ROW_SHARDS])
    with small_calls(resident) as engine:
        assert engine._gen.prefill_scope is None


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
        cli.main([*argv, "--ngram-table", "ssd"])
    table = started["model"].model.layers[1].ple.ple_embedding
    assert type(table) is ngram.StreamedNGramEmbedding
    assert re.search(r"n-gram table on disk: \d+ rows, .* in 8 row shards", caplog.text)
    # The mode and, where no kernel can wait, the reason.
    modes = r"a kernel waits for them|read before the step is sent off \(.+\)"
    assert re.search(f"n-gram rows of a decode step: ({modes})", caplog.text)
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
            cli.main([*argv, "--ngram-table", "ssd"])
        assert built["streamed"] == {"ngram_table": swapped[0]}
    finally:
        for part in swapped:
            part.close()


@pytest.fixture
def placed(tmp_path, monkeypatch, caplog):
    """Where a start puts the table, by what the package names and the flags: what
    the engine is told, whether the model reads it from its files, and what of the
    package is not used."""
    folder = served_checkpoint(tmp_path / "ck")
    (folder / "extras").mkdir()
    caplog.set_level("INFO")
    config = json.loads((folder / "config.json").read_text())
    config["extras"] = {"manifest": "extras/manifest.json"}
    (folder / "config.json").write_text(json.dumps(config))

    def run(named, *flags):
        block = {"choices": {"ngram_table": named}}
        manifest = {"format": "beam", "version": 2, "parts": {}, "mlx_beam": block}
        (folder / "extras" / "manifest.json").write_text(json.dumps(manifest))
        served = []
        monkeypatch.setattr("mlx_beam.server.serve", lambda s, *a: served.append(s))
        caplog.clear()
        argv = ["serve", "--model", str(folder), "--port", free_port(), *flags]
        assert cli.main(argv) == 0, caplog.text
        health = served[0].health()
        place, missed = health["ngram_table"], health["package"]["not_used"]
        assert (health["streamed"] is not None) is (
            place is not None and place["value"] == "ssd"
        )
        if place is None:
            assert "n-gram table: " not in caplog.text
            return None, missed
        value, source = place["value"], place["source"]
        assert caplog.text.count(f"n-gram table: {value} ({source})") == 1
        return (value, source), missed

    return run


@pytest.mark.parametrize(
    "named, flags, place",
    [
        (None, (), ("ram", "default")),
        ("ssd", (), ("ssd", "manifest")),
        ("ram", (), ("ram", "manifest")),
        ("ssd", ("--ngram-table", "ram"), ("ram", "flag")),
        ("ram", ("--ngram-table", "ssd"), ("ssd", "flag")),
    ],
)
def test_the_user_goes_before_the_package_and_memory_is_the_rest(
    placed, named, flags, place
):
    assert placed(named, *flags) == (place, [])


def test_a_place_that_beam_cannot_follow_leaves_the_table_in_memory(
    placed, monkeypatch, caplog
):
    for named, told in (
        ("tape", "'tape'"),
        ("SSD", "'SSD'"),
        (1, "of type int"),
        (["ssd"], "of type list"),
    ):
        place, missed = placed(named)
        assert place == ("ram", "default")
        assert missed == [f"ngram_table: the place is {told}, not ssd or ram"]
    for error in (ValueError, OSError, ReadError):

        def unreadable(*a, error=error):
            raise error("layer 1: the row shards differ in length")

        monkeypatch.setattr(ngram, "stream_tables", unreadable)
        place, missed = placed("ssd")
        assert place == ("ram", "default")
        assert missed == ["ngram_table: layer 1: the row shards differ in length"]
        assert caplog.text.count(missed[0]) == 1


def test_weights_that_cannot_be_read_are_no_fault_of_the_table(
    placed, monkeypatch, caplog
):
    """They are read behind the table, which is replaced by then."""

    def cut(*a):
        raise RuntimeError("[read] Unable to read from file.")

    monkeypatch.setattr(mx, "eval", cut)
    with pytest.raises(AssertionError, match="the weights do not load: .read. Unable"):
        placed("ssd")
    assert "package: ngram_table" not in caplog.text


@pytest.mark.parametrize("named", [None, "ssd", "ram"])
@pytest.mark.parametrize("asked", ["auto", "ram"])
@pytest.mark.parametrize(
    "config", [{"model_type": "llama"}, {"model_type": "llama", "architectures": [1]}]
)
def test_a_model_of_another_family_has_no_place_for_a_table(
    tmp_path, config, asked, named
):
    (tmp_path / "config.json").write_text(json.dumps(config))
    choices = Choices({"ngram_table": named})
    args = SimpleNamespace(ngram_table=asked)
    assert cli.choose_table_place(args, choices, tmp_path) is None
    assert len(choices.missed) == (named == "ssd" and asked == "auto")


def test_a_model_of_the_family_without_a_table_has_none_in_health(
    placed, monkeypatch, caplog
):
    monkeypatch.setattr(ngram, "has_table", lambda model: False)
    assert placed(None) == (None, [])
    assert placed(None, "--ngram-table", "ram") == (None, [])
    assert "no effect here: --ngram-table" in caplog.text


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
    assert cli.main([*argv, "--ngram-table", "ssd"]) == 3
    assert re.search(r"--ngram-table ssd: .*read at \d+ failed", caplog.text)


@pytest.mark.parametrize(
    "flags, steps",
    [
        ((), ["render", "load"]),
        (("--ngram-table", "ssd"), ["render", "load", "stream"]),
    ],
    ids=["resident", "streamed"],
)
def test_the_format_weights_and_table_come_from_one_download(
    tmp_path, monkeypatch, flags, steps
):
    """The branch moves once config.json is there: the renderer, the weights, the
    streamed table if asked for and the draft head the checkpoint names come
    from the commit of the `config.json` the start checked."""
    from mlx_beam import renderer

    hub = Hub(tmp_path / "hub")
    folder = served_checkpoint(hub.root / FIRST)
    config = json.loads((folder / "config.json").read_text())
    hub.put("config.json", {**config, "mtp_file": "mtp/weights.safetensors"})
    hub.put("mtp/weights.safetensors", b"head")
    shutil.copytree(folder, hub.root / SECOND)
    hub.moves_to = SECOND
    used = []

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
    monkeypatch.setattr(utils, "load_model", noting("load", utils.load_model))
    monkeypatch.setattr(renderer, "choose", noting("render", renderer.choose))
    monkeypatch.setattr(ngram, "stream_tables", stream)
    monkeypatch.setattr(modalities, "load_frontend", past)
    argv = ["serve", "--model", "tiny-org/qwen4-ngram", "--port", free_port()]
    with serving(hub, monkeypatch, tmp_path / "cache"):
        with pytest.raises(Past):
            cli.main([*argv, *flags])
    assert [name for name, _ in used] == steps
    assert {path.name for _, path in used} == {FIRST}
    # `--draft-model bundled` reads the head from the folder of the weights.
    assert (used[1][1] / "mtp" / "weights.safetensors").is_file()
    # The check of the format reads its config alone, the others every file but
    # the weights; those come once, the head with them.
    weights = [name for name in hub.sent if name.endswith(".safetensors")]
    others = [name for name in hub.sent if name not in weights]
    assert hub.sent == [*others, *weights] and others[0] == "config.json"
    # Its code never runs, so it does not come.
    whole = [name for name in hub.files(FIRST) if not name.endswith(".py")]
    assert sorted(hub.sent) == sorted(whole)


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
        cli.main([*argv, "--ngram-table", "ssd"])
    table = started["model"].model.layers[1].ple.ple_embedding
    assert type(table) is ngram.StreamedNGramEmbedding


def start_with_the_flag(folder, monkeypatch) -> tuple[int, list, list]:
    """(exit code, folders fetched, `lazy` of each load) of a start whose
    load gives a model without the table."""
    tokenizer = SimpleNamespace(
        has_chat_template=True,
        vocabulary_source="test",
        tool_parser_type=None,
        think_markers=Markers(),
    )
    fetched, asked = [], []

    def fetch(model, *a, **k):
        fetched.append(model)
        return Path(model)

    def load(*a, **k):
        asked.append(k.get("lazy"))
        return classes.tiny("flint"), {}

    def past(*a, **k):
        raise Past

    monkeypatch.setattr(download, "fetch_weights", fetch)
    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: tokenizer)
    monkeypatch.setattr(utils, "load_model", load)
    monkeypatch.setattr(modalities, "load_frontend", past)
    argv = ["serve", "--model", str(folder), "--port", free_port()]
    return cli.main([*argv, "--ngram-table", "ssd"]), fetched, asked


def test_the_flag_for_another_family_stops_the_start_before_the_weights(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    code, fetched, asked = start_with_the_flag(tmp_path, monkeypatch)
    assert (code, fetched, asked) == (3, [], [])
    assert "--ngram-table ssd: a llama checkpoint has no n-gram table" in caplog.text


def test_the_flag_on_a_model_without_the_table_stops_the_start(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "config.json").write_text(json.dumps(MOE))
    code, fetched, asked = start_with_the_flag(tmp_path, monkeypatch)
    assert (code, asked) == (3, [True])
    assert "--ngram-table ssd: the model has no n-gram table" in caplog.text

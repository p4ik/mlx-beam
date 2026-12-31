"""The vendored towers: what their files may import, and the upstream
behaviour the families rest on, held on tiny towers against the reference."""

import ast
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_beam_vision._vendor import mlx_vlm as vendored
from mlx_beam_vision.families import qwen3_vl

TREE = Path(vendored.__file__).parent

QWEN = {
    "model_type": "qwen3_5",
    "image_token_id": 62,
    "vision_config": {
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "out_hidden_size": 32,
        "num_heads": 2,
        "patch_size": 14,
        "spatial_patch_size": 14,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "num_position_embeddings": 64,
        "fullatt_block_indexes": [1],
        "deepstack_visual_indexes": [0],
        "in_channels": 3,
    },
}


def qwen_pixels(grid):
    n = grid[0] * grid[1] * grid[2]
    return np.random.RandomState(n).randn(n, 3 * 2 * 14 * 14).astype(np.float32)


def read_backs(work) -> int:
    """How often `work` makes Python values of an array: each is a wait for the
    GPU when the array is not computed yet."""
    seen, tool, on = [], 4, sys.monitoring

    def called(code, offset, callee, first):
        name = getattr(callee, "__name__", "")
        if isinstance(first, mx.array) and name in ("tolist", "item", "int", "float"):
            seen.append(name)

    on.use_tool_id(tool, "read-backs")
    try:
        on.register_callback(tool, on.events.CALL, called)
        on.set_events(tool, on.events.CALL)
        work()
    finally:
        on.set_events(tool, on.events.NO_EVENTS)
        on.free_tool_id(tool)
    return len(seen)


def test_the_tower_is_laid_out_without_reading_an_array_back():
    """Only the grids are read, which are there from the start: as often for many
    images and layers as for one."""

    def laid_out(depth, images):
        config = {**QWEN, "vision_config": {**QWEN["vision_config"], "depth": depth}}
        tower = qwen3_vl.Tower(config, None, dtype=mx.float32)
        grids = [(1, 4, 4 + 2 * i) for i in range(images)]
        pixels = mx.array(np.concatenate([qwen_pixels(grid) for grid in grids]))
        thw = mx.array(grids)
        return read_backs(lambda: tower.encode(pixels, thw))

    assert laid_out(depth=1, images=1) > 0  # it counts
    assert laid_out(depth=5, images=1) == laid_out(depth=1, images=1)
    assert laid_out(depth=1, images=5) == laid_out(depth=1, images=1)


def test_neither_images_nor_frames_of_one_call_attend_to_each_other():
    tower = qwen3_vl.Tower(QWEN, None, dtype=mx.float32)
    grids = [(1, 4, 4), (2, 2, 6), (1, 6, 4)]
    pixels = [qwen_pixels(grid) for grid in grids]
    together = tower.encode(mx.array(np.concatenate(pixels)), mx.array(grids))
    for image, (t, h, w), got in zip(pixels, grids, together, strict=True):
        frames = [
            tower.encode(mx.array(frame), mx.array([(1, h, w)]))[0].features
            for frame in np.split(image, t)
        ]
        assert mx.allclose(got.features, mx.concatenate(frames), atol=1e-5)


def test_the_frontend_names_the_commit_the_vendor_tool_compares_with():
    """/health.vision and the identity of a stored image entry carry the
    pin of the tower code, the one `tools/vendor.toml` holds."""
    import tomllib

    from mlx_beam_vision.frontend import VisionFrontend

    root = Path(__file__).resolve().parents[3]
    parts = tomllib.loads((root / "tools" / "vendor.toml").read_text())["parts"]
    assert vendored.UPSTREAM_COMMIT == parts["mlx-vlm-vision"]["commit"]
    assert vendored.UPSTREAM_VERSION == parts["mlx-vlm-vision"]["version"]
    tower = qwen3_vl.Tower(QWEN, None, dtype=mx.float32)
    described = VisionFrontend(None, tower, "qwen3_vl", renderer=object()).describe()
    assert described["vendored"] == {"mlx_vlm": vendored.UPSTREAM_COMMIT}


def test_only_a_tower_built_of_vendored_files_names_their_commit(tmp_path):
    """/health.vision.vendored and the identity of a stored image entry say
    what the loaded tower runs: Gemma 4's encoder-free embedder is this
    package's own code, so no mlx-vlm commit stands for it."""
    from types import SimpleNamespace

    from mlx_beam_vision import frontend
    from mlx_beam_vision.families import gemma4_unified
    from mlx_beam_vision.frontend import VisionFrontend

    from mlx_beam.cli import cache_identity

    unified = {
        "model_type": "gemma4_unified",
        "vision_config": {
            "model_patch_size": 4,
            "mm_embed_dim": 32,
            "mm_posemb_size": 8,
        },
        "text_config": {"hidden_size": 12},
    }
    towers = {
        "qwen3_vl": qwen3_vl.Tower(QWEN, None, dtype=mx.float32),
        "gemma4_unified": gemma4_unified.Tower(unified, None, dtype=mx.float32),
    }
    processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=dict))
    (tmp_path / "config.json").write_text("{}")
    reported = {}
    for family, tower in towers.items():
        front = VisionFrontend(processor, tower, family)
        identity = cache_identity(tmp_path, front, None)["vision"]
        reported[family] = (front.describe()["vendored"], identity["vendored"])
        # So an entry with an image that was made in another way is not used.
        assert identity["images"] == front.describe()["images"] == frontend.AS_SEEN
    pin = {"mlx_vlm": vendored.UPSTREAM_COMMIT}
    assert reported == {"qwen3_vl": (pin, pin), "gemma4_unified": ({}, {})}


def test_the_vendored_towers_import_only_mlx_numpy_and_their_own_tree():
    """A tower file that reaches for a module the tree does not carry fails
    only when its family loads: no installed mlx-vlm answers, and Pillow is
    the processors' business, not the towers'."""
    allowed = sys.stdlib_module_names | {"mlx", "numpy"}
    foreign, missing = [], []
    for file in sorted(TREE.rglob("*.py")):
        for node in ast.walk(ast.parse(file.read_text())):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            place = f"{file.relative_to(TREE)}:{node.lineno}"
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif node.level == 0:
                names = [node.module]
            else:
                base = file.parents[node.level - 1]
                target = base.joinpath(*(node.module or "").split("."))
                if not (
                    target.with_suffix(".py").is_file()
                    or (target / "__init__.py").is_file()
                ):
                    missing.append(place)
                continue
            foreign += [place for n in names if n.split(".")[0] not in allowed]
    assert foreign == [] and missing == []


def test_the_tower_takes_the_vision_type_names_of_qwen4():
    """Qwen4 and Qwen4-MoE carry the Qwen3-VL tower under their own type
    names, by the family (`qwen4_moe`) or by transformers' class
    (`qwen4_moe_vision`); the tower builds for each."""
    refused = []
    for name in (
        "qwen4",
        "qwen4_vision",
        "qwen4_moe",
        "qwen4_moe_vision",
        "qwen4_exp",
        "qwen4_exp_vision",
    ):
        config = {
            **QWEN,
            "vision_config": {**QWEN["vision_config"], "model_type": name},
        }
        try:
            qwen3_vl.Tower(config, None, dtype=mx.float32)
        except ValueError:
            refused.append(name)
    assert refused == []


def test_a_packed_position_table_keeps_its_fractional_weights(tmp_path):
    """A conversion can pack the tower's position table. A patch between
    rows of the table mixes the rows around it by their weights, as with
    the same rows in floating point."""
    mx.random.seed(2)
    source = qwen3_vl.Tower(QWEN, None, dtype=mx.float32)
    nn.quantize(
        source.model,
        group_size=32,
        bits=8,
        class_predicate=lambda p, m: isinstance(m, nn.Embedding),
    )
    mx.eval(source.model.parameters())
    weights = dict(tree_flatten(source.model.parameters()))
    assert "pos_embed.scales" in weights
    stored = {
        f"model.visual.{k}": (
            v.transpose(0, 4, 1, 2, 3) if k == "patch_embed.proj.weight" else v
        )
        for k, v in weights.items()
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), stored)
    config = {**QWEN, "quantization": {"group_size": 32, "bits": 8}}
    packed = qwen3_vl.Tower(config, tmp_path, dtype=mx.float32)
    table = packed.model.pos_embed
    assert isinstance(table, nn.QuantizedEmbedding)

    plain = qwen3_vl.Tower(QWEN, None, dtype=mx.float32)
    floats = {k: v for k, v in weights.items() if not k.startswith("pos_embed.")}
    floats["pos_embed.weight"] = mx.dequantize(
        table.weight, table.scales, table.biases, table.group_size, table.bits
    )
    plain.model.load_weights(list(floats.items()), strict=True)
    # Six rows and columns over the 8 x 8 table: inner patches fall between rows on both axes.
    grid = (1, 6, 6)
    pv, grids = mx.array(qwen_pixels(grid)), mx.array([grid])
    want = plain.encode(pv, grids)[0].features
    # atol 1e-5: measured 0 on Metal and CPU (2026-12-06, M4 Pro, mlx 0.32.5).
    assert mx.allclose(packed.encode(pv, grids)[0].features, want, rtol=0, atol=1e-5)


def test_muse_glimmer_reads_its_position_table_as_the_reference_does():
    """The reference resamples the position table with height and width
    in each other's place, which shows on every image that is not square;
    the checkpoint is trained that way. Patch embedding plus positions
    against transformers' embedder, same weights."""
    torch = pytest.importorskip("torch")
    reference = pytest.importorskip(
        "transformers.models.muse_glimmer.modeling_muse_glimmer"
    )
    from mlx_beam_vision._vendor.mlx_vlm.muse_glimmer.config import VisionConfig
    from mlx_beam_vision._vendor.mlx_vlm.muse_glimmer.vision import PatchEmbedder
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerVisionConfig,
    )

    sizes = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "patch_size": 14,
        "patch_temporal": 2,
        "pos_emb_height": 4,
        "pos_emb_width": 4,
    }
    rng = np.random.RandomState(0)
    patch = rng.randn(32, 2 * 3 * 14 * 14).astype(np.float32) * 0.02
    table = rng.randn(16, 32).astype(np.float32)
    ours = PatchEmbedder(VisionConfig.from_dict(sizes))
    ours.load_weights(
        [
            ("patch_embedding.weight", mx.array(patch)),
            ("position_embedding_table.weight", mx.array(table)),
        ],
        strict=True,
    )
    theirs = reference.MuseGlimmerVisionPatchEmbedder(MuseGlimmerVisionConfig(**sizes))
    with torch.no_grad():
        theirs.patch_embedding.weight.copy_(torch.tensor(patch))
        theirs.position_embedding_table.weight.copy_(torch.tensor(table))
    differing = []
    for grid in ((1, 4, 4), (1, 2, 6), (1, 6, 2), (2, 4, 2)):
        n = grid[0] * grid[1] * grid[2]
        pixels = rng.randn(n, 2 * 3 * 14 * 14).astype(np.float32)
        with torch.no_grad():
            want = theirs(torch.tensor(pixels), grid_thw=torch.tensor([grid])).numpy()
        got = np.array(ours(mx.array(pixels), [grid]))
        # atol 1e-5: 3.3e-6 on Metal, 7.2e-7 on CPU (2026-12-06, M4 Pro, mlx 0.32.5).
        if not np.allclose(got, want, rtol=0, atol=1e-5):
            differing.append(grid)
    assert differing == []

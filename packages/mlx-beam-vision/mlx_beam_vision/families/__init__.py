"""One module per tower family. A family's `Tower` knows how to build
itself from the checkpoint's config and tensors, and how the processor's
pixel inputs (`pixel_inputs`) become the features of one image -
projected to the text model's width, with the per-layer extras a family
adds ahead of certain text layers (DeepStack) when it has them. What the
five share - reading the tower's shards, the prefix a layout uses, the
fit of a module to its tensors (quantized or not), the cast, the split of
a stacked output per image - lives here."""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import mlx.core as mx
import mlx.nn as nn
from mlx_beam_vision.weights import INDEX, load_prefixed, shards_for


@dataclass
class Encoded:
    """One image encoded: features (tokens, hidden), and what is added at
    its positions ahead of certain text layers ({layer: features})."""

    features: mx.array
    deepstack: dict[int, mx.array] = field(default_factory=dict)


FAMILIES: dict[str, str] = {
    # model_type -> family module under mlx_beam_vision.families
    "qwen3_vl": "qwen3_vl",
    "qwen3_vl_moe": "qwen3_vl",
    "qwen3_5": "qwen3_vl",
    "qwen3_5_moe": "qwen3_vl",
    # Qwen4 MoE carries the Qwen3-VL tower and positions; the engine renders
    # its prompt (frontend.NativePrompt).
    "qwen4_moe": "qwen3_vl",
    "mistral3": "mistral3",
    "gemma4": "gemma4",
    "gemma4_unified": "gemma4_unified",
    "muse_glimmer": "muse_glimmer",
    "granite4_vision": "granite4_vision",
}

# Model types with images this package knows and does not serve, and why;
# the reason reaches /health.vision.refused instead of a wrong tower.
UNSERVED: dict[str, str] = {}


def module_for(family: str) -> ModuleType:
    return importlib.import_module(f"mlx_beam_vision.families.{family}")


def image_blocks(config: dict) -> bool:
    """Whether an image's tokens attend to each other both ways in the text
    model, as its config says (Gemma 4 from the 12B on, not the E-series)."""
    text = config.get("text_config") or {}
    return text.get("use_bidirectional_attention") == "vision"


def needs(family: str, config: dict) -> tuple[str, ...]:
    """What the family's tower asks of the prefill for this checkpoint,
    read from the config alone: the features at the placeholder positions
    always, the per-layer extras when it adds them (DeepStack)."""
    module = module_for(family)
    out = ["input_embeddings"]
    if module.per_layer(config):
        out.append("layer_hook")
    if hasattr(module, "positions"):
        # The family's text model rotates with several position axes.
        out.append("position_ids")
    if image_blocks(config):
        out.append("block_mask")
    return tuple(out)


ROOTS = ("model.", "")
"""Where checkpoints keep a part: HF nests everything under `model.`,
mlx-vlm's conversions do not."""


def prefixes(parts: Iterable[str]) -> tuple[str, ...]:
    return tuple(f"{root}{part}" for root in ROOTS for part in parts)


def files(family: str, model_path: Path) -> list[str]:
    """The files that `Loaded` reads for the family's tower, by the index alone:
    they need not be there. Without an index it reads the model's own file."""
    if not (model_path / INDEX).is_file():
        return []
    shards = shards_for(model_path, prefixes(module_for(family).PARTS))
    # What is no name is for the load to report.
    return sorted(shard for shard in shards if isinstance(shard, str))


class Loaded:
    """The tensors of the named parts (`vision_tower`, `embed_vision`, ...)
    under either root, the root stripped, the shards they came from
    (`/health.vision.tower.loaded_from`) and how those were chosen
    (`index`: `followed`, `stale` or `none`, `/health.vision.tower.index`).
    `quantized` says whether any of them come packed (a `.scales` beside
    the weight); `fit` loads them either way."""

    def __init__(
        self, model_path: Path, parts: Iterable[str], config: dict | None = None
    ):
        parts = tuple(parts)
        raw, self.shards, self.index = load_prefixed(model_path, prefixes(parts))
        if not raw:
            raise FileNotFoundError(
                f"{model_path}: no tensors under {parts}; the checkpoint ships "
                "no vision tower the index knows"
            )
        self.weights = {k.removeprefix("model."): v for k, v in raw.items()}
        self.quantized = any(k.endswith(".scales") for k in raw)
        config = config or {}
        self.quantization = (
            config.get("quantization") or config.get("quantization_config") or {}
        )

    def part(self, *names: str) -> dict[str, mx.array]:
        """The tensors under the first of `names` that has any, that name
        stripped; a part a layout may call two ways names both."""
        for name in names:
            found = {
                k[len(name) + 1 :]: v
                for k, v in self.weights.items()
                if k.startswith(name + ".")
            }
            if found:
                return found
        raise FileNotFoundError(f"no tensors under {names} in the checkpoint")

    def tensor(self, name: str) -> mx.array | None:
        return self.weights.get(name)

    def fit(self, module: nn.Module, weights: dict[str, mx.array], dtype) -> nn.Module:
        """`module` takes `weights` (names relative to it), strictly, and is
        handed back: a layer whose tensors come packed is swapped for its
        quantized form first - a child of `module` in place, `module`
        itself (a part that is one bare layer) as the return value, so the
        caller keeps what it gets. The mode (affine or mxfp4) is the
        checkpoint-wide one from config.json's quantization; no checkpoint
        writes it per layer."""
        if self.quantized:
            mode = self.quantization.get("mode", "affine")
            packed = packed_as(module, weights, "", mode)
            if packed is not None:
                # nn.quantize swaps leaf modules only, never the root.
                module = module.to_quantized(**packed)
            else:
                nn.quantize(
                    module,
                    class_predicate=lambda path, m: packed_as(m, weights, path, mode)
                    or False,
                )
        module.load_weights(cast(weights, dtype), strict=True)
        return module


def packed_as(module: nn.Module, weights: dict[str, mx.array], path: str, mode: str):
    """The `to_quantized` arguments a layer's packed tensors imply, or None
    when the tensors at `path` (relative to `weights`, "" for the root) are
    not packed: a packed weight holds `in * bits / 32` words per row and
    its scales `in / group_size`, and the layer knows `in`."""
    at = f"{path}." if path else ""
    if not hasattr(module, "to_quantized") or f"{at}scales" not in weights:
        return None
    width = module.weight.shape[-1]
    packed, scales = weights[f"{at}weight"], weights[f"{at}scales"]
    return {
        "bits": packed.shape[-1] * 32 // width,
        "group_size": width // scales.shape[-1],
        "mode": mode,
    }


def cast(weights: dict[str, mx.array], dtype) -> list[tuple[str, mx.array]]:
    """Floating tensors to `dtype`; packed ones (uint32 words, uint8 scales
    of mxfp4) stay what they are."""
    return [
        (k, v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in weights.items()
    ]


def split_by_grid(features: mx.array, grid_thw: mx.array, merge: int) -> list[mx.array]:
    """A stacked (tokens, hidden) output cut per image: one image is
    t * h * w patches, merged `merge` at a time."""
    out = []
    at = 0
    for t, h, w in grid_thw.tolist():
        n = int(t * h * w) // merge
        out.append(features[at : at + n])
        at += n
    return out


def grid_inputs(processed: dict) -> tuple[mx.array, mx.array]:
    """(pixel_values, image_grid_thw) as the Qwen-style processors return
    them: the patches of every image concatenated, with their grids."""
    return mx.array(processed["pixel_values"]), mx.array(processed["image_grid_thw"])


def grid_select(inputs: tuple[mx.array, mx.array], keep: list[int]):
    """The images `keep` (indices) out of grid inputs: their patches and
    their grids, the rest left out of the tower pass."""
    pv, grid = inputs
    sizes = [int(t * h * w) for t, h, w in grid.tolist()]
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    return (
        mx.concatenate([pv[offsets[i] : offsets[i] + sizes[i]] for i in keep]),
        mx.stack([grid[i] for i in keep]),
    )


def grid_count(inputs: tuple[mx.array, mx.array]) -> int:
    return int(inputs[1].shape[0])


def list_select(inputs: tuple, keep: list[int]):
    """The images `keep` out of inputs given per image as lists (a None
    stays None)."""
    return tuple(None if part is None else [part[i] for i in keep] for part in inputs)


def list_count(inputs: tuple) -> int:
    return len(inputs[0])

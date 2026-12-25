"""Gemma 4: an image's tokens attend to each other both ways in the sliding
layers when the text model's config says so, whatever family has the tower."""

import importlib
import io

import mlx.core as mx
import numpy as np
import PIL.Image
import pytest
from mlx_beam_vision import provider
from mlx_beam_vision.families import gemma4, gemma4_unified
from mlx_beam_vision.frontend import VisionFrontend

from mlx_beam._vendor.mlx_lm.models import gemma4_text
from mlx_beam.modalities import Image

core = importlib.import_module("tests.test_engine")
IMAGE = 62
# Two images of six and three soft tokens in one user turn.
IDS = [2, 6, 3, 61, *[IMAGE] * 6, 60, 61, *[IMAGE] * 3, 60, 7]
SPANS = [(4, 10), (12, 15)]
UNIFIED = {
    "model_patch_size": 4,
    "mm_embed_dim": 32,
    "mm_posemb_size": 8,
    "output_proj_dims": 32,
    "rms_norm_eps": 1e-6,
}
TOWER = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "global_head_dim": 16,
    "patch_size": 16,
    "pooling_kernel_size": 3,
    "position_embedding_size": 64,
    "layer_types": ["full_attention"],
}
FAMILIES = {"gemma4": (gemma4, TOWER), "gemma4_unified": (gemma4_unified, UNIFIED)}


class Processor:
    """What a Gemma 4 processor hands back for two images, the i-th 8 + i
    pixels wide."""

    image_token = "<|image|>"

    @staticmethod
    def tokenizer(texts, **kwargs):
        return {"input_ids": [[2, 6, 3, IMAGE, IMAGE, 7]]}

    def __init__(self, family):
        # The tower pools 3 x 3 patches to a token, the 12B has one per patch.
        side, size = (3, 16) if family == "gemma4" else (1, 4)
        shapes = [(2 * side, 3 * side), (1 * side, 3 * side)]
        rows = max(h * w for h, w in shapes)
        rs = np.random.RandomState(0)
        self.pixels = rs.randn(2, rows, size * size * 3).astype(np.float32)
        self.positions = np.full((2, rows, 2), -1)
        for i, (h, w) in enumerate(shapes):
            xs, ys = np.meshgrid(np.arange(w), np.arange(h), indexing="xy")
            grid = np.stack([xs.flatten(), ys.flatten()], axis=-1)
            self.positions[i, : h * w] = grid

    def apply_chat_template(self, messages, **kwargs):
        return self.image_token * 2

    def __call__(self, images, text=None, **kwargs):
        i = (getattr(images[0], "width", None) or images[0].shape[-1]) - 8
        return {
            "input_ids": np.array([[61, *[IMAGE] * (6, 3)[i], 60]]),
            "pixel_values": self.pixels[i : i + 1],
            "image_position_ids": self.positions[i : i + 1],
        }


def png(size: int) -> Image:
    out = io.BytesIO()
    PIL.Image.new("RGB", (size, size)).save(out, "PNG")
    return Image(out.getvalue())


def served(family, setting):
    """The checkpoint's config, its text model and the prompt with two images."""
    text = dict(core.GEMMA4_SHARED, hidden_size_per_layer_input=0)
    model = core._tiny(gemma4_text, **text, use_bidirectional_attention=setting)
    module, vision = FAMILIES[family]
    config = {
        "model_type": family,
        "image_token_id": IMAGE,
        "vision_config": vision,
        "text_config": {
            "hidden_size": model.args.hidden_size,
            "use_bidirectional_attention": setting,
        },
    }
    tower = module.Tower(config, None, dtype=mx.float32)
    front = VisionFrontend(Processor(family), tower, family)
    parts = [{"type": "image"}, {"type": "image"}]
    messages = [{"role": "user", "content": parts}]
    built = front.build(messages, [png(8), png(9)], {})
    assert built.tokens == IDS
    return config, model, front, front.encode(built)


@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("setting", ["vision", None])
def test_the_text_model_s_config_says_whether_an_image_is_a_block(family, setting):
    config, _, front, spans = served(family, setting)
    asks = ("input_embeddings", "block_mask") if setting else ("input_embeddings",)
    assert provider.needs(config) == asks and front.needs == asks
    placed = [(s.start, s.end, s.block) for s in spans]
    assert placed == [(*span, setting == "vision") for span in SPANS]


@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("setting", ["vision", None])
def test_the_masks_are_those_of_transformers(family, setting):
    torch = pytest.importorskip("torch")
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4 import modeling_gemma4 as reference

    _, model, _, spans = served(family, setting)
    args, n = model.args, len(IDS)
    config = Gemma4TextConfig(
        num_hidden_layers=len(args.layer_types),
        layer_types=list(args.layer_types),
        sliding_window=args.sliding_window,
        use_bidirectional_attention=setting,
        attn_implementation="eager",
    )
    # In order: the cache has another name in older releases of transformers.
    given = (
        config,
        torch.zeros(1, n, 8),
        torch.ones(1, n, dtype=torch.long),
        None,
        torch.arange(n)[None],
    )
    if setting:
        types = torch.tensor([[int(t == IMAGE) for t in IDS]])
        blocks = reference.get_block_sequence_ids_for_mask(types, device="cpu")
        want = reference.create_masks_for_vision_model(*given, blocks)
    else:
        want = reference.create_masks_for_generate(*given)

    ids = mx.full((1, n), -1, dtype=mx.int32)
    for span in spans:
        if span.block:
            ids[0, span.start : span.end] = span.start
    has_blocks = any(span.block for span in spans)
    text = model.model
    masks = text._make_masks(
        mx.zeros((1, n, args.hidden_size)),
        [None] * len(text.layers),
        ids if has_blocks else None,
    )
    causal = np.tril(np.ones((n, n), dtype=bool))
    for layer, mask in zip(text.layers, masks, strict=True):
        allowed = causal if isinstance(mask, str) else np.array(mask).reshape(n, n)
        theirs = want[layer.layer_type]
        allows = causal if theirs is None else (theirs[0, 0] == 0).numpy()
        assert (allowed == allows).all(), layer.layer_type

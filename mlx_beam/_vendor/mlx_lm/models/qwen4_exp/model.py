# Copyright © 2026 Apple Inc.

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_beam._vendor.mlx_lm.layers.attention import create_attention_mask
from mlx_beam._vendor.mlx_lm.layers.recurrent import create_ssm_mask
from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_beam._vendor.mlx_lm.models.mrope import mrope_section_of
from mlx_beam._vendor.mlx_lm.models.qwen4_exp import checkpoint
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.config import ModelArgs, TextArgs
from mlx_beam._vendor.mlx_lm.models.qwen4_exp.layers import (
    DecoderLayer,
    GatedResidual,
    Positions,
    _write,
)

__all__ = [
    "Model",
    "Qwen4ExpModel",
]


class Qwen4ExpModel(nn.Module):
    # The n-gram layer hashes the ids it is given: at an image's positions
    # the prefill hands the placeholder's own id, as the reference does.
    image_placeholder_ids = True

    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        # No final norm: the mixer normalizes the streams before it merges them.
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.first_attention = args.layer_types.index("full_attention")
        self.first_linear = args.layer_types.index("linear_attention")
        # A key block can start this many tokens before a call's first token.
        self.positions_before = args.indexer_compress_ratio - 1
        # Explicit positions need an interleaved MRoPE section; the engine
        # reads this before it takes an image.
        self.mrope = mrope_section_of(args.rope_parameters) is not None

    def __call__(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        position_ids: mx.array | None = None,
        rope_offset: mx.array | None = None,
        *,
        streams: bool = False,
    ) -> mx.array:
        # position_ids (3, B, L), or (3, B, positions_before + L) with the
        # tokens ahead of the call first; rope_offset (B,) shifts the indices
        # of the call and of those tokens. VENDORED.md, multimodal positions.
        positions = self._positions(ids, cache, position_ids, rope_offset)
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)

        # Each kind of layer shares the mask of its first layer.
        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        # The deltanet and PLE must skip the padding.
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])

        h, branch, inject = mx.tile(h, (1, 1, self.hc)), None, None
        for layer, c in zip(self.layers, cache, strict=True):
            h, branch, inject = layer.with_open_write(
                h,
                branch,
                inject,
                mask=mask,
                conv_mask=conv_mask,
                cache=c,
                ids=ids,
                positions=positions,
            )
        # Not in one call with the mixer's read: the draft head reads the streams
        # as they are written, and both ways give the same bytes.
        h = _write(h, branch, inject)
        # The draft head reads the streams before the mixer (VENDORED.md,
        # hyper-connection streams).
        return h if streams else self.hyper_connection_mixer(h)

    def _positions(self, ids, cache, position_ids, rope_offset) -> Positions | None:
        if position_ids is None:
            return None if rope_offset is None else Positions(shift=rope_offset)
        if not self.mrope:
            raise ValueError(
                "this model has no interleaved MRoPE layout; explicit "
                "positions cannot be applied"
            )
        before = position_ids.shape[-1] - ids.shape[1]
        if before == self.positions_before:
            return Positions(position_ids[..., before:], position_ids[..., :before])
        if before != 0:
            raise ValueError(
                f"position_ids cover {position_ids.shape[-1]} tokens for a call of "
                f"{ids.shape[1]}; give the call's, or {self.positions_before} more "
                "ahead of it"
            )
        if cache is not None and cache[self.first_attention] is not None:
            # A row whose call starts inside a key block reads where it began.
            r = self.positions_before + 1
            offset = cache[self.first_attention][1].offset
            if mx.any(mx.array(offset) % r != 0).item():
                raise ValueError(
                    "the call starts inside a key block; position_ids must "
                    f"carry the positions of the {r - 1} tokens ahead of it"
                )
        ahead = mx.zeros((3, ids.shape[0], self.positions_before), position_ids.dtype)
        return Positions(position_ids, ahead)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args.text)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        position_ids: mx.array | None = None,
        rope_offset: mx.array | None = None,
    ) -> mx.array:
        out = self.model(
            inputs,
            cache,
            input_embeddings,
            position_ids=position_ids,
            rope_offset=rope_offset,
        )
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool]:
        def predicate(path: str, _: nn.Module) -> bool:
            # The MoE router is not quantized.
            return not path.endswith("mlp.gate")

        return predicate

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        caches = []
        for layer in self.layers:
            if layer.layer_type == "full_attention":
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                # The deltanet conv and recurrent state; a PLE layer adds its
                # conv state and n-gram context.
                caches.append(ArraysCache(2 if layer.ple is None else 4))
        return caches

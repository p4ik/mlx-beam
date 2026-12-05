# Copyright © 2026 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_beam._vendor.mlx_lm.layers.attention import create_attention_mask
from mlx_beam._vendor.mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_beam._vendor.mlx_lm.models.muse_glimmer import checkpoint
from mlx_beam._vendor.mlx_lm.models.muse_glimmer.config import ModelArgs
from mlx_beam._vendor.mlx_lm.models.muse_glimmer.layers import DecoderLayer

__all__ = [
    "Model",
    "MuseGlimmerModel",
    "MuseGlimmerTextModel",
]


class MuseGlimmerTextModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_eps = args.rms_norm_eps
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.window = args.sliding_window

    def embed_inputs(self, inputs: mx.array) -> mx.array:
        # Scaleless RMSNorm on the embeddings (not Gemma's sqrt scaling).
        return mx.fast.rms_norm(self.embed_tokens(inputs), None, self.embed_eps)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None):
        # input_embeddings stand in for embed_inputs(inputs): the normed
        # token embeddings, with a vision frontend's image features (normed
        # by its own scaleless norm) in place of the placeholders. VENDORED.md.
        h = self.embed_inputs(inputs) if input_embeddings is None else input_embeddings

        if cache is None:
            cache = [None] * len(self.layers)

        masks = self._masks(h, cache)
        for layer, c, mask in zip(self.layers, cache, masks):
            h = layer(h, mask, c)
        return self.norm(h)

    def _masks(self, h, cache):
        made, out = {}, []
        for layer, c in zip(self.layers, cache):
            t = layer.self_attn.layer_type
            if t not in made:
                if t == "sliding_attention":
                    made[t] = create_attention_mask(h, c, window_size=self.window)
                else:
                    made[t] = create_attention_mask(h, c)
            out.append(made[t])
        return out


class MuseGlimmerModel(nn.Module):
    """Puts the language model at model.language_model, as the checkpoint names it."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.language_model = MuseGlimmerTextModel(args)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MuseGlimmerModel(args)
        self.tie_word_embeddings = args.tie_word_embeddings
        if not self.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None):
        language_model = self.model.language_model
        out = language_model(inputs, cache=cache, input_embeddings=input_embeddings)
        if self.tie_word_embeddings:
            out = language_model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        out = out * self.args.output_multiplier
        cap = self.args.final_logit_softcapping
        return mx.tanh(out / cap) * cap

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.language_model.layers

    def make_cache(self):
        caches = []
        for lt in self.args.layer_types:
            if lt == "sliding_attention":
                caches.append(
                    RotatingKVCache(max_size=self.args.sliding_window, keep=0)
                )
            else:
                caches.append(KVCache())
        return caches

    @property
    def head_dim(self):
        return self.args.head_dim

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads

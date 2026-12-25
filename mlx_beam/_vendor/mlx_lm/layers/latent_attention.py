"""Attention whose heads share one latent per token as key and value (MLA)."""

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.layers.attention import (
    create_causal_mask,
    scaled_dot_product_attention,
)

__all__ = [
    "latent_attention",
]

# Keys in one block of the weighted sum. 2026-12-24, M5 Ultra, in bfloat16, 47
# layers, 20 heads of width 512, 4 rows of 8,000 keys: 4.8 ms, with 128 keys 5.2,
# with 2,048 7.2, in one block 11.6.
SUM_BLOCK = 512


# Up to this width of the latent MLX has a kernel for one query per head with
# scores in float32. The own sum rounds them; in float32 it copies the keys, 0.7
# GiB for 1.6 of 9.0 ms (2026-12-25, M5 Ultra, 36 layers, 32 heads of width 256,
# 4 rows of 8,000 keys).
KERNEL_WIDTH = 256
# Keys that all heads and rows read, and keys of all rows, below which MLX's own call
# is about as fast or faster for one token. 2026-12-25, M5 Ultra, 48 layers of width
# 512, own sum against MLX: 20 heads 3.3 to 4.3 ms at 2 rows of 2,000 keys, 4.4 to
# 3.4 at 2 of 1,000; 128 heads 5.6 to 9.2 at 4 of 312, 3.8 to 2.7 at 1 of 625.
FEW_READS = 80_000
FEW_KEYS = 1024
# Up to so many tokens, and from FEW_KEYS keys a row on, each head and token is a row
# of one product with the shared keys. 2026-12-25, M5 Ultra, one layer, 32 heads, one
# row: at 30,000 keys 4 tokens take 0.5 ms, in upstream's form 3.4, and 64 take 3.1
# and 6.5; at 1,000 keys 64 take as long. 4 rows of 4,000 keys: 64 take 1.9 and 3.0.
FEW_TOKENS = 64
# MLX has a kernel for keys and values of this width, but writes the scores out below
# 512 tokens, and always on a GPU without Neural Accelerators. It is forced from
# KERNEL_TOKENS tokens on, and for fewer keys than FEW_KEYS. 2026-12-25, M5 Ultra, one
# layer, 20 heads: at 30,000 keys 256 tokens take 8.4 ms, not forced 9.4, and 192 take
# 8.6, as rows of one product 5.5; a prompt of 128 tokens takes 0.18, not forced 0.26.
FORCED_WIDTH = 256
KERNEL_TOKENS = 256


def _masked(scores, mask):
    if mask is None:
        return scores
    return mx.where(mask, scores, mx.array(mx.finfo(scores.dtype).min, scores.dtype))


def _position_scores(q_pe, k_pe, mask):
    return _masked(q_pe @ k_pe.swapaxes(-1, -2), mask)


def _weighted_sum(weights, values):
    """`weights @ values`. MLX splits the keys of one product over the GPU, but
    not those of a batch: a batch goes in blocks of keys, and the result is in
    float32, so that the blocks do not round once more than one product."""
    B, T = values.shape[0], values.shape[2]
    n = T // SUM_BLOCK
    if B == 1 or n < 2:
        return weights @ values
    cut = n * SUM_BLOCK
    w = mx.unflatten(weights[:, 0, :, :cut], -1, (n, SUM_BLOCK)).swapaxes(1, 2)
    v = mx.unflatten(values[:, 0, :cut], 1, (n, SUM_BLOCK))
    out = (w @ v).astype(mx.float32).sum(axis=1, keepdims=True)
    if cut < T:
        out = out + weights[..., cut:] @ values[:, :, cut:]
    return out


def _one_token(q, q_pe, kv, k_pe, scale, mask):
    # With the heads as query positions a row reads the shared keys once; with
    # one query per head MLX reads them once per head.
    q, q_pe = (q * scale).swapaxes(1, 2), (q_pe * scale).swapaxes(1, 2)
    scores = q @ kv.swapaxes(-1, -2) + _position_scores(q_pe, k_pe, mask)
    weights = mx.softmax(scores, axis=-1, precise=True)
    return _weighted_sum(weights, kv).swapaxes(1, 2)


def _few_tokens(attn, q, q_pe, kv, k_pe, mask):
    # In half precision the scores lose more than in MLX's kernels. The scale comes last:
    # a GPU with Neural Accelerators keeps 10 bits of the factors of a float32 product.
    (B, H, L, width), dtype = q.shape, q.dtype
    q = mx.concatenate([q, q_pe], axis=-1).astype(mx.float32)
    k = mx.concatenate([kv, k_pe], axis=-1).astype(mx.float32)
    scores = q.reshape(B, 1, H * L, -1) @ k.swapaxes(-1, -2) * attn.scale
    weights = mx.softmax(_masked(scores.reshape(B, H, L, -1), mask), axis=-1)
    # Without the blocks of `_weighted_sum`, which hold a sum for each head and token.
    # bfloat16 keeps 7 bits of a weight. A float32 product keeps 10 on that GPU, which is
    # no more than float16 keeps.
    values = kv if dtype == mx.float16 else k[..., :width]
    out = weights.astype(values.dtype).reshape(B, 1, H * L, -1) @ values
    return attn.unembed_out(out.astype(dtype).reshape(B, H, L, width))


def latent_attention(attn, q_nope, q_pe, kv_latent, k_pe, mask):
    """[B, H, L, v_head_dim]. `attn` holds the projections of the latent for
    each head (`embed_q`, `unembed_out`) and the `scale`; `kv_latent` and `k_pe`
    are [B, 1, T, ...]; `mask` is boolean, with one row for all heads, or None, and
    for several tokens also "causal"."""
    (_, H, L, _), (B, _, T, width) = q_nope.shape, kv_latent.shape
    if L == 1:
        q = attn.embed_q(q_nope)
        if width > KERNEL_WIDTH and B * T >= max(FEW_KEYS, FEW_READS / H):
            out = _one_token(q, q_pe, kv_latent, k_pe, attn.scale, mask)
            return attn.unembed_out(out).astype(q.dtype)
        pe_scores = _position_scores(q_pe * attn.scale, k_pe, mask)
        out = scaled_dot_product_attention(
            q, kv_latent, kv_latent, cache=None, scale=attn.scale, mask=pe_scores
        )
        return attn.unembed_out(out)

    v, key_width = attn.unembed_out(kv_latent), q_nope.shape[-1] + q_pe.shape[-1]
    beside = key_width == v.shape[-1]
    forced = beside and key_width == FORCED_WIDTH and mx.default_device() == mx.gpu
    few = T >= FEW_KEYS and L <= (KERNEL_TOKENS - 1 if forced else FEW_TOKENS)
    k = attn.embed_q(kv_latent, transpose=False)
    if beside and not few:
        # MLX has kernels for keys as wide as the values. They need no matrix of all
        # heads, tokens and keys; the scores of the position alone are one.
        k_pe = mx.broadcast_to(k_pe, (*k.shape[:-1], k_pe.shape[-1]))
        return mx.fast.scaled_dot_product_attention(
            mx.concatenate([q_nope, q_pe], axis=-1),
            mx.concatenate([k, k_pe], axis=-1),
            v,
            scale=attn.scale,
            mask=mask,
            force_fused=forced,
        )
    if isinstance(mask, str):
        mask = create_causal_mask(L, T - L)
    if few:
        return _few_tokens(attn, attn.embed_q(q_nope), q_pe, kv_latent, k_pe, mask)
    pe_scores = _position_scores(q_pe * attn.scale, k_pe, mask)
    return scaled_dot_product_attention(
        q_nope, k, v, cache=None, scale=attn.scale, mask=pe_scores
    )

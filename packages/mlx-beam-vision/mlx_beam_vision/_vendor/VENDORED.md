# Vendored in mlx-beam-vision

The vision towers come from [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm)
(MIT; `mlx_vlm/LICENSE`), at commit
`d3effe6db7dbb16747529738b985709da36b864f` - the commit tagged `v0.8.3`
(2026-12-04), the same pin as the kernels in the core package. The
repository's former address, `Blaizzy/mlx-vlm`, redirects there. Each tower
is the model family's `vision.py` and `config.py` under
`mlx_vlm/models/<family>/`, copied and served from `mlx_vlm/<family>/` here,
unchanged but for the local changes listed below. Two files serve them all:
`rope_utils.py` is upstream's `mlx_vlm/models/rope_utils.py`, whole and
unchanged (four towers take `rotate_half` from it; the rest of the file is
not called), and `base.py` holds the three pieces the towers import from
`mlx_vlm/models/base.py` (`BaseModelConfig`, `check_array_shape`,
`ensure_fused_sdpa`), each copied verbatim - the rest of that module imports
Pillow and mlx-vlm's caches. What mlx-vlm does around a tower - the
processor, the merge of image features into the text embeddings, the
language model - is not vendored: the processor is the checkpoint's own
through transformers, the merge is mlx-beam's prefill (image spans), the
language model is mlx-beam's.

| Family here | Upstream directory | Serves |
|---|---|---|
| `qwen3_vl` | `mlx_vlm/models/qwen3_vl/` (`vision.py`, `config.py`) | Qwen3-VL, Qwen3.5, Qwen3.8 (the same tower; DeepStack features returned alongside) |
| `pixtral` | `mlx_vlm/models/pixtral/` (`vision.py`, `config.py`) | Mistral 3 (the projector is ours, after upstream's `mistral3.py`) |
| `gemma4` | `mlx_vlm/models/gemma4/` (`vision.py`, `config.py`) | Gemma 4 E-series, 26B-A4B and 31B (the embedder is ours, after upstream's `gemma4.py`); nothing of upstream's `gemma4_unified/` is taken - the encoder-free 12B's patch embedder is ours, after transformers' `Gemma4UnifiedVisionEmbedder` (`families/gemma4_unified.py`) |
| `muse_glimmer` | `mlx_vlm/models/muse_glimmer/` (`vision.py`, `config.py`) | Muse Glimmer (adapter and projection ours, after upstream's `muse_glimmer.py`) |
| `granite4_vision` | `mlx_vlm/models/granite4_vision/` (`vision.py`, `config.py`, `downsampling.py`, `qformer.py`) | Granite Vision 4.1 (the packing and per-layer routing ours, after upstream's `granite4_vision.py`) |

`tools/vendor_diff.py` in the repository root compares these files against
upstream at the pin (`tools/vendor.toml`, part `mlx-vlm-vision`).
`mlx_vlm/__init__.py` names the pin (`UPSTREAM_COMMIT`). The frontend
reports it in `/health.vision.vendored` when the loaded tower holds a
module from these files, and `{}` when it does not (Gemma 4's encoder-free
embedder is this package's own code); an image entry of the persistent
prompt cache is continued only by a build that reports the same.
The files import mlx, numpy and each other, nothing else
(`tests/test_vendored_towers.py`,
`test_the_vendored_towers_import_only_mlx_numpy_and_their_own_tree`).

## Local changes

`moe type` - `qwen3_vl/vision.py`: the tower's type check takes
`qwen3_vl_moe` and `qwen3_vl_moe_vision` (Qwen3-VL-MoE's family name and
transformers' name for its vision config) and `qwen3_vl_vision`
(transformers' name for the dense vision config) beside the names upstream
lists. `families.FAMILIES` routes the types to this tower; without
the entry a checkpoint whose vision_config names its type was refused
before its processor was built. Upstream at `v0.8.3` still lacks the three
names. Tests: `tests/test_qwen3_vl.py`
(`test_the_tower_takes_every_vision_type_name_of_its_family`).

`no read-back` - `qwen3_vl/vision.py`: the forward lays its graph out
without reading an array back. Upstream does so 93 times for one image: three
times in each of the 27 blocks for the ends of the images, and for the
rows and weights of the position table. Each time Python waits for the GPU.
The ends are Python numbers here, and the rest stays in arrays. The features
are the same bit for bit; 16 images of 256 x 256 one by one take 155 ms
instead of 226 (Qwen3.5-9B, 2026-12-25, M5 Ultra, mlx 0.33.0). Tests:
`tests/test_vendored_towers.py`
(`test_the_tower_is_laid_out_without_reading_an_array_back`).

`base pieces` - `base.py`: three pieces of upstream's module instead of
the module (see above), each with upstream's text, decorator included.
`check_array_shape` is new here with `v0.8.3`: the Pixtral and Granite
towers import it since mlx-vlm #2414, where they carried their own copy
before. `ensure_fused_sdpa` carries upstream's `@mx.compile`, which the
copy under the old pin lacked; compiled and plain give the same bytes at
the towers' attention shapes, positional and keyword calls, with and
without a mask, float32 and bfloat16 (2026-12-06, M4 Pro, mlx 0.32.5).

## What changed upstream from v0.7.1 to v0.8.3

Measured on tiny towers with fixed weights and inputs, each family through
its `Tower.encode`, old tree against new (2026-12-06, M4 Pro, mlx 0.32.5,
Metal; 72 arrays, 40 bit-equal): Gemma 4, Granite Vision and Mistral 3
give the same bytes in float32 and bfloat16; the two others differ as said
below.

`qwen3_vl/vision.py`, four commits:

- mlx-vlm #2304: `fast_pos_embed_interpolate` weights the four table rows
  of a patch in the type the rows come back in. Before, the weights were
  cast to the type of `pos_embed.weight`, which is the packed integer
  array when a conversion quantized the table: every fractional weight
  became 0, so a patch between rows of the table got no position (features
  off by up to 0.17 on the tiny tower with an 8-bit table). The family
  loads a packed table as `nn.QuantizedEmbedding` (`Loaded.fit` in
  `families/__init__.py`) and has no handling of its own for the
  interpolation, so the old code was wrong for such a checkpoint; a float
  table gives the same values as before. Test:
  `test_a_packed_position_table_keeps_its_fractional_weights`.
- mlx-vlm #2822: the patch embedding is a matrix product over the
  convolution's weight (stride equals kernel), and the rotary function is
  compiled. The matrix product rounds otherwise than the convolution, in
  float32 and in bfloat16: at the width of Qwen3.5's tower (hidden 1152,
  patch 16, random weights, four layers; 2026-12-06, M4 Pro, mlx 0.32.5,
  Metal) about one patch-embedding output in 7 000 to 10 500 differs, by
  at most 0.008 (the bias is added in bfloat16 after the rounded product),
  and most features differ after the four layers, by at
  most 0.05 in bfloat16 and 1.8e-5 in float32 on features up to 6. The
  old patch embedding put back into the new tower gives the old bytes in
  both types, and the rotary function gives the same bytes compiled and
  plain, so the patch embedding is the whole difference. On a tiny tower
  (hidden 32) bfloat16 stayed bit-equal and float32 moved by at most
  4.5e-7. The compiled function is traced once per input shape and
  request thread (MLX keeps its compile cache per thread).
- mlx-vlm #2897: the type check takes `qwen4`, `qwen4_vision`,
  `qwen4_moe` and `qwen4_moe_vision`. `families.FAMILIES` routes a
  `qwen4_moe` checkpoint to this tower (family `qwen3_vl`, its prompt
  rendered by the engine's own format); a `qwen4` checkpoint has no entry,
  so no frontend claims it. Tests:
  `test_the_tower_takes_the_vision_type_names_of_qwen4`,
  `test_the_family_routes_qwen4_moe_to_the_qwen3_vl_tower`.
- mlx-vlm #2414: `rotate_half` comes from `rope_utils.py`; same
  arithmetic.

`muse_glimmer/vision.py`: `PatchEmbedder._position_embeddings` resamples
the position table with height and width in each other's place (commit
`0d3ed9ee`), as transformers' `MuseGlimmerVisionPatchEmbedder` does
(`grid_thw[:, [0, 2, 1]]`). The old code took them in order, which gives
other positions for every image that is not square (features off by 0.6
to 0.96 on the tiny tower; a square grid is bit-equal). Test:
`test_muse_glimmer_reads_its_position_table_as_the_reference_does`,
against transformers' class with the same weights. Also #2414.

`pixtral/vision.py`, `gemma4/vision.py`, `granite4_vision/vision.py`:
#2414 only - `rotate_half` and `check_array_shape` are imported instead of
defined in the file. `rotate_half` is the same code. The shared
`check_array_shape` adds a branch for 3-dimensional arrays, where the
towers' own copies returned False; both towers call it on the
4-dimensional weight of the patch convolution only, so the result is the
same.

`gemma4/config.py`: helpers for a per-layer attention config of the text
model and one new `TextConfig` field. `families/gemma4.py` takes
`VisionConfig` only, which is unchanged.

`granite4_vision/qformer.py`: `QFormerConfig.layer_norm_eps` (default
1e-5, the value `nn.LayerNorm` had by default) is passed to the layer
norms (#2881). `downsampling.py` builds the config without it, so the
value stays.

Unchanged: `config.py` of `qwen3_vl`, `pixtral`, `muse_glimmer` and
`granite4_vision`, `granite4_vision/downsampling.py`.

Callers checked: the five family modules (`families/qwen3_vl.py`,
`mistral3.py`, `gemma4.py`, `muse_glimmer.py`, `granite4_vision.py`) build
`VisionModel` from the config class, call its `sanitize` and its forward;
no signature they use changed. `weights.py`, `provider.py` and
`frontend.py` call nothing of the vendored files but the pin's name.

Not taken: upstream's Qwen4 packages (`models/qwen4/`, `models/qwen4_moe/`
and their text-only twins). They hold a config, a processor and the text
model, no tower code: their `VisionModel` is the Qwen3-VL class above,
subclassed without a change (`models/qwen4_exp/vision.py`), with a vision
config that names its type `qwen4_vision` or `qwen4_moe_vision` and allows
no DeepStack layers.

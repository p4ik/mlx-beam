# mlx-beam-vision

The towers that let [mlx-beam](https://github.com/p4ik/mlx-beam) see. Install
it next to the engine (`pip install mlx-beam[vision]`, or this package by
name) and a checkpoint that ships a vision tower serves images: an
`image_url` part with a `data:` URL in a chat request, the checkpoint's own
processor renders the template, the tower encodes the image, and the
engine's prefill takes the image's features in place of the placeholder
tokens - beside text-only requests in the same batch, with the prefix cache
keyed on the image's digest. Without this package the engine answers an image
of the user with a 400 that names the `vision` extra; in a tool result, and with
`--compatibility-mode all` there too, a note takes the image's place.

Towers vendored from [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (MIT,
see `mlx_beam_vision/_vendor/VENDORED.md`):

| Family | Models | Notes |
|---|---|---|
| `qwen3_vl` | Qwen3-VL, Qwen3.5, Qwen3.8 | DeepStack applied: the tower's intermediate features are added after the text model's first layers; the text model's multimodal positions (MRoPE: time, height, width per image token) are built from the processor's grids and applied through prefill, cache and decoding |
| `qwen3_vl` | Qwen4 MoE | the same tower, no DeepStack. The checkpoint's processor and tokenizer are Python files that never run: the engine's own format writes one vision-start, image-pad, vision-end per image, the pad grows to the image's tokens, and the pixels come from transformers' Qwen2-VL image processor as `preprocessor_config.json` names it. The positions also reach the sparse indexer's query and its key blocks, and the n-gram embedding reads the placeholder's id at the image, as the reference does. The format puts tool results into call order, and an image in a result moves with it |
| `mistral3` | Mistral Small 3.x (Pixtral tower) | the image's rows are separate spans (`[IMG_BREAK]` between them) |
| `gemma4` | Gemma 4 E2B, E4B, 26B-A4B, 31B | image only; audio is not served yet. In the 26B-A4B and the 31B an image's tokens attend to each other both ways in the sliding layers, as the text model's config says |
| `gemma4_unified` | Gemma 4 12B | encoder-free: the checkpoint's own patch embedder (after transformers' `Gemma4UnifiedVisionEmbedder`, no mlx-vlm part) in place of a tower; an image's tokens attend to each other both ways in the text model's sliding layers, which the engine's prefill masks and keeps in one call |
| `muse_glimmer` | Muse Glimmer | the projector's norm matches the text model's input norm |
| `granite4_vision` | Granite Vision 4.1 | AnyRes tiles, window Q-Former projectors; nothing at the embedding, every projector's features added ahead of its text layer |

Not yet: audio and video input. A quantized tower, projector or adapter
loads as such.

An image is a PNG, JPEG, GIF (its first frame) or WebP, by its content and not by
the media type the request names. It takes the size and the tokens the checkpoint's
processor gives it, which its header is enough for: a request that does not fit in
the context is refused before an image is decoded, and `count_tokens` refuses images
that do not fit by themselves. It decodes none, so it is an estimate for a file
whose damage shows only then. The images are decoded one at a time, for the whole
server. Small ones are encoded while the next is prepared, up to 4096 tokens of
images at once, so the memory for pixels does not grow with the number of images.
The features of all of them stay until the answer is done. An image above 89
megapixels or wider than 33,554,424 pixels is refused, and so are files that take
very long to decode.

In a user message an image that cannot be read is a 400 with the reason. In a tool
result a note with the reason takes its place, so the session of an agent goes on and
the model can ask for the image in another form. The same note stands for every image
in a tool result where the model's prompt format takes none there, as Devstral's.
Images that do not fit in the context are a 400 in both.

The model gets an image as a person sees it, whatever the family: turned as its
EXIF orientation says, what is transparent on white, 16-bit grey scaled to 8 bit.

The package installs torch and torchvision: the processors transformers
ships for these families (the template rendering and the image-to-patches
step) are written on them. The towers themselves run on MLX; torch does no
inference here.

Every family is exercised in the tests on a tiny random tower against a
direct forward; the real towers and processors are validated on Apple
silicon with the checkpoints themselves.

`/health.vision` reports the family, the tower, the processor, what is done to
an image ahead of it (`images`) and the feature cache (encoder outputs by image
digest, bounded in bytes).

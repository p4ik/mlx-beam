"""The frontend for a request with images: the checkpoint's processor, mistral-common
(tekken) or `NativePrompt` (Qwen4) renders the prompt and expands each image into its
placeholder tokens; the tower encodes each image once per digest; the placeholder runs
become the image spans the prefill embeds. Nothing here touches the language model."""

from __future__ import annotations

import base64
import io
import logging
import threading
from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from jinja2.exceptions import TemplateError
from mlx_beam_vision import families
from mlx_beam_vision._vendor import mlx_vlm as vendored
from mlx_beam_vision.cache import FeatureCache

from mlx_beam.engine.request import ImageSpan
from mlx_beam.modalities import Built, Image

logger = logging.getLogger("beam.vision")

MISTRAL_COMMON = "mistral-common"


def mistral_common_backend(tokenizer):
    """The MistralCommonBackend behind the engine's tokenizer, or None: it
    renders ids and pixel values itself, so no processor is loaded for it.
    The engine wraps the backend (mlx-lm's TokenizerWrapper); the wrapper
    forces `return_dict=False`, so the backend is taken out of it."""
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    if type(inner).__name__ == "MistralCommonBackend":
        return inner
    return None


def native_encoder(tokenizer):
    """The engine's own encoder behind its tokenizer (Qwen4's format), or
    None: it writes an image part as one placeholder triple, so no
    processor or tokenizer of the checkpoint is loaded for it."""
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    return inner if callable(getattr(inner, "encode_with_images", None)) else None


# The largest image decoded, in pixels. The tower runs in the request's
# thread, outside the engine's prefill valve, and PIL's own guard starts
# at ~89 MP; Qwen's processors take up to ~16.7 MP. Decided 2026-09-25;
# a larger image is a 400, not a stall of the whole server.
MAX_IMAGE_PIXELS = 32_000_000


def _spans_from(
    ids: list[int], token: int, counts: list[int]
) -> list[list[tuple[int, int]]]:
    """Per image, the runs [start, end) of its placeholders: the positions
    holding `token`, in order, dealt out by the images' token counts. A
    layout that breaks an image's row with another token (Mistral's
    `[IMG_BREAK]`) gives an image several runs."""
    positions = [i for i, t in enumerate(ids) if t == token]
    if len(positions) != sum(counts):
        # The template's count was checked before the processor ran; what is
        # left is a tower image_token_id that is not the processor's
        # placeholder, or an image expanded into more tokens than features.
        raise RuntimeError(
            f"the prompt holds {len(positions)} image tokens for "
            f"{sum(counts)} image features ({len(counts)} images)"
        )
    spans = []
    at = 0
    for n in counts:
        chunk = positions[at : at + n]
        at += n
        runs = []
        for pos in chunk:
            if runs and runs[-1][1] == pos:
                runs[-1][1] = pos + 1
            else:
                runs.append([pos, pos + 1])
        spans.append([tuple(r) for r in runs])
    return spans


def open_images(images: Sequence[Image]):
    """PIL images from the request's bytes: size checked before a pixel
    is decoded, EXIF orientation applied (a phone's photo is stored as
    the sensor saw it), RGB."""
    from PIL import Image as PILImage
    from PIL import ImageOps

    out = []
    for img in images:
        try:
            pil = PILImage.open(io.BytesIO(img.data))
            w, h = pil.size
            if w * h > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"{w} x {h} pixels is above the {MAX_IMAGE_PIXELS} this "
                    "server decodes; scale the image down"
                )
            pil = ImageOps.exif_transpose(pil)
            pil.load()
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001 - the bytes are the client's
            raise ValueError(f"not a readable image ({e})") from None
        out.append(pil.convert("RGB"))
    return out


class _Stage:
    """A `with` block that says whose fault an exception inside it is: the
    `passed` types go on as they are, any other Exception becomes `wrap`
    with the original as its cause. A class, not a contextmanager
    generator: that one hands a StopIteration on as itself."""

    def __init__(self, passed: tuple, wrap: type, message: str, warn: bool = False):
        self.passed = passed
        self.wrap = wrap
        self.message = message
        self.warn = warn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not isinstance(exc, Exception) or isinstance(exc, self.passed):
            return False
        if self.warn:
            logger.warning(self.message, exc_info=exc)
        raise self.wrap(f"{self.message} ({type(exc).__name__}: {exc})") from exc


def _client_stage(what: str) -> _Stage:
    """`what` - the template, the processor or the renderer - judging the
    request: a ValueError or TemplateError is its verdict, the client's 400;
    anything else is made one too, with the traceback in the log in case
    the engine was at fault after all."""
    return _Stage(
        (ValueError, TemplateError),
        ValueError,
        f"the {what} refused the request",
        warn=True,
    )


def _engine_stage(what: str) -> _Stage:
    """`what` - the tower, the positions, an output - failing is the
    server's."""
    return _Stage((RuntimeError,), RuntimeError, f"the {what} failed")


def vendored_in(tower) -> dict:
    """{"mlx_vlm": commit} when a module the tower holds comes from the
    vendored mlx-vlm files, {} when it runs only this package's code."""
    prefix = vendored.__name__ + "."
    todo = list(getattr(tower, "__dict__", {}).values())
    while todo:
        value = todo.pop()
        if isinstance(value, nn.Module):
            if any(type(m).__module__.startswith(prefix) for m in value.modules()):
                return {"mlx_vlm": vendored.UPSTREAM_COMMIT}
        elif isinstance(value, (list, tuple)):
            todo.extend(value)
    return {}


def _image_parts(messages) -> int:
    """The `{"type": "image"}` parts in the messages' content lists, the
    ones the engine put there, one per image."""
    return sum(
        1
        for m in messages
        for part in (m.get("content") if isinstance(m.get("content"), list) else ())
        if isinstance(part, dict) and part.get("type") == "image"
    )


class NativePrompt:
    """The prompt of a family whose format the engine encodes (Qwen4): one
    image pad per image part, grown to grid / merge^2 pads. `ValueError`
    at load when the format's image ids are not config.json's."""

    def __init__(self, tokenizer, image_processor, config: dict):
        self.encoder = native_encoder(tokenizer)
        self.image_processor = image_processor
        self.triple = tuple(
            int(config[k])
            for k in ("vision_start_token_id", "image_token_id", "vision_end_token_id")
        )
        image = [{"role": "user", "content": [{"type": "image"}]}]
        written = self.encoder.encode_with_images(image, add_generation_prompt=False)
        if not _holds(written, self.triple):
            raise ValueError(
                f"the format writes an image as other ids than config.json's "
                f"vision start, image and vision end ({list(self.triple)})"
            )

    def render(self, messages, images: Sequence[Image], template_kwargs: dict):
        """(ids with every pad expanded, the processor's arrays, where the
        assistant's turn begins, the images in the order of their pads)."""
        import numpy as np

        with _client_stage("renderer"):
            kwargs = dict(template_kwargs)
            goes_on = bool(kwargs.pop("continue_final_message", False))
            ids = self.encoder.encode_with_images(
                messages,
                add_generation_prompt=not goes_on,
                continue_final_message=goes_on,
                **kwargs,
            )
            head = self.encoder.encode_with_images(
                messages[:-1] if goes_on else messages,
                add_generation_prompt=False,
                **kwargs,
            )
            order = self.encoder.image_order(messages, **kwargs)
        with _engine_stage("prompt's placeholders"):
            if sorted(order) != list(range(len(images))):
                raise RuntimeError(
                    f"the format orders {len(order)} image parts for {len(images)} images"
                )
            # Tool results move into call order; each image moves with its part.
            images = [images[i] for i in order]
        with _client_stage("processor"):
            pil = open_images(images)
            if pil:
                processed = dict(self.image_processor(pil, return_tensors="np"))
            else:
                processed = {
                    "pixel_values": np.zeros((0, 0), np.float32),
                    "image_grid_thw": np.zeros((0, 3), np.int64),
                }
        with _engine_stage("prompt's placeholders"):
            if ids[: len(head)] != head:
                raise RuntimeError("the assistant's turn does not follow the others")
            grids = [tuple(int(v) for v in g) for g in processed["image_grid_thw"]]
            expanded = self.expand(ids, grids)
        # Every image is in the turns, ahead of the assistant's.
        return expanded, processed, len(head) + len(expanded) - len(ids), images

    def expand(self, ids: list[int], grids) -> list[int]:
        """Each image's one pad as its token count, in image order; the pads
        must be the images', each inside its triple."""
        start, pad, end = self.triple
        at = [i for i, t in enumerate(ids) if t == pad]
        if len(at) != len(grids) or not all(
            0 < i < len(ids) - 1 and ids[i - 1] == start and ids[i + 1] == end
            for i in at
        ):
            raise RuntimeError(
                f"the format wrote {len(at)} image placeholders for {len(grids)} "
                "images, or one outside its vision start and end"
            )
        merge = self.image_processor.merge_size
        out, done = [], 0
        for i, (t, h, w) in zip(at, grids, strict=True):
            out += ids[done:i] + [pad] * (int(t) * int(h) * int(w) // merge**2)
            done = i + 1
        return out + ids[done:]


def _holds(ids: list[int], part: tuple[int, ...]) -> bool:
    n = len(part)
    return any(tuple(ids[i : i + n]) == part for i in range(len(ids) - n + 1))


class VisionFrontend:
    """`processor` is the checkpoint's transformers processor (its
    `apply_chat_template` and `__call__`), `tower` a family's Tower.
    `chat_template` set by the server, the one of the text path, overrides
    the processor's own."""

    name = "mlx-beam-vision"

    def __init__(
        self,
        processor,
        tower,
        family: str,
        cache_bytes: int = 512 << 20,
        processor_info: dict | None = None,
        renderer=None,
        native: NativePrompt | None = None,
    ):
        self.processor = processor
        self.tower = tower
        self.family = family
        # Whether an image's tokens are a block in the text model.
        self.image_blocks = families.image_blocks(getattr(tower, "checkpoint", {}))
        # Features can change with the upstream commit of the tower code.
        self.vendored = vendored_in(tower)
        # A tekken checkpoint has no processor: mistral-common (transformers'
        # MistralCommonBackend, handed in as `renderer`) turns the messages
        # with their images into ids and pixel values in one call.
        self.renderer = renderer
        self.native = native
        self.processor_info = processor_info or (
            {"source": MISTRAL_COMMON, "class": type(renderer).__name__}
            if renderer is not None
            else {"source": "checkpoint", "class": type(processor).__name__}
        )
        self.cache = FeatureCache(cache_bytes)
        self.chat_template: str | None = None
        self.images_encoded = 0
        self._count = threading.Lock()

    @property
    def image_processor(self):
        """The object that prepares the pixels, whose settings key the
        prompt cache; None for mistral-common."""
        if self.native is not None:
            return self.native.image_processor
        return getattr(self.processor, "image_processor", None)

    @property
    def needs(self) -> tuple[str, ...]:
        """What the prefill must take of the text model for this tower's
        spans: the features at the placeholder positions always, the
        per-layer extras when the family adds them (DeepStack)."""
        module = families.module_for(self.family)
        out = ["input_embeddings"]
        if getattr(self.tower, "per_layer", False):
            out.append("layer_hook")
        if hasattr(module, "positions"):
            out.append("position_ids")
        if self.image_blocks:
            out.append("block_mask")
        return tuple(out)

    def _text_kwargs(self, text: str) -> dict:
        # The rendered template already carries the BOS the tokenizer would
        # add; adding it again would start the prompt with two.
        tok = getattr(self.processor, "tokenizer", None)
        bos = getattr(tok, "bos_token", None)
        if bos and isinstance(text, str) and text.startswith(bos):
            return {"add_special_tokens": False}
        return {}

    def build(self, messages, images: Sequence[Image], template_kwargs: dict) -> Built:
        kwargs = dict(template_kwargs)
        # The engine makes the image part and the image in one step.
        parts = _image_parts(messages)
        if parts != len(images):
            raise RuntimeError(
                f"{len(images)} images for {parts} image parts in the messages"
            )
        if self.renderer is not None:
            ids, processed = self._render_mistral_common(messages, images, kwargs)
            assistant_start = len(ids)
        elif self.native is not None:
            if self.chat_template is not None:
                raise RuntimeError("the engine's own format renders no template")
            ids, processed, assistant_start, images = self.native.render(
                messages, images, kwargs
            )
        else:
            if self.chat_template is not None:
                kwargs["chat_template"] = self.chat_template
            with _client_stage("template"):
                # The engine says so when the answer goes on from the last message.
                begins = not kwargs.get("continue_final_message")
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=begins, **kwargs
                )
            # A template that drops an image part: the processor would take
            # the image anyway and the mismatch surface later, if at all.
            placed = text.count(self.processor.image_token)
            if placed != len(images):
                raise ValueError(
                    f"the chat template placed {placed} image placeholders for "
                    f"{len(images)} images"
                )
            with _client_stage("processor"):
                pil = open_images(images)
                processed = self.processor(
                    text=[text],
                    images=pil or None,
                    return_tensors="np",
                    **self._text_kwargs(text),
                )
            with _engine_stage("processor's output"):
                ids = [int(t) for t in processed["input_ids"][0]]
            assistant_start = None
        with _engine_stage("vision tower"):
            encoded = self._encode(images, processed)
        counts = [int(enc.features.shape[0]) for enc in encoded]
        family = families.module_for(self.family)
        positions, delta = None, 0
        if hasattr(family, "positions"):
            with _engine_stage("image positions"):
                positions, delta = family.positions(
                    ids,
                    self.tower.image_token_id,
                    processed.get("image_grid_thw", []),
                    self.tower.config.spatial_merge_size,
                )
        spans = []
        for runs, image, enc in zip(
            _spans_from(ids, self.tower.image_token_id, counts),
            images,
            encoded,
            strict=True,
        ):
            off = 0
            for start, end in runs:
                n = end - start
                spans.append(
                    ImageSpan(
                        start,
                        end,
                        enc.features[off : off + n],
                        image.digest,
                        {k: d[off : off + n] for k, d in enc.deepstack.items()},
                        block=self.image_blocks,
                    )
                )
                off += n
        return Built(
            ids,
            spans,
            (
                assistant_start
                if assistant_start is not None
                else self._assistant_start(messages, kwargs, text, ids)
            ),
            positions=positions,
            rope_delta=delta,
        )

    def _render_mistral_common(self, messages, images: Sequence[Image], kwargs):
        """The prompt's ids and pixel values from mistral-common: the image
        placeholders the engine left in the messages become the images
        themselves (as data URLs, the form the backend takes), and the
        backend expands them into `[IMG]` runs and prepares the pixels the
        way the model was trained with. There is no generation prompt in
        Mistral's format: the assistant's turn starts right after the last
        marker, so the prompt ends where the assistant begins. Images of
        several sizes come back one array each; the tower takes them
        padded to one size with the real sizes beside."""
        import numpy as np

        open_images(images)  # the size guard and readability check, as for a processor
        queue = list(images)
        with_images = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image":
                        img = queue.pop(0)
                        data = base64.b64encode(img.data).decode("ascii")
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{img.media_type};base64,{data}"
                                },
                            }
                        )
                    else:
                        parts.append(part)
                m = {**m, "content": parts}
            with_images.append(m)
        with _client_stage("renderer"):
            out = self.renderer.apply_chat_template(
                with_images, tokenize=True, return_dict=True, **kwargs
            )
        with _engine_stage("renderer's output"):
            ids = [int(t) for t in out["input_ids"]]
            pixels = [
                np.asarray(p, dtype=np.float32) for p in out.get("pixel_values") or []
            ]
            if not pixels:
                return ids, {
                    "pixel_values": np.zeros((0, 3, 0, 0), np.float32),
                    "image_sizes": [],
                }
            height = max(p.shape[1] for p in pixels)
            width = max(p.shape[2] for p in pixels)
            padded = np.zeros(
                (len(pixels), pixels[0].shape[0], height, width), np.float32
            )
            for i, p in enumerate(pixels):
                padded[i, :, : p.shape[1], : p.shape[2]] = p
            sizes = [[int(h), int(w)] for h, w in out["image_sizes"]]
        return ids, {"pixel_values": padded, "image_sizes": sizes}

    def _assistant_start(self, messages, kwargs: dict, text, ids: list[int]) -> int:
        """Where the generation prompt begins in `ids`: the template
        rendered without it is a prefix of `text`, and the frame that
        follows tokenizes on its own (it opens with a marker or a line
        break). No processor call, no image: the frame's ids are matched
        against the prompt's tail. A template that renders the same either
        way puts the start at the end (nothing of the prompt is the
        assistant's, as the text path reads it); 0 - the whole prompt - is
        the answer only when the frame cannot be located (no tokenizer or
        no text, a template that will not render without the generation
        prompt or renders no prefix of the prompt, frame ids that are not
        the prompt's tail), and the log says which."""
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None or not isinstance(text, str):
            return _no_start("the processor has no tokenizer, or rendered no text")
        kwargs = dict(kwargs)
        if kwargs.pop("continue_final_message", False):
            messages = messages[:-1]
        try:
            without = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, **kwargs
            )
        except Exception as e:  # noqa: BLE001 - the template's business
            return _no_start(
                "the template will not render without the generation prompt", e
            )
        if not isinstance(without, str) or not text.startswith(without):
            return _no_start(
                "the prompt does not start with what the template renders "
                "without the generation prompt"
            )
        suffix = text[len(without) :]
        if not suffix:
            return len(ids)
        frame = tok.encode(suffix, add_special_tokens=False)
        n = len(frame)
        if not n or n > len(ids) or ids[-n:] != [int(t) for t in frame]:
            return _no_start("the generation prompt's ids are not the prompt's tail")
        return len(ids) - n

    def _encode(self, images: Sequence[Image], processed: dict) -> list:
        """Every image's features: from the cache by digest, else one tower
        pass over the ones missing (the family picks them out of the
        processor's batch), evaluated and cached as arrays of their own."""
        family = families.module_for(self.family)
        keys = [(img.digest, self.family) for img in images]
        found = [self.cache.get(k) for k in keys]
        missing = [i for i, f in enumerate(found) if f is None]
        if missing:
            # The pixel arrays are read here: a key missing from them is the
            # output's fault, not the tower's.
            source = (
                "processor's output" if self.renderer is None else "renderer's output"
            )
            with _engine_stage(source):
                inputs = family.pixel_inputs(processed)
                if family.count(inputs) != len(images):
                    raise RuntimeError("the processor's grids do not match the images")
                if len(missing) < len(images):
                    inputs = family.select(inputs, missing)
            fresh = self.tower.encode(*inputs)
            for i, enc in zip(missing, fresh, strict=True):
                # A slice of the call's batch would keep the whole batch
                # alive in the cache and count only its own bytes.
                enc.features = mx.contiguous(enc.features)
                enc.deepstack = {k: mx.contiguous(d) for k, d in enc.deepstack.items()}
                mx.eval(enc.features, *enc.deepstack.values())
                self.cache.put(keys[i], enc, [enc.features, *enc.deepstack.values()])
                found[i] = enc
            with self._count:
                self.images_encoded += len(missing)
        return found

    def describe(self) -> dict:
        return {
            "provider": self.name,
            "family": self.family,
            "tower": self.tower.describe(),
            "vendored": self.vendored,
            # The checkpoint's own, or built from the model when it ships no
            # preprocessor_config.json - then with where each setting came from.
            "processor": self.processor_info,
            "chat_template": (
                "server"
                if self.chat_template is not None
                else "engine" if self.native is not None else "processor"
            ),
            # How the text model places image tokens: three axes (Qwen's
            # MRoPE, the frontend hands the positions in) or one per token.
            "positions": "mrope" if "position_ids" in self.needs else "sequential",
            "feature_cache": self.cache.describe(),
            "images_encoded": self.images_encoded,
        }


def _no_start(why: str, exc: BaseException | None = None) -> int:
    # The frame is not located: the reasoning check and the parser read the
    # whole prompt, and no boundary can be claimed at the generation prompt.
    if exc is None:
        logger.warning("assistant_start 0 (the whole prompt): %s", why)
    else:
        logger.warning(
            "assistant_start 0 (the whole prompt): %s (%s: %.300s)",
            why,
            type(exc).__name__,
            exc,
        )
    return 0


def load_processor(
    model_path: Path, config: dict | None = None, trust_remote_code: bool = False
) -> tuple[object, dict]:
    """The checkpoint's processor and where it came from. A checkpoint that
    ships no preprocessor_config.json (mlx-community's conversions leave it
    out) gets one built from what it does carry - see `build_processor`;
    without a config to build from, that checkpoint is refused here rather
    than with a KeyError on the first image. A processor_config.json that
    AutoProcessor refuses for a part it has no block for is put together
    from the parts it has - see `assemble_processor`."""
    from transformers import AutoProcessor

    shipped = any(
        (model_path / name).is_file()
        for name in ("preprocessor_config.json", "processor_config.json")
    )
    try:
        processor = AutoProcessor.from_pretrained(
            str(model_path), trust_remote_code=trust_remote_code
        )
    except OSError as e:
        # "Can't load image processor": AutoProcessor knows the model type
        # and looked for the file; a missing directory would have failed
        # when the text model loaded.
        if shipped:
            file = _processor_file(model_path)
            if config is None or file is None:
                raise
            return assemble_processor(model_path, config, file, trust_remote_code, e)
        processor = None
    if processor is not None and getattr(processor, "image_processor", None):
        return processor, {"source": "checkpoint", "class": type(processor).__name__}
    if config is None or shipped:
        what = "AutoProcessor" if processor is None else type(processor).__name__
        raise ValueError(
            f"{what} has no image processor; the checkpoint ships no "
            "preprocessor_config.json, so images cannot be prepared"
        )
    return build_processor(model_path, config, trust_remote_code)


def load_image_processor(model_path: Path, tower) -> tuple[object, dict]:
    """(processor, its health entry): transformers' image processor for the
    class preprocessor_config.json names, never the checkpoint's code.
    `ValueError` without the file or when its patch, merge or temporal size
    is not the tower's."""
    from transformers import AutoImageProcessor

    if not (model_path / "preprocessor_config.json").is_file():
        raise ValueError(
            "the checkpoint ships no preprocessor_config.json, so images cannot "
            "be prepared"
        )
    processor = AutoImageProcessor.from_pretrained(
        str(model_path), trust_remote_code=False
    )
    config = tower.config
    for name, want in (
        ("patch_size", config.patch_size),
        ("temporal_patch_size", config.temporal_patch_size),
        ("merge_size", config.spatial_merge_size),
    ):
        if getattr(processor, name, None) != want:
            raise ValueError(
                f"{type(processor).__name__} has {name} "
                f"{getattr(processor, name, None)}, the tower {want}"
            )
    return processor, {
        "source": "transformers",
        "class": type(processor).__name__,
        "backend": getattr(processor, "backend", None),
        "config": "preprocessor_config.json",
        "prompt": "engine",
    }


def _processor_file(model_path: Path) -> dict | None:
    """processor_config.json when the checkpoint ships one with an
    image_processor block, else None (no file, no block, not JSON)."""
    import json

    path = model_path / "processor_config.json"
    if not path.is_file():
        return None
    try:
        file = json.loads(path.read_text())
    except ValueError:
        return None
    if isinstance(file, dict) and isinstance(file.get("image_processor"), dict):
        return file
    return None


PART_NAMES = ("image_processor", "video_processor", "feature_extractor")
"""The parts a processor keeps beside its tokenizer, in the order
`classes_for` lists their classes after the processor's."""

# Model types transformers maps to a processor but to no image processor
# of their own: the dense sibling's, which that processor is built with.
IMAGE_SIBLINGS: dict[str, str] = {"qwen3_vl_moe": "qwen3_vl"}


def assemble_processor(
    model_path: Path, config: dict, file: dict, trust_remote_code: bool, failed: OSError
):
    """The processor put together from processor_config.json when
    AutoProcessor failed on it (`failed`): a file that has no block for one
    of the parts the class takes (a video processor, say). Every part with
    a block is loaded the way transformers loads it; only a part without
    one is built from the model and the class defaults; the tokenizer, the
    top-level values and the chat template are the checkpoint's. The
    second value says what was built. Anything that fails here - a part
    that cannot be built, a class the file names otherwise, no part missing
    at all - is logged with its traceback and raised as an OSError that
    names the reason first, with its type, then `failed`'s text, so the
    health shows both."""
    try:
        return _assemble(model_path, config, file, trust_remote_code, failed)
    except Exception as e:  # noqa: BLE001 - whatever a part or transformers raises
        logger.warning(
            "%s: processor_config.json could not be assembled into a processor: %s",
            model_path,
            e,
            exc_info=True,
        )
        raise OSError(
            f"assembling: {type(e).__name__}: {e}; AutoProcessor: {failed}"
        ) from e


def _part_block(file: dict, name: str):
    """The part's block in processor_config.json; a feature extractor's may
    stand under `audio_processor`, as transformers reads it."""
    block = file.get(name)
    if block is None and name == "feature_extractor":
        block = file.get("audio_processor")
    return block


def _assemble(
    model_path: Path, config: dict, file: dict, trust_remote_code: bool, failed
):
    from transformers import (
        AutoFeatureExtractor,
        AutoImageProcessor,
        AutoTokenizer,
        AutoVideoProcessor,
    )

    # A part with a block in the file is loaded by the Auto class of its
    # modality, which reads the block and picks class and backend the way
    # AutoProcessor does; a part under any other name is not assembled.
    auto = {
        "image_processor": AutoImageProcessor,
        "feature_extractor": AutoFeatureExtractor,
        "video_processor": AutoVideoProcessor,
    }
    model_type = str(config.get("model_type", ""))
    processor_cls, *part_classes = classes_for(model_type)
    named = file.get("processor_class")
    if named and named != processor_cls.__name__:
        raise ValueError(
            f"processor_config.json names {named}, transformers' processor for "
            f"model type {model_type!r} is {processor_cls.__name__}"
        )
    from_class = dict(zip(PART_NAMES, part_classes, strict=True))
    values = ModelValues(config)
    args, built, defaults_used = [], [], {}
    for name in processor_cls.get_attributes():
        if name == "tokenizer":
            args.append(
                AutoTokenizer.from_pretrained(
                    str(model_path), trust_remote_code=trust_remote_code
                )
            )
        elif name not in auto:
            raise ValueError(
                f"{processor_cls.__name__} takes a {name}, which this loader "
                "does not assemble"
            )
        elif isinstance(_part_block(file, name), dict):
            args.append(
                auto[name].from_pretrained(
                    str(model_path), trust_remote_code=trust_remote_code
                )
            )
        else:
            cls = from_class[name]
            if cls is None:
                raise ValueError(
                    f"processor_config.json has no {name} block and transformers "
                    f"has no {name} for model type {model_type!r}"
                )
            part, defaults_used[cls.__name__] = part_from_model(cls, values)
            args.append(part)
            built.append(name)
    if not built:
        # Another processor than the file's could come out, for a reason
        # nobody named.
        raise ValueError(
            "every part the class takes has a block in the file, so "
            "AutoProcessor's failure is not a missing part"
        )
    processor_dict, _ = processor_cls.get_processor_dict(str(model_path))
    processor = processor_cls.from_args_and_dict(args, processor_dict)
    logger.warning(
        "%s: AutoProcessor could not load processor_config.json (%s); %s "
        "assembled from its parts, %s built from the model (%s)",
        model_path,
        failed,
        processor_cls.__name__,
        ", ".join(built),
        ", ".join(f"{k} from {v}" for k, v in sorted(values.origin.items())),
    )
    return processor, {
        "source": "checkpoint",
        "class": processor_cls.__name__,
        "built": built,
        "from_model": dict(sorted(values.origin.items())),
        "defaults": defaults_used,
    }


def classes_for(model_type: str):
    """transformers' own (processor, image processor, video processor,
    feature extractor) for a model type, None where it has none of a kind;
    the image class per backend - torchvision when it is installed, PIL
    otherwise - as AutoImageProcessor picks it, the video class likewise,
    None without torchvision. A type in `IMAGE_SIBLINGS` without an image
    class of its own gets the sibling's when both name the same processor."""
    from transformers.models.auto.feature_extraction_auto import (
        FEATURE_EXTRACTOR_MAPPING_NAMES,
        feature_extractor_class_from_name,
    )
    from transformers.models.auto.image_processing_auto import (
        IMAGE_PROCESSOR_MAPPING_NAMES,
        get_image_processor_class_from_name,
    )
    from transformers.models.auto.processing_auto import (
        PROCESSOR_MAPPING_NAMES,
        processor_class_from_name,
    )
    from transformers.models.auto.video_processing_auto import (
        VIDEO_PROCESSOR_MAPPING_NAMES,
        video_processor_class_from_name,
    )
    from transformers.utils import is_torchvision_available

    proc = PROCESSOR_MAPPING_NAMES.get(model_type)
    backend = "torchvision" if is_torchvision_available() else "pil"
    image = _class_name(IMAGE_PROCESSOR_MAPPING_NAMES.get(model_type), backend)
    if proc and not image:
        sibling = IMAGE_SIBLINGS.get(model_type)
        if sibling and PROCESSOR_MAPPING_NAMES.get(sibling) == proc:
            image = _class_name(IMAGE_PROCESSOR_MAPPING_NAMES.get(sibling), backend)
    if not proc or not image:
        missing = [
            name
            for name, found in (("processor", proc), ("image processor", image))
            if not found
        ]
        raise ValueError(
            f"transformers maps no {' and no '.join(missing)} for model type "
            f"{model_type!r}, so images cannot be prepared"
        )
    video = _class_name(VIDEO_PROCESSOR_MAPPING_NAMES.get(model_type), backend)
    feature = _class_name(FEATURE_EXTRACTOR_MAPPING_NAMES.get(model_type), backend)
    return (
        processor_class_from_name(proc),
        get_image_processor_class_from_name(image),
        video_processor_class_from_name(video) if video else None,
        feature_extractor_class_from_name(feature) if feature else None,
    )


def _class_name(names, backend: str):
    """One class name out of a transformers mapping value: a string as it
    is, a dict by `backend` (else the first name it holds), a tuple or a
    list by its first name; None when there is none."""
    if isinstance(names, str):
        return names
    if isinstance(names, dict):
        return names.get(backend) or next((n for n in names.values() if n), None)
    if isinstance(names, (tuple, list)):
        return next((n for n in names if n), None)
    return None


class ModelValues:
    """What a checkpoint says about its own preprocessing, looked up by the
    names transformers' classes use: a key is read from vision_config, then
    config.json's top level, under its own name or the one the config uses
    for it (`merge_size` is `spatial_merge_size` there, `size` is
    `image_size`). Every hit is recorded with its origin."""

    ALIASES = {"merge_size": "spatial_merge_size", "size": "image_size"}

    def __init__(self, config: dict):
        self.config = config
        self.vision = config.get("vision_config") or {}
        self.origin: dict[str, str] = {}

    def find(self, key: str):
        for name in (key, self.ALIASES.get(key)):
            if name is None:
                continue
            for where, table in (
                ("vision_config", self.vision),
                ("config.json", self.config),
            ):
                if name in table and not isinstance(table[name], (dict, list)):
                    self.origin[key] = f"{where}.{name}"
                    return table[name]
        return None

    def fill(self, cls, keys, defaults: dict) -> dict:
        """The kwargs for `cls`: the model's value for every key it has one
        for, shaped like the class's default when that is a size dict
        (`{"longest_edge": 1024}` takes the model's image_size; a
        `{"height", "width"}` pair takes its patch size); the rest stays the
        class's default and is listed as such."""
        out = {}
        for key in keys:
            value = self.find(key)
            default = defaults.get(key)
            if value is None:
                continue
            if isinstance(default, dict) and not isinstance(value, dict):
                if len(default) == 1 or set(default) == {"height", "width"}:
                    value = {k: value for k in default}
                else:
                    self.origin.pop(key, None)
                    continue
            out[key] = value
        return out


def _defaults(cls) -> dict:
    """The class's own defaults for the keys its kwargs TypedDict names."""
    kwargs_type = getattr(cls, "valid_kwargs", None)
    keys = list(getattr(kwargs_type, "__annotations__", {}))
    return {k: getattr(cls, k) for k in keys if hasattr(cls, k)}


def part_from_model(cls, values: ModelValues):
    """One part (an image or video processor) from the model first and the
    class's defaults where the model says nothing; the second value names
    the keys left at the defaults."""
    defaults = _defaults(cls)
    kwargs = values.fill(cls, defaults, defaults)
    return cls(**kwargs), sorted(k for k in defaults if k not in kwargs)


def build_processor(model_path: Path, config: dict, trust_remote_code: bool = False):
    """A processor for a checkpoint without preprocessor_config.json, from
    the model first and the class's defaults only where the model says
    nothing: the classes are transformers' own for the model type, the
    tokenizer and chat template the checkpoint's, sizes and merges from
    config.json, the image token the one config.json's id names (a token
    default the tokenizer does not know is refused). The second value says
    where each setting came from; it reaches /health.vision.processor."""
    import inspect

    from transformers import AutoTokenizer

    model_type = str(config.get("model_type", ""))
    processor_cls, image_cls, video_cls, _ = classes_for(model_type)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=trust_remote_code
    )
    values = ModelValues(config)
    parts = {}
    defaults_used: dict[str, list[str]] = {}
    for name, cls in (("image_processor", image_cls), ("video_processor", video_cls)):
        if cls is None:
            continue
        parts[name], defaults_used[cls.__name__] = part_from_model(cls, values)
    attributes = set(processor_cls.get_attributes())
    parts = {k: v for k, v in parts.items() if k in attributes}
    extra = {}
    for name, param in inspect.signature(processor_cls.__init__).parameters.items():
        if name in attributes or name in ("self", "chat_template", "args", "kwargs"):
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        default = param.default if param.default is not param.empty else None
        if name.endswith("_token") and isinstance(default, str):
            token_id = (
                config.get(f"{name}_id") or config.get(f"{name}_index")
                if name == "image_token"
                else None
            )
            if token_id is not None:
                extra[name] = tokenizer.convert_ids_to_tokens(int(token_id))
                values.origin[name] = "config.json.image_token_id"
            elif tokenizer.convert_tokens_to_ids(default) in (
                None,
                tokenizer.unk_token_id,
            ):
                raise ValueError(
                    f"{processor_cls.__name__} expects the token {default!r}, "
                    "which the checkpoint's tokenizer does not know"
                )
            continue
        value = values.fill(processor_cls, [name], {name: default}).get(name)
        if value is not None:
            extra[name] = value
    processor = processor_cls(
        **parts, tokenizer=tokenizer, chat_template=tokenizer.chat_template, **extra
    )
    provenance = {
        "source": "built",
        "class": processor_cls.__name__,
        "from_model": dict(sorted(values.origin.items())),
        "defaults": defaults_used,
    }
    logger.info(
        "no preprocessor_config.json: %s built from the model (%s); %s",
        processor_cls.__name__,
        ", ".join(f"{k} from {v}" for k, v in sorted(values.origin.items())),
        "; ".join(
            f"{cls} defaults for {', '.join(keys)}"
            for cls, keys in defaults_used.items()
        ),
    )
    return processor, provenance

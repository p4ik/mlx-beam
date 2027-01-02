"""The frontend for a request with images: the checkpoint's processor, mistral-common
(tekken) or `NativePrompt` (Qwen4) renders the prompt and expands each image into its
placeholder tokens, which the images' headers are enough for; then the tower encodes
the images one by one, each once per digest, and the placeholder runs become the image
spans the prefill embeds. Nothing here touches the language model."""

from __future__ import annotations

import functools
import io
import logging
import re
import struct
import threading
import zlib
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from functools import cached_property
from itertools import chain, groupby, islice, repeat
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn
from jinja2.exceptions import TemplateError
from mlx_beam_vision import families
from mlx_beam_vision._vendor import mlx_vlm as vendored
from mlx_beam_vision.cache import FeatureCache

from mlx_beam.chat_formats.mistral_common import image_encoder
from mlx_beam.client_text import MARK, ClientText, MarkedTokenizer
from mlx_beam.engine.request import ImageSpan
from mlx_beam.engine.thinking import ContextTooLong
from mlx_beam.foreign_text import one_line
from mlx_beam.modalities import Built, Image, UnreadableImages

if TYPE_CHECKING:
    from PIL.Image import Image as Picture
    from PIL.ImageFile import ImageFile

logger = logging.getLogger("beam.vision")

MISTRAL_COMMON = "mistral-common"
# How one text is encoded, in every call alike: a tokenizer that changes its
# padding while another request encodes raises on tokenizers 0.22.
ONE_TEXT = {"padding": False}
# A PNG of one pixel.
ONE_PIXEL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4"
    "2mNgAAAAAgAB5Sfe/AAAAABJRU5ErkJggg=="
)


def mistral_common_backend(tokenizer):
    """The MistralCommonBackend behind the engine's tokenizer, or None: it
    renders the ids and its encoder prepares the pixels, so no processor is
    loaded for it.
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


# The formats an image may have, by Pillow's names.
FORMATS = ("PNG", "JPEG", "GIF", "WEBP")
NOT_AN_IMAGE = "not a readable PNG, JPEG, GIF or WebP image"
NOT_IN_RESULTS = "this model takes no images in tool results, only from the user"
# What `VisionFrontend.takes_result_images` looks for in a prompt.
A_TEXT = "the text of a result"
# (height, width) of a picture that every processor takes.
ORDINARY_SIZE = (256, 256)

# The largest image decoded, in pixels: from here on Pillow, which the reference
# opens images with, warns of a decompression bomb. One of this size takes up to
# 3.1 GiB on its way to the tower (2026-12-24, M5 Ultra).
MAX_IMAGE_PIXELS = 89_478_485
# Pillow counts the bits of a row in 31 bit, with room for 7 more pixels, and a pixel
# of a PNG has up to 64: a PNG of 33,554,424 decodes, one of 33,554,425 does not
# (2026-12-31, M5 Ultra, Pillow 13.0.0).
MAX_IMAGE_WIDTH = (2**31 - 1) // 64 - 7


# The most scans a JPEG may have, each a pass over the whole picture: 100 take 2.7 s
# at the largest size (2026-12-24, M5 Ultra). Pillow writes 6 to 18.
MAX_JPEG_SCANS = 100

# The same for a JPEG that may be lossless or in arithmetic coding, which hardly any
# program writes: 20 take 4 s there (2026-12-24, M5 Ultra).
MAX_SLOW_JPEG_SCANS = 20

# The most segments of EXIF data a JPEG may have, each of 64 KiB at most: 64 full ones
# take 5 ms to read (2026-12-24, M5 Ultra). Programs write one.
MAX_EXIF_SEGMENTS = 64
_EXIF_SEGMENT = re.compile(rb"\xff\xe1..Exif\0\0", re.DOTALL)

# The most tokens the images of a prompt take when the model names no context
# (placeholder).
LONGEST_CONTEXT = 1 << 20


# The most tokens of images that are on their way through the tower at once; an image
# with more goes alone. 16 small ones take 505 ms at 1024, 492 at 2048 and 486 at 4096
# in Gemma 4 E4B, with the memory peak of one (2026-12-25, M5 Ultra, mlx 0.33.0).
MAX_GROUP_TOKENS = 4096


class Placeholders:
    """The ids that stand for one image in the prompt, kept as runs of one id: a
    layout that breaks the rows of an image with another token (Mistral's
    `[IMG_BREAK]`) has several, the others one and a frame."""

    def __init__(self, runs: list[tuple[int, int]]):
        self.runs = runs
        self.length = sum(count for _, count in runs)

    @classmethod
    def of(cls, ids: Iterable[int]) -> Placeholders:
        alike: dict[tuple[int, int], tuple[int, int]] = {}
        runs = [(token, len(list(group))) for token, group in groupby(ids)]
        return cls([alike.setdefault(run, run) for run in runs])

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator[int]:
        return chain.from_iterable(repeat(token, count) for token, count in self.runs)

    def count(self, token: int) -> int:
        return sum(count for run, count in self.runs if run == token)


class Unreadable(ValueError):
    """What is wrong with one image, whatever the server does with it."""


def _open(image: Image) -> ImageFile:
    """The image with its size read and no pixel decoded, by what the bytes
    are, not by what the client calls them."""
    from PIL import Image as PILImage

    data = _within_scan_limit(image.data)
    if data.startswith(b"\xff\xd8") and _nth(_EXIF_SEGMENT, data, MAX_EXIF_SEGMENTS):
        raise Unreadable(
            f"the JPEG has more than {MAX_EXIF_SEGMENTS} segments of EXIF data; save "
            "the image again"
        )
    try:
        pil = PILImage.open(io.BytesIO(data), formats=FORMATS)
    except PILImage.UnidentifiedImageError:
        raise Unreadable(NOT_AN_IMAGE) from None
    except PILImage.DecompressionBombError as e:
        raise Unreadable(f"the image is too large; scale it down ({e})") from None
    except Exception as e:  # noqa: BLE001 - the bytes are the client's
        raise _unreadable(image, e) from None
    _check_size(*pil.size)
    return pil


def _check_size(w: int, h: int) -> None:
    if not w or not h:
        raise Unreadable(f"the image has no pixels ({w} x {h})")
    if w * h > MAX_IMAGE_PIXELS:
        raise Unreadable(
            f"{w} x {h} pixels is above the {MAX_IMAGE_PIXELS} this server "
            "decodes; scale the image down"
        )
    if w > MAX_IMAGE_WIDTH:
        raise Unreadable(
            f"a row of {w} pixels is above the {MAX_IMAGE_WIDTH} this server decodes; "
            "scale the image down"
        )


TOO_MANY_SCANS = "the JPEG is damaged or has too many scans; save the image again"
_SCAN = re.compile(rb"\xff\xda")
# What may stand ahead of the first scan of a JPEG in Huffman coding: the header
# that names it (SOF 0 to 2), tables, the restart interval, metadata and comments.
_AHEAD = b"\xc0\xc1\xc2\xc4\xdb\xdd\xfe" + bytes(range(0xE0, 0xF0))


def _first_scan(data: bytes) -> int | None:
    """Where the first scan of a JPEG in Huffman coding begins. That is certain
    when each segment ahead of it is a known one and begins where the one before
    ends, as programs write them: libjpeg reads those no other way. None for any
    other file."""
    at = 2
    while data[at : at + 1] == b"\xff" and at + 4 <= len(data):
        kind = data[at + 1]
        if kind == 0xDA:
            return at
        if kind not in _AHEAD:
            return None
        at += 2 + int.from_bytes(data[at + 2 : at + 4])
    return None


def _nth(pattern: re.Pattern, data: bytes, n: int, start: int = 0) -> re.Match | None:
    """The match behind the first `n` ones, if there are as many."""
    return next(islice(pattern.finditer(data, start), n, None), None)


def _within_scan_limit(data: bytes) -> bytes:
    """`data`, of a JPEG only up to the first scan above the limit: libjpeg cannot
    decode what it is not given. From the first scan on the marker counts wherever
    it stands, so there may be fewer scans than counted, never more. libjpeg does
    not miss a film behind the picture. Unreadable when no picture ends ahead of
    that scan."""
    if not data.startswith(b"\xff\xd8"):
        return data
    # Most files have fewer, whatever they are.
    if data.count(b"\xff\xda") <= MAX_SLOW_JPEG_SCANS:
        return data
    first = _first_scan(data)
    most = MAX_SLOW_JPEG_SCANS if first is None else MAX_JPEG_SCANS
    over = _nth(_SCAN, data, most, first or 0)
    if over is None:
        return data
    if data.find(b"\xff\xd9", first or 0, over.start()) < 0:
        raise Unreadable(TOO_MANY_SCANS)
    return data[: over.start()]


def _unreadable(image: Image, e: Exception) -> Unreadable:
    """What an exception of Pillow says of the image. A lack of memory says nothing
    of it, and is raised as it is."""
    from PIL import UnidentifiedImageError

    if isinstance(e, MemoryError):
        raise e
    if len(_within_scan_limit(image.data)) < len(image.data):
        return Unreadable(TOO_MANY_SCANS)
    if isinstance(e, UnidentifiedImageError):
        # Its text has an address of this process, another one at every turn.
        return Unreadable(NOT_AN_IMAGE)
    return Unreadable(f"not a readable image ({e})")


_PNG_METADATA = (b"eXIf", b"tEXt", b"zTXt", b"iTXt")
# What Pillow takes for the name of a chunk; it reads no further at another one.
_PNG_NAME = re.compile(rb"\w{4}")


def _png_metadata_first(data: bytes, is_animated: bool) -> bytes | None:
    """The header of a PNG and behind it the metadata that follows the pixels,
    which Pillow else reads only after it has decoded them; None when none
    follows them."""
    at, pixels, late = 8, None, []
    while at + 8 <= len(data):
        length, kind = int.from_bytes(data[at : at + 4]), data[at + 4 : at + 8]
        if kind == b"IDAT" and pixels is None:
            pixels = at
        is_next_frame = is_animated and kind == b"fcTL"
        if pixels is not None and (kind == b"IEND" or is_next_frame):
            break
        if not _PNG_NAME.match(kind):
            break
        if pixels is not None and kind in _PNG_METADATA:
            late.append(_png_chunk(data[at + 4 : at + 8 + length]))
        at += 12 + length
    if not late:
        return None
    return b"".join([data[:pixels], *late, _png_chunk(b"IDAT")])


def _png_chunk(kind_and_body: bytes) -> bytes:
    # With a checksum of its own: behind the pixels Pillow does not check it.
    length = len(kind_and_body) - 4
    checksum = zlib.crc32(kind_and_body)
    return length.to_bytes(4) + kind_and_body + checksum.to_bytes(4)


def _webp_header(data: bytes) -> tuple[int, int, dict[str, bytes]]:
    """(width, height, metadata) of a WebP, the metadata by Pillow's names.
    Pillow makes a decoder to read them, with two buffers of the picture's
    size."""
    # The library reads no further than the file says it is long.
    data = data[: 8 + int.from_bytes(data[4:8], "little")]
    kind, length = data[12:16], int.from_bytes(data[16:20], "little")
    body = data[20 : 20 + length]
    if kind == b"VP8 " and len(body) >= 10 and body[3:6] == b"\x9d\x01\x2a":
        w, h = struct.unpack("<HH", body[6:10])
        return w & 0x3FFF, h & 0x3FFF, {}
    if kind == b"VP8L" and len(body) >= 5 and body[:1] == b"\x2f":
        bits = int.from_bytes(body[1:5], "little")
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1, {}
    if kind != b"VP8X" or len(body) < 10:
        raise Unreadable(NOT_AN_IMAGE)
    # The flags say which metadata the file has; the library reads no other.
    names = {b"EXIF": ("exif", 0x08), b"XMP ": ("xmp", 0x04)}
    metadata: dict[str, bytes] = {}
    at = 12
    while at + 8 <= len(data):
        length = int.from_bytes(data[at + 4 : at + 8], "little")
        name, flag = names.get(data[at : at + 4], ("", 0))
        if body[0] & flag:
            metadata.setdefault(name, data[at + 8 : at + 8 + length])
        at += 8 + length + length % 2
    w, h = (int.from_bytes(body[i : i + 3], "little") + 1 for i in (4, 7))
    return w, h, metadata


def _header(image: Image) -> tuple[tuple[int, int], Picture]:
    """((width, height), a picture with the file's metadata), no pixel decoded
    and no buffer for one made."""
    from PIL import Image as PILImage

    data = image.data
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        w, h, metadata = _webp_header(data)
        _check_size(w, h)
        pil = PILImage.new("1", (1, 1))
        pil.info.update(metadata)
        return (w, h), pil
    pil = _open(image)
    size = pil.size
    if pil.format == "PNG" and (first := _png_metadata_first(data, pil.is_animated)):
        pil = PILImage.open(io.BytesIO(first), formats=("PNG",))
    return size, pil


# How a picture is turned that has this orientation in its EXIF data, by Pillow's
# names of the ways.
TURNS = {
    2: "FLIP_LEFT_RIGHT",
    3: "ROTATE_180",
    4: "FLIP_TOP_BOTTOM",
    5: "TRANSPOSE",
    6: "ROTATE_270",
    7: "TRANSVERSE",
    8: "ROTATE_90",
}


def _orientation(pil: Picture) -> int:
    """As the file says how it is held; 1, as it is stored, where that cannot be
    read: the picture itself may still be whole."""
    from PIL import ExifTags
    from PIL import Image as PILImage

    try:
        # Not `pil.getexif()`: a PNG's decodes the pixels to look behind them.
        exif = PILImage.Image.getexif(pil)
        return exif.get(ExifTags.Base.Orientation, 1)
    except MemoryError:
        raise
    except Exception as e:  # noqa: BLE001 - the bytes are the client's
        logger.debug("the orientation of an image cannot be read: %r", e)
        return 1


def image_size(image: Image) -> tuple[int, int]:
    """(height, width) as `decode_image` gives the image, from its header."""
    try:
        (w, h), pil = _header(image)
    except Unreadable:
        raise
    except Exception as e:  # noqa: BLE001 - the bytes are the client's
        raise _unreadable(image, e) from None
    return (w, h) if _orientation(pil) in (5, 6, 7, 8) else (h, w)


# What `decode_image` makes of a file. /health shows it, and a prompt stored on
# disk names it: with another text here, an old entry with an image is not used.
AS_SEEN = "upright, on white, in 8 bit"


def decode_image(image: Image) -> Picture:
    """The image as a person sees it, in RGB: upright (a phone's photo is stored
    as the sensor saw it), what is transparent on white, of an animated one the
    first frame. The same for every family: transformers turns an image that it
    loads itself, mistral-common does not; both put white behind a picture that
    they are given, but not for each kind of transparency, nor in each version
    of transformers."""
    from PIL import Image as PILImage

    pil = _open(image)
    try:
        pil.load()
    except Exception as e:  # noqa: BLE001 - the bytes are the client's
        raise _unreadable(image, e) from None
    turn = TURNS.get(_orientation(pil))
    # What fails from here on is no fault of the file: its pixels are read.
    if pil.format == "PNG":
        pil = _png_in_8_bit(pil, image.data)
    picture = _on_white(pil)
    if turn is not None:
        picture = picture.transpose(PILImage.Transpose[turn])
    # A processor that turns an image itself finds nothing left to turn it by.
    # The time stamp stays: Pillow 13.1 reads a WebP again only with it there.
    picture.info = {k: v for k, v in picture.info.items() if k == "timestamp"}
    if (picture.height, picture.width) != image_size(image):
        # The prompt has the tokens and the positions of the other size.
        raise Unreadable("the image decodes to another size than its header has")
    return picture


def _png_depth(data: bytes) -> int:
    """The bits of a value. Pillow also reads a PNG whose header is not first, and
    one with several, its pixels by one of them and its key color by another."""
    at, depths = 8, []
    while (kind := data[at + 4 : at + 8]) not in (b"", b"IEND"):
        if kind == b"IHDR":
            depths += data[at + 16 : at + 17]
        at += 12 + int.from_bytes(data[at : at + 4], "big")
    if len(depths) != 1:
        raise Unreadable(f"not a readable image (a PNG with {len(depths)} headers)")
    return depths[0]


def _png_in_8_bit(pil: ImageFile, data: bytes) -> Picture:
    """A decoded PNG with its transparent color, if it names one, as its pixels
    have it. Pillow gives the pixels 8 bit, except 16-bit grey, and leaves that
    color as the file writes it."""
    import numpy as np
    from PIL import Image as PILImage
    from PIL import ImageChops

    depth, key = _png_depth(data), pil.info.get("transparency")
    if pil.mode in ("I", "I;16"):
        # Else the 8-bit picture has it too, and it means another grey there.
        pil.info.pop("transparency", None)
        # The upper byte. A conversion alone makes each value above 255 white.
        grey = pil.point(lambda value: value * (1 / 256)).convert("L")
        if key is not None:
            grey.paste(255, None, PILImage.fromarray(np.asarray(pil) == key))
        return grey
    if pil.mode == "P" and key is not None:
        last = key if isinstance(key, int) else len(key) - 1
        if last > 255:
            # No palette has so many colors: Pillow stops, 13.1 only at a single
            # color, and libpng takes it as opaque.
            del pil.info["transparency"]
    elif pil.mode == "L" and key is not None:
        most = 2**depth - 1
        pil.info["transparency"] = (key & most) * (255 // most)
    elif pil.mode == "RGB" and key is not None and depth == 16:
        is_key = ImageChops.darker(
            _where(pil, [value >> 8 for value in key]),
            _where(_lower_bytes(data), [value & 0xFF for value in key]),
        )
        del pil.info["transparency"]
        pil.putalpha(ImageChops.invert(is_key))
    return pil


def _where(pil: Picture, color: list[int]) -> Picture:
    """255 where a picture has exactly this color, else 0."""
    from PIL import ImageChops

    bands = [
        band.point([255 * (value == wanted) for value in range(256)])
        for band, wanted in zip(pil.split(), color, strict=True)
    ]
    return functools.reduce(ImageChops.darker, bands)


def _lower_bytes(data: bytes) -> Picture:
    """The lower byte of each value of a PNG in 16-bit RGB; Pillow keeps the upper
    one. Read as little endian, it takes the other byte."""
    from PIL import Image as PILImage

    pil = PILImage.open(io.BytesIO(data), formats=("PNG",))
    (tile,) = pil.tile
    # Pillow 13.1 gives the decoder more than the format when the file is interlaced.
    more = tile.args[1:] if isinstance(tile.args, tuple) else ()
    pil.tile = [tile._replace(args=("RGB;16L", *more))]
    pil.load()
    return pil


def _on_white(pil: Picture) -> Picture:
    """`pil` in RGB, what is transparent on white."""
    from PIL import Image as PILImage

    # Pillow 13.1 has the alphas of a palette in it. A broken file has no palette.
    bands = (*pil.getbands(), *(pil.palette.mode if pil.palette else ""))
    if "transparency" not in pil.info and "A" not in bands:
        return pil if pil.mode == "RGB" else pil.convert("RGB")
    if pil.mode != "RGBA":
        pil = pil.convert("RGBA")
    page = PILImage.new("RGB", pil.size, "white")
    page.paste(pil, (0, 0), pil)
    return page


def _pieces(
    ids: list[int],
    placeholder: int,
    written: tuple[int, ...],
    expansions: list[Placeholders],
) -> list[Collection[int]]:
    """`Built.pieces`: `ids` cut at each `written`, the ids a format writes for an
    image, with the images' placeholders between; every `placeholder` must stand
    in one."""
    n, before = len(written), written.index(placeholder)
    at = [i - before for i, t in enumerate(ids) if t == placeholder]
    if len(at) != len(expansions) or not all(
        i >= 0 and tuple(ids[i : i + n]) == written for i in at
    ):
        raise RuntimeError(
            f"the format wrote {len(at)} image placeholders for {len(expansions)} "
            f"images, or one outside its place ({list(written)})"
        )
    pieces: list[Collection[int]] = []
    done = 0
    for i, expansion in zip(at, expansions, strict=True):
        pieces += [ids[done:i], expansion]
        done = i + n
    return [*pieces, ids[done:]]


class Failure(ValueError):
    """What a stage makes of an exception that is no verdict: the client gets the 400
    with it, and the log the traceback."""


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
        Failure,
        f"the {what} refused the request",
        warn=True,
    )


def _pixel_stage(what: str) -> _Stage:
    """`what` - the processor or the renderer - with an image that was decoded and
    whose size it has taken: no exception is a verdict on the image."""
    return _Stage((), Failure, f"the {what} refused the request", warn=True)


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


def _by_origin(messages, images: Sequence[Image]) -> tuple[list[Image], list[Image]]:
    """(the images of the user, those of tool results)."""
    left = iter(images)
    origins: tuple[list[Image], list[Image]] = ([], [])
    for message in messages:
        for _ in range(_image_parts([message])):
            origins[message["role"] == "tool"].append(next(left))
    return origins


def _with_dots(messages: list[dict]) -> list[dict]:
    """The messages with a picture of one token for each image, as mistral-common
    takes them."""
    dot = {"type": "image_url", "image_url": {"url": ONE_PIXEL}}
    with_dots = []
    for m in messages:
        if isinstance(m.get("content"), list):
            content = [
                dot if isinstance(p, dict) and p.get("type") == "image" else p
                for p in m["content"]
            ]
            m = {**m, "content": content}
        with_dots.append(m)
    return with_dots


# The placeholders of an image, and its grid where the family has one.
Layout = tuple[Placeholders, tuple[int, ...] | None]


def _by_size(
    images: Sequence[Image],
    lay_out: Callable[[tuple[int, int]], Layout],
    most: int,
) -> list[Layout]:
    """What `lay_out` makes of each image's (height, width), asked once per size.
    Ends with the image whose tokens are above `most`."""
    by_size: dict[tuple[int, int], Layout] = {}
    unreadable: dict[str, str] = {}
    layouts, total = [], 0
    for n, image in enumerate(images, 1):
        try:
            size = image_size(image)
            if size not in by_size:
                by_size[size] = lay_out(size)
        except Unreadable as e:
            unreadable[image.digest] = str(e)
            continue
        layouts.append(by_size[size])
        total += len(by_size[size][0])
        if total > most:
            raise ContextTooLong(
                f"the first {n} of the prompt's {len(images)} images take {total} "
                f"tokens; it may have {most}"
            )
    if unreadable:
        raise UnreadableImages(unreadable)
    return layouts


def _layouts(
    images: Sequence[Image],
    processor,
    read: Callable[[dict], Layout],
    most: int,
    **kwargs,
) -> list[Layout]:
    """`_by_size` with what `read` takes out of what `processor` returns for a
    size, with no pixel in it. The processor gets a tensor on torch's meta
    device, which has a shape and no data, and resizes it as it would the
    image. Nothing else of the call is kept."""
    import torch
    from PIL.Image import Resampling

    def lay_out(size: tuple[int, int]) -> Layout:
        try:
            return of_size(size)
        except Failure:
            raise
        except ValueError as e:
            try:
                of_size(ORDINARY_SIZE)
            except ValueError:
                # Not for its size: it takes no image at all.
                logger.warning("the processor refuses each image", exc_info=e)
                raise Failure(str(e)) from e
            raise Unreadable(str(e)) from e

    def of_size(size: tuple[int, int]) -> Layout:
        with _client_stage("processor"):
            out = processor(
                images=[torch.empty((3, *size), dtype=torch.uint8, device="meta")],
                return_tensors="pt",
                input_data_format="channels_first",
                # Any filter gives the size; for some, transformers would log
                # that it takes another one off the CPU.
                resample=Resampling.BICUBIC,
                **kwargs,
            )
        with _engine_stage("processor's output"):
            return read(out)

    return _by_size(images, lay_out, most)


def _grid(out: dict) -> tuple[int, ...] | None:
    """The image's (frames, rows, columns) of patches, where a family has them."""
    grids = out.get("image_grid_thw")
    return None if grids is None else tuple(int(v) for v in grids[0])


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

    def render(
        self, messages, images: Sequence[Image], template_kwargs: dict, most: int
    ):
        """(`Built.pieces`, the images' grids, where the assistant's turn begins,
        the images in the order of their pads)."""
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
        layouts = _layouts(images, self.image_processor, self._layout, most)
        grids = [grid for _, grid in layouts]
        with _engine_stage("prompt's placeholders"):
            if ids[: len(head)] != head:
                raise RuntimeError("the assistant's turn does not follow the others")
            pieces = self.expand(ids, grids)
        # Every image is in the turns, ahead of the assistant's.
        start = sum(map(len, pieces)) - (len(ids) - len(head))
        return pieces, grids, start, images

    def expand(self, ids: list[int], grids) -> list[Collection[int]]:
        """`Built.pieces`: each image's one pad as its token count, in image
        order; the pads must be the images', each inside its triple."""
        expansions = [self._placeholders(grid) for grid in grids]
        return _pieces(ids, self.triple[1], self.triple, expansions)

    def _placeholders(self, grid: tuple[int, ...]) -> Placeholders:
        (start, pad, end), (t, h, w) = self.triple, grid
        n = t * h * w // self.image_processor.merge_size**2
        return Placeholders([(start, 1), (pad, n), (end, 1)])

    def _layout(self, out: dict) -> Layout:
        grid = _grid(out)
        return self._placeholders(grid), grid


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
        known: Iterable[str] = (),
    ):
        self.processor = processor
        # `known`: names of tokens beside those of the vocabulary's control tokens
        # that a client's text must not become.
        self._client_text = None
        tokenizer = getattr(processor, "tokenizer", None)
        if processor is None:
            # It writes and encodes the prompt, and says how it keeps them apart.
            tokenizer = renderer if native is None else native.encoder
        if tokenizer is not None:
            known = {*known, getattr(processor, "image_token", None)}
            client_text = ClientText(tokenizer, self._written, self._template, known)
            self._client_text = client_text
            if client_text.is_needed:
                processor.tokenizer = MarkedTokenizer(tokenizer, client_text)
        self.tower = tower
        self.family = family
        # Whether an image's tokens are a block in the text model.
        self.image_blocks = families.image_blocks(getattr(tower, "checkpoint", {}))
        # Features can change with the upstream commit of the tower code.
        self.vendored = vendored_in(tower)
        # A tekken checkpoint has no processor: mistral-common (transformers'
        # MistralCommonBackend, handed in as `renderer`) renders the messages,
        # and its encoder gives the size and the pixels of each image.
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
        self._one_group = threading.Lock()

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

    def _template(self, tools=None) -> str | None:
        """The chat template that renders."""
        if self.chat_template is not None:
            return self.chat_template
        own = getattr(self.processor, "chat_template", None)
        return own.get("default") if isinstance(own, dict) else own

    def _written(self, messages, **kwargs) -> str:
        if self.chat_template is not None:
            kwargs["chat_template"] = self.chat_template
        return self.processor.apply_chat_template(messages, tokenize=False, **kwargs)

    def _text_kwargs(self, text: str) -> dict:
        # The rendered template already carries the BOS the tokenizer would
        # add; adding it again would start the prompt with two.
        tok = getattr(self.processor, "tokenizer", None)
        bos = getattr(tok, "bos_token", None)
        if bos and isinstance(text, str) and text.startswith(bos):
            return {**ONE_TEXT, "add_special_tokens": False}
        return ONE_TEXT

    def build(
        self,
        messages,
        images: Sequence[Image],
        template_kwargs: dict,
        max_image_tokens: int | None = None,
    ) -> Built:
        most = max_image_tokens or LONGEST_CONTEXT
        if len(images) > most:
            # Each has a token at least.
            raise ContextTooLong(
                f"the prompt has {len(images)} images; it may have {most} tokens"
            )
        kwargs = dict(template_kwargs)
        # The engine makes the image part and the image in one step.
        parts = _image_parts(messages)
        if parts != len(images):
            raise RuntimeError(
                f"{len(images)} images for {parts} image parts in the messages"
            )
        by_user, results = _by_origin(messages, images)
        if results and not self.takes_result_images:
            raise UnreadableImages(
                {image.digest: NOT_IN_RESULTS for image in results}, in_results=True
            )
        grids = []
        if self.renderer is not None:
            pieces = self._render_mistral_common(messages, images, kwargs, most)
            assistant_start = sum(map(len, pieces))
        elif self.native is not None:
            if self.chat_template is not None:
                raise RuntimeError("the engine's own format renders no template")
            pieces, grids, assistant_start, images = self.native.render(
                messages, images, kwargs, most
            )
        else:
            # The engine says so when the answer goes on from the last message.
            begins = not kwargs.get("continue_final_message")
            asked = {**kwargs, "add_generation_prompt": begins}
            with _client_stage("template"):
                if self._client_text is not None and self._client_text.is_needed:
                    text = self._client_text.prompts().write(messages, asked)
                else:
                    text = self._written(messages, **asked)
            # A template that drops an image part: the processor would take
            # the image anyway and the mismatch surface later, if at all.
            placed = text.count(self.processor.image_token)
            if placed != len(images):
                raise ValueError(
                    f"the chat template placed {placed} image placeholders for "
                    f"{len(images)} images"
                )
            self._refuse_other_media(text)
            with _client_stage("processor"):
                written = self.processor.tokenizer([text], **self._text_kwargs(text))
            layouts = _layouts(
                images,
                self.processor,
                lambda out: (
                    Placeholders.of(map(int, out["input_ids"][0].tolist())),
                    _grid(out),
                ),
                most,
                text=[self.processor.image_token],
                add_special_tokens=False,
                **ONE_TEXT,
            )
            with _engine_stage("processor's output"):
                pad = self.tower.image_token_id
                pieces = _pieces(
                    [int(t) for t in written["input_ids"][0]],
                    pad,
                    (pad,),
                    [placeholders for placeholders, _ in layouts],
                )
            grids = [grid for _, grid in layouts]
            assistant_start = self._assistant_start(messages, kwargs, text, pieces)
        by_user = frozenset(image.digest for image in by_user)
        return Built(pieces, list(images), assistant_start, grids, by_user)

    @cached_property
    def takes_result_images(self) -> bool:
        """Whether an image in a tool result gets into the prompt. False only where a
        text in its place does, so that it is the image that the format leaves out
        or refuses."""
        if self.native is not None:
            return True
        takes = self._writes_result([{"type": "image"}])
        takes = takes or not self._writes_result(A_TEXT)
        logger.info(
            "the prompt format %s in a tool result",
            "takes an image" if takes else "takes a text and no image",
        )
        return takes

    def _writes_result(self, content: str | list[dict]) -> bool:
        """Whether the format writes this content of a tool result."""
        call = {"id": "000000000", "type": "function"}
        messages = [
            {"role": "user", "content": "a question"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{**call, "function": {"name": "f", "arguments": {}}}],
            },
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": "f",
                "content": content,
            },
        ]
        schema = {"type": "object", "properties": {}}
        function = {"name": "f", "description": "", "parameters": schema}
        kwargs = {"tools": [{"type": "function", "function": function}]}
        try:
            if self.renderer is not None:
                # It refuses what it does not write.
                self.renderer.apply_chat_template(
                    _with_dots(messages), tokenize=True, return_dict=True, **kwargs
                )
                return True
            text = self._written(messages, add_generation_prompt=True, **kwargs)
        except Exception as e:  # noqa: BLE001 - the format's business
            what = "a text" if content == A_TEXT else "an image"
            said = one_line(f"{type(e).__name__}: {e}")
            logger.info("the prompt format refuses %s in a tool result: %s", what, said)
            return False
        return (A_TEXT if content == A_TEXT else self.processor.image_token) in text

    def _refuse_other_media(self, text: str) -> None:
        """The processor would refuse a placeholder of a video or a sound that
        does not come with one; it is not given the whole text here."""
        for medium in ("video", "audio"):
            token = getattr(self.processor, f"{medium}_token", None)
            if token and token in text:
                raise ValueError(
                    f"the text has {token}, the placeholder of {medium} input, "
                    "which is not served"
                )

    def positions(self, built: Built) -> tuple[Any, int]:
        family = families.module_for(self.family)
        if not hasattr(family, "positions"):
            return None, 0
        with _engine_stage("image positions"):
            return family.positions(
                built.tokens,
                self.tower.image_token_id,
                built.grids,
                self.tower.config.spatial_merge_size,
            )

    def encode(
        self, built: Built, proceed: Callable[[], object] = lambda: None
    ) -> list[ImageSpan]:
        token = self.tower.image_token_id
        features = self._features(built, proceed)
        spans, at = [], 0
        for i, piece in enumerate(built.pieces):
            if i % 2 == 0:
                at += len(piece)
                continue
            image = built.images[i // 2]
            encoded = features[image.digest]
            done = 0
            for run, count in piece.runs:
                if run == token:
                    part = slice(done, done + count)
                    spans.append(
                        ImageSpan(
                            at,
                            at + count,
                            encoded.features[part],
                            image.digest,
                            {k: d[part] for k, d in encoded.deepstack.items()},
                            block=self.image_blocks,
                        )
                    )
                    done += count
                at += count
        return spans

    def _render_mistral_common(
        self, messages: list[dict], images: Sequence[Image], kwargs: dict, most: int
    ) -> list[Collection[int]]:
        """`Built.pieces` from mistral-common. It takes no size for an image,
        only the image, so it renders with a picture of one token in each one's
        place, which then grows to the rows its encoder gives an image of that
        size. There is no generation prompt in Mistral's format: the
        assistant's turn starts right after the last marker, so the prompt ends
        where the assistant begins."""
        expansions = []
        if images:
            # Ahead of the rendering, which keeps 11 KiB of pixels for each picture
            # of one token (2026-12-24, M5 Ultra).
            with _client_stage("renderer"):
                encoder = image_encoder(self.renderer)
            layouts = _by_size(
                images,
                lambda size: (_rows(encoder, *size), None),
                most,
            )
            expansions = [placeholders for placeholders, _ in layouts]
        with _client_stage("renderer"):
            out = self.renderer.apply_chat_template(
                _with_dots(messages), tokenize=True, return_dict=True, **kwargs
            )
        with _engine_stage("renderer's output"):
            ids = [int(t) for t in out["input_ids"]]
            if not images:
                return [ids]
            mark = encoder.special_ids
            return _pieces(ids, mark.img, (mark.img, mark.img_end), expansions)

    def _assistant_start(
        self, messages, kwargs: dict, text, pieces: list[Collection[int]]
    ) -> int:
        """Where the generation prompt begins in the prompt: the template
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
            without = self._written(messages, add_generation_prompt=False, **kwargs)
        except Exception as e:  # noqa: BLE001 - the template's business
            return _no_start(
                "the template will not render without the generation prompt", e
            )
        plain = text.replace(MARK, "")
        if not isinstance(without, str) or not plain.startswith(without):
            return _no_start(
                "the prompt does not start with what the template renders "
                "without the generation prompt"
            )
        suffix = _behind(text, len(without))
        length = sum(map(len, pieces))
        if not suffix:
            return length
        frame = tok.encode(suffix, add_special_tokens=False)
        n = len(frame)
        # The text behind the last image.
        tail = pieces[-1]
        if not n or n > len(tail) or tail[-n:] != [int(t) for t in frame]:
            return _no_start("the generation prompt's ids are not the prompt's tail")
        return length - n

    def _features(
        self, built: Built, proceed: Callable[[], object]
    ) -> dict[str, families.Encoded]:
        """The features of a prompt's images by digest: from the cache, else from
        the tower, a group of images at a time."""
        found, missing = {}, {}
        unreadable: dict[str, str] = {}
        for image, piece in zip(built.images, built.pieces[1::2], strict=True):
            if image.digest in found or image.digest in missing:
                continue
            cached = self.cache.get((image.digest, self.family))
            if cached is None:
                missing[image.digest] = (image, piece)
            else:
                found[image.digest] = cached
        for group in _groups(missing.values(), MAX_GROUP_TOKENS):
            found |= self._encoded(built, group, proceed, unreadable)
        if unreadable:
            raise UnreadableImages(unreadable)
        return found

    def _encoded(
        self,
        built: Built,
        group: list[Laid],
        proceed: Callable[[], object],
        unreadable: dict[str, str],
    ) -> dict[str, families.Encoded]:
        """The features of images that the cache did not have. Each goes through
        the tower by itself, so that they do not depend on the others, and the GPU
        works on it while the next one is prepared. An image that cannot be decoded
        goes to `unreadable` with the reason, and the others are encoded all the same:
        with a note in its place the prompt still has them. One of the user ends the
        request."""
        found: dict[str, families.Encoded] = {}
        started: dict[str, families.Encoded] = {}
        # Pixels are the largest thing a request holds, so there is one group at a
        # time for the whole server.
        with self._one_group:
            try:
                for image, piece in group:
                    # Another request may have had it while this one waited.
                    late = self.cache.get_late((image.digest, self.family))
                    if late is not None:
                        found[image.digest] = late
                        continue
                    proceed()
                    try:
                        inputs = self._pixels(image)
                    except Unreadable as e:
                        if image.digest in built.by_user:
                            raise UnreadableImages({image.digest: str(e)}) from e
                        unreadable[image.digest] = str(e)
                        continue
                    with _engine_stage("vision tower"):
                        (enc,) = self.tower.encode(*inputs)
                        self._check_rows(enc, piece)
                        # A slice would keep the tower's whole output alive in the
                        # cache and count only its own bytes.
                        enc.features = mx.contiguous(enc.features)
                        enc.deepstack = {
                            k: mx.contiguous(d) for k, d in enc.deepstack.items()
                        }
                        mx.async_eval(_arrays(enc))
                    started[image.digest] = enc
                    # Before the next image is prepared, which is as large again.
                    del inputs
            except BaseException:
                # The GPU is done with the group before the next one begins. What it
                # reports now came later than what ended the group.
                try:
                    mx.eval([_arrays(enc) for enc in started.values()])
                except Exception:  # noqa: BLE001 - the first error is the one raised
                    logger.warning("an image on its way failed too", exc_info=True)
                raise
            with _engine_stage("vision tower"):
                mx.eval([_arrays(enc) for enc in started.values()])
            # Only of a whole group: MLX reports an error of the GPU once, so behind
            # any exception nothing says that these are right.
            self.images_encoded += len(started)
            for digest, enc in started.items():
                self.cache.put((digest, self.family), enc, _arrays(enc))
        return found | started

    def _check_rows(self, enc: families.Encoded, piece: Placeholders) -> None:
        """Ahead of the cache, which would give another count to the next request."""
        wanted = piece.count(self.tower.image_token_id)
        rows = [len(array) for array in _arrays(enc)]
        if any(n != wanted for n in rows):
            raise RuntimeError(
                f"the prompt holds {wanted} image tokens for the {rows} features of "
                "an image"
            )

    def _pixels(self, image: Image) -> tuple:
        """What the tower takes for one image, prepared as the model was
        trained with: by the processor, or by mistral-common for a tekken
        checkpoint."""
        family = families.module_for(self.family)
        picture = decode_image(image)
        if self.renderer is not None:
            from mistral_common.protocol.instruct.chunk import ImageChunk

            with _pixel_stage("renderer"):
                pixels = image_encoder(self.renderer)(ImageChunk(image=picture)).image
                processed = {
                    "pixel_values": pixels[None],
                    "image_sizes": [pixels.shape[1:]],
                }
        else:
            processor = self.processor if self.native is None else self.image_processor
            with _pixel_stage("processor"):
                processed = processor(images=[picture], return_tensors="np")
        source = "processor's output" if self.renderer is None else "renderer's output"
        with _engine_stage(source):
            inputs = family.pixel_inputs(processed)
            if family.count(inputs) != 1:
                raise RuntimeError("the processor's grids do not match the image")
        return inputs

    def describe(self) -> dict:
        return {
            "provider": self.name,
            "family": self.family,
            "tower": self.tower.describe(),
            "vendored": self.vendored,
            # The checkpoint's own, or built from the model when it ships no
            # preprocessor_config.json - then with where each setting came from.
            "processor": self.processor_info,
            "images": AS_SEEN,
            "chat_template": (
                "server"
                if self.chat_template is not None
                else "engine" if self.native is not None else "processor"
            ),
            "control_tokens": self._client_text and self._client_text.described,
            # How the text model places image tokens: three axes (Qwen's
            # MRoPE, the frontend hands the positions in) or one per token.
            "positions": "mrope" if "position_ids" in self.needs else "sequential",
            "feature_cache": self.cache.describe(),
            "images_encoded": self.images_encoded,
        }


def _arrays(enc: families.Encoded) -> list[mx.array]:
    return [enc.features, *enc.deepstack.values()]


Laid = tuple[Image, Placeholders]


def _groups(images: Iterable[Laid], most: int) -> Iterator[list[Laid]]:
    """`images` in their order: as many at a time as have `most` tokens together,
    but one at least."""
    group: list[Laid] = []
    total = 0
    for image, piece in images:
        if group and total + len(piece) > most:
            yield group
            group, total = [], 0
        group.append((image, piece))
        total += len(piece)
    if group:
        yield group


def _rows(encoder, h: int, w: int) -> Placeholders:
    """The tokens that mistral-common's encoder gives an image of this size."""
    with _client_stage("renderer"):
        # What the encoder itself calls; it reads nothing but the size.
        columns, rows = encoder._image_to_num_tokens(SimpleNamespace(size=(w, h)))
    with _engine_stage("renderer's output"):
        mark = encoder.special_ids
        runs = [(mark.img, columns), (mark.img_break, 1)] * rows
        runs[-1] = (mark.img_end, 1)
        return Placeholders(runs)


def _behind(text: str, length: int) -> str:
    """The marked text behind its first `length` characters, marks not counted."""
    for mark in re.finditer(MARK, text):
        if mark.start() > length:
            break
        length = mark.end() + length - mark.start()
    return text[length:]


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

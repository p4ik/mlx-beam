"""What a request's images cost and what they become: laid out from their
headers as the reference lays them out, refused before a pixel is decoded when
the prompt does not fit, decoded one at a time, and only in four formats. The
processors are transformers' own and mistral-common's, over small vocabularies."""

import base64
import importlib
import importlib.resources
import io
import json
import queue
import shutil
import socket
import struct
import sys
import threading
import time
import tracemalloc
import weakref
import zlib
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_beam_vision import families, frontend
from mlx_beam_vision.families import Encoded
from mlx_beam_vision.frontend import NativePrompt, VisionFrontend
from PIL import EpsImagePlugin, ExifTags
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFile, ImageOps, PngImagePlugin, WebPImagePlugin

from mlx_beam import server as server_module
from mlx_beam.api import chat, messages, responses, room
from mlx_beam.api.errors import ApiError
from mlx_beam.chat_formats import mistral_system
from mlx_beam.chat_formats.mistral_common import image_encoder
from mlx_beam.engine import ContextTooLong, Engine, QueueFull
from mlx_beam.modalities import Image, UnreadableImages
from mlx_beam.server import BeamServer, Served

pytest.importorskip("torchvision")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # mlx-beam's own tests: the tiny text model
StubTokenizer = importlib.import_module("tests.stub_tokenizer").StubTokenizer
call = importlib.import_module("tests.test_server").call
tiny_qwen35 = importlib.import_module("tests.test_speculative").tiny_qwen35

TEMPLATE = (
    "{% for m in messages %}{% for p in m['content'] %}"
    "{% if p['type'] == 'image' %}IMAGE{% else %} {{ p['text'] }} {% endif %}"
    "{% endfor %}{% endfor %}{% if add_generation_prompt %} w7{% endif %}"
)


def tokenizer(*special, **named):
    """62 words, w0 to w61, then the special tokens from id 62 on."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(62)}, unk_token="w1"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=words, unk_token="w1", pad_token="w0"
    )
    tok.add_special_tokens({"additional_special_tokens": [*named.values(), *special]})
    for name, token in named.items():
        setattr(tok, name, token)
        setattr(tok, f"{name}_id", tok.convert_tokens_to_ids(token))
    return tok


def qwen3_vl():
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as image
    from transformers.models.qwen3_vl import processing_qwen3_vl as whole
    from transformers.models.qwen3_vl import video_processing_qwen3_vl as video

    return whole.Qwen3VLProcessor(
        image.Qwen2VLImageProcessor(
            size={"shortest_edge": 56 * 56, "longest_edge": 28 * 28 * 64}
        ),
        tokenizer("<|video_pad|>", image_token="<|image_pad|>"),
        video.Qwen3VLVideoProcessor(),
        chat_template=TEMPLATE.replace("IMAGE", "<|image_pad|>"),
    )


def muse_glimmer():
    from transformers.models.muse_glimmer import image_processing_muse_glimmer as image
    from transformers.models.muse_glimmer import processing_muse_glimmer as whole
    from transformers.models.muse_glimmer import video_processing_muse_glimmer as video

    marks = ("<|patch|>", "<|image_start|>", "<|image_end|>", "<|video|>")
    return whole.MuseGlimmerProcessor(
        image_processor=image.MuseGlimmerImageProcessor(max_image_tokens=64),
        video_processor=video.MuseGlimmerVideoProcessor(),
        tokenizer=tokenizer(*marks),
        chat_template=TEMPLATE.replace("IMAGE", "<|patch|>"),
    )


def _gemma(name, class_name):
    root = f"transformers.models.{name}"

    def part(kind, suffix):
        module = importlib.import_module(f"{root}.{kind}_{name}")
        return getattr(module, f"{class_name}{suffix}")

    marks = {
        "image_token": "<|image|>",
        "boi_token": "<|image>",
        "eoi_token": "<image|>",
        "audio_token": "<|audio|>",
        "boa_token": "<|audio>",
        "eoa_token": "<audio|>",
    }
    return part("processing", "Processor")(
        feature_extractor=part("feature_extraction", "AudioFeatureExtractor")(),
        image_processor=part("image_processing", "ImageProcessor")(),
        tokenizer=tokenizer(**marks),
        video_processor=part("video_processing", "VideoProcessor")(),
        chat_template=TEMPLATE.replace("IMAGE", "<|image|>"),
    )


def mistral3():
    from transformers.models.pixtral import image_processing_pixtral as image
    from transformers.models.pixtral import processing_pixtral as whole

    return whole.PixtralProcessor(
        image.PixtralImageProcessor(size={"longest_edge": 280}, patch_size=14),
        tokenizer("[IMG]", "[IMG_BREAK]", "[IMG_END]"),
        patch_size=14,
        spatial_merge_size=2,
        chat_template=TEMPLATE.replace("IMAGE", "[IMG]"),
    )


PINPOINTS = [[64, 128], [128, 64], [128, 128], [64, 192], [192, 64]]


def granite4_vision():
    from transformers.models.granite4_vision import processing_granite4_vision as whole
    from transformers.models.llava_next import image_processing_llava_next as image

    side = {"height": 64, "width": 64}
    return whole.Granite4VisionProcessor(
        image.LlavaNextImageProcessor(
            size=side, crop_size=side, image_grid_pinpoints=PINPOINTS
        ),
        tokenizer("<image>"),
        patch_size=16,
        vision_feature_select_strategy="full",
        downsample_rate="1/2",
        chat_template=TEMPLATE.replace("IMAGE", "<image>"),
    )


PROCESSORS = {
    "qwen3_vl": qwen3_vl,
    "muse_glimmer": muse_glimmer,
    "gemma4": lambda: _gemma("gemma4", "Gemma4"),
    "gemma4_unified": lambda: _gemma("gemma4_unified", "Gemma4Unified"),
    "mistral3": mistral3,
    "granite4_vision": granite4_vision,
}


class CountingTower:
    """Features of the count the prompt has room for, and what it was given."""

    per_layer = False

    class config:
        spatial_merge_size = 2

    def __init__(self, image_token_id):
        self.image_token_id = image_token_id
        self.checkpoint = {}
        self.counts = []
        self.given = []

    def encode(self, *inputs):
        self.given.append(inputs)
        return [Encoded(mx.zeros((self.counts.pop(0), 32)))]


def _front(family):
    processor = PROCESSORS[family]()
    return VisionFrontend(processor, CountingTower(processor.image_token_id), family)


def picture(width, height, seed=0, mode="RGB"):
    rs = np.random.RandomState(seed)
    small = rs.randint(0, 255, (height // 8 + 1, width // 8 + 1, 3), np.uint8)
    return PILImage.fromarray(small).resize((width, height)).convert(mode)


def saved(pil, fmt="PNG", **options) -> Image:
    out = io.BytesIO()
    pil.save(out, format=fmt, **options)
    return Image(out.getvalue())


def turned(orientation) -> PILImage.Exif:
    exif = PILImage.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    return exif


def exif_chunk(orientation) -> tuple[bytes, bytes]:
    return b"eXIf", turned(orientation).tobytes().removeprefix(b"Exif\0\0")


def xmp_chunk(orientation) -> tuple[bytes, bytes]:
    xmp = b'<x:xmpmeta tiff:Orientation="%d"/>' % orientation
    return b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + xmp


def raw_profile_chunk(orientation) -> tuple[bytes, bytes]:
    """EXIF as ImageMagick writes it: hexadecimal, in a compressed text."""
    exif = turned(orientation).tobytes()
    profile = b"\nexif\n%8d\n%s\n" % (len(exif), exif.hex().encode())
    return b"zTXt", b"Raw profile type exif\0\0" + zlib.compress(profile)


def plain_profile_chunk(orientation) -> tuple[bytes, bytes]:
    _, body = raw_profile_chunk(orientation)
    keyword, _, packed = body.partition(b"\0\0")
    return b"tEXt", keyword + b"\0" + zlib.decompress(packed)


def written(*chunks) -> bytes:
    """The chunks of a PNG, (name, content) each."""
    return b"".join(
        struct.pack(">I", len(body))
        + kind
        + body
        + struct.pack(">I", zlib.crc32(kind + body))
        for kind, body in chunks
    )


def png_with(pil, ahead=(), behind=(), after=(), **options) -> Image:
    """A PNG with chunks right ahead of its pixels, right behind them - of an
    animated one, those of its last frame - and after its end."""
    data = saved(pil, **options).data
    pixels = data.index(b"IDAT") - 4
    head, body, end = data[:pixels], data[pixels:-12], data[-12:]
    return Image(
        head + written(*ahead) + body + written(*behind) + end + written(*after)
    )


def jpeg_with(pil, orientation, where) -> Image:
    """A JPEG whose EXIF stands ahead of its last scan or behind its end."""
    data = saved(pil, "JPEG", progressive=True).data
    body = turned(orientation).tobytes()
    segment = b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body
    at = data.rindex(b"\xff\xda") if where == "scan" else len(data)
    return Image(data[:at] + segment + data[at:])


def cut(image: Image) -> Image:
    """The same header, half of the pixels missing."""
    return Image(image.data[: len(image.data) // 2])


def ask(n) -> list[dict]:
    parts = [{"type": "text", "text": "w3"}]
    for _ in range(n):
        parts += [{"type": "image"}, {"type": "text", "text": "w4"}]
    return [{"role": "user", "content": parts}]


def _per_image(family, inputs) -> list[np.ndarray]:
    """What the tower takes of each image out of a call with several."""
    first, second = inputs
    if family in ("qwen3_vl", "muse_glimmer"):
        ends = np.cumsum([np.prod(grid) for grid in second.tolist()])
        return np.split(np.array(first), ends[:-1])
    if family == "mistral3":
        return [np.array(p)[:h, :w] for p, (h, w) in zip(first, second, strict=True)]
    if family == "granite4_vision":
        # The processor pads every image to the most tiles of the call.
        from mlx_beam_vision.families.granite4_vision import grid_shape

        tiles = [1 + int(np.prod(grid_shape(size, PINPOINTS, 64))) for size in second]
        return [np.array(p)[:n] for p, n in zip(first, tiles, strict=True)]
    return [np.array(p) for p in first]


@pytest.mark.parametrize("family", list(PROCESSORS))
def test_the_prompt_and_the_pixels_are_those_of_the_reference_s_one_call(family):
    """The reference takes the text and all images in one call. Laid out from
    the headers and prepared one by one, they give the same ids and the same
    arrays - of every shape, orientation and format, the first frame of an
    animated one."""
    front = _front(family)
    scan = picture(900, 1300)
    clip = [picture(96, 64, seed) for seed in (5, 6, 7)]
    images = [
        saved(scan, "JPEG"),
        saved(picture(40, 33, 1)),
        saved(picture(1000, 30, 2), "WEBP"),
        saved(picture(300, 200, 3), "JPEG", exif=turned(6)),
        png_with(picture(300, 120, 4), behind=[exif_chunk(8)]),
        saved(clip[0], "GIF", save_all=True, append_images=clip[1:]),
        saved(clip[0], "WEBP", save_all=True, append_images=clip[1:], lossless=True),
        saved(picture(64, 64, 8, "L")),
        saved(picture(64, 64, 9, "P")),
        saved(scan, "JPEG"),
    ]
    pictures = [
        scan if i in (0, 9) else PILImage.open(io.BytesIO(image.data))
        for i, image in enumerate(images)
    ]
    pictures[0] = pictures[9] = PILImage.open(io.BytesIO(images[0].data))
    pictures[3] = pictures[3].transpose(PILImage.Transpose.ROTATE_270)
    pictures[4] = pictures[4].transpose(PILImage.Transpose.ROTATE_90)
    text = front.processor.apply_chat_template(
        ask(len(images)), tokenize=False, add_generation_prompt=True
    )
    whole = front.processor(
        text=[text],
        images=[p.convert("RGB") for p in pictures],
        return_tensors="np",
    )
    module = families.module_for(family)

    built = front.build(ask(len(images)), images, {})
    assert built.tokens == whole["input_ids"][0].tolist()
    if hasattr(module, "positions"):
        want, delta = module.positions(
            built.tokens, front.tower.image_token_id, whole["image_grid_thw"], 2
        )
        ours, our_delta = front.positions(built)
        assert np.array_equal(ours, want) and our_delta == delta
    pad = front.tower.image_token_id
    alone = [front.build(ask(1), [image], {}).tokens.count(pad) for image in images]
    front.tower.counts = list(alone[:-1])
    spans = front.encode(built)
    assert sum(s.end - s.start for s in spans) == built.tokens.count(pad)
    # The last image is the first one again: from the feature cache.
    assert len(front.tower.given) == len(images) - 1
    given = [_per_image(family, inputs)[0] for inputs in front.tower.given]
    for mine, theirs in zip(
        given, _per_image(family, module.pixel_inputs(whole))[:-1], strict=True
    ):
        assert np.array_equal(mine, theirs)


def _write_tekken(folder) -> None:
    """The vocabulary that mistral-common ships."""
    data = importlib.resources.files("mistral_common") / "data" / "tekken_240911.json"
    with importlib.resources.as_file(data) as source:
        shutil.copy(source, folder / "tekken.json")


@pytest.fixture(scope="module")
def tekken(tmp_path_factory):
    """mistral-common's own backend over the vocabulary it ships, its pictures
    at most 256 pixels wide or high."""
    from transformers.tokenization_mistral_common import MistralCommonBackend

    folder = tmp_path_factory.mktemp("tekken")
    _write_tekken(folder)
    backend = MistralCommonBackend.from_pretrained(str(folder))
    image_encoder(backend).image_config.max_image_size = 256
    return backend


def _tekken_front(backend):
    tower = CountingTower(image_encoder(backend).special_ids.img)
    return VisionFrontend(None, tower, "mistral3", renderer=backend)


def test_mistral_common_s_prompt_and_pixels_are_those_it_gives_the_images(tekken):
    """The same for a tekken checkpoint: the backend with the images
    themselves, as data URLs, is the reference; it gets them upright."""
    images = [
        saved(picture(900, 1300), "JPEG"),
        saved(picture(40, 33, 1)),
        saved(picture(300, 200, 3), "JPEG", exif=turned(6)),
        saved(picture(64, 80, 4, "RGBA")),
    ]
    shown = [*images]
    sideways = PILImage.open(io.BytesIO(images[2].data))
    shown[2] = saved(sideways.transpose(PILImage.Transpose.ROTATE_270))
    urls = iter(shown)
    parts = [
        (
            {"type": "image_url", "image_url": {"url": data_url(next(urls))}}
            if part["type"] == "image"
            else part
        )
        for part in ask(len(images))[0]["content"]
    ]
    want = tekken.apply_chat_template(
        [{"role": "user", "content": parts}], tokenize=True, return_dict=True
    )
    front = _tekken_front(tekken)
    built = front.build(ask(len(images)), images, {})
    assert built.tokens == list(want["input_ids"])
    assert built.assistant_start == len(built.tokens)
    patch = image_encoder(tekken).image_config.image_patch_size
    front.tower.counts = [(h // patch) * (w // patch) for h, w in want["image_sizes"]]
    spans = front.encode(built)
    marked = [i for span in spans for i in range(span.start, span.end)]
    pad = front.tower.image_token_id
    assert marked == [i for i, token in enumerate(built.tokens) if token == pad]
    for (pixels, sizes), theirs in zip(
        front.tower.given, want["pixel_values"], strict=True
    ):
        assert sizes == [theirs.shape[1:]]
        assert np.array_equal(np.array(pixels[0]).transpose(2, 0, 1), theirs)


def test_an_image_request_gets_the_maker_s_system_prompt(tekken, tmp_path):
    """The renderer writes it, so a prompt with images has it too."""
    _write_tekken(tmp_path)
    (tmp_path / "SYSTEM_PROMPT.txt").write_text("Be kind.")
    backend = mistral_system.load_backend(tmp_path, template=None)
    image_encoder(backend).image_config.max_image_size = 256
    images = [saved(picture(64, 80))]
    own = [{"role": "system", "content": "Be kind."}, *ask(1)]
    built = _tekken_front(backend).build(ask(1), images, {})
    assert built.tokens == _tekken_front(tekken).build(own, images, {}).tokens
    assert built.tokens != _tekken_front(tekken).build(ask(1), images, {}).tokens
    assert built.assistant_start == len(built.tokens)


def _exif_segments(n) -> Image:
    """A JPEG on its side whose EXIF data fills `n` segments but the last."""
    exif = turned(6)
    exif[ExifTags.Base.ImageDescription] = "x" * (65_000 * (n - 1))
    body = exif.tobytes().removeprefix(b"Exif\0\0")
    parts = [b"Exif\0\0" + body[i * 65_000 : (i + 1) * 65_000] for i in range(n)]
    segments = b"".join(
        b"\xff\xe1" + struct.pack(">H", len(part) + 2) + part for part in parts
    )
    data = saved(picture(60, 40), "JPEG").data
    return Image(data[:2] + segments + data[2:])


@pytest.mark.parametrize("n", [1, 4, frontend.MAX_EXIF_SEGMENTS])
def test_exif_data_in_several_segments_is_read(n):
    image = _exif_segments(n)
    assert image.data.count(b"Exif\0\0") == n
    assert frontend.image_size(image) == (60, 40)
    assert frontend.decode_image(image).size == (40, 60)


def test_a_jpeg_with_too_many_segments_of_exif_data_is_refused():
    image = _exif_segments(frontend.MAX_EXIF_SEGMENTS + 1)
    for read in (frontend.image_size, frontend.decode_image):
        with pytest.raises(ValueError, match="segments of EXIF data"):
            read(image)


def data_url(image: Image, claimed="image/png") -> str:
    return f"data:{claimed};base64,{base64.b64encode(image.data).decode()}"


def _body(surface, images, claimed="image/png") -> dict:
    if surface == "responses":
        parts = [
            {"type": "input_image", "image_url": data_url(i, claimed)} for i in images
        ]
        return {"input": [{"role": "user", "content": parts}], "max_output_tokens": 16}
    if surface == "chat":
        parts = [
            {"type": "image_url", "image_url": {"url": data_url(i, claimed)}}
            for i in images
        ]
    else:
        source = {"type": "base64", "media_type": claimed}
        parts = [
            {
                "type": "image",
                "source": {**source, "data": base64.b64encode(i.data).decode()},
            }
            for i in images
        ]
    return {"messages": [{"role": "user", "content": parts}], "max_tokens": 16}


SURFACES = {
    "chat": (chat.parse_chat_request, chat, "/v1/chat/completions"),
    "messages": (messages.parse_messages_request, messages, "/v1/messages"),
    "responses": (responses.parse_responses_request, responses, "/v1/responses"),
}


def _request(front, images, surface="chat", claimed="image/png", **limits):
    parse, api, _ = SURFACES[surface]
    req = parse(_body(surface, images, claimed), "m", vision=True)
    return api.to_generation_request(StubTokenizer(), req, frontend=front, **limits)


def _features(front, monkeypatch, during=lambda: None):
    """The tower of `front` gives each image of a call the count its grid has."""

    def encode(pixels, grids):
        during()
        return [
            Encoded(mx.zeros((int(np.prod(grid)) // 4, 32))) for grid in grids.tolist()
        ]

    monkeypatch.setattr(front.tower, "encode", encode)


@pytest.fixture
def served(request):
    """A server over a tiny model whose limits the test names."""
    front = _front("qwen3_vl")
    engine = Engine(tiny_qwen35(), **request.param).start()
    httpd = BeamServer(Served(engine, StubTokenizer(), "m", frontend=front), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    engine.stop()


@pytest.mark.parametrize("surface", list(SURFACES))
@pytest.mark.parametrize(
    "served", [{"max_context": 100}, {"max_prompt_tokens": 100}], indirect=True
)
def test_a_prompt_that_does_not_fit_is_refused_before_an_image_is_decoded(
    served, surface
):
    """Three images of 64 tokens each against a limit of 100. Their pixels are
    cut off, so a server that decodes one first refuses the image instead."""
    images = [cut(saved(picture(900, 900, seed))) for seed in range(3)]
    status, _, raw = call(served, "POST", SURFACES[surface][2], _body(surface, images))
    error = json.loads(raw)["error"]
    assert (status, "may have 100" in error["message"]) == (400, True), error
    assert surface == "messages" or error["code"] == "context_length_exceeded"


@pytest.mark.parametrize("served", [{"max_context": 200}], indirect=True)
def test_an_image_is_counted_without_its_pixels(served):
    images = [cut(saved(picture(900, 900, seed))) for seed in range(3)]
    status, _, raw = call(
        served, "POST", "/v1/messages/count_tokens", _body("messages", images)
    )
    assert status == 200, raw
    whole = [saved(picture(900, 900, seed)) for seed in range(3)]
    turn = [{"role": "user", "content": [{"type": "image"}] * 3}]
    built = served.served.frontend.build(turn, whole, {})
    assert json.loads(raw) == {"input_tokens": len(built.tokens)}


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("limit", ["max_context", "max_prompt_tokens", "the request's"])
def test_the_tokens_of_a_prompt_that_does_not_fit_are_not_written_out(
    served, limit, monkeypatch
):
    """The length alone refuses it, and is all that a count needs. Here the images
    fit, but not the text with them."""
    front, engine = served.served.frontend, served.served.engine
    built, positioned = [], []
    build, positions = front.build, front.positions
    monkeypatch.setattr(
        front, "build", lambda *args: built.append(build(*args)) or built[-1]
    )
    monkeypatch.setattr(
        front, "positions", lambda b: positioned.append(b) or positions(b)
    )
    monkeypatch.setattr(engine, "max_context", None)
    images = [saved(PILImage.new("1", (900, 900)))] * 300
    bodies = [_body(surface, images) for surface in ("messages", "chat")]
    for body in bodies:
        body["messages"][0]["content"].append({"type": "text", "text": "w3 w4 w5"})
    _, _, raw = call(served, "POST", "/v1/messages/count_tokens", bodies[0])
    counted = json.loads(raw)["input_tokens"]
    assert counted > 300 * 60
    if limit == "the request's":
        bodies[1]["max_prompt_tokens"] = counted - 1
    else:
        monkeypatch.setattr(engine, limit, counted - 1)
    status, _, raw = call(served, "POST", "/v1/chat/completions", bodies[1])
    message = json.loads(raw)["error"]["message"]
    assert (status, f"prompt ({counted} tokens)" in message) == (400, True), raw
    assert ["tokens" in vars(b) for b in built] == [False, False]
    assert positioned == []


LIMITS = {
    "the context": {"max_context": 1000, "max_prompt_tokens": None},
    "the server's limit": {"max_context": 9000, "max_prompt_tokens": 1000},
    "an unknown context": {"max_context": None, "max_prompt_tokens": None},
}


def _refused_at_1000(served, path, images, limits, monkeypatch) -> bool:
    if not any(limits.values()):
        monkeypatch.setattr(frontend, "LONGEST_CONTEXT", 1000)
    for name, value in limits.items():
        monkeypatch.setattr(served.served.engine, name, value)
    status, _, raw = call(served, "POST", path, _body("messages", images))
    return status == 400 and "may have 1000" in json.loads(raw)["error"]["message"]


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("limits", list(LIMITS.values()), ids=list(LIMITS))
@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_no_image_is_laid_out_behind_the_one_that_is_too_many(
    served, path, limits, monkeypatch
):
    """Each size is a call of the processor."""
    calls = []
    processor = type(served.served.frontend.processor)
    whole = processor.__call__

    def counted(self, *args, **kwargs):
        calls.append(1)
        return whole(self, *args, **kwargs)

    monkeypatch.setattr(processor, "__call__", counted)
    images = [cut(saved(PILImage.new("1", (400 + i, 400)))) for i in range(100)]
    assert _refused_at_1000(served, path, images, limits, monkeypatch)
    # 49 to 64 tokens each.
    assert 1000 // 64 < len(calls) <= 1000 // 49 + 1


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("limits", list(LIMITS.values()), ids=list(LIMITS))
@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_more_images_than_a_prompt_may_have_tokens_are_not_looked_at(
    served, path, limits, monkeypatch
):
    images = [Image(b"no image at all")] * 1001
    assert _refused_at_1000(served, path, images, limits, monkeypatch)


def test_mistral_common_renders_only_images_that_fit(tekken, monkeypatch):
    """They are laid out before it renders."""
    rendered = []
    backend = type(tekken)
    render = backend.apply_chat_template
    monkeypatch.setattr(
        backend,
        "apply_chat_template",
        lambda self, *args, **kw: rendered.append(1) or render(self, *args, **kw),
    )
    # A row of two patches and its end, or the end of the image, twice.
    images = [saved(PILImage.new("1", (20, 20)))] * 50
    with pytest.raises(ContextTooLong):
        _request(_tekken_front(tekken), images, max_context=299)
    assert rendered == []
    built = _tekken_front(tekken).build(ask(50), images, {}, 300)
    assert sum(map(len, built.pieces[1::2])) == 300


@pytest.mark.parametrize("surface", list(SURFACES))
def test_an_image_that_fits_and_cannot_be_decoded_is_the_client_s_400(
    surface, monkeypatch
):
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    with pytest.raises(Exception, match="refused: not a readable image") as refused:
        _request(front, [cut(saved(picture(300, 300)))], surface)
    assert refused.type is ApiError and refused.value.status == 400


@pytest.mark.parametrize(
    ("family", "medium"),
    [
        ("qwen3_vl", "video"),
        ("muse_glimmer", "video"),
        ("gemma4", "video"),
        ("gemma4", "audio"),
        ("gemma4_unified", "video"),
        ("gemma4_unified", "audio"),
    ],
)
def test_a_placeholder_of_another_medium_beside_an_image_is_the_client_s_400(
    family, medium, monkeypatch
):
    """The model would read a video or a sound that is not there."""
    front = _front(family)
    assert getattr(front.processor, f"{medium}_token")
    # A word stands for the family's own.
    monkeypatch.setattr(front.processor, f"{medium}_token", "w9")
    turn = ask(1)
    turn[0]["content"][0]["text"] = "w3 w9 w5"
    with pytest.raises(ValueError, match=f"the placeholder of {medium} input"):
        front.build(turn, [saved(picture(100, 100))], {})


# Where the placeholder is a control token of the tokenizers here.
IN_THE_VOCABULARY = [
    ("qwen3_vl", "video"),
    ("muse_glimmer", "video"),
    ("gemma4", "audio"),
    ("gemma4_unified", "audio"),
]


@pytest.mark.parametrize(("family", "medium"), IN_THE_VOCABULARY)
def test_a_placeholder_of_another_medium_counts_only_from_the_template(family, medium):
    front = _front(family)
    token = getattr(front.processor, f"{medium}_token")
    token_id = front.processor.tokenizer.get_added_vocab()[token]
    turn, images = ask(1), [saved(picture(100, 100))]
    turn[0]["content"][0]["text"] = f"w3 {token} w5"
    tokens = front.build(turn, images, {}).tokens
    assert token_id not in tokens and {3, 5} <= set(tokens)

    turn[0]["content"][0]["text"] = "w3 w5"
    image = f"{front.processor.image_token} {token}"
    front.chat_template = TEMPLATE.replace("IMAGE", image)
    with pytest.raises(ValueError, match=f"the placeholder of {medium} input"):
        front.build(turn, images, {})


def test_the_images_of_a_request_are_prepared_one_at_a_time(monkeypatch):
    """The decoded pixels and the tensors made of them are most of what a
    request holds; no call of the processor or the tower has two images'."""
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    prepared = []
    processor = type(front.processor.image_processor)
    whole = processor.preprocess

    def preprocess(self, images, **kwargs):
        flat = images if isinstance(images, list) else [images]
        prepared.append(sum(isinstance(i, PILImage.Image) for i in flat))
        return whole(self, images, **kwargs)

    monkeypatch.setattr(processor, "preprocess", preprocess)
    images = [saved(picture(200 + 40 * i, 300, i)) for i in range(4)]
    gen = _request(front, images)
    assert [s.digest for s in gen.spans] == [i.digest for i in images]
    assert max(prepared) == 1 and sum(prepared) == 4


def _steps(front, monkeypatch) -> list:
    """What `front` does from here on: "prepare" an image, ("start", n) the GPU on
    the features of n images, ("wait", n) for those of n."""
    steps = []

    def watched(name, whole):
        def step(*arrays):
            shapes = [a.shape for _, a in tree_flatten(list(arrays))]
            steps.append((name, sum(len(s) == 2 and s[1] == 32 for s in shapes)))
            return whole(*arrays)

        return step

    pixels = front._pixels
    monkeypatch.setattr(
        front, "_pixels", lambda image: steps.append("prepare") or pixels(image)
    )
    monkeypatch.setattr(mx, "async_eval", watched("start", mx.async_eval))
    monkeypatch.setattr(mx, "eval", watched("wait", mx.eval))
    return steps


@pytest.mark.parametrize(
    ("most", "groups"), [(200, [3, 2]), (192, [3, 2]), (191, [2, 2, 1]), (10, [1] * 5)]
)
def test_an_image_is_started_before_the_next_one_is_prepared(most, groups, monkeypatch):
    """As many are on their way at once as have `most` tokens, here of 64 each; an
    image with more goes alone."""
    monkeypatch.setattr(frontend, "MAX_GROUP_TOKENS", most, raising=False)
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    images = [saved(picture(900, 900, seed)) for seed in range(5)]
    built = front.build(ask(5), images, {})
    steps = _steps(front, monkeypatch)
    spans = front.encode(built)
    want = []
    for n in groups:
        want += ["prepare", ("start", 1)] * n + [("wait", n)]
    assert (steps, len(spans)) == (want, 5)


def test_an_image_in_the_feature_cache_is_in_no_group(monkeypatch):
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    one, two, three = [saved(picture(900, 900, seed)) for seed in range(3)]
    front.encode(front.build(ask(1), [two], {}))
    images = [one, two, three, one]
    built = front.build(ask(4), images, {})
    steps = _steps(front, monkeypatch)
    spans = front.encode(built)
    assert [s.digest for s in spans] == [i.digest for i in images]
    assert (steps[-1], front.images_encoded) == (("wait", 2), 3)
    cache = front.cache.describe()
    assert (cache["hits"], cache["misses"]) == (1, 3)


def test_a_group_that_ends_early_is_waited_for_and_not_kept(monkeypatch):
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    images = [saved(picture(900, 900, seed)) for seed in range(3)]
    built = front.build(ask(3), images, {})
    asked = []

    def proceed():
        asked.append(1)
        if len(asked) == 2:
            raise ConnectionResetError("client went away")

    steps = _steps(front, monkeypatch)
    with pytest.raises(ConnectionResetError):
        front.encode(built, proceed)
    assert steps == ["prepare", ("start", 1), ("wait", 1)]
    assert (front.cache.describe()["entries"], front.images_encoded) == (0, 0)
    # Nothing holds the next request up.
    built = front.build(ask(3), images, {})
    assert len(front.encode(built)) == 3 and front.images_encoded == 3


def test_a_group_goes_on_behind_an_image_that_cannot_be_decoded(monkeypatch):
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    images = [saved(picture(900, 900, seed)) for seed in range(3)]
    images[1] = cut(images[1])
    built = front.build(ask(3), images, {})
    # In a tool result; the format here writes it as it writes one of the user.
    built.by_user = frozenset()
    steps = _steps(front, monkeypatch)
    with pytest.raises(UnreadableImages):
        front.encode(built)
    assert steps == ["prepare", ("start", 1), "prepare", *steps[:2], ("wait", 2)]
    assert (front.cache.describe()["entries"], front.images_encoded) == (2, 2)


def test_what_goes_into_the_tower_is_let_go_before_the_next_image(monkeypatch):
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    built = front.build(ask(3), [saved(picture(900, 900, i)) for i in range(3)], {})

    class Pixels:
        pass

    alive, pixels = weakref.WeakSet(), front._pixels
    most = []

    def prepared(image):
        most.append(len(alive))
        _, grids = pixels(image)
        given = Pixels()
        alive.add(given)
        return given, grids

    monkeypatch.setattr(front, "_pixels", prepared)
    assert len(front.encode(built)) == 3 and most == [0, 0, 0]


def _failing(front, monkeypatch, nth, then=lambda: None) -> list:
    """The GPU fails with the features of the nth image; `then` is what the tower does
    for each one behind it. The list has an entry for each image in the tower."""
    calls, early = [], []
    start, wait = mx.async_eval, mx.eval

    def started(*arrays):
        # A quick failure comes out here; a wait reports it, as it does a slow one.
        try:
            start(*arrays)
        except RuntimeError as e:
            early.append(e)

    def waited(*arrays):
        if early:
            raise early.pop()
        wait(*arrays)

    monkeypatch.setattr(mx, "async_eval", started)
    monkeypatch.setattr(mx, "eval", waited)

    def encode(pixels, grids):
        calls.append(1)
        features = mx.ones((int(np.prod(grids.tolist())) // 4, 32))
        if len(calls) == nth:
            features = features * mx.linalg.inv(mx.zeros((4, 4))).sum()
        elif len(calls) > nth:
            then()
        return [Encoded(features)]

    monkeypatch.setattr(front.tower, "encode", encode)
    return calls


@pytest.mark.parametrize(
    ("met", "nth"),
    [
        ("by the next image", 1),
        ("at the end", 1),
        ("at the end", 2),
        ("behind a refusal", 1),
    ],
)
def test_an_image_that_fails_while_it_is_computed_is_not_kept(met, nth, monkeypatch):
    """Nor is a whole one ahead of it. MLX reports the error once, to whoever waits
    first. A tower that reads an array back for the next image is told of this one's."""
    front = _front("qwen3_vl")
    reads_back = met == "by the next image"
    then = (lambda: mx.eval(mx.ones(4).sum())) if reads_back else lambda: None
    calls = _failing(front, monkeypatch, nth, then)
    images = [saved(picture(900, 900, seed)) for seed in range(2)]
    built = front.build(ask(2), images, {})
    if met == "behind a refusal":
        built.images[1] = cut(images[1])
        built.by_user = frozenset()
    with mx.stream(mx.cpu):
        with pytest.raises(RuntimeError):
            front.encode(built)
        assert len(calls) == (1 if met == "behind a refusal" else 2)
        assert (front.cache.describe()["entries"], front.images_encoded) == (0, 0)
        (span,) = front.encode(front.build(ask(1), images[:1], {}))
        assert mx.all(span.features == 1).item()


def test_what_ended_a_group_is_told_and_not_what_came_later(monkeypatch, caplog):
    front = _front("qwen3_vl")
    calls = _failing(front, monkeypatch, 1)
    images = [saved(picture(900, 900, seed)) for seed in range(2)]
    built = front.build(ask(2), images, {})

    def proceed():
        if calls:
            raise ConnectionResetError("client went away")

    with mx.stream(mx.cpu), pytest.raises(ConnectionResetError):
        front.encode(built, proceed)
    [record] = [r for r in caplog.records if "failed too" in r.getMessage()]
    assert record.exc_info[0] is RuntimeError
    assert (front.cache.describe()["entries"], front.images_encoded) == (0, 0)


def test_the_extras_of_an_image_are_started_and_counted_with_it(monkeypatch):
    front = _front("qwen3_vl")

    def encode(pixels, grids):
        n = int(np.prod(grids.tolist())) // 4
        return [Encoded(mx.zeros((n, 32)), {1: mx.zeros((n, 32))})]

    monkeypatch.setattr(front.tower, "encode", encode)
    built = front.build(ask(1), [saved(picture(900, 900))], {})
    steps = _steps(front, monkeypatch)
    (span,) = front.encode(built)
    assert steps == ["prepare", ("start", 2), ("wait", 2)]
    size = span.features.nbytes + span.extras[1].nbytes
    assert front.cache.describe()["bytes"] == size


def test_requests_at_once_have_one_image_between_them(monkeypatch):
    """From before it is decoded until the tower has it."""
    front = _front("qwen3_vl")
    inside, most = [], []
    decode = frontend.decode_image

    def counted(*args, **kwargs):
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.02)
        return decode(*args, **kwargs)

    def during():
        time.sleep(0.02)
        inside.pop()

    monkeypatch.setattr(frontend, "decode_image", counted)
    _features(front, monkeypatch, during)
    threads = [
        threading.Thread(target=_request, args=(front, [saved(picture(200, 200, i))]))
        for i in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(most) == 4 and max(most) == 1


def test_an_image_that_several_requests_bring_at_once_is_encoded_once(monkeypatch):
    front = _front("qwen3_vl")
    _features(front, monkeypatch, lambda: time.sleep(0.05))
    image = saved(picture(200, 200))
    threads = [
        threading.Thread(target=_request, args=(front, [image])) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    cache = front.cache.describe()
    assert (front.images_encoded, cache["hits"], cache["misses"]) == (1, 3, 1)


def test_a_scan_of_more_pixels_than_the_model_sees_is_scaled(monkeypatch):
    """A4 at 600 dpi, 35 megapixels: the processor's 64 tokens at most."""
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    try:
        gen = _request(front, [saved(PILImage.new("1", (4960, 7016), 1))])
    except ApiError as e:
        gen = e
    assert not isinstance(gen, ApiError), gen
    (span,) = gen.spans
    assert 32 < span.end - span.start <= 64


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
@pytest.mark.parametrize("side", [9_500, 40_000])
@pytest.mark.parametrize("kind", ["png", "webp"])
def test_a_small_file_with_too_many_pixels_is_refused_by_its_header(kind, side):
    """No pixel is decoded for it."""
    image = _png_of(side, side) if kind == "png" else _webp_of(side, side)
    with pytest.raises(ValueError, match="scale (the image|it) down"):
        frontend.image_size(image)
    with pytest.raises(ApiError, match="scale (the image|it) down") as refused:
        _request(_front("qwen3_vl"), [image])
    assert refused.value.status == 400


def _webp_with_a_chunk_of(kind, length) -> Image:
    """A header with all its fields, in a chunk that says it has `length` bytes."""
    fields = {
        b"VP8 ": b"\0\0\0\x9d\x01\x2a" + struct.pack("<HH", 100, 100),
        b"VP8L": b"\x2f" + (99 | 99 << 14).to_bytes(4, "little"),
        b"VP8X": b"\0" * 4 + (99).to_bytes(3, "little") * 2,
    }[kind]
    data = _webp(kind, fields + b"\0" * 20).data
    return Image(data[:16] + struct.pack("<I", length) + data[20:])


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize(
    "image",
    [
        lambda: _scans(frontend.MAX_JPEG_SCANS + 1),
        lambda: _webp_with_a_chunk_of(b"VP8 ", 9),
        lambda: _webp_with_a_chunk_of(b"VP8L", 4),
        lambda: _webp_with_a_chunk_of(b"VP8X", 9),
    ],
    ids=["jpeg with too many scans", "vp8", "vp8l", "vp8x"],
)
def test_a_count_refuses_an_image_whose_header_a_request_refuses(served, image):
    body = _body("messages", [image()])
    paths = ("/v1/messages", "/v1/messages/count_tokens")
    assert [call(served, "POST", path, body)[0] for path in paths] == [400, 400]


@pytest.mark.parametrize("kind", [b"VP8 ", b"VP8L", b"VP8X"])
def test_the_header_of_a_webp_is_enough_for_its_size(kind):
    assert frontend.image_size(_webp_with_a_chunk_of(kind, 30)) == (100, 100)


def _png_of(width, height) -> Image:
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    out = b"\x89PNG\r\n\x1a\n"
    for kind, body in ((b"IHDR", header), (b"IDAT", b"\0" * 300)):
        crc = zlib.crc32(kind + body)
        out += struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)
    return Image(out)


def _webp(kind, body) -> Image:
    chunk = kind + struct.pack("<I", len(body)) + body
    return Image(b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk)


def _webp_of(width, height) -> Image:
    sides = [(side - 1).to_bytes(3, "little") for side in (width, height)]
    return _webp(b"VP8X", b"\0" * 4 + b"".join(sides))


def _without_pixels() -> dict[str, Image]:
    """Files whose header names no width or no height."""
    gif = bytearray(saved(picture(8, 8, mode="P"), "GIF").data)
    frame = gif.index(b"\x2c\0\0\0\0\x08\0\x08\0")
    gif[8:10] = gif[frame + 7 : frame + 9] = b"\0\0"
    jpeg = bytearray(saved(picture(8, 8), "JPEG").data)
    start = jpeg.index(b"\xff\xc0")
    jpeg[start + 5 : start + 7] = b"\0\0"
    vp8 = b"\0\0\0\x9d\x01\x2a"
    return {
        "png": _png_of(100, 0),
        "gif": Image(bytes(gif)),
        "jpeg": Image(bytes(jpeg)),
        "webp, no height": _webp(b"VP8 ", vp8 + struct.pack("<HH", 100, 0)),
        "webp, no width": _webp(b"VP8 ", vp8 + struct.pack("<HH", 0, 100)),
    }


@pytest.mark.parametrize("renders", ["processor", "mistral-common"])
@pytest.mark.parametrize("kind", list(_without_pixels()))
def test_an_image_without_pixels_is_the_client_s_400(kind, renders, tekken):
    front = _front("qwen3_vl")
    if renders == "mistral-common":
        front = _tekken_front(tekken)
    try:
        outcome = len(chat.build_prompt(StubTokenizer(), _asked(kind), front))
    except Exception as e:  # noqa: BLE001 - its type is what is asked
        outcome = (type(e), getattr(e, "status", None))
    assert outcome == (ApiError, 400)


def _asked(kind):
    return chat.parse_chat_request(
        _body("chat", [_without_pixels()[kind]]), "m", vision=True
    )


@pytest.mark.filterwarnings("ignore:Tag data larger than file")
def test_the_metadata_of_an_image_takes_no_more_memory_than_its_file():
    """As Pillow reads it from 13.0 on."""
    n, shared = 300, b"x" * 100_000
    at = 8 + 2 + 12 * n + 4
    entries = [struct.pack(">HHLL", 1 + i, 7, len(shared), at) for i in range(n)]
    directory = struct.pack(">H", n) + b"".join(entries) + b"\0" * 4
    exif = b"MM\0*" + struct.pack(">L", 8) + directory + shared
    image = png_with(picture(60, 40), ahead=[(b"eXIf", exif)])
    # What the first image of all imports is not measured.
    frontend.image_size(saved(picture(60, 40), exif=turned(6)))
    tracemalloc.start()
    try:
        assert frontend.image_size(image) == (40, 60)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 10 * len(image.data)


ACCEPTED = {
    "png": saved(picture(80, 60)),
    "jpeg": saved(picture(80, 60), "JPEG"),
    "gif": saved(picture(80, 60, mode="P"), "GIF"),
    "webp": saved(picture(80, 60), "WEBP"),
    # What some phones write: a JPEG with a second picture behind the first.
    "mpo": saved(
        picture(80, 60), "MPO", save_all=True, append_images=[picture(80, 60, 1)]
    ),
}
REFUSED = {
    **{
        fmt.lower(): saved(picture(80, 60), fmt)
        for fmt in ("BMP", "TIFF", "PPM", "ICO", "TGA", "EPS")
    },
    "text": Image(b"no image at all"),
    # Too short for the size that stands in it.
    "webp": Image(b"RIFF\x0d\0\0\0WEBPVP8L\x01\0\0\0\x2f"),
    "webp, lossy": Image(b"RIFF\x12\0\0\0WEBPVP8 \x06\0\0\0\0\0\0\x9d\x01\x2a"),
}


@pytest.mark.parametrize("surface", list(SURFACES))
@pytest.mark.parametrize("claimed", ["image/png", "image/bmp", "text/plain"])
@pytest.mark.parametrize(
    "kind", [*((True, k) for k in ACCEPTED), *((False, k) for k in REFUSED)], ids=str
)
def test_an_image_is_taken_by_its_content_and_only_in_four_formats(
    surface, claimed, kind, monkeypatch
):
    """Whatever the client calls it, and no other program reads it."""
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    started = []
    monkeypatch.setattr(
        EpsImagePlugin,
        "Ghostscript",
        lambda *args, **kwargs: started.append(args) or picture(80, 60).im,
    )
    is_taken, name = kind
    image = (ACCEPTED if is_taken else REFUSED)[name]
    try:
        outcome = len(_request(front, [image], surface, claimed).spans)
    except ApiError as e:
        outcome = (e.status, "not a readable PNG, JPEG, GIF or WebP image" in str(e))
    assert (outcome, started) == (1 if is_taken else (400, True), [])


def test_a_prompt_with_images_leaves_the_tokenizer_s_padding_alone(monkeypatch):
    """Gemma's processor pads by default. A tokenizer whose padding changes
    while another request encodes raises on tokenizers 0.22."""
    from transformers import PreTrainedTokenizerFast
    from transformers.utils import PaddingStrategy

    front = _front("gemma4")
    whole = PreTrainedTokenizerFast.set_truncation_and_padding
    asked = set()

    def set_padding(self, padding_strategy, *args, **kwargs):
        asked.add(padding_strategy)
        return whole(self, padding_strategy, *args, **kwargs)

    monkeypatch.setattr(
        PreTrainedTokenizerFast, "set_truncation_and_padding", set_padding
    )
    front.build(ask(1), [saved(picture(80, 60))], {})
    assert asked == {PaddingStrategy.DO_NOT_PAD}


METADATA = {
    "none": lambda pil, o: saved(pil),
    "jpeg": lambda pil, o: saved(pil, "JPEG", exif=turned(o)),
    "jpeg, ahead of a scan": lambda pil, o: jpeg_with(pil, o, "scan"),
    "jpeg, behind its end": lambda pil, o: jpeg_with(pil, o, "end"),
    # Behind the pixels in the file, which the WebP library reads as a whole.
    "webp": lambda pil, o: saved(pil, "WEBP", exif=turned(o)),
    "webp, xmp": lambda pil, o: saved(pil, "WEBP", xmp=xmp_chunk(o)[1][22:]),
    "webp, lossless": lambda pil, o: saved(pil, "WEBP", lossless=True),
    "webp, without metadata": lambda pil, o: saved(pil, "WEBP"),
    "webp, animated": lambda pil, o: saved(
        pil, "WEBP", exif=turned(o), lossless=True, **_two_frames()
    ),
    "webp, exif that its header does not name": lambda pil, o: _unnamed_exif(pil, o),
    "webp, exif behind a chunk of odd length": lambda pil, o: _behind_odd(pil, o),
    "webp, exif behind its end": lambda pil, o: _behind_its_end(pil, o),
    "gif": lambda pil, o: saved(pil, "GIF"),
    "png": lambda pil, o: saved(pil, exif=turned(o)),
    "png, exif behind": lambda pil, o: png_with(pil, behind=[exif_chunk(o)]),
    "png, xmp behind": lambda pil, o: png_with(pil, behind=[xmp_chunk(o)]),
    "png, profile behind": lambda pil, o: png_with(pil, behind=[raw_profile_chunk(o)]),
    "png, one ahead and another behind": lambda pil, o: png_with(
        pil, [exif_chunk(9 - o)], [exif_chunk(o)]
    ),
    "png, exif ahead without one, xmp behind": lambda pil, o: png_with(
        pil, [(b"eXIf", _camera_only())], [xmp_chunk(o)]
    ),
    "png, plain profile behind": lambda pil, o: png_with(
        pil, behind=[plain_profile_chunk(o)]
    ),
    "png, exif after its end": lambda pil, o: png_with(pil, after=[exif_chunk(o)]),
    "png, animated": lambda pil, o: saved(pil, exif=turned(o), **_two_frames()),
    "png, animated, exif behind the next frame": lambda pil, o: png_with(
        pil, behind=[exif_chunk(o)], **_two_frames()
    ),
    "png, not animated, exif behind a frame's header": lambda pil, o: png_with(
        pil, behind=[(b"fcTL", b"\0" * 26), exif_chunk(o)]
    ),
    "png, exif behind a chunk without a name": lambda pil, o: png_with(
        pil, behind=[(b"a-b!", b""), exif_chunk(o)]
    ),
}


def _unnamed_exif(pil, orientation) -> Image:
    data = bytearray(saved(pil, "WEBP", exif=turned(orientation)).data)
    assert data[12:16] == b"VP8X" and data[20] & 0x08
    data[20] &= ~0x08
    return Image(bytes(data))


def _behind_odd(pil, orientation) -> Image:
    data = saved(pil, "WEBP", exif=turned(orientation)).data
    at = data.rindex(b"EXIF")
    data = data[:at] + b"abcd" + struct.pack("<I", 1) + b"x\0" + data[at:]
    return Image(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])


def _behind_its_end(pil, orientation) -> Image:
    """Its header names metadata, which stands behind the end the file names."""
    data = saved(pil, "WEBP", exif=turned(orientation)).data
    at = data.rindex(b"EXIF")
    return Image(data[:4] + struct.pack("<I", at - 8) + data[8:])


def _two_frames() -> dict:
    return {"save_all": True, "append_images": [picture(60, 40, 1)]}


def _camera_only() -> bytes:
    exif = PILImage.Exif()
    exif[ExifTags.Base.Make] = "maker"
    return exif.tobytes().removeprefix(b"Exif\0\0")


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
@pytest.mark.parametrize("where", list(METADATA))
def test_the_size_in_the_header_is_the_decoded_image_s(orientation, where, monkeypatch):
    """Wherever the orientation stands, and of two the one that Pillow takes. The
    prompt gets its size without a pixel decoded."""
    image = METADATA[where](picture(60, 40), orientation)
    decoded = []
    for cls in (ImageFile.ImageFile, WebPImagePlugin.WebPImageFile):
        load = cls.load

        def spy(self, load=load):
            decoded.append(type(self).__name__)
            return load(self)

        monkeypatch.setattr(cls, "load", spy)
    library = WebPImagePlugin._webp
    decoder = library.WebPAnimDecoder
    # It has two buffers of the picture's size from the start.
    monkeypatch.setattr(
        library,
        "WebPAnimDecoder",
        lambda data: decoded.append("WebP decoder") or decoder(data),
    )
    size = frontend.image_size(image)
    assert decoded == []
    reference = ImageOps.exif_transpose(PILImage.open(io.BytesIO(image.data)))
    assert size == (reference.height, reference.width)
    shown = frontend.decode_image(image)
    assert shown.size == ImageOps.exif_transpose(shown).size == reference.size


def test_an_image_that_decodes_to_another_size_than_the_prompt_has_is_refused(
    monkeypatch,
):
    """The prompt's tokens and positions are those of the size in the header; no
    file is known that decodes to another one, so the header is made to lie."""
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    size = frontend.image_size
    monkeypatch.setattr(frontend, "image_size", lambda image: size(image)[::-1])
    try:
        outcome = len(_request(front, [saved(picture(300, 100))]).spans)
    except ApiError as e:
        outcome = (e.status, "decodes to another size" in str(e))
    assert outcome == (400, True)


@pytest.mark.parametrize("more", [(-1, 0), (0, 1), (1, -1)])
def test_a_tower_with_other_features_than_an_image_has_tokens_is_an_error(more):
    """The layout and the tower disagree: the server's fault, whatever the image,
    and also when the sum over the images is right."""
    front = _front("qwen3_vl")
    built = front.build(ask(2), [saved(picture(100, 100, s)) for s in (0, 1)], {})
    n = built.tokens.count(front.tower.image_token_id) // 2
    front.tower.counts = [n + difference for difference in more]
    with pytest.raises(Exception, match=f"holds {n} image tokens for the") as exc:
        front.encode(built)
    assert exc.type is RuntimeError
    # The next request does not get them from the cache.
    assert front.cache.describe()["entries"] == 0
    front.tower.counts = [n, n]
    assert [len(span.features) for span in front.encode(built)] == [n, n]


def test_extras_with_other_rows_than_an_image_has_tokens_are_an_error(monkeypatch):
    front = _front("qwen3_vl")
    built = front.build(ask(1), [GOOD], {})
    n = built.tokens.count(front.tower.image_token_id)
    short = Encoded(mx.zeros((n, 32)), {1: mx.zeros((n - 1, 32))})
    monkeypatch.setattr(front.tower, "encode", lambda *inputs: [short])
    with pytest.raises(RuntimeError, match=f"holds {n} image tokens for the"):
        front.encode(built)
    assert front.cache.describe()["entries"] == 0


def _scans(n, preview=b"", behind=b"", coding=0xC2, fmt="JPEG", **options) -> Image:
    """A JPEG, the first one of an MPO, with its last scan written until it has
    `n`; `coding` is the marker that names how the pixels are coded."""
    pil = picture(200, 100, mode="L")
    data = saved(pil, fmt, progressive=True, **options).data
    data = data.replace(b"\xff\xc2", bytes([0xFF, coding]), 1)
    end = data.index(b"\xff\xd9")
    last = data.rindex(b"\xff\xda", 0, end)
    more = data[last:end] * (n - data.count(b"\xff\xda", 0, end))
    comment = b"\xff\xfe" + struct.pack(">H", len(preview) + 2) + preview
    image = Image(data[:2] + comment + data[2:end] + more + data[end:] + behind)
    assert PILImage.open(io.BytesIO(image.data)).format == fmt
    return image


def _hidden_scans(n) -> Image:
    """A JPEG with `n` more scans inside a segment."""
    data = _scans(6).data
    first = data.index(b"\xff\xda")
    header = data[first : first + 10]
    hidden = b"\xff\xda\0\x08\1\1\0\0\0\0" * n
    segment = b"\xff\x02" + struct.pack(">H", len(hidden) + 2) + hidden
    restart = b"\xff\xdd\0\4\0\1"
    return Image(data[:first] + restart + header + segment + b"\xff\xd9")


def _with_a_gap(image: Image) -> Image:
    """The second segment does not begin where the first one ends."""
    at = 4 + int.from_bytes(image.data[4:6])
    return Image(image.data[:at] + b"\0" + image.data[at:])


SLOW = frontend.MAX_SLOW_JPEG_SCANS
FILM = b"\0\0" + b"\xff\xda\0\x02" * 200
# A PNG has the pixels of a palette as they are.
ALIKE = PILImage.frombytes("P", (100, 100), b"\xff\xda" * 5000)
ALIKE.putpalette(bytes(range(256)) * 3)
TWO_PICTURES = {
    "fmt": "MPO",
    "save_all": True,
    "append_images": [picture(200, 100, 1, "L")],
}


@pytest.mark.parametrize(
    ("image", "is_taken"),
    [
        (_scans(6), True),
        (_scans(frontend.MAX_JPEG_SCANS), True),
        (_scans(frontend.MAX_JPEG_SCANS + 1), False),
        (_scans(2000), False),
        (_hidden_scans(200), False),
        (_scans(SLOW, coding=0xCA), True),
        (_scans(SLOW + 1, coding=0xCA), False),
        (_scans(SLOW + 1, coding=0xC3), False),
        (_with_a_gap(_scans(SLOW)), True),
        (_with_a_gap(_scans(SLOW + 1)), False),
        # The bytes of a scan's marker in the metadata, and in a film behind the
        # end; and those of a slow coding.
        (_scans(frontend.MAX_JPEG_SCANS, preview=b"\xff\xca" + FILM), True),
        (_scans(frontend.MAX_JPEG_SCANS + 1, preview=b"\xff\xca" + FILM), False),
        (_scans(6, behind=FILM), True),
        (_scans(6, behind=b"\xff\xca" + FILM), True),
        (_scans(2000, preview=b"\xff\xd9"), False),
        # Another format may have them in its pixels as often as it likes.
        (saved(ALIKE, compress_level=0), True),
        # Two pictures in one file, as some phones write them.
        (_scans(6, **TWO_PICTURES), True),
        (_scans(frontend.MAX_JPEG_SCANS + 1, **TWO_PICTURES), False),
    ],
    ids=[
        "6",
        "most",
        "one more",
        "2000",
        "hidden",
        "most of the slow",
        "one more of the slow",
        "one more of a lossless",
        "a gap, most",
        "a gap, one more",
        "metadata, most",
        "metadata, one more",
        "film",
        "film with a slow marker",
        "end in a comment",
        "png",
        "two pictures",
        "one more in the first of two",
    ],
)
@pytest.mark.parametrize("surface", list(SURFACES))
def test_a_jpeg_of_very_many_scans_is_refused(surface, image, is_taken, monkeypatch):
    """On every API, and an ordinary file is taken."""
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    try:
        outcome = len(_request(front, [image], surface).spans)
    except ApiError as e:
        outcome = (e.status, "scans; save the image again" in str(e))
    assert outcome == (1 if is_taken else (400, True))


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_no_further_image_is_encoded_for_a_client_that_went_away(
    served, monkeypatch, caplog
):
    front = served.served.frontend
    in_tower, is_closed, given = threading.Event(), threading.Event(), []

    def during():
        given.append(1)
        in_tower.set()
        is_closed.wait(10)

    _features(front, monkeypatch, during)
    images = [saved(picture(100, 100, seed)) for seed in range(4)]
    with caplog.at_level("INFO", logger="mlx_beam.server"):
        with socket.create_connection(("127.0.0.1", served.server_port)) as client:
            client.sendall(_raw(_body("chat", images)))
            assert in_tower.wait(10)
        is_closed.set()
        _until(lambda: "client went away" in caplog.text or front.images_encoded == 4)
    assert given == [1]


class Format:
    """A format the engine encodes itself, as Qwen4's: 2, then a word's id or
    the three ids of an image, then the generation prompt."""

    has_thinking = False
    start, pad, end = 61, 62, 63

    def encode_with_images(self, messages, add_generation_prompt=True, **kwargs):
        ids = [2]
        for part in messages[0]["content"]:
            is_image = part["type"] == "image"
            ids += [self.start, self.pad, self.end] if is_image else [3]
        return ids + [7] * add_generation_prompt

    def image_order(self, messages, **kwargs):
        parts = messages[0]["content"]
        return list(range(sum(part["type"] == "image" for part in parts)))


def _native_front():
    marks = {
        "vision_start_token_id": Format.start,
        "image_token_id": Format.pad,
        "vision_end_token_id": Format.end,
    }
    native = NativePrompt(Format(), qwen3_vl().image_processor, marks)
    tower = CountingTower(Format.pad)
    return VisionFrontend(None, tower, "qwen3_vl", native=native)


FRONTS = [*PROCESSORS, "the engine's own format", "mistral-common"]


@pytest.fixture
def front(request):
    if request.param == "mistral-common":
        return _tekken_front(request.getfixturevalue("tekken"))
    if request.param == "the engine's own format":
        return _native_front()
    return _front(request.param)


def _reference(front, page) -> tuple[list[int], np.ndarray]:
    """The prompt and the pixels that the reference gives an RGB picture."""
    from mistral_common.protocol.instruct.chunk import ImageChunk

    tokens = front.build(ask(1), [saved(page)], {}).tokens
    if front.renderer is not None:
        pixels = image_encoder(front.renderer)(ImageChunk(image=page)).image
        return tokens, pixels.transpose(1, 2, 0)
    processor = front.processor or front.image_processor
    whole = processor(images=[page], return_tensors="np")
    inputs = families.module_for(front.family).pixel_inputs(whole)
    return tokens, _per_image(front.family, inputs)[0]


def _seen(front, image) -> tuple[list[int], np.ndarray]:
    """The prompt and the pixels that the tower gets for an image."""
    built = front.build(ask(1), [image], {})
    front.tower.counts = [built.tokens.count(front.tower.image_token_id)]
    front.encode(built)
    return built.tokens, _per_image(front.family, front.tower.given.pop())[0]


def _ink() -> PILImage.Image:
    """A line of text, 255 where it is written: what a page shows in black."""
    ink = PILImage.new("L", (40, 14))
    ImageDraw.Draw(ink).text((2, 1), "seen", fill=255)
    ink = ink.point(lambda v: 255 * (v > 127))
    assert ink.getextrema() == (0, 255)
    return ink.resize((160, 56), PILImage.Resampling.NEAREST)


def _black(mode, ink) -> PILImage.Image:
    """The text as nothing but its transparency: the colour is black throughout,
    under the text and where nothing is."""
    black = PILImage.new(mode.removesuffix("A"), ink.size)
    black.putalpha(ink)
    return black


def _two_blacks(ink, second=(0, 0, 0)) -> PILImage.Image:
    """Colour 0 for the ground, 1 for the text."""
    pil = ink.point(lambda v: v // 255).convert("L")
    pil = PILImage.frombytes("P", ink.size, pil.tobytes())
    pil.putpalette([*(0, 0, 0), *second])
    return pil


def _keyed(ink, mode, ground) -> PILImage.Image:
    """Black text on an almost black ground, which the file calls transparent."""
    return PILImage.composite(
        PILImage.new(mode, ink.size), PILImage.new(mode, ink.size, ground), ink
    )


def _coded(values, depth, key, orientation=1) -> Image:
    """A PNG in grey (h, w) or RGB (h, w, 3) of any depth with a key color.
    Pillow writes few of them."""
    is_rgb = values.ndim == 3
    bits = values[..., None] >> np.arange(depth)[::-1] & 1
    rows = np.packbits(bits.reshape(len(values), -1).astype(np.uint8), axis=1)
    height, width = values.shape[:2]
    header = struct.pack(">IIBBBBB", width, height, depth, 2 * is_rgb, 0, 0, 0)
    pixels = zlib.compress(b"".join(b"\0" + row.tobytes() for row in rows))
    return Image(
        b"\x89PNG\r\n\x1a\n"
        + written(
            (b"IHDR", header),
            (b"tRNS", struct.pack(f">{len(key)}H", *key)),
            exif_chunk(orientation),
            (b"IDAT", pixels),
            (b"IEND", b""),
        )
    )


def _coded_text(ink, depth, *key) -> Image:
    """Text of the value 0 on a ground of the key color."""
    is_text = np.array(ink)[..., None] > 0
    values = np.where(is_text, 0, key)
    return _coded(values if len(key) == 3 else values[..., 0], depth, key)


TRANSPARENT = {
    "png, RGBA": lambda ink: saved(_black("RGBA", ink)),
    "png, LA": lambda ink: saved(_black("LA", ink)),
    "png, palette": lambda ink: saved(_two_blacks(ink), transparency=0),
    "png, RGB with a key": lambda ink: saved(
        _keyed(ink, "RGB", (0, 1, 0)), transparency=(0, 1, 0)
    ),
    "png, grey with a key": lambda ink: saved(_keyed(ink, "L", 1), transparency=1),
    "png, 2-bit grey with a key": lambda ink: _coded_text(ink, 2, 1),
    "png, 4-bit grey with a key": lambda ink: _coded_text(ink, 4, 9),
    "png, 16-bit RGB with a key": lambda ink: _coded_text(ink, 16, *[0x100] * 3),
    # The text differs from the ground in the lower byte of a value only.
    "png, 16-bit RGB close to its key": lambda ink: _coded_text(ink, 16, 0, 0, 1),
    "gif": lambda ink: saved(_two_blacks(ink), "GIF", transparency=0, optimize=False),
    "webp": lambda ink: saved(_black("RGBA", ink), "WEBP", lossless=True, exact=True),
}


@pytest.mark.parametrize("kind", list(TRANSPARENT))
@pytest.mark.parametrize("front", FRONTS, indirect=True)
def test_text_on_a_transparent_ground_is_read_as_on_white(front, kind):
    """A person sees black text on a white page. What the file has under the
    transparency is black too: on that ground nothing could be read."""
    ink = _ink()
    page = ImageOps.invert(ink).convert("RGB")
    tokens, pixels = _seen(front, TRANSPARENT[kind](ink))
    want_tokens, want = _reference(front, page)
    assert tokens == want_tokens
    assert np.array_equal(pixels, want)


def _mixed_by_mistral_common(pil) -> np.ndarray:
    from mistral_common.tokens.tokenizers.image import _convert_to_rgb

    return np.array(_convert_to_rgb(pil))


def _mixed_by_transformers(pil) -> np.ndarray:
    from transformers.image_transforms import convert_to_rgb

    if np.array(convert_to_rgb(PILImage.new("RGBA", (1, 1)))).max() == 0:
        pytest.skip("this version of transformers drops the transparency")
    return np.array(convert_to_rgb(pil))


@pytest.mark.parametrize("mixed", [_mixed_by_mistral_common, _mixed_by_transformers])
def test_a_half_transparent_image_is_mixed_with_white_as_the_references_do(mixed):
    """Every grey under every transparency."""
    grey, alpha = np.meshgrid(np.arange(256), np.arange(256))
    pil = PILImage.fromarray(np.stack([grey, grey, grey, alpha], -1).astype(np.uint8))
    ours = np.array(frontend.decode_image(saved(pil)))
    assert np.array_equal(ours, mixed(pil))
    exact = (grey * alpha + 255 * (255 - alpha)) / 255
    assert np.array_equal(ours[..., 0], np.rint(exact))


@pytest.mark.parametrize(
    ("depth", "channels"), [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (8, 3), (16, 3)]
)
def test_the_key_color_of_a_png_is_white_and_no_other(depth, channels):
    """The PNG specification: a pixel is transparent when all its values are
    those of the key, at the depth of the file. The file lies on its side."""
    most = 2**depth - 1
    rs = np.random.RandomState(depth)
    for key in {0, 1, most // 3, most - 1, most}:
        values = rs.randint(0, most + 1, (12, 16, channels))
        values[2, :9] = key
        # Those next to it, and those with one of its two bytes.
        values[4, :9] = min(key + 1, most)
        values[6, :9], values[8, :9] = key & 0xFF00, key & 0xFF
        shown = values >> 8 if depth == 16 else values * (255 // most)
        shown = np.where((values == key).all(-1, keepdims=True), 255, shown)
        shown = np.rot90(np.broadcast_to(shown, (12, 16, 3)), -1)
        pixels = values if channels == 3 else values[..., 0]
        image = _coded(pixels, depth, [key] * channels, orientation=6)
        assert np.array_equal(np.array(frontend.decode_image(image)), shown), key


@pytest.mark.parametrize(
    "text", [b"a\0b", b"\0" * 20, b"IHDR" + b"\5" * 20, b"IHDR" + b"\x10" * 20]
)
@pytest.mark.parametrize(
    ("depth", "channels"), [(1, 1), (4, 1), (8, 1), (16, 1), (8, 3), (16, 3)]
)
def test_a_png_whose_header_is_not_first_has_its_key_color(depth, channels, text):
    """Pillow reads it. What stands in front was taken for the depth: the image
    failed, or its transparent parts kept their color."""
    # The key is not 0, which is the same grey in any depth.
    values = np.arange(1, 13).reshape(1, 4, 3) % 2**depth
    key = values[0, 0, :channels].tolist()
    image = _coded(values if channels == 3 else values[..., 0], depth, key)
    seen = [np.array(frontend.decode_image(i)) for i in (image, _behind(image, text))]
    assert (seen[0][0, 0] == 255).all() and np.array_equal(*seen)


def _behind(image, body, kind=b"tEXt") -> Image:
    """The PNG with another chunk ahead of its first."""
    return Image(image.data[:8] + written((kind, body)) + image.data[8:])


@pytest.mark.parametrize(("depth", "color"), [(0, 0), (4, 0), (8, 0), (16, 2)])
def test_a_png_with_two_headers_is_refused(depth, color):
    """Pillow 13.0 read the pixels by the second, 13.1 reads all by the first: a key
    of one value is then too short for the three of a color."""
    image = _coded(np.arange(4)[None] + 1, 8, [1])
    header = struct.pack(">IIBBBBB", 4, 1, depth, color, 0, 0, 0)
    with pytest.raises(frontend.Unreadable, match="2 headers|Truncated tRNS"):
        frontend.decode_image(_behind(image, header, b"IHDR"))


def test_a_png_that_ends_in_the_name_of_another_header_is_read():
    """Pillow has stopped ahead of it, at a chunk without a name."""
    image = _coded(np.arange(4)[None] + 1, 8, [1])
    pixels = image.data[: -len(written((b"IEND", b"")))]
    cut_off = Image(pixels + written((b"\0" * 4, b"")) + b"\0\0\0\rIHDR")
    seen = [np.array(frontend.decode_image(i)) for i in (image, cut_off)]
    assert np.array_equal(*seen)


def test_the_header_of_a_png_is_looked_for_up_to_its_end():
    start = b"\x89PNG\r\n\x1a\n" + written((b"tEXt", b"a\0b"))
    for data in (
        start,
        start[:-2],
        start + written((b"IEND", b""), (b"IHDR", b"0" * 13)),
    ):
        with pytest.raises(frontend.Unreadable, match="0 headers"):
            frontend._png_depth(data)


def test_an_image_with_a_row_too_long_for_pillow_is_refused_by_its_header():
    """Its decoder says that there is no memory, which is no fault of the image."""

    def wide(width):
        header = struct.pack(">IIBBBBB", width, 1, 16, 6, 0, 0, 0)
        chunks = written((b"IHDR", header), (b"IDAT", b""), (b"IEND", b""))
        return Image(b"\x89PNG\r\n\x1a\n" + chunks)

    # The decoder begins with the longest row, and misses the pixels.
    with pytest.raises(frontend.Unreadable, match="truncated"):
        frontend.decode_image(wide(33_554_424))
    for read in (frontend.image_size, frontend.decode_image):
        with pytest.raises(frontend.Unreadable, match="a row of 33554425 pixels"):
            read(wide(33_554_425))


GREYS_AND_ALPHAS = {
    "for each color": (bytes([0, 128, 255]), [[255, 128, 2, 3]]),
    # Pillow 13.1 takes those of the colors that there are.
    "for more colors than a palette has": (
        bytes([0, 128] * 200),
        [[0, 1, 2, 3], [255, 128, 255, 129]],
    ),
    "one color, behind the last": (b"\xff" * 256 + b"\0", [[0, 1, 2, 3]]),
}


@pytest.mark.parametrize("kind", list(GREYS_AND_ALPHAS))
def test_the_transparency_of_a_palette(kind):
    """The four darkest greys. Browsers show the picture without a transparency that
    is longer than a palette can be, so one such file ends no conversation."""
    alphas, shown = GREYS_AND_ALPHAS[kind]
    image = Image(
        b"\x89PNG\r\n\x1a\n"
        + written(
            (b"IHDR", struct.pack(">IIBBBBB", 4, 1, 8, 3, 0, 0, 0)),
            (b"PLTE", bytes(v for v in range(256) for _ in range(3))),
            (b"tRNS", alphas),
            (b"IDAT", zlib.compress(bytes([0, 0, 1, 2, 3]))),
            (b"IEND", b""),
        )
    )
    assert np.array(frontend.decode_image(image))[0, :, 0].tolist() in shown


@pytest.mark.parametrize("transparency", [[], [(b"tRNS", b"\0\x80")]])
def test_a_png_without_its_palette_ends_no_conversation(transparency):
    image = Image(
        b"\x89PNG\r\n\x1a\n"
        + written(
            (b"IHDR", struct.pack(">IIBBBBB", 4, 1, 8, 3, 0, 0, 0)),
            *transparency,
            (b"IDAT", zlib.compress(bytes([0, 0, 1, 2, 3]))),
            (b"IEND", b""),
        )
    )
    assert frontend.decode_image(image).size == (4, 1)


def test_an_interlaced_png_in_16_bit_has_its_key_color():
    """A row of eight pixels; the file has them in the order of the passes."""
    values = np.full((8, 3), 0x0102)
    values[3] = values[6] = 0x0101
    passes = [[0], [4], [2, 6], [1, 3, 5, 7]]
    rows = b"".join(b"\0" + values[at].astype(">u2").tobytes() for at in passes)
    image = Image(
        b"\x89PNG\r\n\x1a\n"
        + written(
            (b"IHDR", struct.pack(">IIBBBBB", 8, 1, 16, 2, 0, 0, 1)),
            (b"tRNS", struct.pack(">3H", *[0x0101] * 3)),
            (b"IDAT", zlib.compress(rows)),
            (b"IEND", b""),
        )
    )
    shown = np.array(frontend.decode_image(image))[0, :, 0].tolist()
    assert shown == [1, 1, 1, 255, 1, 1, 255, 1]


WEBPS = {
    "lossy": {},
    "lossless": {"lossless": True},
    "animated": {"save_all": True, "append_images": [picture(60, 40).rotate(180)]},
    "with a profile": {"icc_profile": b"a profile"},
}


@pytest.mark.parametrize("kind", list(WEBPS))
@pytest.mark.parametrize("front", FRONTS, indirect=True)
def test_a_webp_is_read_as_its_pixels_in_a_png(front, kind):
    """A processor reads a picture again, which Pillow does for a WebP with what it
    keeps in `info`."""
    webp = saved(picture(60, 40), "WEBP", **WEBPS[kind])
    tokens, pixels = _seen(front, webp)
    page = PILImage.open(io.BytesIO(webp.data)).convert("RGB")
    page.info.clear()
    want_tokens, want = _reference(front, page)
    assert tokens == want_tokens and np.array_equal(pixels, want)


STORED = {
    2: PILImage.Transpose.FLIP_LEFT_RIGHT,
    3: PILImage.Transpose.ROTATE_180,
    4: PILImage.Transpose.FLIP_TOP_BOTTOM,
    5: PILImage.Transpose.TRANSPOSE,
    6: PILImage.Transpose.ROTATE_90,
    7: PILImage.Transpose.TRANSVERSE,
    8: PILImage.Transpose.ROTATE_270,
}


@pytest.mark.parametrize("orientation", list(STORED))
@pytest.mark.parametrize("front", FRONTS, indirect=True)
def test_a_photo_arrives_upright(front, orientation):
    """The file has the picture as the sensor saw it and says in its EXIF how a
    person holds it."""
    photo = picture(200, 90, 2)
    image = saved(photo.transpose(STORED[orientation]), exif=turned(orientation))
    tokens, pixels = _seen(front, image)
    want_tokens, want = _reference(front, photo)
    assert tokens == want_tokens
    assert np.array_equal(pixels, want)


def _exif_with(orientation, entries) -> bytes:
    """EXIF data with the orientation and more entries of (tag, type, value)."""
    entries = [(int(ExifTags.Base.Orientation), 3, orientation), *entries]
    fields = b"".join(
        struct.pack("<HHI", tag, kind, 1) + (value % 2**32).to_bytes(4, "little")
        for tag, kind, value in entries
    )
    head = b"Exif\0\0II*\0" + struct.pack("<IH", 8, len(entries))
    return head + fields + bytes(4)


# The place in a signed number ahead of the file, which stops Pillow when it writes
# the data back; and none that can be read.
BROKEN_EXIF = {
    "gps": (_exif_with(6, [(int(ExifTags.IFD.GPSInfo), 9, -1)]), 6),
    "all of it": (b"Exif\0\0no header at all", 1),
}


@pytest.mark.parametrize("kind", list(BROKEN_EXIF))
@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
@pytest.mark.parametrize("front", FRONTS, indirect=True)
def test_a_photo_with_broken_metadata_is_read(front, fmt, kind):
    """What it says of the place or the camera is of no use here."""
    exif, orientation = BROKEN_EXIF[kind]
    lossless = {} if fmt == "PNG" else {"lossless": True}
    image = saved(picture(200, 90, 2), fmt, exif=exif, **lossless)
    photo = PILImage.open(io.BytesIO(image.data)).convert("RGB")
    photo.info.clear()
    if orientation == 6:
        photo = photo.transpose(PILImage.Transpose.ROTATE_270)
    tokens, pixels = _seen(front, image)
    want_tokens, want = _reference(front, photo)
    assert tokens == want_tokens and np.array_equal(pixels, want)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
@pytest.mark.parametrize("orientation", [1, 3, 6])
def test_a_processor_has_nothing_left_to_turn_an_image_by(fmt, orientation):
    decoded = frontend.decode_image(
        saved(picture(60, 40), fmt, exif=turned(orientation))
    )
    assert ImageOps.exif_transpose(decoded).tobytes() == decoded.tobytes()
    assert ImageOps.exif_transpose(decoded).size == decoded.size


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_a_lack_of_memory_for_the_picture_is_an_error_and_no_note(
    served, monkeypatch, caplog
):
    """The file is whole and decoded."""

    def full(pil):
        raise MemoryError()

    _features(served.served.frontend, monkeypatch)
    monkeypatch.setattr(frontend, "_on_white", full)
    body = {**_with_result("chat", _parts("chat", [GOOD])), "max_tokens": 1}
    status, _, raw = call(served, "POST", "/v1/chat/completions", body)
    assert status == 500 and b"MemoryError" in raw
    assert "a note in" not in caplog.text


@pytest.mark.parametrize("front", FRONTS, indirect=True)
def test_a_16_bit_grey_scan_keeps_its_greys(front):
    """Text of a dark grey on light grey paper, which Pillow's own conversion
    makes white throughout."""
    ink = np.array(_ink())
    scan = PILImage.fromarray(np.where(ink, 0x2000, 0xE000).astype(np.uint16))
    page = PILImage.fromarray(np.where(ink, 0x20, 0xE0).astype(np.uint8))
    _, pixels = _seen(front, saved(scan))
    assert np.array_equal(pixels, _reference(front, page.convert("RGB"))[1])
    # The paper as the file's transparent grey: white.
    clear = saved(scan, transparency=0xE000)
    page = PILImage.fromarray(np.where(ink, 0x20, 0xFF).astype(np.uint8))
    assert np.array_equal(
        _seen(front, clear)[1], _reference(front, page.convert("RGB"))[1]
    )


@pytest.mark.parametrize("kind", list(TRANSPARENT))
def test_the_processor_gets_nothing_to_decide_about_transparency(kind):
    """What transformers does with a transparent image depends on its version."""
    decoded = frontend.decode_image(TRANSPARENT[kind](_ink()))
    assert decoded.mode == "RGB" and "transparency" not in decoded.info


def _full(engine, monkeypatch):
    monkeypatch.setattr(engine, "max_queued", 0)
    monkeypatch.setitem(engine.batching, "decode_concurrency", 0)


REFUSALS = {
    "a full queue": (_full, {}, 503, "the limit is 0"),
    "a dead engine": (lambda engine, _: engine.stop(), {}, 503, "engine"),
    "a value above the vocabulary": (lambda *_: None, {"top_k": 9999}, 400, "top_k"),
}


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("why", list(REFUSALS))
def test_what_the_engine_refuses_is_refused_before_an_image_is_decoded(
    served, why, monkeypatch
):
    """The image cannot be decoded: a server that begins with it says so. Nor
    does the answer wait for the image of another request."""
    prepare, fields, status, message = REFUSALS[why]
    prepare(served.served.engine, monkeypatch)
    body = {**_body("chat", [cut(saved(picture(300, 300)))]), **fields}
    answers = []
    asking = threading.Thread(
        target=lambda: answers.append(
            call(served, "POST", "/v1/chat/completions", body)
        )
    )
    with served.served.frontend._one_group:
        asking.start()
        asking.join(10)
        assert answers
    ((got, _, raw),) = answers
    assert got == status and message in json.loads(raw)["error"]["message"], raw
    if why == "a full queue":
        assert served.served.engine.health()["rejected_queue_full"] == 1


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("why", ["a full queue", "a dead engine"])
def test_no_further_image_is_encoded_once_the_engine_has_no_place(
    served, why, monkeypatch
):
    prepare, _, status, message = REFUSALS[why]
    engine, front, given = served.served.engine, served.served.frontend, []
    _features(
        front, monkeypatch, lambda: given.append(1) or prepare(engine, monkeypatch)
    )
    images = [saved(picture(100, 100, seed)) for seed in range(3)]
    got, _, raw = call(served, "POST", "/v1/chat/completions", _body("chat", images))
    assert got == status and message in json.loads(raw)["error"]["message"], raw
    assert given == [1]


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_a_client_that_leaves_while_it_waits_for_its_turn_has_no_image_encoded(
    served, monkeypatch, caplog
):
    front = served.served.frontend
    in_tower, may_end = threading.Event(), threading.Event()

    def during():
        in_tower.set()
        may_end.wait(10)

    _features(front, monkeypatch, during)
    first = threading.Thread(target=_request, args=(front, [saved(picture(100, 100))]))
    first.start()
    assert in_tower.wait(10)
    waiting = front.cache.misses + 1
    with caplog.at_level("INFO", logger="mlx_beam.server"):
        with socket.create_connection(("127.0.0.1", served.server_port)) as client:
            client.sendall(_raw(_body("chat", [saved(picture(100, 100, 1))])))
            _until(lambda: front.cache.misses == waiting)
        may_end.set()
        first.join()
        _until(lambda: "client went away" in caplog.text or front.images_encoded == 2)
    assert front.images_encoded == 1


def _raw(body) -> bytes:
    content = json.dumps(body).encode()
    head = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        f"Content-Length: {len(content)}\r\n\r\n"
    )
    return head.encode() + content


def _until(is_reached) -> None:
    deadline = time.monotonic() + 10
    while not is_reached():
        assert time.monotonic() < deadline
        time.sleep(0.01)


NOT_OURS = "not a readable PNG, JPEG, GIF or WebP image"
# What the server cannot read, and what it says of it.
BY_HEADER = {
    "tiff": (lambda: saved(picture(60, 40), "TIFF"), NOT_OURS),
    "bmp": (lambda: saved(picture(60, 40), "BMP"), NOT_OURS),
    "too many pixels": (lambda: _png_of(9_500, 9_500), "scale the image down"),
    "too long": (lambda: saved(PILImage.new("1", (4000, 10))), "aspect ratio"),
}
BY_PIXELS = {
    "cut": (lambda: cut(saved(picture(300, 300))), "not a readable image (image file"),
}
UNREADABLE = {**BY_HEADER, **BY_PIXELS}


def _with_result(surface, parts) -> dict:
    """A turn in which a tool gives these parts of `_body`."""
    if surface == "responses":
        asked = {"type": "function_call", "call_id": "c", "name": "f"}
        asked["arguments"] = "{}"
        result = {"type": "function_call_output", "call_id": "c", "output": parts}
        return {"input": [{"role": "user", "content": "w1"}, asked, result]}
    if surface == "chat":
        function = {"name": "f", "arguments": "{}"}
        asked = {"id": "c", "type": "function", "function": function}
        turns = [{"role": "assistant", "tool_calls": [asked]}]
        turns.append({"role": "tool", "tool_call_id": "c", "content": parts})
    else:
        asked = {"type": "tool_use", "id": "c", "name": "f", "input": {}}
        result = {"type": "tool_result", "tool_use_id": "c", "content": parts}
        turns = [{"role": "assistant", "content": [asked]}]
        turns.append({"role": "user", "content": [result]})
    return {"messages": [{"role": "user", "content": "w1"}, *turns]}


def _parts(surface, images) -> list[dict]:
    body = _body(surface, images)
    return body["input" if surface == "responses" else "messages"][0]["content"]


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("surface", list(SURFACES))
@pytest.mark.parametrize("kind", list(UNREADABLE))
def test_a_session_goes_on_behind_an_image_that_cannot_be_read(
    served, surface, kind, monkeypatch, caplog
):
    """The model gets the reason in its place, and the image beside it."""
    _features(served.served.frontend, monkeypatch)
    make, why = UNREADABLE[kind]
    prompts = []
    submit = served.served.engine.submit
    monkeypatch.setattr(
        served.served.engine,
        "submit",
        lambda request, *args: prompts.append(request) or submit(request, *args),
    )
    limit = {"max_output_tokens" if surface == "responses" else "max_tokens": 1}
    body = {**_with_result(surface, _parts(surface, [make(), GOOD])), **limit}
    paths = [SURFACES[surface][2]] * 2
    if surface == "messages" and kind in BY_HEADER:
        paths.append("/v1/messages/count_tokens")
    with caplog.at_level("INFO"):
        answers = [call(served, "POST", path, body) for path in paths]
    assert [status for status, _, _ in answers] == [200] * len(paths), answers[0]
    lines = [r.getMessage() for r in caplog.records if "a note in" in r.getMessage()]
    assert len(lines) == len(paths) and all(why in line for line in lines)
    first, second = prompts
    assert first.tokens == second.tokens
    assert [span.digest for span in first.spans] == [GOOD.digest]
    if len(paths) == 3:
        assert json.loads(answers[2][2]) == {"input_tokens": len(first.tokens)}


GOOD = saved(picture(100, 100, 7))


@pytest.mark.parametrize("renders", ["processor", "mistral-common"])
def test_all_images_that_cannot_be_read_are_named_at_once(renders, tekken, monkeypatch):
    """Else a prompt with many is laid out again for each."""
    is_tekken = renders == "mistral-common"
    front = _tekken_front(tekken) if is_tekken else _front("qwen3_vl")
    monkeypatch.setattr(type(front), "takes_result_images", True)
    bad = [BY_HEADER[kind][0]() for kind in ("tiff", "bmp", "too many pixels")]
    with pytest.raises(UnreadableImages) as refused:
        front.build(ask(5), [GOOD, bad[0], bad[1], GOOD, bad[2]], {})
    assert refused.value.reasons.keys() == {image.digest for image in bad}

    sides = [cut(saved(picture(300, 300, seed))) for seed in range(2)]
    images = [sides[0], GOOD, sides[1], sides[0]]
    built = front.build(ask(4), images, {})
    # In a tool result; the formats here write it as they write one of the user.
    built.by_user = frozenset()
    front.tower.counts = [built.pieces[3].count(front.tower.image_token_id)]
    with pytest.raises(UnreadableImages) as refused:
        front.encode(built)
    assert refused.value.reasons.keys() == {image.digest for image in sides}
    # The prompt with the notes finds the others in the cache.
    assert front.images_encoded == 1
    assert front.cache.get((GOOD.digest, front.family)) is not None


@pytest.mark.parametrize("surface", list(SURFACES))
def test_nothing_is_encoded_behind_an_image_of_the_user_that_cannot_be_decoded(
    surface, monkeypatch
):
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    images = [cut(saved(picture(300, 300))), GOOD, cut(GOOD)]
    with pytest.raises(ApiError, match="image file is truncated"):
        _request(front, images, surface)
    assert front.images_encoded == 0


def test_the_reason_for_an_unreadable_image_has_nothing_of_the_process():
    """It stands in the prompt, and an address would be another one at each turn."""
    compressed_in_no_known_way = (b"zTXt", b"w1\0\7")
    image = png_with(picture(60, 40), behind=[compressed_in_no_known_way])
    with pytest.raises(ValueError) as refused:
        frontend.image_size(image)
    assert str(refused.value) == NOT_OURS


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("surface", list(SURFACES))
@pytest.mark.parametrize("of", ["the layout", "the pixels"])
@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_a_processor_that_fails_is_an_error_and_no_note(
    served, surface, of, error, monkeypatch, caplog
):
    """The image is whole: the client has to learn that the server is at fault."""
    front = served.served.frontend
    _features(front, monkeypatch)
    processor = type(front.processor)
    whole = processor.__call__

    def broken(self, images=None, **kwargs):
        if isinstance(images[0], PILImage.Image) == (of == "the pixels"):
            raise error("an argument of another version")
        return whole(self, images=images, **kwargs)

    monkeypatch.setattr(processor, "__call__", broken)
    body = _with_result(surface, _parts(surface, [GOOD]))
    if surface != "responses":
        body["max_tokens"] = 1
    with caplog.at_level("INFO"):
        status, _, raw = call(served, "POST", SURFACES[surface][2], body)
    assert status == 400 and b"an argument of another version" in raw
    assert "a note in" not in caplog.text and "Traceback" in caplog.text


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("of", ["the header", "the pixels"])
def test_a_lack_of_memory_is_an_error_and_no_note(served, of, monkeypatch, caplog):
    """The image is whole here too."""

    def full(*args, **kwargs):
        raise MemoryError()

    _features(served.served.frontend, monkeypatch)
    name = "load" if of == "the pixels" else "_open"
    monkeypatch.setattr(PngImagePlugin.PngImageFile, name, full)
    body = {**_with_result("chat", _parts("chat", [GOOD])), "max_tokens": 1}
    status, _, raw = call(served, "POST", "/v1/chat/completions", body)
    assert status == 500 and b"MemoryError" in raw
    assert "a note in" not in caplog.text


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("surface", list(SURFACES))
def test_a_note_says_why_an_image_is_not_in_the_request(
    served, surface, monkeypatch, caplog
):
    front = served.served.frontend
    _features(front, monkeypatch)
    given = []
    build = front.build
    monkeypatch.setattr(
        front,
        "build",
        lambda messages, *args: given.append(messages) or build(messages, *args),
    )
    remote = "https://example.invalid/a.png"
    elsewhere = {
        "chat": {"type": "image_url", "image_url": {"url": remote}},
        "messages": {"type": "image", "source": {"type": "url", "url": remote}},
        "responses": {"type": "input_image", "image_url": remote},
    }[surface]
    body = _with_result(surface, [elsewhere, *_parts(surface, [GOOD])])
    if surface != "responses":
        body["max_tokens"] = 1
    with caplog.at_level("INFO"):
        status, _, raw = call(served, "POST", SURFACES[surface][2], body)
    assert status == 200, raw
    why = "only data: URLs are accepted; the server fetches nothing"
    note = f"[There was an image here. It was left out: {why}.]"
    assert given[0][-1]["content"] == [
        {"type": "text", "text": note},
        {"type": "image"},
    ]
    [line] = [r.getMessage() for r in caplog.records if "a note in" in r.getMessage()]
    assert why in line


def _tekken_of(folder, version) -> VisionFrontend:
    """mistral-common with the format of a version, over the vocabulary it ships."""
    from mistral_common.tokens.tokenizers.base import SpecialTokens
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    from transformers.tokenization_mistral_common import MistralCommonBackend

    data = importlib.resources.files("mistral_common") / "data" / "tekken_240911.json"
    file = json.loads(data.read_text())
    file["config"]["version"] = version
    old = [token["token_str"] for token in Tekkenizer.DEPRECATED_SPECIAL_TOKENS]
    names = dict.fromkeys([*old, *(token.value for token in SpecialTokens)])
    file["special_tokens"] = [
        {"rank": rank, "token_str": name, "is_control": True}
        for rank, name in enumerate(names)
    ]
    if version == "v15":
        file["model_settings_builder"] = {}
    (folder / "tekken.json").write_text(json.dumps(file))
    backend = MistralCommonBackend.from_pretrained(str(folder))
    ids = backend.tokenizer.instruct_tokenizer.image_encoder.special_ids
    return VisionFrontend(None, CountingTower(ids.img), "mistral3", renderer=backend)


PARTS = (
    "{% for p in m['content'] %}{% if p['type'] == 'image' %}IMAGE"
    "{% else %} {{ p['text'] }} {% endif %}{% endfor %}"
)
# What a template writes for a tool result with an image, and a tekken.json of these
# versions does.
TAKES = {"takes it": PARTS, "v15": None}
TAKES_NOT = {
    "refuses it": "{{ raise_exception('text only') }}",
    "cannot join it to a text": "{{ 'w1' + m['content'] }}",
    "writes it as text": "{{ m['content'] }}",
    "v11": None,
    "v13": None,
}


# What it writes for any tool result, and what the request is refused for.
KNOWS_NO_RESULTS = {
    "refuses the role": ("{{ raise_exception('no tools') }}", "no tools"),
    "leaves it out": ("", "placed 0 image placeholders for 1 images"),
}


def _front_of(kind, folder, monkeypatch) -> VisionFrontend:
    if {**TAKES, **TAKES_NOT}.get(kind, "") is None:
        return _tekken_of(folder, kind)
    text, turn = "{% if m['content'] is string %} {{ m['content'] }} ", PARTS
    if kind in KNOWS_NO_RESULTS:
        of_the_role, _ = KNOWS_NO_RESULTS[kind]
        text = f"{{% if m['role'] == 'tool' %}}{of_the_role}" + text.replace(
            "{% if", "{% elif"
        )
    else:
        of_a_result = {**TAKES, **TAKES_NOT}[kind]
        text += f"{{% elif m['role'] == 'tool' %}}{of_a_result}"
    front = _front("qwen3_vl")
    _features(front, monkeypatch)
    template = f"{{% for m in messages %}}{text}{{% else %}}{turn}{{% endif %}}"
    template += "{% endfor %} w7"
    front.chat_template = template.replace("IMAGE", front.processor.image_token)
    return front


@pytest.mark.parametrize("surface", list(SURFACES))
@pytest.mark.parametrize("kind", [*TAKES, *TAKES_NOT])
def test_a_format_that_takes_no_image_in_a_result_gets_a_note(
    kind, surface, tmp_path, monkeypatch, caplog
):
    """By what the format does with one, not by its name. The same image from the
    user stays."""
    front = _front_of(kind, tmp_path, monkeypatch)
    given = []
    build = front.build
    monkeypatch.setattr(
        front, "build", lambda turns, *args: given.append(turns) or build(turns, *args)
    )
    body = _with_result(surface, _parts(surface, [GOOD]))
    body = json.loads(json.dumps(body).replace('"c"', '"call00001"'))
    asked = body["input" if surface == "responses" else "messages"]
    asked[0]["content"] = _parts(surface, [GOOD])
    body["max_output_tokens" if surface == "responses" else "max_tokens"] = 1
    req = SURFACES[surface][0](body, "m", vision=True)
    with caplog.at_level("INFO"):
        prompt = chat.build_prompt(
            StubTokenizer(), req if surface == "chat" else req.chat, front
        )
    why = "this model takes no images in tool results, only from the user"
    note = f"[There was an image here (PNG, 100x100). It was left out: {why}.]"
    shown = {True: [{"type": "image"}], False: note}[kind in TAKES]
    assert given[-1][-1]["content"] == shown
    assert [image.digest for image in prompt.images] == [GOOD.digest] * (
        2 if kind in TAKES else 1
    )
    lines = [r.getMessage() for r in caplog.records]
    notes = [line for line in lines if "a note in" in line]
    assert len(notes) == (kind in TAKES_NOT) and all(why in line for line in notes)
    # What the format was found to do, once.
    takes = "takes an image" if kind in TAKES else "takes a text and no image"
    assert lines.count(f"the prompt format {takes} in a tool result") == 1
    refusals = [line for line in lines if "refuses an image in a tool result" in line]
    said = {
        "refuses it": "text only",
        "cannot join it to a text": "TypeError",
        "v11": "InvalidToolMessageException",
        "v13": "InvalidToolMessageException",
    }
    assert len(refusals) == (kind in said)
    assert all(said[kind] in line for line in refusals)


@pytest.mark.parametrize("surface", list(SURFACES))
@pytest.mark.parametrize("kind", list(KNOWS_NO_RESULTS))
def test_a_format_that_knows_no_tool_results_is_an_error_and_no_note(
    kind, surface, tmp_path, monkeypatch, caplog
):
    """The note would not reach the model either."""
    front = _front_of(kind, tmp_path, monkeypatch)
    body = _with_result(surface, _parts(surface, [GOOD]))
    body["max_output_tokens" if surface == "responses" else "max_tokens"] = 1
    req = SURFACES[surface][0](body, "m", vision=True)
    with caplog.at_level("INFO"), pytest.raises(ApiError) as refused:
        chat.build_prompt(
            StubTokenizer(), req if surface == "chat" else req.chat, front
        )
    assert KNOWS_NO_RESULTS[kind][1] in refused.value.message
    assert "a note in" not in caplog.text


@pytest.mark.parametrize("surface", ["chat", "messages"])
@pytest.mark.parametrize("kind", ["takes it", "refuses it", "v15", "v13"])
def test_an_answer_that_the_client_begins_goes_on_behind_a_note(
    kind, surface, tmp_path, monkeypatch
):
    """The prompt is that of a client that sends the note itself."""
    front = _front_of(kind, tmp_path, monkeypatch)
    if front.renderer is not None:
        pad = front.tower.image_token_id
        front.tower.counts = [front.build(ask(1), [GOOD], {}).tokens.count(pad)]
    parse, api, _ = SURFACES[surface]

    def asked(parts):
        body = _with_result(surface, parts)
        body = json.loads(json.dumps(body).replace('"c"', '"call00001"'))
        body["messages"][0]["content"] = _parts(surface, [GOOD])
        body["messages"].append({"role": "assistant", "content": "w5 w6"})
        fields = {"continue_final_message": True} if surface == "chat" else {}
        req = parse({**body, **fields, "max_tokens": 1}, "m", vision=True)
        made = api.to_generation_request(StubTokenizer(), req, frontend=front)
        turns = (req if surface == "chat" else req.chat).messages
        return made, turns[-2]["content"], front.renderer or front.processor

    made, note, writer = asked(_parts(surface, [cut(saved(picture(300, 300)))]))
    assert "It was left out" in note
    same, _, _ = asked([{"type": "text", "text": note}])
    assert (made.tokens, made.resume_at) == (same.tokens, same.resume_at)
    assert {span.digest for span in made.spans} == {GOOD.digest}
    assert writer.decode(made.tokens).endswith("w5 w6")


@pytest.mark.parametrize("surface", ["chat", "messages"])
def test_an_answer_does_not_go_on_behind_an_unreadable_image_of_the_user(
    surface, tmp_path, monkeypatch
):
    """The reason is the image, not the beginning of the answer."""
    front = _front_of("takes it", tmp_path, monkeypatch)
    turn = {"role": "assistant", "content": "w5"}
    fields = {"continue_final_message": True} if surface == "chat" else {}
    parse, api, _ = SURFACES[surface]
    for make, why in UNREADABLE.values():
        body = {**_body(surface, [make()]), **fields}
        body["messages"].append(turn)
        req = parse(body, "m", vision=True)
        with pytest.raises(ApiError) as refused:
            api.to_generation_request(StubTokenizer(), req, frontend=front)
        assert why in refused.value.message and refused.value.param == "messages"


class _HeldBack:
    """An engine whose answers do not begin before `may_begin` is set."""

    def __init__(self, engine, monkeypatch):
        self.may_begin = threading.Event()
        self.submitted = []
        submit = engine.submit

        def held(request):
            result = submit(request)
            next_event = result.next_event

            def after(timeout=None):
                if not self.may_begin.wait(timeout):
                    raise queue.Empty
                return next_event(timeout)

            result.next_event = after
            self.submitted.append(request)  # Now nothing can refuse it any more.
            return result

        monkeypatch.setattr(engine, "submit", held)


def _posting(served, body) -> tuple[threading.Thread, list]:
    answers = []
    thread = threading.Thread(
        target=lambda: answers.append(
            call(served, "POST", "/v1/chat/completions", body)
        )
    )
    thread.start()
    return thread, answers


@pytest.fixture
def one_at_a_time(served, monkeypatch):
    """A server with room for the images of one request, whose engine is held back
    with the first one."""
    monkeypatch.setattr(room, "CHECK_S", 0.01)
    monkeypatch.setattr(server_module, "KEEPALIVE_S", 0.05)
    front, tokens = served.served.frontend, served.served.image_tokens
    _features(front, monkeypatch)
    tokens.most = 100
    engine = _HeldBack(served.served.engine, monkeypatch)
    first = _posting(served, _body("chat", [saved(picture(900, 900))]))
    _until(lambda: engine.submitted)
    yield engine, tokens
    engine.may_begin.set()
    first[0].join(10)
    assert first[1][0][0] == 200 and tokens.taken == 0


SECOND = _body("chat", [saved(picture(900, 900, 1))])


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_images_wait_for_room_before_they_are_decoded(served, one_at_a_time):
    """Until the prompt with the others is read; a text goes ahead."""
    engine, tokens = one_at_a_time
    front = served.served.frontend
    thread, answers = _posting(served, SECOND)
    _until(lambda: tokens.describe()["waiting"] == 1)
    text = {"messages": [{"role": "user", "content": "w3"}], "max_tokens": 1}
    texts = _posting(served, text)
    _until(lambda: len(engine.submitted) == 2)
    assert (front.images_encoded, answers) == (1, [])
    assert 64 <= tokens.taken <= 66
    engine.may_begin.set()
    for one in (thread, texts[0]):
        one.join(10)
    assert (answers[0][0], texts[1][0][0], front.images_encoded) == (200, 200, 2)


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_images_that_wait_are_refused_when_the_queue_is_full(
    served, one_at_a_time, monkeypatch
):
    _, tokens = one_at_a_time
    thread, answers = _posting(served, SECOND)
    _until(lambda: tokens.describe()["waiting"] == 1)
    with monkeypatch.context() as patch:
        _full(served.served.engine, patch)
        thread.join(10)
    [(status, _, raw)] = answers
    assert (status, json.loads(raw)["error"]["code"]) == (503, "queue_full")
    assert (tokens.describe()["waiting"], served.served.frontend.images_encoded) == (
        0,
        1,
    )


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_images_do_not_wait_for_an_engine_that_stopped(
    served, one_at_a_time, monkeypatch
):
    _, tokens = one_at_a_time
    thread, answers = _posting(served, SECOND)
    _until(lambda: tokens.describe()["waiting"] == 1)
    with monkeypatch.context() as patch:
        patch.setattr(served.served.engine, "_dead", True)
        thread.join(10)
    [(status, _, raw)] = answers
    assert (status, json.loads(raw)["error"]["code"]) == (503, "engine_dead")
    assert tokens.describe()["waiting"] == 0
    # A refused request gives its room back behind the answer.
    _until(lambda: served.served.bodies.taken == 0)


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_images_do_not_wait_for_a_client_that_went_away(served, one_at_a_time):
    _, tokens = one_at_a_time
    with socket.create_connection(("127.0.0.1", served.server_port)) as client:
        client.sendall(_raw(SECOND))
        _until(lambda: tokens.describe()["waiting"] == 1)
    _until(lambda: tokens.describe()["waiting"] == 0)
    assert served.served.frontend.images_encoded == 1


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("surface", list(SURFACES))
def test_the_files_of_the_images_are_let_go_before_the_answer(
    served, surface, monkeypatch
):
    """Also when a prompt was built twice, for a note in place of one of them."""
    front, engine = served.served.frontend, served.served.engine
    _features(front, monkeypatch)
    files, left = weakref.WeakSet(), []
    build, submit = front.build, engine.submit

    def built(turns, images, *args):
        files.update(images)
        return build(turns, images, *args)

    def submitted(request):
        left.append((len(files), served.served.bodies.taken))
        return submit(request)

    monkeypatch.setattr(front, "build", built)
    monkeypatch.setattr(engine, "submit", submitted)
    images = [cut(saved(picture(300, 300))), GOOD]
    body = _with_result(surface, _parts(surface, images))
    body["max_output_tokens" if surface == "responses" else "max_tokens"] = 1
    status, _, raw = call(served, "POST", SURFACES[surface][2], body)
    assert status == 200, raw
    assert left == [(0, 0)] and served.served.image_tokens.taken == 0


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_a_prompt_with_a_note_for_its_only_image_takes_no_room_for_it(
    served, monkeypatch
):
    front, engine = served.served.frontend, served.served.engine
    _features(front, monkeypatch)
    taken, submit = [], engine.submit

    def submitted(request):
        taken.append(served.served.image_tokens.taken)
        return submit(request)

    monkeypatch.setattr(engine, "submit", submitted)
    body = _with_result("chat", _parts("chat", [cut(saved(picture(300, 300)))]))
    body["max_tokens"] = 1
    assert call(served, "POST", "/v1/chat/completions", body)[0] == 200
    assert taken == [0]


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_the_room_for_images_comes_back_when_the_request_ends_early(
    served, monkeypatch
):
    """An image that cannot be decoded, an engine that takes no more requests."""
    front, engine = served.served.frontend, served.served.engine
    _features(front, monkeypatch)
    tokens, held, encode = served.served.image_tokens, [], front.encode

    def encoding(*args):
        held.append(tokens.taken)
        return encode(*args)

    def full(request):
        held.append(tokens.taken)
        raise QueueFull("no place")

    monkeypatch.setattr(front, "encode", encoding)
    body = _body("chat", [GOOD, cut(saved(picture(300, 300)))])
    assert call(served, "POST", "/v1/chat/completions", body)[0] == 400
    # The answer goes out first.
    _until(lambda: tokens.taken == 0)
    assert held.pop() > 0
    monkeypatch.setattr(engine, "submit", full)
    assert call(served, "POST", "/v1/chat/completions", _body("chat", [GOOD]))[0] == 503
    _until(lambda: tokens.taken == 0)
    assert held.pop() > 0


@pytest.mark.parametrize("served", [{}], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
def test_the_room_for_images_comes_back_when_the_client_goes(
    served, stream, monkeypatch
):
    monkeypatch.setattr(server_module, "KEEPALIVE_S", 0.05)
    _features(served.served.frontend, monkeypatch)
    engine = _HeldBack(served.served.engine, monkeypatch)
    tokens = served.served.image_tokens
    with socket.create_connection(("127.0.0.1", served.server_port)) as client:
        client.sendall(_raw({**_body("chat", [GOOD]), "stream": stream}))
        _until(lambda: engine.submitted)
        assert tokens.taken > 0
    _until(lambda: tokens.taken == 0)
    engine.may_begin.set()


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_a_small_body_counts_when_it_has_an_image(served, monkeypatch):
    """Its file waits with it for the tower; a text does not."""
    front, bodies = served.served.frontend, served.served.bodies
    _features(front, monkeypatch)
    bodies.most = 1000
    bodies.take(999)
    status, _, raw = call(served, "POST", "/v1/chat/completions", SECOND)
    assert (status, json.loads(raw)["error"]["code"]) == (503, "queue_full")
    assert front.images_encoded == 0
    text = {"messages": [{"role": "user", "content": "w3"}], "max_tokens": 1}
    assert call(served, "POST", "/v1/chat/completions", text)[0] == 200
    bodies.give_back(999)
    assert call(served, "POST", "/v1/chat/completions", SECOND)[0] == 200
    assert bodies.taken == 0


@pytest.mark.parametrize("served", [{}], indirect=True)
def test_a_small_body_with_an_image_counts_while_its_tokens_are_counted(served):
    bodies, path = served.served.bodies, "/v1/messages/count_tokens"
    bodies.most = 1000
    bodies.take(999)
    status, _, raw = call(served, "POST", path, _body("messages", [GOOD]))
    assert status == 503 and json.loads(raw)["error"]["type"] == "overloaded_error"
    text = {"messages": [{"role": "user", "content": "w3"}]}
    assert call(served, "POST", path, text)[0] == 200
    bodies.give_back(999)
    assert call(served, "POST", path, _body("messages", [GOOD]))[0] == 200
    _until(lambda: bodies.taken == 0)

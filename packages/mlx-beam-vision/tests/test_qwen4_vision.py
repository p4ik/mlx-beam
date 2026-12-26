"""Qwen4 MoE with images: the Qwen3-VL tower under the family's type names,
the prompt rendered by mlx-beam's own encoder - one vision-start,
image-pad, vision-end per image, the pad expanded to the image's tokens -
the pixels prepared by the image processor transformers ships for the
checkpoint's preprocessor_config.json, and none of the checkpoint's Python
imported, with remote code allowed or not. On a tiny tower and trunk and a
small vocabulary in the checkpoint's file formats."""

import base64
import copy
import importlib
import io
import json
import sys
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_beam_vision import families, provider
from mlx_beam_vision._vendor import mlx_vlm as vendored
from mlx_beam_vision.families import qwen3_vl
from mlx_beam_vision.frontend import load_image_processor

from mlx_beam import cli, modalities, renderer
from mlx_beam._vendor.mlx_lm import tokenizer_utils
from mlx_beam._vendor.mlx_lm.models import qwen4_exp
from mlx_beam.api import chat, messages, responses
from mlx_beam.api.errors import ApiError
from mlx_beam.chat_formats import qwen4 as chat_format
from mlx_beam.client_text import ITSELF
from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest
from mlx_beam.engine.core import InvalidRequest
from mlx_beam.modalities import Built, Image
from mlx_beam.server import BeamServer, Served

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # mlx-beam's own tests: the vocabulary files
stub = importlib.import_module("tests.qwen4_stub")
images_core = importlib.import_module("tests.test_qwen4_images")
call = importlib.import_module("tests.test_server").call

TOKENS = stub.rank_table()
CONTROL = stub.controls(len(TOKENS))
IM_END, END_OF_TEXT = CONTROL["<|im_end|>"], CONTROL["<|endoftext|>"]
TRIPLE = [CONTROL[k] for k in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")]
# The family's preprocessor_config.json and processor_config.json as the
# checkpoints ship them: transformers' Qwen2-VL image processor, a processor
# class only the checkpoint's own Python defines.
PREPROCESSOR = {
    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen4VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
    "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"},
}
PROCESSOR = {
    "processor_class": "Qwen4VLProcessor",
    "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"},
}
CONFIG = {
    **copy.deepcopy(images_core.CONFIG),
    "eos_token_id": [IM_END, END_OF_TEXT],
    "image_token_id": TRIPLE[1],
    "video_token_id": CONTROL["<|video_pad|>"],
    "vision_start_token_id": TRIPLE[0],
    "vision_end_token_id": TRIPLE[2],
    "vision_config": {
        "model_type": "qwen4_moe_vision",
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 128,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 64,
        "deepstack_visual_indexes": [],
        "hidden_act": "gelu_pytorch_tanh",
    },
}
CONFIG["text_config"]["vocab_size"] = len(TOKENS) + stub.CONTROL_SLOTS
CONFIG["text_config"]["eos_token_id"] = IM_END
CODE = "raise RuntimeError('code of the checkpoint ran')\n"


def tower_weights(seed=3, torch_layout=False):
    mx.random.seed(seed)
    t = qwen3_vl.Tower(CONFIG, None, dtype=mx.float32)
    mx.eval(t.model.parameters())
    out = {}
    for k, v in tree_flatten(t.model.parameters()):
        if torch_layout and k == "patch_embed.proj.weight":
            v = v.transpose(0, 4, 1, 2, 3)  # (out, C, T, H, W)
        out[f"vision_tower.{k}"] = v
    return out


def write_folder(folder: Path, torch_layout=False) -> Path:
    stub.write_checkpoint(folder, TOKENS)
    (folder / "config.json").write_text(json.dumps(CONFIG))
    (folder / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    (folder / "processor_config.json").write_text(json.dumps(PROCESSOR))
    for name in ("processing_qwen4.py", "tokenization_qwen4.py"):
        (folder / name).write_text(CODE)
    weights = tower_weights(torch_layout=torch_layout)
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    return folder


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_folder(tmp_path_factory.mktemp("qwen4_vision"))


@pytest.fixture(scope="module")
def tok(folder):
    chosen = renderer.choose(folder)
    return tokenizer_utils.load(
        folder, dict(chosen.tokenizer_kwargs), eos_token_ids=[IM_END, END_OF_TEXT]
    )


@pytest.fixture(scope="module")
def model():
    mx.random.seed(0)
    m = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(CONFIG))
    mx.eval(m.parameters())
    return m.eval()


@pytest.fixture(scope="module")
def front(model, folder, tok):
    return provider.load(model, folder, CONFIG, tok)


def png(width, height, seed=0):
    from PIL import Image as PILImage

    buf = io.BytesIO()
    arr = np.random.RandomState(seed).randint(0, 255, (height, width, 3), np.uint8)
    PILImage.fromarray(arr).save(buf, format="PNG")
    return Image(buf.getvalue())


def user(*parts):
    content = [
        {"type": "image"} if p is None else {"type": "text", "text": p} for p in parts
    ]
    return [{"role": "user", "content": content}]


def ours(module: str) -> bool:
    return any(module in name for name in sys.modules)


def test_the_family_routes_qwen4_moe_to_the_qwen3_vl_tower():
    assert families.FAMILIES["qwen4_moe"] == "qwen3_vl"
    assert "qwen4_moe" not in families.UNSERVED
    assert provider.supports(CONFIG) and provider.family_for(CONFIG) == "qwen3_vl"
    # No DeepStack: the features and the positions, nothing per layer.
    assert provider.needs(CONFIG) == ("input_embeddings", "position_ids")
    for name in ("qwen4_moe", "qwen4_moe_vision"):
        config = {**CONFIG, "vision_config": {**CONFIG["vision_config"]}}
        config["vision_config"]["model_type"] = name
        assert qwen3_vl.Tower(config, None).model.model_type == name


def test_the_patch_weight_in_either_layout_gives_one_tower(tmp_path):
    """The checkpoint stores the 5-D patch weight in MLX's layout; a tower
    from torch's layout is the same tower, and its patch embedding is
    torch's Conv3d over the patch."""
    mlx_folder = write_folder(tmp_path / "mlx")
    torch_folder = write_folder(tmp_path / "torch", torch_layout=True)
    a = qwen3_vl.Tower(CONFIG, mlx_folder, dtype=mx.float32)
    b = qwen3_vl.Tower(CONFIG, torch_folder, dtype=mx.float32)
    grid = mx.array([[1, 4, 6]])
    pixels = mx.array(np.random.RandomState(1).randn(24, 3 * 2 * 16 * 16), mx.float32)
    fa, fb = a.encode(pixels, grid)[0].features, b.encode(pixels, grid)[0].features
    assert fa.shape == (6, 128) and mx.array_equal(fa, fb)
    torch = pytest.importorskip("torch")
    weight = tower_weights(torch_layout=True)["vision_tower.patch_embed.proj.weight"]
    bias = tower_weights()["vision_tower.patch_embed.proj.bias"]
    conv = torch.nn.functional.conv3d(
        torch.tensor(np.array(pixels)).reshape(-1, 3, 2, 16, 16),
        torch.tensor(np.array(weight)),
        torch.tensor(np.array(bias)),
        stride=(2, 16, 16),
    ).reshape(24, -1)
    mine = a.model.patch_embed(pixels)
    # float32 on both sides; 2026-12-06, Mac mini M4 Pro: at most 4.8e-7.
    np.testing.assert_allclose(np.array(mine), conv.numpy(), atol=1e-4)


@pytest.mark.parametrize("remote_code", [False, True])
def test_the_native_path_loads_nothing_of_the_checkpoint_s_code(
    model, folder, tok, remote_code
):
    assert not ours("processing_qwen4") and not ours("tokenization_qwen4")
    front = provider.load(model, folder, CONFIG, tok, trust_remote_code=remote_code)
    modalities.register(provider)
    try:
        loaded, reason = modalities.load_frontend(
            model, folder, CONFIG, tok, trust_remote_code=remote_code
        )
    finally:
        modalities._registered.remove(provider)
    assert reason is None and loaded is not None
    assert not ours("processing_qwen4") and not ours("tokenization_qwen4")
    d = front.describe()
    assert d["family"] == "qwen3_vl" and d["positions"] == "mrope"
    assert d["processor"] == {
        "source": "transformers",
        "class": "Qwen2VLImageProcessor",
        "backend": front.image_processor.backend,
        "config": "preprocessor_config.json",
        "prompt": "engine",
    }
    assert d["chat_template"] == "engine"
    assert d["control_tokens"] == {"way": ITSELF, "why": None}
    assert d["vendored"] == {"mlx_vlm": vendored.UPSTREAM_COMMIT}
    assert d["tower"]["loaded_from"] == ["model.safetensors"]
    assert "refused" not in d
    # The prompt cache's key reads the image settings of this processor.
    assert len(cli._settings_digest(front)) == 64


def test_the_prompt_holds_one_triple_per_image_expanded_to_its_grid(front, tok):
    messages = user("look", None, "and", None, "say")
    a, b = png(640, 480, 1), png(300, 300, 2)
    inner = tok._tokenizer
    written = inner.encode_with_images(messages, enable_thinking=True)
    pads = [i for i, t in enumerate(written) if t == TRIPLE[1]]
    assert len(pads) == 2 and all(written[i - 1 : i + 2] == TRIPLE for i in pads)
    # The images have 302 and 83 tokens with their frames.
    built = front.build(messages, [a, b], {"enable_thinking": True}, 385)
    with pytest.raises(ContextTooLong, match="the first 2 of the prompt's 2 images"):
        front.build(messages, [a, b], {"enable_thinking": True}, 384)
    spans = front.encode(built)
    # 640 x 480 is a grid of 30 x 40 patches, 300 tokens; 300 x 300 rounds
    # to 288 x 288 (multiples of 32): 18 x 18 patches, 81 tokens.
    assert [(s.end - s.start) for s in spans] == [300, 81]
    assert built.tokens == expanded(written, [300, 81])
    for s in spans:
        assert built.tokens[s.start - 1] == TRIPLE[0]
        assert built.tokens[s.end] == TRIPLE[2]
        assert s.features.shape == (s.end - s.start, 128)
    grids = [(1, 30, 40), (1, 18, 18)]
    pos, delta = qwen3_vl.positions(built.tokens, TRIPLE[1], grids, 2)
    ours, our_delta = front.positions(built)
    assert np.array_equal(np.array(ours), pos) and our_delta == delta
    # The generation prompt is the conversation's tail: the assistant frame.
    head = inner.encode_with_images(
        messages, add_generation_prompt=False, enable_thinking=True
    )
    assert built.assistant_start == len(expanded(head, [300, 81]))
    frame = built.tokens[built.assistant_start :]
    assert tok.decode(frame) == "<|im_start|>assistant\n<think>"
    # The same image twice: one tower pass, the second from the cache.
    before = front.images_encoded
    front.encode(front.build(user(None, None), [a, a], {}))
    assert front.images_encoded - before <= 1


def test_an_answer_with_an_image_goes_on_from_its_beginning(front, tok):
    """The engine asks for it as it asks a text prompt; the assistant's turn is
    located, and the image's span is the same."""
    messages = user("look", None)
    begun = [*messages, {"role": "assistant", "content": "It shows "}]
    image, kwargs = png(300, 300, 2), {"enable_thinking": True}
    plain = front.build(messages, [image], kwargs)
    built = front.build(begun, [image], {**kwargs, "continue_final_message": True})
    turn = tok.decode(built.tokens[built.assistant_start :])
    assert turn == "<|im_start|>assistant\n<think></think>It shows "
    start = plain.assistant_start
    assert built.assistant_start == start
    assert built.tokens[:start] == plain.tokens[:start]
    [span], [same] = front.encode(built), front.encode(plain)
    assert (span.start, span.end) == (same.start, same.end)
    positions, _ = front.positions(built)
    assert np.array(positions).shape == (3, len(built.tokens))


def expanded(ids, counts):
    out, counts = [], list(counts)
    for t in ids:
        out += [t] * (counts.pop(0) if t == TRIPLE[1] else 1)
    return out


def test_the_ids_the_format_writes_for_an_image_must_be_the_config_s(
    model, folder, tok
):
    config = {**CONFIG, "vision_end_token_id": CONTROL["<|vision_pad|>"]}
    with pytest.raises(ValueError, match="other ids than config.json"):
        provider.load(model, folder, config, tok)


def test_a_checkpoint_without_a_preprocessor_config_is_refused(tmp_path, front):
    with pytest.raises(ValueError, match="no preprocessor_config.json"):
        load_image_processor(tmp_path, front.tower)


@pytest.mark.parametrize("remote_code", [False, True])
def test_the_checkpoint_s_image_processor_is_never_imported(
    model, tok, tmp_path, remote_code
):
    """preprocessor_config.json names an image processor of the checkpoint's
    own: transformers' class for its image_processor_type serves, with remote
    code allowed or not."""
    folder = write_folder(tmp_path / "ck")
    own = {"AutoImageProcessor": "image_processing_qwen4.Qwen4ImageProcessor"}
    config = {**PREPROCESSOR, "auto_map": {**PREPROCESSOR["auto_map"], **own}}
    (folder / "preprocessor_config.json").write_text(json.dumps(config))
    (folder / "image_processing_qwen4.py").write_text(CODE)
    front = provider.load(model, folder, CONFIG, tok, trust_remote_code=remote_code)
    assert not ours("image_processing_qwen4")
    assert front.describe()["processor"]["class"] == "Qwen2VLImageProcessor"


def test_a_preprocessor_config_that_is_not_the_tower_s_is_refused(model, tok, tmp_path):
    """A patch size other than the vision config's would give other grids
    than the tower computes."""
    folder = write_folder(tmp_path / "ck")
    config = {**PREPROCESSOR, "patch_size": 14}
    (folder / "preprocessor_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="has patch_size 14, the tower 16"):
        provider.load(model, folder, CONFIG, tok)


def test_an_image_s_pad_inside_its_triple_is_expanded(front):
    start, pad, end = TRIPLE
    built = Built(front.native.expand([5, start, pad, end, 6], [(1, 4, 4)]))
    assert built.tokens == [5, start] + [pad] * 4 + [end, 6] and len(built) == 8


@pytest.mark.parametrize(
    "case",
    [
        "a-pad-outside",
        "no-start",
        "no-end",
        "a-triple-too-many",
        "no-triple",
        "a-pad-first",
        "a-pad-last",
    ],
)
def test_a_pad_that_is_not_an_image_s_is_refused(front, case):
    """Each part of the check refuses alone: the count of pads, the start
    before a pad and the end after it."""
    start, pad, end = TRIPLE
    ids = {
        "a-pad-outside": [5, start, pad, end, pad, 6],
        "no-start": [5, pad, end, 6],
        "no-end": [5, start, pad, 6],
        "a-triple-too-many": [5, start, pad, end, start, pad, end, 6],
        "no-triple": [5, 6],
        # The start before the first id is the last id: no triple.
        "a-pad-first": [pad, end, 6, start],
        # No id after the last pad: no end.
        "a-pad-last": [5, start, pad],
    }[case]
    with pytest.raises(RuntimeError, match="image placeholders for 1 images"):
        front.native.expand(ids, [(1, 4, 4)])


def test_video_and_audio_parts_are_refused(front, tok):
    for kind in ("video", "audio", "video_url", "audio_url"):
        messages = [{"role": "user", "content": [{"type": kind}]}]
        with pytest.raises(ValueError, match="only images are served"):
            tok._tokenizer.encode_with_images(messages)
        with pytest.raises(ValueError, match="only images are served"):
            front.build(messages, [], {})
    for part in (
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}},
        {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
    ):
        body = {"messages": [{"role": "user", "content": [part]}]}
        with pytest.raises(ApiError, match="audio and video input") as refused:
            chat.parse_chat_request(body, "m", vision=True)
        assert refused.value.status == 400


def data_url(image: Image) -> str:
    return f"data:image/png;base64,{base64.b64encode(image.data).decode()}"


def body_with(image: Image, text="what is it?", **fields):
    part = {"type": "image_url", "image_url": {"url": data_url(image)}}
    content = [{"type": "text", "text": text}, part]
    return {"messages": [{"role": "user", "content": content}], **fields}


def _shots(surface: str, results) -> dict:
    """An assistant turn calls c1, c2, ... in turn; the client sends the
    `results` ((call id, label, image), ...) in the order given."""
    ids = sorted(c for c, _, _ in results)
    if surface == "chat":
        calls = [
            {
                "id": c,
                "type": "function",
                "function": {"name": "shot", "arguments": "{}"},
            }
            for c in ids
        ]
        return {
            "messages": [
                {"role": "user", "content": "take the shots"},
                {"role": "assistant", "content": None, "tool_calls": calls},
                *(
                    {
                        "role": "tool",
                        "tool_call_id": c,
                        "content": [
                            {"type": "text", "text": label},
                            {"type": "image_url", "image_url": {"url": data_url(img)}},
                        ],
                    }
                    for c, label, img in results
                ),
            ]
        }
    if surface == "messages":
        source = {"type": "base64", "media_type": "image/png"}
        return {
            "max_tokens": 4,
            "messages": [
                {"role": "user", "content": "take the shots"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": c, "name": "shot", "input": {}}
                        for c in ids
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": c,
                            "content": [
                                {"type": "text", "text": label},
                                {
                                    "type": "image",
                                    "source": {
                                        **source,
                                        "data": base64.b64encode(img.data).decode(),
                                    },
                                },
                            ],
                        }
                        for c, label, img in results
                    ],
                },
            ],
        }
    return {
        "input": [
            {"type": "message", "role": "user", "content": "take the shots"},
            *(
                {
                    "type": "function_call",
                    "call_id": c,
                    "name": "shot",
                    "arguments": "{}",
                }
                for c in ids
            ),
            *(
                {
                    "type": "function_call_output",
                    "call_id": c,
                    "output": [
                        {"type": "input_text", "text": label},
                        {"type": "input_image", "image_url": data_url(img)},
                    ],
                }
                for c, label, img in results
            ),
        ]
    }


SURFACES = {
    "chat": (chat.parse_chat_request, chat),
    "messages": (messages.parse_messages_request, messages),
    "responses": (responses.parse_responses_request, responses),
}


@pytest.fixture(scope="module")
def shot_images(model, folder, tok):
    """SMALL and OTHER of one size, BIG another; each image's features
    encoded alone by a frontend of its own."""
    images = {
        "SMALL": png(300, 300, 2),
        "BIG": png(640, 480, 1),
        "OTHER": png(300, 300, 3),
    }
    ref = provider.load(model, folder, CONFIG, tok)
    alone = {
        img.digest: ref.encode(ref.build(user(None), [img], {}))[0].features
        for img in images.values()
    }
    return images, alone


@pytest.mark.parametrize("surface", list(SURFACES))
def test_images_in_tool_results_sent_out_of_call_order_stay_with_their_results(
    model, folder, tok, shot_images, surface
):
    """The format puts tool results into the order of their calls; each
    image goes with its result: pixels, grid, features, span and
    positions in the order the pads are written - with the feature cache
    cold, warm, and holding one of the images."""
    images, alone = shot_images
    small, big, other = images["SMALL"], images["BIG"], images["OTHER"]
    assert not mx.array_equal(alone[small.digest], alone[other.digest])
    sent = (("c3", "OTHER", other), ("c2", "BIG", big), ("c1", "SMALL", small))
    parse, api = SURFACES[surface]
    cold = provider.load(model, folder, CONFIG, tok)
    partial = provider.load(model, folder, CONFIG, tok)
    partial.encode(partial.build(user(None), [big], {}))
    for front in (cold, cold, partial):
        req = parse(_shots(surface, sent), "m", vision=True)
        gen = api.to_generation_request(tok, req, frontend=front)
        assert [(s.end - s.start, s.digest) for s in gen.spans] == [
            (81, small.digest),
            (300, big.digest),
            (81, other.digest),
        ]
        for s, label in zip(gen.spans, ("SMALL", "BIG", "OTHER"), strict=True):
            before = tok.decode(gen.tokens[: s.start])
            assert before.endswith(f"{label}<|vision_start|>")
            assert mx.array_equal(s.features, alone[s.digest])
        grids = [(1, 18, 18), (1, 30, 40), (1, 18, 18)]
        pos, delta = qwen3_vl.positions(gen.tokens, TRIPLE[1], grids, 2)
        assert np.array_equal(np.array(gen.positions), pos)
        assert gen.rope_delta == delta


@pytest.mark.parametrize("surface", list(SURFACES))
@pytest.mark.parametrize(
    "broken, why",
    [
        (Image(b"MM\0*" + bytes(40)), "not a readable PNG, JPEG, GIF or WebP image"),
        (Image(png(300, 300, 5).data[:400]), "image file is truncated"),
    ],
    ids=["tiff", "cut"],
)
def test_the_note_for_an_unreadable_image_stands_in_its_own_result(
    front, tok, shot_images, surface, broken, why
):
    """With the results out of call order, and the prompt that of the same results
    with the note sent as text."""
    images, alone = shot_images
    small = images["SMALL"]
    sent = (("c3", "OTHER", broken), ("c2", "SMALL", small), ("c1", "CUT", broken))
    parse, api = SURFACES[surface]
    req = parse(_shots(surface, sent), "m", vision=True)
    gen = api.to_generation_request(tok, req, frontend=front)
    asked = req if surface == "chat" else req.chat
    texts = [m["content"] for m in asked.messages if m["role"] == "tool"]
    note = texts[0][1]["text"]
    assert note.startswith("[There was an image here") and why in note
    first, middle, last = (tok.decode(gen.tokens).split(label)[1:] for label in LABELS)
    assert first[0].startswith(note) and last[0].startswith(note)
    assert middle[0].startswith("<|vision_start|>")
    [span] = gen.spans
    assert mx.array_equal(span.features, alone[small.digest])


LABELS = ("CUT", "SMALL", "OTHER")


@pytest.mark.parametrize("surface", ["chat", "messages"])
def test_an_answer_that_the_client_begins_goes_on_behind_a_note(front, tok, surface):
    """The prompt is that of the same results with the note sent as text."""
    small, broken = png(256, 256, 7), Image(png(300, 300, 5).data[:400])
    parse, api = SURFACES[surface]

    def asked(body):
        turn = {"role": "assistant", "content": "It shows "}
        fields = {"continue_final_message": True} if surface == "chat" else {}
        body = {**body, "messages": [*body["messages"], turn], **fields}
        req = parse(body, "m", vision=True)
        made = api.to_generation_request(tok, req, frontend=front)
        turns = (req if surface == "chat" else req.chat).messages
        return made, [m["content"] for m in turns if m["role"] == "tool"]

    body = _shots(surface, (("c1", "CUT", broken), ("c2", "SMALL", small)))
    made, (first, _) = asked(body)
    note = first[1]["text"]
    assert "It was left out" in note
    result = body["messages"][2]
    if surface == "messages":
        result = result["content"][0]
    result["content"][1] = {"type": "text", "text": note}
    same, _ = asked(body)
    assert (made.tokens, made.resume_at) == (same.tokens, same.resume_at)
    [span] = made.spans
    assert tok.decode(made.tokens[made.resume_at :]) == (
        "<|im_start|>assistant\n<think></think>It shows "
    )
    assert span.digest == small.digest


def test_an_image_request_decodes_as_the_whole_forward(model, front, tok):
    req = chat.parse_chat_request(
        body_with(png(256, 256, 4), max_tokens=5), "m", vision=True
    )
    gen = chat.to_generation_request(tok, req, frontend=front)
    (span,) = gen.spans
    assert span.end - span.start == 64
    with Engine(model, prefill_step_size=7, prefill_slice=7) as engine:
        events = list(engine.submit(gen))
    want, want_lp = images_core.greedy(
        model, gen.tokens, list(gen.spans), np.array(gen.positions), gen.rope_delta, 5
    )
    assert [e.token for e in events] == want
    # The engine's chunks against whole forwards, float32.
    # 2026-12-06, Mac mini M4 Pro: equal (0.0).
    np.testing.assert_allclose([e.logprob for e in events], want_lp, atol=1e-4)


@pytest.mark.parametrize("layout", ["no section", "not interleaved"])
def test_a_trunk_without_the_mrope_layout_refuses_images_and_serves_text(
    folder, tok, layout
):
    """The trunk takes `position_ids` by its signature but has no layout to
    apply them with: the frontend is refused at load with the reason, an
    image is a 400 that names it on every surface, a request with positions
    is refused before the worker sees it, and text is served."""
    config = copy.deepcopy(CONFIG)
    rope = config["text_config"]["rope_parameters"]
    if layout == "no section":
        del rope["mrope_section"]
    else:
        rope["mrope_interleaved"] = False
    mx.random.seed(0)
    trunk = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config)).eval()
    modalities.register(provider)
    try:
        loaded, reason = modalities.load_frontend(trunk, folder, config, tok)
    finally:
        modalities._registered.remove(provider)
    assert loaded is None
    assert "position_ids" in reason and "MRoPE" in reason
    engine = Engine(trunk).start()
    httpd = BeamServer(
        Served(engine, tok, "tiny-qwen4", vision_refused=reason), "127.0.0.1", 0
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with pytest.raises(InvalidRequest, match="no interleaved MRoPE section"):
            engine.submit(
                GenerationRequest(
                    images_core.PROMPT,
                    positions=mx.array(images_core.POSITIONS),
                    rope_delta=images_core.DELTA,
                )
            )
        status, _, raw = call(httpd, "GET", "/health")
        health = json.loads(raw)
        assert health["vision"] == {"refused": reason}
        assert health["capabilities"]["vision"] is False and health["alive"]
        image = png(64, 64)
        status, _, raw = call(
            httpd, "POST", "/v1/chat/completions", body_with(image, max_tokens=2)
        )
        error = json.loads(raw)["error"]
        assert status == 400 and error["code"] == "unsupported"
        assert reason in error["message"]
        data = base64.b64encode(image.data).decode()
        source = {"type": "base64", "media_type": "image/png", "data": data}
        content = [{"type": "image", "source": source}]
        body = {"max_tokens": 2, "messages": [{"role": "user", "content": content}]}
        status, _, raw = call(httpd, "POST", "/v1/messages", body)
        assert status == 400 and reason in json.loads(raw)["error"]["message"]
        body = {"messages": [{"role": "user", "content": content}]}
        status, _, raw = call(httpd, "POST", "/v1/messages/count_tokens", body)
        assert status == 400 and reason in json.loads(raw)["error"]["message"]
        content = [{"type": "input_image", "image_url": data_url(image)}]
        body = {
            "max_output_tokens": 16,
            "input": [{"role": "user", "content": content}],
        }
        status, _, raw = call(httpd, "POST", "/v1/responses", body)
        error = json.loads(raw)["error"]
        assert status == 400 and error["code"] == "unsupported"
        assert reason in error["message"]
        text = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        status, _, raw = call(httpd, "POST", "/v1/chat/completions", text)
        assert status == 200, raw
    finally:
        httpd.shutdown()
        engine.stop()


@pytest.fixture(scope="module")
def server(model, front, tok):
    engine = Engine(model).start()
    served = Served(engine, tok, "tiny-qwen4", frontend=front)
    httpd = BeamServer(served, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    engine.stop()


def test_without_a_word_in_the_request_the_format_gets_no_switch(server, monkeypatch):
    """With an image as without one the format's own default applies, and what
    the request says reaches it."""
    call(server, "GET", "/health", None)  # measures the format, which renders too
    seen, segments = [], chat_format.segments

    def spy(*args, **kwargs):
        seen.append((kwargs["enable_thinking"], kwargs["reasoning_effort"]))
        return segments(*args, **kwargs)

    monkeypatch.setattr(chat_format, "segments", spy)
    with_image = body_with(png(64, 64, 6), max_tokens=1)
    without = {"messages": user("what is it?"), "max_tokens": 1}
    for body in (with_image, without):
        for fields, pair in (
            ({}, (None, None)),
            ({"max_reasoning_tokens": 5}, (True, None)),
            ({"reasoning_effort": "low"}, (True, "low")),
            ({"enable_thinking": False}, (False, None)),
        ):
            seen.clear()
            status, _, raw = call(
                server, "POST", "/v1/chat/completions", {**body, **fields}
            )
            assert status == 200, raw
            assert set(seen) == {pair}


@pytest.mark.parametrize(
    "setting", [{"truncation": True}, {"return_dict": True}, {"chat_template": "x"}]
)
def test_a_setting_of_the_renderer_is_refused_with_an_image_as_without_one(
    server, setting
):
    with_image = body_with(png(64, 64, 6), max_tokens=3)
    without = {"messages": user("what is it?"), "max_tokens": 3}
    said = []
    for body in (with_image, without):
        body = {**body, "chat_template_kwargs": setting}
        status, _, raw = call(server, "POST", "/v1/chat/completions", body)
        assert status == 400, raw
        said.append(json.loads(raw)["error"]["message"])
    assert said[0] == said[1] and f"chat_template_kwargs.{[*setting][0]} is" in said[0]


def test_the_server_answers_an_image_and_says_how(server, tok):
    status, _, raw = call(server, "GET", "/health")
    health = json.loads(raw)
    assert status == 200 and health["vision"]["positions"] == "mrope"
    assert health["vision"]["processor"]["source"] == "transformers"
    assert health["capabilities"]["vision"] is True
    body = body_with(png(640, 480, 5), max_tokens=3, temperature=0)
    status, _, raw = call(server, "POST", "/v1/chat/completions", body)
    out = json.loads(raw)
    assert status == 200, out
    text = tok._tokenizer.encode_with_images(
        user("what is it?", None), enable_thinking=True
    )
    # One pad in the format's ids, 300 for a 640 x 480 image.
    assert out["usage"]["prompt_tokens"] == len(text) - 1 + 300
    video = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}
    body = {"messages": [{"role": "user", "content": [video]}], "max_tokens": 3}
    status, _, raw = call(server, "POST", "/v1/chat/completions", body)
    assert status == 400 and "audio and video input" in raw.decode()

"""An image in a tool result on a server that reads no images: a note stands in its
place on every endpoint, and the log says why. An image of the user is a 400."""

import base64
import json
import struct
import threading

import pytest

from mlx_beam import modalities
from mlx_beam.api import chat, messages, responses
from mlx_beam.api.errors import ApiError
from mlx_beam.engine import Engine
from mlx_beam.server import BeamServer, Served
from tests.stub_tokenizer import StubTokenizer
from tests.test_own_turns import TOKENIZERS, results_of, shown, turn_of
from tests.test_quantized_kv import tiny_llama
from tests.test_server import call

CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"
RESPONSES, COUNT = "/v1/responses", "/v1/messages/count_tokens"
URLS = (CHAT, MESSAGES, RESPONSES)

PNG = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">II", 1280, 720) + bytes(40)
GIF = b"GIF89a" + struct.pack("<HH", 320, 200) + bytes(40)
JPEG = b"\xff\xd8\xff\xe0" + bytes(60)
WEBP = b"RIFF\0\0\0\0WEBPVP8 " + bytes(40)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def note(what: str = "") -> str:
    about = f" ({what})" if what else ""
    return f"[There was an image here{about}. This model cannot read images.]"


def parts_of(url: str, *images: str, media: str = "image/png") -> list[dict]:
    if url in (MESSAGES, COUNT):
        sources = [{"type": "base64", "media_type": media, "data": i} for i in images]
        return [{"type": "image", "source": source} for source in sources]
    urls = [f"data:{media};base64,{i}" for i in images]
    if url == RESPONSES:
        return [{"type": "input_image", "image_url": u} for u in urls]
    return [{"type": "image_url", "image_url": {"url": u}} for u in urls]


def body(url: str, *images: str, by_user: bool = False, **kw) -> dict:
    """A turn whose tool result, or whose user, has the images behind a text."""
    return of_parts(url, parts_of(url, *images, **kw), by_user)


def of_parts(url: str, shown: list[dict], by_user: bool = False) -> dict:
    text = {"type": "input_text" if url == RESPONSES else "text", "text": "w3 "}
    parts = [text, *shown]
    user = {"role": "user", "content": parts if by_user else "w1"}
    result = "w3" if by_user else parts
    if url == RESPONSES:
        asked = {"type": "function_call", "call_id": "c", "name": "f"}
        output = {"type": "function_call_output", "call_id": "c", "output": result}
        items = [user, {**asked, "arguments": "{}"}, output]
        return {"input": items, "max_output_tokens": 1}
    if url == CHAT:
        asked = {"id": "c", "type": "function"}
        asked["function"] = {"name": "f", "arguments": "{}"}
        turns = [user, {"role": "assistant", "tool_calls": [asked]}]
        turns.append({"role": "tool", "tool_call_id": "c", "content": result})
        return {"messages": turns, "max_tokens": 1}
    asked = {"type": "tool_use", "id": "c", "name": "f", "input": {}}
    given = {"type": "tool_result", "tool_use_id": "c", "content": result}
    turns = [user, {"role": "assistant", "content": [asked]}]
    turns.append({"role": "user", "content": [given]})
    return {"messages": turns, "max_tokens": 1}


PARSERS = {
    CHAT: chat.parse_chat_request,
    MESSAGES: messages.parse_messages_request,
    RESPONSES: responses.parse_responses_request,
}


def result_of(url: str, sent: dict, vision: bool = False):
    """The tool result as the template gets it, and how many images it lost."""
    try:
        req = PARSERS[url](sent, "m", vision=vision)
    except ApiError as e:
        pytest.fail(f"refused: {e.message}")
    asked = req if url == CHAT else req.chat
    [result] = [m for m in asked.messages if m["role"] == "tool"]
    return result["content"], getattr(asked, "unread_images", 0)


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize(
    "data, what",
    [
        (PNG, "PNG, 1280x720"),
        (GIF, "GIF, 320x200"),
        (JPEG, "JPEG"),
        (WEBP, "WebP"),
        (b"\x89PNG\r\n\x1a\n" + bytes(40), "PNG"),
        (b"no image at all" * 3, ""),
        (b"\x89PNG", ""),
    ],
    ids=["png", "gif", "jpeg", "webp", "png without a head", "no image", "cut"],
)
def test_a_note_stands_where_the_image_was(url, data, what):
    assert result_of(url, body(url, b64(data))) == (f"w3 {note(what)}", 1)


@pytest.mark.parametrize("url", URLS)
def test_each_image_has_a_note_of_its_own(url):
    said, unread = result_of(url, body(url, b64(PNG), b64(JPEG), b64(PNG)))
    big, small = note("PNG, 1280x720"), note("JPEG")
    assert (said, unread) == (f"w3 {big}{small}{big}", 3)


@pytest.mark.parametrize("url", URLS)
def test_a_broken_image_costs_no_request(url):
    # In lines, as some encoders write it, cut in the middle, or no base64.
    lines = "\n".join(b64(PNG)[i : i + 8] for i in range(0, 80, 8))
    assert result_of(url, body(url, lines))[0] == f"w3 {note('PNG, 1280x720')}"
    assert result_of(url, body(url, b64(PNG)[:-3]))[1] == 1
    assert result_of(url, body(url, "?" * 80)) == (f"w3 {note()}", 1)
    remote = "https://example.invalid/a.png"
    shown = {
        CHAT: {"type": "image_url", "image_url": {"url": remote}},
        MESSAGES: {"type": "image", "source": {"type": "url", "url": remote}},
        RESPONSES: {"type": "input_image", "image_url": remote},
    }[url]
    assert result_of(url, of_parts(url, [shown])) == (f"w3 {note()}", 1)
    bare = {"type": shown["type"]}
    assert result_of(url, of_parts(url, [bare])) == (f"w3 {note()}", 1)


PLACES = {
    CHAT: "messages[2].content[1]",
    MESSAGES: "messages[2].content[0].content[1]",
    RESPONSES: "input[2].output[1]",
}


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize(
    "data, media, holds",
    [
        (b"%PDF-1.7" + bytes(40), "image/png", "a PDF"),
        (b"%PDF-1.7" + bytes(40), "", "a PDF"),
        (bytes(40), "application/pdf", "application/pdf"),
        (b"a,b", "Text/CSV; charset=utf-8", "text/csv"),
    ],
)
def test_an_attachment_marked_as_an_image_is_refused(url, data, media, holds):
    sent = body(url, b64(data), media=media)
    with pytest.raises(ApiError) as exc:
        PARSERS[url](sent, "m")
    said = f"{PLACES[url]} is marked as an image and holds {holds}: "
    assert exc.value.message.startswith(said)
    assert exc.value.param == PLACES[url].split("[")[0]


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize(
    "media", ["", "IMAGE/PNG", "application/png", "binary/octet-stream", "png"]
)
@pytest.mark.parametrize(
    "data, what",
    [(PNG, "PNG, 1280x720"), (GIF, "GIF, 320x200"), (JPEG, "JPEG"), (WEBP, "WebP")],
    ids=["png", "gif", "jpeg", "webp"],
)
def test_an_image_is_known_by_its_bytes_whatever_its_type_says(url, media, data, what):
    assert result_of(url, body(url, b64(data), media=media)) == (f"w3 {note(what)}", 1)


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize("media", ["", "image/avif", "application/octet-stream"])
def test_bytes_that_show_nothing_are_an_image_unless_the_type_denies_it(url, media):
    assert result_of(url, body(url, b64(bytes(40)), media=media)) == (f"w3 {note()}", 1)


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize("family", ["gpt-oss", "muse 1.5", "gemma"])
def test_the_prompt_has_the_same_note_at_every_turn(family, url):
    """In the templates of the authors, up to the end of the note."""
    api = {CHAT: "chat", MESSAGES: "messages", RESPONSES: "responses"}[url]
    result = results_of(api, call00001=parts_of(url, b64(PNG)))
    turn = [*turn_of(api, ("call", "call00001", "get_weather")), *result]
    more = turn_of(api, ("call", "call00002", "get_weather"))
    first = shown(TOKENIZERS[family], api, turn)
    later = shown(
        TOKENIZERS[family], api, [*turn, *more, *results_of(api, call00002="wet")]
    )
    said = note("PNG, 1280x720")
    assert first.count(said) == later.count(said) == 1 and "wet" in later
    assert later.startswith(first[: first.index(said) + len(said)])


@pytest.mark.parametrize("url", URLS)
def test_only_the_first_bytes_are_read(url, monkeypatch):
    read = []

    def b64decode(text, *args, **kwargs):
        read.append(len(text))
        return real(text, *args, **kwargs)

    real = base64.b64decode
    monkeypatch.setattr(base64, "b64decode", b64decode)
    huge = body(url, b64(PNG) + "A" * 4_000_000)
    assert result_of(url, huge)[0] == f"w3 {note('PNG, 1280x720')}"
    assert read == [32]
    # What stands behind the first characters is not looked for.
    assert result_of(url, body(url, " " * 300 + b64(PNG)))[0] == f"w3 {note()}"


@pytest.mark.parametrize("url", URLS)
def test_a_server_that_reads_images_gets_the_image(url):
    said, unread = result_of(url, body(url, b64(PNG)), vision=True)
    assert [part["type"] for part in said] == ["text", "image"] and unread == 0


@pytest.fixture(scope="module")
def serve():
    """Servers without a frontend: `refused` is why the model's images are not read."""
    engine = Engine(tiny_llama()).start()
    running = []

    def start(refused=None):
        served = Served(engine, StubTokenizer(), "tiny", vision_refused=refused)
        httpd = BeamServer(served, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        running.append(httpd)
        return httpd

    yield start
    for httpd in running:
        httpd.shutdown()
    engine.stop()


class Installed:
    """The entry point of a package that serves no checkpoint of this kind."""

    name = "vision"

    def load(self):
        return self

    def supports(self, config):
        return False


class Broken(Installed):
    def load(self):
        raise ImportError("no torch")


class Refused(Installed):
    def supports(self, config):
        raise ValueError("it needs a hook")


WHY = {
    "the 'vision' extra (mlx-beam[vision]) is not installed": [],
    "no installed vision package serves this checkpoint": [Installed()],
    "modality provider vision failed to load: ImportError('no torch')": [Broken()],
    "it needs a hook": [Refused()],
}


@pytest.mark.parametrize("why, installed", WHY.items())
def test_the_log_says_once_why_a_note_stands_there(
    serve, caplog, monkeypatch, why, installed
):
    monkeypatch.setattr(modalities, "_registered", [])
    monkeypatch.setattr(modalities, "entry_points", lambda group: installed)
    # As the start asks, which needs no model to find none.
    frontend, refused = modalities.load_frontend(None, None, {}, StubTokenizer())
    assert frontend is None
    httpd = serve(refused)
    status, _, raw = call(httpd, "GET", "/health")
    assert status == 200 and why in json.loads(raw)["vision"]["refused"]
    status, _, raw = call(httpd, "POST", CHAT, body(CHAT, b64(PNG), by_user=True))
    error = json.loads(raw)["error"]
    assert status == 400 and why in error["message"]
    code = "unsupported" if installed else "extra_not_installed"
    assert error["code"] == code
    with caplog.at_level("WARNING"):
        for url in (MESSAGES, COUNT, CHAT, RESPONSES, MESSAGES):
            status, _, raw = call(httpd, "POST", url, body(url, b64(PNG)))
            assert status == 200, raw
    said = [r.getMessage() for r in caplog.records if "a note in" in r.getMessage()]
    [line] = said
    assert "a note in place of an image in a tool result" in line and why in line


@pytest.mark.parametrize("url", [*URLS, COUNT])
def test_an_image_of_the_user_is_still_refused(serve, url):
    sent = body(url, b64(PNG), by_user=True)
    status, _, raw = call(serve(), "POST", url, sent)
    assert status == 400
    assert "needs the 'vision' extra" in json.loads(raw)["error"]["message"]

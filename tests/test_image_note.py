"""An image in a tool result that the server cannot give the model, since it reads no
images or not this one: a note stands in its place on every endpoint, and the log says
why. An image of the user is a 400."""

import base64
import json
import struct
import threading

import pytest

from mlx_beam import modalities
from mlx_beam.api import chat, messages, responses
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.engine import Engine
from mlx_beam.engine.valve import PEAK
from mlx_beam.modalities import Image, UnreadableImages
from mlx_beam.server import BeamServer, Served
from tests.stub_tokenizer import StubTokenizer
from tests.test_own_turns import TOKENIZERS, results_of, shown, turn_of
from tests.test_quantized_kv import tiny_llama
from tests.test_server import call
from tests.test_vision_core import FakeFrontend, K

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


BAD, CUT = b"MM\0*" + bytes(40), GIF[:20]
WHY_NOT = {BAD: "not a format of ours", CUT: "the pixels are cut"}


class Reads(FakeFrontend):
    """A frontend that knows `BAD` by its header, and `CUT` when it decodes it."""

    def build(self, messages, images, *args):
        self.refuse(images, BAD)
        self.built = messages
        return super().build(messages, images, *args)

    def encode(self, built, *args):
        spans = super().encode(built, *args)
        self.refuse(built.images, CUT)
        return spans

    def refuse(self, images, *which):
        reasons = {i.digest: WHY_NOT[i.data] for i in images if i.data in which}
        if reasons:
            raise UnreadableImages(reasons)


def unread(why: str, what: str = "") -> str:
    about = f" ({what})" if what else ""
    return f"[There was an image here{about}. It was left out: {why}.]"


UNREAD = {
    "by its header": (BAD, unread(WHY_NOT[BAD])),
    "by its pixels": (CUT, unread(WHY_NOT[CUT], "GIF, 320x200")),
}
BUILDS = {
    CHAT: chat.to_generation_request,
    MESSAGES: messages.to_generation_request,
    RESPONSES: responses.to_generation_request,
}


def served(url: str, sent: dict):
    """The request as it goes to a model that sees, and what the engine gets."""
    req = PARSERS[url](sent, "m", vision=True)
    front = Reads(StubTokenizer())
    asked = req if url == CHAT else req.chat
    return asked, BUILDS[url](StubTokenizer(), req, frontend=front), front


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize("data, said", UNREAD.values(), ids=UNREAD)
def test_a_note_stands_for_an_image_that_a_model_with_vision_cannot_read(
    url, data, said, caplog
):
    with caplog.at_level("INFO"):
        try:
            asked, request, front = served(url, body(url, b64(data)))
        except ApiError as e:
            pytest.fail(f"refused: {e.message}")
    assert asked.messages[-1]["content"] == f"w3 {said}"
    assert asked.text_parts[len(asked.messages) - 1] == ["w3 ", said]
    assert (asked.images, request.spans) == ([], ())
    [line] = [r.getMessage() for r in caplog.records if "a note in" in r.getMessage()]
    assert WHY_NOT[data] in line


@pytest.mark.parametrize("url", URLS)
def test_the_other_images_of_a_result_stay_where_they_are(url):
    sent = body(url, *map(b64, (PNG, BAD, CUT, JPEG, BAD)))
    asked, request, front = served(url, sent)
    bad, cut = (said for _, said in UNREAD.values())
    parts = [part.get("text", "image") for part in front.built[-1]["content"]]
    assert parts == ["w3 ", "image", bad, cut, "image", bad]
    seen = [Image(PNG).digest, Image(JPEG).digest]
    assert [image.digest for image in asked.images] == seen
    assert [span.digest for span in request.spans] == seen


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize("data", [BAD, CUT], ids=UNREAD)
def test_an_image_of_the_user_that_cannot_be_read_is_refused(url, data):
    with pytest.raises(ApiError) as exc:
        served(url, body(url, b64(data), by_user=True))
    assert exc.value.message == f"the image input was refused: {WHY_NOT[data]}"
    # Also where a tool gave the same one.
    sent = body(url, b64(data))
    turns = sent["input" if url == RESPONSES else "messages"]
    turns[0] = {"role": "user", "content": parts_of(url, b64(data))}
    with pytest.raises(ApiError, match=WHY_NOT[data]):
        served(url, sent)


@pytest.mark.parametrize("url", URLS)
def test_an_image_that_is_not_in_the_request_has_a_note_too(url, caplog):
    """Cut in the middle, no base64, or somewhere else: the note says which, and the
    log once for the request."""
    remote = "https://example.invalid/a.png"
    elsewhere = {
        CHAT: {"type": "image_url", "image_url": {"url": remote}},
        MESSAGES: {"type": "image", "source": {"type": "url", "url": remote}},
        RESPONSES: {"type": "input_image", "image_url": remote},
    }[url]
    shown = [*parts_of(url, b64(PNG)[:-3], "?" * 80), elsewhere]
    no_base64 = "the data URL is not valid base64"
    whys = [unread(no_base64, "PNG, 1280x720"), unread(no_base64)]
    fetched = "only data: URLs are accepted; the server fetches nothing"
    nothing = fetched if url == MESSAGES else "an image_url is missing"
    whys += [unread(fetched), unread(nothing)]
    sent = of_parts(url, [*shown, {"type": elsewhere["type"]}])
    with caplog.at_level("INFO"):
        asked, _, _ = served(url, sent)
    assert asked.messages[-1]["content"] == f"w3 {''.join(whys)}"
    [line] = [r.getMessage() for r in caplog.records if "a note in" in r.getMessage()]
    counts = [f"2 x {no_base64}", f"1 x {fetched}", f"1 x {nothing}"]
    if url == MESSAGES:
        counts[1:] = [f"2 x {fetched}"]
    assert line.endswith("; ".join(counts))


@pytest.mark.parametrize("url", URLS)
def test_an_attachment_marked_as_an_image_is_refused_with_vision_too(url):
    for data, media in ((b"%PDF-1.7", "image/png"), (b"a,b", "text/csv")):
        with pytest.raises(ApiError, match="reads text and images only") as exc:
            served(url, body(url, b64(data), media=media))
        assert exc.value.message.startswith(PLACES[url])


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize("data, said", UNREAD.values(), ids=UNREAD)
def test_the_note_of_an_unreadable_image_is_the_same_at_every_turn(url, data, said):
    """Also when a later result has an image that the model sees."""
    api = {CHAT: "chat", MESSAGES: "messages", RESPONSES: "responses"}[url]
    field = "input" if url == RESPONSES else "messages"
    turns = [{"role": "user", "content": "w1"}]
    shown = []
    for i, image in enumerate((data, PNG, JPEG)):
        call_id = f"call0000{i}"
        turns += turn_of(api, ("call", call_id, "get_weather"))
        turns += results_of(api, **{call_id: parts_of(url, b64(image))})
        limit = {} if api == "responses" else {"max_tokens": 1}
        asked, request, _ = served(url, {field: turns, **limit})
        shown.append(([m["content"] for m in asked.messages], request.tokens))
    contents, tokens = zip(*shown, strict=True)
    assert contents[0][-1] == said
    # The last token opens the answer.
    for earlier, later in ((0, 1), (1, 2)):
        assert contents[later][: len(contents[earlier])] == contents[earlier]
        assert tokens[later][: len(tokens[earlier]) - 1] == tokens[earlier][:-1]


@pytest.mark.parametrize("url", URLS)
def test_a_prompt_with_a_note_has_the_room_that_it_leaves(url):
    """The first prompt, longer by the images, leaves no room to think, so thinking is
    switched off for it. The one with the notes is as if the client had sent them."""

    def asked_for(parts, room=None):
        sent = of_parts(url, parts)
        sent["max_output_tokens" if url == RESPONSES else "max_tokens"] = 100
        if url == MESSAGES:
            sent["thinking"] = {"type": "adaptive"}
        else:
            sent["enable_thinking"] = True
        req = PARSERS[url](sent, "m", vision=True)
        request = BUILDS[url](
            StubTokenizer(),
            req,
            RequestDefaults(min_response_tokens=10),
            room,
            Reads(StubTokenizer()),
        )
        return (req if url == CHAT else req.chat).template_kwargs, request

    said = unread(WHY_NOT[CUT], "GIF, 320x200")
    notes = [{"type": "input_text" if url == RESPONSES else "text", "text": said}] * 4
    # The answer's own, and as much as the images take.
    room = len(asked_for(notes)[1].tokens) + 10 + 4 * K
    kwargs, _ = asked_for(parts_of(url, *[b64(PNG)] * 4), room)
    assert kwargs["enable_thinking"] is False
    wanted_kwargs, wanted = asked_for(notes, room)
    assert wanted_kwargs.get("enable_thinking") is not False
    kwargs, request = asked_for(parts_of(url, *[b64(CUT)] * 4), room)
    assert kwargs == wanted_kwargs
    assert request.tokens == wanted.tokens
    assert request.reasoning.max_tokens == wanted.reasoning.max_tokens > 0


def test_the_type_of_a_source_says_which_one_counts():
    """Of an image block on `/v1/messages`."""
    remote = "https://example.invalid/a.png"
    data = {"media_type": "image/png", "data": b64(PNG)}
    for source, is_taken in (
        ({"type": "base64", **data, "url": remote}, True),
        ({"type": "url", "url": remote, **data}, False),
        ({"type": "file", "file_id": "f", **data}, False),
    ):
        shown = [{"type": "image", "source": source}]
        asked, _, _ = served(MESSAGES, of_parts(MESSAGES, shown))
        assert [i.data for i in asked.images] == [PNG] * is_taken
        assert ("There was an image" in str(asked.messages[-1])) != is_taken


@pytest.mark.parametrize("url", URLS)
def test_a_format_that_takes_no_image_in_a_result_gets_the_same_one_of_the_user(url):
    class OfTheUser(FakeFrontend):
        def build(self, messages, images, *args):
            if any(m["role"] == "tool" and len(m["content"]) == 2 for m in messages):
                raise UnreadableImages({images[0].digest: "why"}, in_results=True)
            return super().build(messages, images, *args)

    sent = body(url, b64(PNG))
    turns = sent["input" if url == RESPONSES else "messages"]
    turns[0] = {"role": "user", "content": parts_of(url, b64(PNG))}
    req = PARSERS[url](sent, "m", vision=True)
    front = OfTheUser(StubTokenizer())
    request = BUILDS[url](StubTokenizer(), req, frontend=front)
    asked = req if url == CHAT else req.chat
    assert asked.messages[0]["content"] == [{"type": "image"}]
    assert asked.messages[-1]["content"] == f"w3 {unread('why', 'PNG, 1280x720')}"
    assert [span.digest for span in request.spans] == [Image(PNG).digest]


def test_a_frontend_that_refuses_an_image_of_nobody_is_the_server_s_error():
    class Wrong(FakeFrontend):
        def build(self, *args):
            raise UnreadableImages({"another": "why"})

    req = chat.parse_chat_request(body(CHAT, b64(PNG)), "m", vision=True)
    with pytest.raises(RuntimeError, match="not the request's"):
        chat.build_prompt(StubTokenizer(), req, Wrong(StubTokenizer()))


def test_what_an_image_takes_while_it_is_encoded_is_no_price_of_a_step():
    """The step runs in another thread, and MLX has one peak for both."""
    seen = []

    class Watched(FakeFrontend):
        def encode(self, *args):
            seen.append((PEAK.of_call() is None, PEAK.of_call_alone()))
            return super().encode(*args)

    req = chat.parse_chat_request(body(CHAT, b64(PNG)), "m", vision=True)
    PEAK.begin()
    BUILDS[CHAT](StubTokenizer(), req, frontend=Watched(StubTokenizer()))
    # Nor of one that began before it and ends after it.
    assert seen == [(False, None)] and PEAK.of_call_alone() is None
    PEAK.begin()
    assert PEAK.of_call_alone() is not None

"""The memory that requests share until the engine has read their prompts."""

import codecs
import errno
import json
import mmap
import socket
import threading
import time
import tracemalloc
import weakref

import pytest

from mlx_beam import server as server_module
from mlx_beam.api.room import Room
from mlx_beam.engine import Engine
from mlx_beam.server import BeamServer, Served
from tests.stub_tokenizer import StubTokenizer
from tests.test_quantized_kv import tiny_llama
from tests.test_server import call

CHAT, COMPLETIONS = "/v1/chat/completions", "/v1/completions"
MESSAGES, RESPONSES = "/v1/messages", "/v1/responses"


def until(is_reached) -> None:
    deadline = time.monotonic() + 10
    while not is_reached():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def waiting_for(room, n, still_wanted=lambda: None) -> list:
    """A thread that waits for `n`; the list gets how that ended."""
    done = []

    def wait():
        try:
            room.wait_for(n, still_wanted)
            done.append("in")
        except ConnectionResetError:
            done.append("gone")

    threading.Thread(target=wait, daemon=True).start()
    return done


def waiting(room) -> int:
    return room.describe()["waiting"]


def test_those_that_wait_get_in_as_they_came():
    """So a large one gets in, however many small ones come."""
    room = Room("tokens", 10)
    assert room.take(7)
    large = waiting_for(room, 8)
    until(lambda: waiting(room) == 1)
    small = waiting_for(room, 2)
    until(lambda: waiting(room) == 2)
    time.sleep(0.05)
    assert (large, small, room.taken) == ([], [], 7)
    room.give_back(7)
    until(lambda: large == small == ["in"])
    assert room.describe() == {"most": 10, "taken": 10, "waiting": 0, "refused": 0}


def test_one_that_gives_up_does_not_hold_up_those_behind_it(monkeypatch):
    monkeypatch.setattr("mlx_beam.api.room.CHECK_S", 0.01)
    is_gone = []

    def look():
        if is_gone:
            raise ConnectionResetError("client went away")

    room = Room("tokens", 10)
    assert room.take(7)
    large = waiting_for(room, 8, look)
    until(lambda: waiting(room) == 1)
    small = waiting_for(room, 2)
    until(lambda: waiting(room) == 2)
    is_gone.append(True)
    until(lambda: (large, small) == (["gone"], ["in"]))
    assert (room.taken, waiting(room)) == (9, 0)


def test_a_request_that_does_not_wait_is_refused():
    room = Room("bytes", 10)
    assert room.take(7) and not room.take(4) and room.take(3)
    assert room.describe() == {"most": 10, "taken": 10, "waiting": 0, "refused": 1}


def test_a_request_alone_fits_whatever_it_takes():
    room = Room("tokens", 10)
    room.wait_for(11, lambda: None)
    other = waiting_for(room, 1)
    until(lambda: waiting(room) == 1)
    room.give_back(11)
    until(lambda: other == ["in"])


@pytest.fixture
def server():
    engine = Engine(tiny_llama()).start()
    httpd = BeamServer(Served(engine, StubTokenizer(), "tiny"), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    engine.stop()


def head_of(path: str, length: int) -> bytes:
    lines = [f"POST {path} HTTP/1.1", "Host: localhost", f"Content-Length: {length}"]
    return "\r\n".join([*lines, "", ""]).encode()


def connect(server) -> socket.socket:
    return socket.create_connection(("127.0.0.1", server.server_port), timeout=10)


# A word that the stub has no token for, so the prompt is short whatever its length.
def body_of(path: str, length: int) -> dict:
    text = "w1 " + "x" * length
    if path == COMPLETIONS:
        return {"prompt": text, "max_tokens": 1}
    turns = [{"role": "user", "content": text}]
    if path == RESPONSES:
        return {"input": turns, "max_output_tokens": 1}
    return {"messages": turns, "max_tokens": 1}


def test_a_length_that_is_only_announced_takes_nothing(server, monkeypatch):
    monkeypatch.setattr(server_module, "SMALL_BODY_BYTES", 100)
    bodies = server.served.bodies
    bodies.most = 1000
    with connect(server) as silent:
        silent.sendall(head_of(CHAT, 1000) + b'{"messages": ')
        time.sleep(0.05)
        assert bodies.taken == 0
        assert call(server, "POST", CHAT, body_of(CHAT, 800))[0] == 200


def test_a_body_counts_as_it_comes_in(server, monkeypatch):
    monkeypatch.setattr(server_module, "SMALL_BODY_BYTES", 100)
    bodies = server.served.bodies
    with connect(server) as client:
        client.sendall(head_of(CHAT, 1000) + b" " * 300)
        until(lambda: bodies.taken == 300)
        client.sendall(b" " * 200)
        until(lambda: bodies.taken == 500)
    until(lambda: bodies.taken == 0)


@pytest.fixture
def pages(monkeypatch) -> list[weakref.ref]:
    """What was mapped since. One that nobody holds is None."""
    mapped = []

    class Pages(mmap.mmap):
        def __init__(self, *_, flags):
            assert flags == mmap.MAP_PRIVATE
            mapped.append(weakref.ref(self))

    monkeypatch.setattr(mmap, "mmap", Pages)
    return mapped


def answer_of(client: socket.socket) -> tuple[int, dict]:
    with client.makefile("rb") as f:
        raw = f.read()
    return int(raw.split(b" ", 2)[1]), json.loads(raw.split(b"\r\n\r\n", 1)[1])


def test_a_large_body_leaves_the_heap_and_its_pages_end_before_it_is_parsed(
    server, pages, monkeypatch
):
    parsed, decode = [], json.JSONDecoder.decode

    def decoded(self, text, *args):
        if len(text) > 32_000_000:
            parsed.append([page() is None or page().closed for page in pages])
        return decode(self, text, *args)

    monkeypatch.setattr(json.JSONDecoder, "decode", decoded)
    body = json.dumps(body_of(CHAT, 32_000_000)).encode()
    with connect(server) as client:
        tracemalloc.start()
        try:
            client.sendall(head_of(CHAT, len(body)) + body[:-1000])
            until(lambda: server.served.bodies.taken == len(body) - 1000)
            in_heap = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
        client.sendall(body[-1000:])
        assert answer_of(client)[0] == 200
    # It took 37 MB where the body lay there, and 0.5 beside it (2027-01-01, M5 Ultra).
    assert in_heap < 8_000_000
    assert parsed == [[True]]


def test_a_body_has_no_pages_until_more_of_it_is_there(server, pages):
    with connect(server) as client:
        client.sendall(head_of(CHAT, 60_000_000) + b" " * 2_000_000)
        time.sleep(0.2)
        assert not pages
        client.sendall(b" " * 1_000_000)
        until(lambda: pages)


def test_a_body_without_room_has_no_pages_while_the_rest_comes(server, pages):
    bodies = server.served.bodies
    bodies.take(bodies.most)
    with connect(server) as client:
        client.sendall(head_of(CHAT, 6_000_000) + b" " * 5_000_000)
        until(lambda: bodies.refused)
        until(lambda: [page() for page in pages] == [None])
        client.sendall(b" " * 1_000_000)
        assert answer_of(client)[0] == 503


def test_a_body_that_the_system_has_no_memory_for_gets_an_answer(server, monkeypatch):
    def none(*_, **__):
        raise OSError(errno.ENOMEM, "Cannot allocate memory")

    monkeypatch.setattr(mmap, "mmap", none)
    # Larger than what the sockets hold, so the client still sends when that is known.
    status, _, raw = call(server, "POST", CHAT, body_of(CHAT, 5_000_000))
    assert status == 500 and b"no memory for a body" in raw
    assert server.served.bodies.taken == 0


# One that stays in the heap, and one that does not.
LENGTHS = [10, 3_000_000]


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize(
    "encoding",
    "utf-8 utf-8-sig utf-16 utf-16-le utf-16-be utf-32 utf-32-le utf-32-be".split(),
)
def test_a_body_is_read_in_each_encoding_of_json(server, pages, encoding, length):
    body = body_of(RESPONSES, length) | {"metadata": {"name": "\u00e9\U0001f600"}}
    raw = json.dumps(body, ensure_ascii=False).encode(encoding)
    with connect(server) as client:
        client.sendall(head_of(RESPONSES, len(raw)) + raw)
        status, answer = answer_of(client)
    assert (status, answer["metadata"]) == (200, body["metadata"])
    assert len(pages) == (length > 10)


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize(
    "begin, why",
    [
        (codecs.BOM_UTF8, "invalid JSON: Expecting value"),
        (codecs.BOM_UTF8 * 2, "invalid JSON: Expecting value"),
        (b'"\xff', "request body is not UTF-8: invalid start byte"),
    ],
)
def test_a_body_that_is_no_json_is_refused(server, begin, why, length):
    raw = begin + b" " * length
    with connect(server) as client:
        client.sendall(head_of(CHAT, len(raw)) + raw)
        status, answer = answer_of(client)
    assert (status, answer["error"]["message"]) == (400, why)


def test_a_body_without_room_is_refused_and_a_text_is_not(server, monkeypatch):
    monkeypatch.setattr(server_module, "SMALL_BODY_BYTES", 500)
    bodies = server.served.bodies
    bodies.most = 1000
    bodies.take(900)
    # Larger than what the sockets hold, so the client still sends when it is refused.
    status, _, raw = call(server, "POST", CHAT, body_of(CHAT, 5_000_000))
    assert (status, json.loads(raw)["error"]["code"]) == (503, "queue_full")
    assert bodies.taken == 900
    assert call(server, "POST", CHAT, body_of(CHAT, 300))[0] == 200
    bodies.give_back(900)
    assert call(server, "POST", CHAT, body_of(CHAT, 800))[0] == 200
    assert (bodies.taken, bodies.refused) == (0, 1)


def test_a_body_that_comes_too_slowly_is_given_up(server, monkeypatch, caplog):
    """Each piece comes in time, and all of it does not."""
    monkeypatch.setattr(server_module, "SMALL_BODY_BYTES", 5)
    monkeypatch.setattr(server_module, "SOCKET_TIMEOUT_S", 0.1)
    monkeypatch.setattr(server_module, "MIN_BODY_RATE", 10_000)
    bodies = server.served.bodies
    with caplog.at_level("INFO"), connect(server) as slow:
        # What it announces gives it no more time than what it sends.
        slow.sendall(head_of(CHAT, 1_000_000) + b" " * 10)
        until(lambda: bodies.taken == 10)
        with pytest.raises(OSError):
            for _ in range(200):
                slow.sendall(b" ")
                time.sleep(0.02)
    assert bodies.taken == 0 and "client stalled" in caplog.text


@pytest.mark.parametrize("path", [CHAT, COMPLETIONS, MESSAGES, RESPONSES])
def test_the_text_of_a_request_is_let_go_once_its_prompt_is_built(
    server, path, monkeypatch
):
    monkeypatch.setattr(server_module, "SMALL_BODY_BYTES", 100)
    engine, bodies = server.served.engine, server.served.bodies
    length, seen, submit = 3_000_000, [], engine.submit

    def submitted(request):
        seen.append((tracemalloc.get_traced_memory()[0], bodies.taken))
        return submit(request)

    monkeypatch.setattr(engine, "submit", submitted)
    body = json.dumps(body_of(path, length)).encode()
    sent = head_of(path, len(body)) + body
    with connect(server) as client:
        tracemalloc.start()
        try:
            client.sendall(sent)
            assert b" 200 " in client.recv(1000)
        finally:
            tracemalloc.stop()
    [(held, taken)] = seen
    assert held < length / 2 and taken == 0


def test_what_only_the_template_reads_is_let_go_too(server, monkeypatch):
    engine, length, seen = server.served.engine, 3_000_000, []
    submit = engine.submit

    def submitted(request):
        seen.append(tracemalloc.get_traced_memory()[0])
        return submit(request)

    monkeypatch.setattr(engine, "submit", submitted)
    given = {"note": "x" * length}
    body = json.dumps({**body_of(CHAT, 1), "chat_template_kwargs": given}).encode()
    sent = head_of(CHAT, len(body)) + body
    with connect(server) as client:
        tracemalloc.start()
        try:
            client.sendall(sent)
            assert b" 200 " in client.recv(1000)
        finally:
            tracemalloc.stop()
    assert len(seen) == 1 and seen[0] < length / 2


def test_health_shows_the_room(server):
    status, _, raw = call(server, "GET", "/health")
    room = json.loads(raw)["room"]
    empty = {"taken": 0, "waiting": 0, "refused": 0}
    most = server.served.image_tokens.most
    assert status == 200 and room == {
        "bodies": {"most": server_module.MAX_BODIES_BYTES, **empty},
        "image_tokens": {"most": most, **empty},
    }


def test_the_images_of_all_requests_have_the_tokens_of_one_prompt():
    engine = Engine(tiny_llama(), max_context=300, max_prompt_tokens=200)
    assert Served(engine, StubTokenizer(), "tiny").image_tokens.most == 200
    engine.max_context = engine.max_prompt_tokens = None
    without = Served(engine, StubTokenizer(), "tiny")
    assert without.image_tokens.most == server_module.MAX_IMAGE_TOKENS

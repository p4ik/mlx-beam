"""No value in a field that the server reads ends the worker or gives a 500, and
a refusal quotes a long value cut."""

import contextlib
import dataclasses
import http.client
import json
import logging
import math
import os
import re
import resource
import socket
import threading
import tracemalloc

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_beam._vendor.mlx_lm.sample_utils import make_repetition_penalty
from mlx_beam._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_beam._vendor.mlx_lm.tool_parsers import json_tools
from mlx_beam.api import chat, compatibility, completions, messages, responses
from mlx_beam.api.characters import holds_half
from mlx_beam.api.default_request import check_default_request
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import unreadable
from mlx_beam.api.reasoning import EFFORT_KWARGS
from mlx_beam.engine import Engine, EngineDead, InvalidRequest
from mlx_beam.engine.request import ResultStream, TokenEvent
from mlx_beam.modalities import Built
from mlx_beam.server import BeamServer, Handler, Served
from tests.stub_tokenizer import StubTokenizer
from tests.test_api import word_tokenizer
from tests.test_quantized_kv import tiny_llama
from tests.test_renderer import wrapped

HALF = "hi \ud83d"

TEMPLATE = (
    "{% for m in messages %}{{ m.reasoning_content }}{{ m.content }}"
    "{% for c in m.tool_calls or [] %}<tool_call>{{ c.function | tojson }}"
    "</tool_call>{% endfor %}{% endfor %}"
    "{% for t in tools or [] %}{{ t | tojson }}{% endfor %}"
    "{% if enable_thinking %}<think>{% endif %}"
)


def nested(levels: int) -> list:
    value: list = []
    for _ in range(levels - 1):
        value = [value]
    return value


# One value for each way a field can be wrong.
VALUES = {
    "null": None,
    "true": True,
    "-1": -1,
    "0.5": 0.5,
    "2**31": 2**31,
    "2**32": 2**32,
    "2**64": 2**64,
    "10**400": 10**400,
    "1e308": 1e308,
    "5e-324": 5e-324,
    "NaN": math.nan,
    "Infinity": math.inf,
    "empty string": "",
    "long string": "hi " * 5000,
    "half a character": HALF,
    "null character": "hi\x00",
    "[]": [],
    "{}": {},
    "[[]]": [[]],
    "[null]": [None],
    "[2**40]": [2**40],
    "[true]": [True],
    "[1, true]": [1, True],
    "[1, 0.5]": [1, 0.5],
    "[half a character]": [HALF],
    "{a: 1}": {"a": 1},
    "long key": {"a" * 5000: 1},
    "deep": nested(900),
}

# Every option on, so that each value is read by the code behind its field.
SAMPLING = {
    "model": "tiny",
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 3,
    "min_p": 0.05,
    "min_tokens_to_keep": 2,
    "xtc_probability": 0.5,
    "repetition_penalty": 1.1,
    "presence_penalty": 0.5,
    "frequency_penalty": 0.5,
    "logit_bias": {"5": 1.0},
    "stream_options": {"include_usage": True},
}
SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "string"}},
    "required": ["a"],
}
CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "f", "arguments": '{"a": "hi"}'},
}
IMAGE = "data:image/png;base64,iVBORw0KGgo="
BODIES = {
    "/v1/chat/completions": {
        **SAMPLING,
        "max_tokens": 1,
        "stop": ["hi hi"],
        "logprobs": True,
        "top_logprobs": 2,
        "reasoning": {"effort": True},
        "chat_template_kwargs": {"enable_thinking": True},
        "tools": [
            {"type": "function", "function": {"name": "f", "parameters": SCHEMA}}
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "hi", "tool_calls": [CALL]},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image_url", "image_url": {"url": IMAGE}},
                ],
            },
        ],
    },
    "/v1/completions": {
        **SAMPLING,
        "prompt": "hi hi",
        "max_tokens": 1,
        "stop": ["hi hi"],
        "logprobs": 2,
    },
    "/v1/messages": {
        **SAMPLING,
        "max_tokens": 1,
        "stop_sequences": ["hi hi"],
        "system": [{"type": "text", "text": "hi"}],
        "thinking": {"type": "enabled", "budget_tokens": 1},
        "tool_choice": {"type": "auto"},
        "tools": [{"name": "f", "input_schema": SCHEMA}],
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hi"},
                    {"type": "tool_use", "id": "c1", "name": "f", "input": {"a": "hi"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "c1",
                        "content": [
                            {"type": "text", "text": "hi"},
                            {
                                "type": "image",
                                "source": {"type": "base64", "data": "iVBORw0KGgo="},
                            },
                        ],
                    }
                ],
            },
        ],
    },
    "/v1/responses": {
        **SAMPLING,
        "max_output_tokens": 1,
        "instructions": "hi",
        "metadata": {"a": "hi"},
        "text": {"format": {"type": "text"}},
        "reasoning": {"effort": True},
        "tools": [
            {"type": "function", "name": "f", "parameters": SCHEMA},
            {
                "type": "namespace",
                "name": "n",
                "description": "hi",
                "tools": [{"type": "function", "name": "f", "parameters": SCHEMA}],
            },
        ],
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "hi"}],
            },
            {
                "type": "function_call",
                "call_id": "c1",
                "namespace": "n",
                "name": "f",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "hi"},
                    {"type": "input_image", "image_url": IMAGE},
                ],
            },
        ],
    },
}
TOOL_URLS = [url for url in BODIES if "tools" in BODIES[url]]
PARSERS = {
    "/v1/chat/completions": chat.parse_chat_request,
    "/v1/completions": completions.parse_completion_request,
    "/v1/messages": messages.parse_messages_request,
    "/v1/responses": responses.parse_responses_request,
}


class Watched(dict):
    """A JSON object that notes the path of every field it is asked for."""

    def __init__(self, items: dict, path: tuple, asked: set):
        super().__init__(items)
        self.path, self.asked = path, asked

    def get(self, key, default=None):
        self.asked.add((*self.path, key))
        return super().get(key, default)


def watched(value, asked: set, path: tuple = ()):
    if path:
        asked.add(path)
    if isinstance(value, dict):
        inner = {k: watched(v, asked, (*path, k)) for k, v in value.items()}
        return Watched(inner, path, asked)
    if isinstance(value, list):
        return [watched(v, asked, (*path, i)) for i, v in enumerate(value)]
    return value


def fields_read(url: str) -> list[tuple]:
    """The path of every field the endpoint's parser asks for, sent or not."""
    asked: set[tuple] = set()
    PARSERS[url](watched(BODIES[url], asked), "tiny")
    return sorted(asked, key=str)


def with_value(body, path: tuple, value):
    if not path:
        return value
    key, rest = path[0], path[1:]
    if isinstance(body, list):
        return [
            with_value(v, rest, value) if i == key else v for i, v in enumerate(body)
        ]
    return {**body, key: with_value(body.get(key), rest, value)}


@contextlib.contextmanager
def listening(engine, tokenizer, mode="off"):
    defaults = RequestDefaults(compatibility_mode=mode)
    served = Served(engine, tokenizer, "tiny", defaults=defaults)
    httpd = BeamServer(served, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()


MARKS = ("<think>", "</think>", "<tool_call>", "</tool_call>")


@pytest.fixture(scope="module")
def server():
    engine = Engine(tiny_llama(), max_context=128).start()
    # One that takes tools, so that their values are read.
    tokenizer = TokenizerWrapper(
        word_tokenizer(MARKS, TEMPLATE)._tokenizer,
        tool_call_start=MARKS[2],
        tool_call_end=MARKS[3],
        tool_parser=json_tools.parse_tool_call,
    )
    with listening(engine, tokenizer) as httpd:
        yield httpd
    engine.stop()


# The last event of an answer; the other two APIs name none and send [DONE].
LAST_EVENTS = {
    "/v1/messages": ("message_stop",),
    "/v1/responses": ("response.completed", "response.incomplete"),
}
# What an error in a stream is called when the client made it.
CLIENT_ERRORS = ("invalid_request_error", "context_length_exceeded", "unsupported")


def strict_json(text: str | bytes):
    def refuse(constant: str):
        raise ValueError(f"{constant} is no JSON")

    value = json.loads(text, parse_constant=refuse)
    if holds_half(value):
        raise ValueError("half of a character has no UTF-8")
    return value


def sse_events(raw: bytes) -> list[tuple[str, str]]:
    """The name and the data of each event; ValueError for what is none."""
    *blocks, rest = raw.decode().split("\n\n")
    if rest:
        raise ValueError("the last event is cut")
    events = []
    for block in blocks:
        fields: dict[str, str] = {}
        for line in block.split("\n"):
            name, colon, value = line.partition(": ")
            if not colon or name in fields or name not in ("", "event", "data"):
                raise ValueError(f"{line!r} is no line of an event")
            fields[name] = value
        if "data" in fields:
            events.append((fields.get("event", ""), fields["data"]))
        elif "event" in fields:
            raise ValueError("an event has no data")
    return events


def stream_error(url: str, raw: bytes) -> dict | None:
    """The error a whole stream ends with, None for an answer; ValueError for a
    stream without the end its API gives it."""
    events = sse_events(raw)
    is_named = url in LAST_EVENTS
    if not is_named and (not events or events.pop() != ("", "[DONE]")):
        raise ValueError("the stream does not end with [DONE]")
    payloads = [strict_json(data) for _, data in events]
    if not payloads:
        raise ValueError("the stream has no event")
    if is_named:
        kinds = [payload["type"] for payload in payloads]
        if kinds != [name for name, _ in events]:
            raise ValueError("an event has another name than its data")
        failed = [kind == "error" for kind in kinds]
        is_whole = kinds[-1] in LAST_EVENTS[url]
    else:
        failed = ["error" in payload for payload in payloads]
        choices = [c for payload in payloads for c in payload.get("choices", ())]
        is_whole = any(choice.get("finish_reason") for choice in choices)
    if any(failed[:-1]):
        raise ValueError("the stream goes on behind an error")
    if failed[-1]:
        return payloads[-1].get("error", payloads[-1])
    if not is_whole:
        raise ValueError("the stream ends before the answer does")
    return None


def read_answer(url: str, status: int, kind: str, raw: bytes) -> tuple[int, dict]:
    """The status and the body; for a stream the status of the error in it. An
    answer that is broken is the server's error."""
    try:
        if kind != "text/event-stream":
            return status, strict_json(raw)
        error = stream_error(url, raw)
    except ValueError as e:
        return 500, {"error": {"message": f"the answer is broken: {e}"}}
    if error is None:
        return status, {}
    # The error event of Responses has a code alone.
    called = error["code"] if error.get("type") == "error" else error["type"]
    return 400 if called in CLIENT_ERRORS else 500, {"error": error}


def send(server, url: str, body) -> tuple[int, str, bytes]:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    conn.request("POST", url, body=raw)
    resp = conn.getresponse()
    answer = resp.read()
    conn.close()
    return resp.status, resp.getheader("Content-Type"), answer


def post(server, url: str, body) -> tuple[int, dict]:
    return read_answer(url, *send(server, url, body))


def refusal(server, url: str, body) -> str:
    status, out = post(server, url, body)
    assert status == 400, out
    return out["error"]["message"]


def check_values(server, url: str, body: dict, paths) -> None:
    """Sends the body once for each path and value; none may be a 500."""
    wrong = []
    for path in paths:
        for name, value in VALUES.items():
            status, out = post(server, url, with_value(body, path, value))
            assert server.served.engine.alive, f"{path} = {name} ended the worker"
            if status >= 500 or (status >= 400 and len(out["error"]["message"]) > 1100):
                wrong.append((path, name, status, out["error"]["message"][:80]))
    assert not wrong, f"{len(wrong)} values, the first: {wrong[:5]}"


@pytest.mark.parametrize("url", BODIES)
def test_no_value_in_any_field_is_the_servers_error(server, url):
    assert post(server, url, BODIES[url])[0] == 200
    fields = fields_read(url)
    # Read by the parser and not in the body above.
    assert ("presence_context_size",) in fields and ("seed",) in fields
    check_values(server, url, BODIES[url], fields)


@pytest.mark.parametrize("url", BODIES)
def test_a_stream_that_is_cut_is_the_servers_error(server, url):
    status, kind, whole = send(server, url, {**BODIES[url], "stream": True})
    assert read_answer(url, status, kind, whole) == (200, {})
    ends = [found.end() for found in re.finditer(b"\n\n", whole)]
    assert len(ends) > 2
    broken = [whole[:end] for end in (0, *ends[:-1], *(end - 1 for end in ends))]
    broken.append(whole.replace(b'{"', b'"', 1))
    broken.append(whole.replace(b'{"', b'{"a": NaN, "', 1))
    for raw in broken:
        assert read_answer(url, status, kind, raw)[0] == 500, raw[-200:]


@pytest.mark.parametrize("url", BODIES)
@pytest.mark.parametrize(
    "error, status",
    [
        (InvalidRequest("too much"), 400),
        (EngineDead("too much"), 500),
        (RuntimeError("too much"), 500),
    ],
)
def test_an_error_inside_a_stream_is_its_makers(
    server, monkeypatch, url, error, status
):
    def submit(request):
        result = ResultStream(request, lambda _: None)
        result.put(TokenEvent(token=6, logprob=-1.0, finish_reason=None))
        result.put(error)
        return result

    monkeypatch.setattr(server.served.engine, "submit", submit)
    got, out = post(server, url, {**BODIES[url], "stream": True})
    assert got == status and "too much" in out["error"]["message"]


def reading_effort(name: str, words: list[str]):
    """A tokenizer whose template takes these words alone as `name`."""
    check = (
        f"{{% if {name} is defined and {name} not in {words} %}}"
        "{{ raise_exception('unknown reasoning effort') }}{% endif %}"
    )
    return word_tokenizer(MARKS, TEMPLATE + check)


ARGUMENTS = {
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 1,
    "chat_template_kwargs": {},
}


@pytest.mark.parametrize("words", [["low", "high"], []], ids=["two words", "no word"])
@pytest.mark.parametrize("name", [*EFFORT_KWARGS, "reasoning_mode"])
@pytest.mark.parametrize("mode", compatibility.MODES)
def test_no_effort_that_a_template_refuses_is_the_servers_error(
    server, name, words, mode
):
    paths = [("chat_template_kwargs", name), ("reasoning_effort",)]
    tokenizer = reading_effort(name, words)
    with listening(server.served.engine, tokenizer, mode) as httpd:
        check_values(httpd, "/v1/chat/completions", ARGUMENTS, paths)


@pytest.mark.parametrize("stream", [False, True])
def test_no_template_argument_is_the_servers_error(server, stream):
    # Those that the server or one of its formats reads itself.
    names = (
        *EFFORT_KWARGS,
        "enable_thinking",
        "thinking",
        "preserve_thinking",
        "padding",
        "return_tensors",
        "tokenizer_kwargs",
    )
    paths = [("chat_template_kwargs", name) for name in names]
    tokenizer = reading_effort("reasoning_effort", ["low", "high"])
    with listening(server.served.engine, tokenizer) as httpd:
        body = {**ARGUMENTS, "stream": stream}
        assert post(httpd, "/v1/chat/completions", body)[0] == 200
        check_values(httpd, "/v1/chat/completions", body, paths)


@pytest.mark.parametrize("value", [["low"], {"a": 1}, 3, 0.5])
def test_an_effort_that_is_no_word_is_refused_by_its_field(value):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"reasoning_effort": value},
    }
    with pytest.raises(chat.ApiError, match="must be a word") as err:
        chat.parse_chat_request(body, "tiny")
    assert err.value.param == "chat_template_kwargs"


@pytest.mark.parametrize("penalty", ["repetition", "presence", "frequency"])
def test_a_penalty_window_longer_than_the_text_is_all_of_it(server, penalty):
    body = {
        "prompt": [3, 4, 5, 6] * 4,
        "max_tokens": 8,
        f"{penalty}_penalty": 1.5,
        f"{penalty}_context_size": 100,
    }
    status, whole = post(server, "/v1/completions", body)
    assert status == 200
    for size in (2**31 - 1, 2**31, 2**32, 2**64, 1e300):
        body[f"{penalty}_context_size"] = size
        status, out = post(server, "/v1/completions", body)
        assert status == 200, out
        assert out["choices"][0]["text"] == whole["choices"][0]["text"]


@pytest.mark.parametrize("url", [*BODIES, "/health/reset-peak"])
@pytest.mark.parametrize(
    "body, reason",
    [
        (b'{"max_tokens": ' + b"9" * 5000 + b"}", "digits"),
        (b'{"a": ' + b"[" * 200_000 + b"]" * 200_000 + b"}", "nested deeper"),
        (b'{"a": ' + b"[" * 1000 + b"]" * 1000 + b"}", "nested deeper"),
    ],
    ids=["long integer", "too deep to read", "too deep to write"],
)
def test_json_that_python_cannot_hold_is_refused(server, url, body, reason):
    assert reason in refusal(server, url, body)


def test_a_body_of_a_thousand_levels_is_read(server):
    body = {"input": "hi", "max_output_tokens": 1, "ignored": nested(999)}
    assert post(server, "/v1/responses", body)[0] == 200


@pytest.mark.parametrize("url", BODIES)
@pytest.mark.parametrize("number", [b"1e999", b"-1e999", b"NaN", b"Infinity"])
def test_a_number_that_is_not_finite_is_refused_by_its_field(server, url, number):
    body = json.dumps(BODIES[url]).encode()
    body = body[:-1] + b', "metadata": {"a": [1, ' + number + b"]}}"
    status, out = post(server, url, body)
    assert status == 400
    message = "metadata holds a number that is not finite"
    assert out["error"]["message"] == message
    assert out["error"].get("param") == (None if url == "/v1/messages" else "metadata")


def test_the_check_of_a_wide_body_copies_nothing():
    body = {"prompt": list(range(200_000)), "rows": [[]] * 200_000}
    tracemalloc.start()
    try:
        assert unreadable(body) is None
        _, most = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # A copy of either list is 1.6 MB.
    assert most < 100_000


@pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", "Infinity"])
def test_past_arguments_are_read_alike_as_text_and_as_an_object(server, number):
    arguments = f'{{"a": [{number}]}}'
    for written in (json.dumps(arguments), arguments):
        call = f'{{"function": {{"name": "f", "arguments": {written}}}}}'
        body = f'{{"messages": [{{"role": "assistant", "tool_calls": [{call}]}}]}}'
        message = refusal(server, "/v1/chat/completions", body.encode())
        assert message.endswith("holds a number that is not finite")


@pytest.mark.parametrize(
    "prompt", [[True], [False], [1, True], [True, 1], [1, 2, 3, True], [1, True, 2]]
)
def test_a_boolean_is_no_token_id(server, prompt):
    body = {"prompt": prompt, "max_tokens": 1}
    status, out = post(server, "/v1/completions", body)
    assert server.served.engine.alive
    assert status == 400 and out["error"]["param"] == "prompt"


def without_vocabulary_size():
    model = tiny_llama()
    model.args.vocab_size = None
    # A second table: which of them the tokens index is not said.
    model.positions = nn.Embedding(8, 4)
    mx.eval(model.parameters())
    return model


def test_without_a_vocabulary_size_only_what_needs_it_is_refused(caplog):
    with (
        Engine(without_vocabulary_size(), max_context=64) as engine,
        listening(engine, word_tokenizer(MARKS, TEMPLATE)) as httpd,
    ):
        assert any("names no vocabulary size" in line for line in caplog.messages)
        body = {"prompt": "hi hi", "max_tokens": 2, "temperature": 0.7}
        filters = {"top_k": 5, "min_p": 0.1, "min_tokens_to_keep": 2}
        for unread in (
            {"top_p": 0.9},
            {"min_tokens_to_keep": 2},
            {**filters, "xtc_probability": 0.5, "temperature": 0},
        ):
            status, out = post(httpd, "/v1/completions", {**body, **unread})
            assert status == 200, out
        body["min_p"] = 0.1
        for name, value in {
            "prompt": [3, 4],
            "logit_bias": {"5": 1},
            "top_k": 5,
            "min_tokens_to_keep": 2,
            "xtc_probability": 0.5,
        }.items():
            message = refusal(httpd, "/v1/completions", {**body, name: value})
            assert message.startswith(name) and message.endswith("is unknown")
        # It moves the likeliest token as well.
        greedy = {**body, "temperature": 0, "logit_bias": {"5": 1}}
        assert "is unknown" in refusal(httpd, "/v1/completions", greedy)
        assert engine.alive


def test_the_start_needs_a_vocabulary_size_for_active_filters_alone():
    engine = Engine(without_vocabulary_size(), max_context=1024)
    tokenizer = word_tokenizer(MARKS, TEMPLATE)

    def reason(**flags) -> str:
        defaults = RequestDefaults.resolve(flags=flags)
        try:
            check_default_request(tokenizer, defaults, engine, engine)
        except ValueError as e:
            return str(e)
        return ""

    assert reason(top_k=5, temperature=0.0) == ""
    assert "top_k is not served" in reason(top_k=5, temperature=0.7)


def test_the_smallest_repetition_penalty_fits_the_shortest_float(server):
    smallest = 0.01
    logits = mx.array([[600.0, -600.0, 1.0]], mx.float16)
    out = make_repetition_penalty(smallest)(mx.array([0, 1]), logits)
    assert mx.all(mx.isfinite(out)).item()
    body = {"prompt": [3, 4, 5], "max_tokens": 2, "logprobs": 2}
    url = "/v1/completions"
    assert post(server, url, {**body, "repetition_penalty": smallest})[0] == 200
    message = refusal(server, url, {**body, "repetition_penalty": 0.0099})
    assert message == "repetition_penalty must be at least 0.01"


def test_past_arguments_that_python_cannot_hold_are_refused(server):
    for text in ('{"a": ' + "9" * 5000 + "}", "[" * 200_000 + "]" * 200_000):
        call = {"function": {"name": "f", "arguments": text}}
        past = {"role": "assistant", "content": "", "tool_calls": [call]}
        message = refusal(server, "/v1/chat/completions", {"messages": [past]})
        assert "messages[0].tool_calls[0].function.arguments" in message


def tool_named(name: str, url: str) -> list[dict]:
    if url == "/v1/chat/completions":
        return [{"type": "function", "function": {"name": name}}]
    return [{"name": name, **({} if url == "/v1/messages" else {"type": "function"})}]


@pytest.mark.parametrize("reads_it", [False, True], ids=["raises", "reads another"])
@pytest.mark.parametrize(
    "url, field, value",
    [
        ("/v1/completions", "prompt", HALF),
        ("/v1/completions", "stop", HALF),
        ("/v1/chat/completions", "stop", [HALF]),
        ("/v1/messages", "stop_sequences", [HALF]),
        ("/v1/chat/completions", "chat_template_kwargs", {"city": [HALF]}),
        *((url, "tools", tool_named(HALF, url)) for url in TOOL_URLS),
    ],
)
def test_half_a_character_is_refused_by_that_name(server, url, field, value, reads_it):
    # The tokenizer of the server raises; this one has an id for any character.
    tokenizer = wrapped() if reads_it else server.served.tokenizer
    turns = {"/v1/completions": "prompt", "/v1/responses": "input"}
    turn = "hi" if url in turns else [{"role": "user", "content": "hi"}]
    body = {turns.get(url, "messages"): turn, "max_tokens": 1, field: value}
    with listening(server.served.engine, tokenizer) as httpd:
        status, out = post(httpd, url, body)
    assert status == 400
    named = "a tool name" if field == "tools" else field
    assert out["error"]["message"].startswith(f"{named} holds half of a character")
    # Anthropic's errors name no field.
    assert out["error"].get("param") == (None if url == "/v1/messages" else field)


CUT_SCHEMA = {"type": "object", "properties": {HALF: {"enum": [HALF]}}}
CUT_CALL = {"name": HALF, "arguments": json.dumps({HALF: [HALF]})}
CUT = {
    "/v1/chat/completions": {
        "messages": [
            {"role": "system", "content": HALF},
            {"role": "user", "content": [{"type": "text", "text": HALF}] * 2},
            {
                "role": "assistant",
                "content": HALF,
                "reasoning_content": HALF,
                "tool_calls": [{"id": HALF, "type": "function", "function": CUT_CALL}],
            },
            {"role": "tool", "tool_call_id": HALF, "content": HALF},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "description": HALF,
                    "parameters": CUT_SCHEMA,
                },
            }
        ],
    },
    "/v1/messages": {
        "system": HALF,
        "messages": [
            {"role": "user", "content": HALF},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": HALF},
                    {"type": "text", "text": HALF},
                    {"type": "tool_use", "id": HALF, "name": HALF, "input": {HALF: 1}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": HALF, "content": HALF}
                ],
            },
        ],
        "tools": [{"name": "f", "description": HALF, "input_schema": CUT_SCHEMA}],
    },
    "/v1/responses": {
        "instructions": HALF,
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": HALF}]},
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": HALF}],
            },
            {"type": "function_call", "call_id": HALF, **CUT_CALL},
            {"type": "function_call_output", "call_id": HALF, "output": HALF},
        ],
        "tools": [
            {
                "type": "function",
                "name": "f",
                "description": HALF,
                "parameters": CUT_SCHEMA,
            }
        ],
    },
}
CUT_FIELDS = {
    "/v1/chat/completions": ("messages", "tools"),
    "/v1/messages": ("messages", "system", "tools"),
    "/v1/responses": ("input", "instructions", "tools"),
}


def parsed(url: str, body: dict) -> chat.ChatRequest:
    req = PARSERS[url](body, "tiny")
    return getattr(req, "chat", req)


@pytest.mark.parametrize("url", CUT)
def test_half_a_character_in_a_conversation_is_read_as_u_fffd(url):
    # Written as JSON, also the half in the arguments, which are JSON in a string.
    sent = json.dumps(CUT[url])
    got = parsed(url, json.loads(sent))
    want = parsed(url, json.loads(sent.replace("\\ud83d", "\\ufffd")))
    for name in [part.name for part in dataclasses.fields(got)]:
        # A string shows a half as its escape there.
        assert "ud83d" not in repr(getattr(got, name)), name
        if name != "replaced":
            assert getattr(got, name) == getattr(want, name), name


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["auto", "none"])
def test_responses_repeats_no_half_of_a_character(server, stream, choice):
    url = "/v1/responses"
    body = {**CUT[url], "metadata": {HALF: HALF}, "tool_choice": choice}
    sent = json.dumps({**body, "max_output_tokens": 1, "stream": stream}).encode()
    status, kind, raw = send(server, url, sent)
    assert read_answer(url, status, kind, raw)[0] == 200, raw
    events = [strict_json(data) for _, data in sse_events(raw)] if stream else []
    answers = [e["response"] for e in events if "response" in e] or [json.loads(raw)]
    assert len(answers) == (3 if stream else 1)
    read = json.loads(json.dumps(body).replace("\\ud83d", "\\ufffd"))
    read["tools"] = [{"strict": None, **tool} for tool in read["tools"]]
    for answer in answers:
        for name in ("instructions", "metadata", "tools"):
            assert answer[name] == read[name]
    assert b"ud83d" not in raw


def test_an_error_repeats_no_half_of_a_character(server):
    """A strict reader of JSON takes none, and the client could not tell why."""
    body = json.dumps({"input": [{"type": HALF}]}).encode()
    status, out = read_answer("/v1/responses", *send(server, "/v1/responses", body))
    assert status == 400 and "hi \ufffd" in out["error"]["message"]


def test_a_tool_result_that_is_an_object_is_read_as_text():
    output = {"city": "Köln " + HALF, HALF: "東京"}
    body = {"input": [{"type": "function_call_output", "output": output}]}
    req = responses.parse_responses_request(body, "m").chat
    assert req.messages[0]["content"] == (
        '{"city": "Köln hi \ufffd", "hi \ufffd": "東京"}'
    )
    assert req.replaced == ("input",)


@pytest.mark.parametrize("url", CUT)
def test_the_log_names_each_field_of_a_cut_character_once(server, url, caplog):
    with listening(server.served.engine, server.served.tokenizer) as httpd:
        for _ in range(2):
            status, out = post(httpd, url, {**CUT[url], "max_tokens": 1})
            assert status == 200, out
    said = [line for line in caplog.messages if "holds half of a character" in line]
    assert [line.split(" holds half")[0] for line in said] == [
        f"{url}: {field}" for field in CUT_FIELDS[url]
    ]


@pytest.mark.parametrize("reads_it", [False, True], ids=["raises", "reads another"])
def test_a_cut_character_leaves_the_start_of_the_prompt_the_same(reads_it):
    # What the prompt cache holds of one turn is the start of the next.
    tokenizer = wrapped() if reads_it else word_tokenizer(MARKS, TEMPLATE)
    turns = [
        {"role": "user", "content": HALF},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "hi hi"},
    ]

    def prompt(messages: list[dict]) -> list[int]:
        body = json.loads(json.dumps({"messages": messages}))
        return chat.build_prompt(tokenizer, chat.parse_chat_request(body, "m"))

    first = prompt(turns[:1])
    assert len(first) > 1 and prompt(turns[:1]) == first
    assert prompt(turns)[: len(first)] == first


def test_half_a_character_is_replaced_at_any_depth():
    value = [HALF]
    for _ in range(990):
        value = [value]
    call = {"function": {"name": "f", "arguments": {"a": value}}}
    past = {"role": "assistant", "tool_calls": [call]}
    req = chat.parse_chat_request({"messages": [past]}, "m")
    read = req.messages[0]["tool_calls"][0]["function"]["arguments"]["a"]
    while isinstance(read, list):
        read = read[0]
    assert read == "hi \ufffd"


def _past_call(arguments):
    return {"type": "function_call", "name": "f", "arguments": arguments}


_IMAGE = {"type": "image", "source": {"type": "base64", "data": "@"}}
_INPUT_IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,@"}
_TEXT = {"type": "text", "text": "hi"}
# In a tool result an image that cannot be read is no error, but a PDF is.
_PDF = {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"}
_INPUT_PDF = {
    "type": "input_image",
    "image_url": "data:application/pdf;base64,JVBERi0x",
}


@pytest.mark.parametrize(
    "url, body, place",
    [
        (
            "/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [CALL, {"function": {"arguments": "{"}}],
                    }
                ]
            },
            "messages[0].tool_calls[1].function.arguments",
        ),
        (
            "/v1/responses",
            {"instructions": "hi", "input": [_past_call("{}"), _past_call("{")]},
            "input[1].arguments",
        ),
        (
            "/v1/responses",
            {
                "instructions": "hi",
                "input": [
                    {"role": "user", "content": "hi"},
                    {"role": "user", "content": [{"type": "input_text"}, _INPUT_IMAGE]},
                ],
            },
            "input[1].content[1]",
        ),
        (
            "/v1/responses",
            {
                "input": [
                    _past_call("{}"),
                    {
                        "type": "function_call_output",
                        "output": [{"type": "input_text"}, _INPUT_PDF],
                    },
                ]
            },
            "input[1].output[1]",
        ),
        (
            "/v1/responses",
            {
                "input": [
                    _past_call("{}"),
                    {"type": "function_call_output", "output": "hi"},
                    _past_call("{"),
                ]
            },
            "input[2].arguments",
        ),
        (
            "/v1/responses",
            {"input": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
            "input[0].content[0].text",
        ),
        (
            "/v1/responses",
            {"input": [{"type": "function_call_output", "output": [{"type": "x"}]}]},
            "input[0].output[0]",
        ),
        (
            "/v1/responses",
            {"input": [{"type": "reasoning", "content": [{}, {"text": 5}]}]},
            "input[0].content[1].text",
        ),
        (
            "/v1/responses",
            {
                "input": "hi",
                "tools": [
                    {"type": "function", "function": {"parameters": {"required": 1}}}
                ],
            },
            "tools[0].function.parameters.required",
        ),
        ("/v1/responses", {"input": "hi", "instructions": 5}, "instructions"),
        (
            "/v1/messages",
            {
                "messages": [
                    {"role": "user", "content": [{"type": "tool_result", "content": 5}]}
                ]
            },
            "messages[0].content[0].content",
        ),
        (
            "/v1/messages",
            {
                "system": "hi",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "content": [_TEXT]},
                            {"type": "tool_result", "content": "hi"},
                            _TEXT,
                            _IMAGE,
                        ],
                    }
                ],
            },
            "messages[0].content[3]",
        ),
        (
            "/v1/messages",
            {
                "system": "hi",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "content": "hi"},
                            {
                                "type": "tool_result",
                                "content": [_TEXT, {"type": "image", "source": _PDF}],
                            },
                        ],
                    },
                ],
            },
            "messages[1].content[1].content[1]",
        ),
    ],
)
def test_an_error_names_the_place_the_client_wrote(url, body, place):
    with pytest.raises(chat.ApiError) as err:
        PARSERS[url](body, "tiny", vision=True)
    assert err.value.message.startswith(place)
    assert err.value.param == place.split("[")[0]


@pytest.mark.parametrize("url", ["/v1/chat/completions", "/v1/responses"])
def test_an_empty_prompt_names_the_field_of_the_turns(server, url):
    field = "input" if url == "/v1/responses" else "messages"
    body = {field: [{"role": "user", "content": "hi"}]}
    with listening(server.served.engine, word_tokenizer(MARKS, "{{ '' }}")) as httpd:
        status, out = post(httpd, url, body)
    assert status == 400 and out["error"]["message"] == "the prompt is empty"
    assert out["error"]["param"] == field


def test_half_a_character_in_tools_that_are_not_offered_is_no_reason(server):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tool_named(HALF, "/v1/chat/completions"),
        "tool_choice": "none",
        "max_tokens": 1,
    }
    assert post(server, "/v1/chat/completions", body)[0] == 200


def test_half_a_character_beside_an_image_is_replaced():
    texts = []

    class Frontend:
        def build(self, messages, images, template_kwargs, max_image_tokens=None):
            texts.append(messages[0]["content"][0]["text"])
            return Built([[1]], list(images))

    url = {"url": "data:image/png;base64,AA=="}
    parts = [{"type": "text", "text": HALF}, {"type": "image_url", "image_url": url}]
    body = {"messages": [{"role": "user", "content": parts}]}
    req = chat.parse_chat_request(body, "m", vision=True)
    chat.build_prompt(StubTokenizer(), req, Frontend())
    assert texts == ["hi \ufffd"]


def test_an_id_with_half_a_character_pairs_a_call_with_its_result(server):
    # mistral-common refuses a result whose id is not the one of a call.
    call = {"type": "tool_use", "id": HALF, "name": "f", "input": {}}
    result = {"type": "tool_result", "tool_use_id": HALF, "content": "hi"}
    body = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [call]},
            {"role": "user", "content": [result]},
        ]
    }
    with listening(server.served.engine, wrapped()) as httpd:
        status, out = post(httpd, "/v1/messages/count_tokens", body)
    assert status == 200, out


@pytest.mark.parametrize("token", [-1, 9999, 2**40])
def test_echo_of_an_unknown_token_id_is_refused(server, token):
    body = {"prompt": [1, token], "echo": True, "max_tokens": 1}
    assert "token id" in refusal(server, "/v1/completions", body)


def _with_schema(url: str, schema) -> dict:
    if url == "/v1/chat/completions":
        tool = {"type": "function", "function": {"name": "f", "parameters": schema}}
        return {"messages": [{"role": "user", "content": "hi"}], "tools": [tool]}
    if url == "/v1/messages":
        tool = {"name": "f", "input_schema": schema}
        return {"messages": [{"role": "user", "content": "hi"}], "tools": [tool]}
    tool = {"type": "function", "name": "f", "parameters": schema}
    return {"input": "hi", "tools": [tool]}


@pytest.mark.parametrize("url", TOOL_URLS)
@pytest.mark.parametrize(
    "schema, part",
    [
        ({"required": 123}, ".required must be"),
        ({"required": "a"}, ".required must be"),
        ({"required": [{"a": 1}]}, ".required must be"),
        ({"required": False}, ".required must be"),
        ({"required": 0}, ".required must be"),
        ({"required": ""}, ".required must be"),
        ({"properties": {"a": {"type": {"b": 1}}}}, ".properties.a: type must be"),
        ({"properties": {"a": {"type": [["b"]]}}}, ".properties.a: type must be"),
        ({"properties": {"a": {"type": 5}}}, ".properties.a: type must be"),
        ({"properties": {"a": {"type": False}}}, ".properties.a: type must be"),
        (
            {"properties": {"a": {"type": ["string", True]}}},
            ".properties.a: type must be",
        ),
        (
            {"properties": {"a": {"anyOf": [{"type": "string"}, {"type": 5}]}}},
            ".properties.a: type must be",
        ),
    ],
)
def test_a_schema_that_a_call_could_not_be_checked_by_is_refused(url, schema, part):
    with pytest.raises(chat.ApiError) as err:
        PARSERS[url](_with_schema(url, schema), "tiny")
    assert err.value.param == "tools"
    assert err.value.message.startswith("tools[0].") and part in err.value.message


@pytest.mark.parametrize("url", TOOL_URLS)
@pytest.mark.parametrize(
    "schema",
    [
        None,
        "text",
        [],  # an empty object as PHP writes it
        {"properties": [], "required": None},
        {"required": {}},  # an empty list as some proxies write it
        {"properties": {"a": {}, "b": True, "c": {"type": ["string", None]}}},
        {"properties": {"a": {"type": "string", "required": True}}},
    ],
)
def test_any_other_odd_schema_is_taken(url, schema):
    PARSERS[url](_with_schema(url, schema), "tiny")


@pytest.mark.parametrize("url", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize(
    "tool, place",
    [
        ({"function": {"input_schema": {"required": 1}}}, ".function.input_schema"),
        (
            {"function": {"parameters": {}, "input_schema": {"required": 1}}},
            ".function.input_schema",
        ),
        ({"parameters": {"required": 1}}, ".parameters"),
    ],
)
def test_the_schema_that_a_call_is_checked_by_is_checked(url, tool, place):
    field = "input" if url == "/v1/responses" else "messages"
    turns = [{"role": "user", "content": "hi"}]
    body = {field: turns, "tools": [{"type": "function", **tool}]}
    with pytest.raises(chat.ApiError) as err:
        PARSERS[url](body, "tiny")
    assert err.value.message.startswith(f"tools[0]{place}.required must be")


def test_tools_that_may_not_be_called_are_still_a_list(server):
    body = {"input": "hi", "tool_choice": "none", "max_output_tokens": 1}
    for tools in (5, False, 0, "", {}):
        assert "list" in refusal(server, "/v1/responses", {**body, "tools": tools})
    # Agents offer this one on their own.
    hosted = [{"type": "web_search"}]
    status, out = post(server, "/v1/responses", {**body, "tools": hosted})
    assert status == 200 and out["tools"] == hosted


@pytest.mark.parametrize(
    "settings",
    [
        {"return_tensors": "np"},
        {"padding": "max_length", "max_length": 10**9},
        {"tokenizer_kwargs": {"return_tensors": "np"}},
    ],
)
def test_a_setting_of_the_tokenizer_is_no_template_variable(server, settings):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "chat_template_kwargs": settings,
    }
    message = refusal(server, "/v1/chat/completions", body)
    assert f"chat_template_kwargs.{next(iter(settings))} is" in message


def test_a_setting_of_the_tokenizer_that_is_off_is_taken(server):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "chat_template_kwargs": {"padding": False, "tokenizer_kwargs": {}},
    }
    status, out = post(server, "/v1/chat/completions", body)
    assert status == 200, out


def test_a_refusal_keeps_both_ends_of_a_long_message(server):
    body = {**BODIES["/v1/chat/completions"], "reasoning_effort": "x" * 10_000}
    message = refusal(server, "/v1/chat/completions", body)
    assert message.startswith("unknown reasoning_effort 'xxx")
    assert message.endswith("max, ultra") and "characters left out" in message
    assert len(message) < 1100


def test_a_made_up_field_name_is_cut_in_param_too(server):
    status, out = post(server, "/v1/chat/completions", {"x" * 10_000: math.nan})
    assert status == 400 and len(out["error"]["param"]) < 1100


def test_a_long_request_line_is_cut_in_the_answer_and_in_the_log(server, caplog):
    with (
        caplog.at_level(logging.INFO, "mlx_beam.server"),
        socket.create_connection(("127.0.0.1", server.server_port), 10) as conn,
    ):
        conn.sendall(b"X" * 50_000 + b" / HTTP/1.1\r\n\r\n")
        answer = b"".join(iter(lambda: conn.recv(65536), b""))
    assert b" 501 " in answer.split(b"\r\n")[0] and len(answer) < 5000
    assert caplog.messages and max(map(len, caplog.messages)) < 1200


def test_control_characters_of_a_path_are_masked_in_the_log(server, caplog):
    with (
        caplog.at_level(logging.INFO, "mlx_beam.server"),
        socket.create_connection(("127.0.0.1", server.server_port), 10) as conn,
    ):
        conn.sendall(b"GET /\x1b[2K\x07\x9b HTTP/1.1\r\n\r\n")
        b"".join(iter(lambda: conn.recv(65536), b""))
    assert any(r"GET /\x1b[2K\x07\x9b HTTP/1.1" in line for line in caplog.messages)
    assert all(line.isprintable() for line in caplog.messages)


def test_a_client_on_a_descriptor_past_1024_is_watched(server, monkeypatch):
    def submit(request):
        # A second event, so that the server looks for the client in between.
        result = ResultStream(request, lambda _: None)
        for token, finish in ((3, None), (4, None), (5, "length")):
            result.put(TokenEvent(token=token, logprob=-1.0, finish_reason=finish))
        return result

    watched_on = []
    is_gone = Handler._client_gone

    def client_gone(handler):
        watched_on.append(handler.connection.fileno())
        return is_gone(handler)

    monkeypatch.setattr("mlx_beam.server.DISCONNECT_CHECK_S", 0.0)
    monkeypatch.setattr(Handler, "_client_gone", client_gone)
    monkeypatch.setattr(server.served.engine, "submit", submit)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 2048), hard))
    taken = [os.open(os.devnull, os.O_RDONLY) for _ in range(1024)]
    try:
        status, out = post(server, "/v1/completions", {"prompt": [3], "max_tokens": 3})
    finally:
        for descriptor in taken:
            os.close(descriptor)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert watched_on and min(watched_on) >= 1024
    assert status == 200, out

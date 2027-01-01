"""What a client reads of an answer, and what the server does once nobody reads it.
The model writes what the test says; everything behind it is the server's."""

import http.client
import json
import queue
import threading
import time
from contextlib import closing

import pytest

import mlx_beam.server as server_module
from mlx_beam._vendor.mlx_lm.tool_parsers import json_tools, qwen3_coder
from mlx_beam.engine import Engine
from mlx_beam.engine.request import ResultStream, TokenEvent
from mlx_beam.server import BeamServer, Served
from tests.stub_tokenizer import EOS, TOOL_END, TOOL_START, StubTokenizer
from tests.test_api import MistralLike
from tests.test_quantized_kv import tiny_llama

CHAT, COMPLETIONS = "/v1/chat/completions", "/v1/completions"
MESSAGES, RESPONSES = "/v1/messages", "/v1/responses"


@pytest.fixture(scope="module")
def engine():
    with Engine(tiny_llama()) as engine:
        yield engine


@pytest.fixture
def serve(engine):
    started = []

    def start(tokenizer=None) -> BeamServer:
        served = Served(engine, tokenizer or StubTokenizer(), "tiny")
        httpd = BeamServer(served, "127.0.0.1", 0)
        # The time shutdown takes, once per test.
        threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
        started.append(httpd)
        return httpd

    yield start
    for httpd in started:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def model_writes(engine, monkeypatch):
    """Makes `tokens` the answer to every request."""

    def script(tokens, finish="stop", cached=0):
        def submit(request):
            result = ResultStream(request, lambda _: None)
            result.prompt_cached = cached
            for token in tokens[:-1]:
                result.put(TokenEvent(token, -0.1))
            is_cut = finish == "length"
            result.put(TokenEvent(tokens[-1], -0.1, finish, response_truncated=is_cut))
            return result

        monkeypatch.setattr(engine, "submit", submit)

    return script


def send(server, url, body) -> http.client.HTTPConnection:
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    conn.request("POST", url, body=json.dumps(body).encode())
    return conn


def post(server, url, body):
    """The answer, of a stream the list of its events."""
    with closing(send(server, url, body)) as conn:
        response = conn.getresponse()
        raw = response.read().decode()
    assert response.status == 200, raw
    if not body.get("stream"):
        return json.loads(raw)
    data = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
    return [json.loads(event) for event in data if event != "[DONE]"]


def chat_body(names, **fields):
    tools = [{"type": "function", "function": {"name": name}} for name in names]
    return {"messages": [{"role": "user", "content": "w1"}], "tools": tools, **fields}


def body_with_tools(url, names, **fields):
    if url == MESSAGES:
        tools = [{"name": name, "input_schema": {"type": "object"}} for name in names]
        body = chat_body([], max_tokens=9)
    elif url == RESPONSES:
        tools = [{"type": "function", "name": name} for name in names]
        body = {"input": "w1"}
    else:
        return chat_body(names, **fields)
    return {**body, "tools": tools, **fields}


def deltas(events):
    return [e["choices"][0]["delta"] for e in events if e["choices"]]


def streamed_calls(url, events):
    """Name and arguments of each call, put together the way a client of the API does."""
    names, texts = {}, {}
    for e in events:
        if url == CHAT:
            for piece in e["choices"][0]["delta"].get("tool_calls", []):
                i, call = piece["index"], piece["function"]
                names[i] = names.get(i, "") + (call.get("name") or "")
                texts[i] = texts.get(i, "") + (call.get("arguments") or "")
        elif e["type"] == "content_block_start":
            names[e["index"]] = e["content_block"]["name"]
        elif e["type"] == "content_block_delta":
            text = e["delta"]["partial_json"]
            texts[e["index"]] = texts.get(e["index"], "") + text
        elif e["type"] == "response.output_item.added":
            names[e["output_index"]] = e["item"]["name"]
        elif e["type"] == "response.function_call_arguments.delta":
            i = e["output_index"]
            texts[i] = texts.get(i, "") + e["delta"]
    assert sorted(names) == sorted(texts) == [0, 1]
    return [(names[i], json.loads(texts[i])) for i in (0, 1)]


@pytest.mark.parametrize("url", [CHAT, MESSAGES, RESPONSES])
@pytest.mark.parametrize(
    "tokenizer, tokens, want",
    [
        (
            StubTokenizer(),
            [TOOL_START, 20, 10, TOOL_END, TOOL_START, 21, 11, TOOL_END, EOS],
            [("w20", {"words": "w10"}), ("w21", {"words": "w11"})],
        ),
        (
            MistralLike(),
            [TOOL_START, 30, TOOL_START, 32, EOS],
            [("good", {"x": 1}), ("other", {"y": 2})],
        ),
    ],
    ids=["a block each", "one block"],
)
def test_streamed_calls_do_not_run_into_each_other(
    serve, model_writes, tokenizer, tokens, want, url
):
    """A client puts the pieces of a call together by its index."""
    model_writes(tokens)
    body = body_with_tools(url, [name for name, _ in want], stream=True)
    assert streamed_calls(url, post(serve(tokenizer), url, body)) == want


def test_the_role_comes_once_in_a_stream(serve, model_writes):
    """Clients put the pieces of a field together: twice is `assistantassistant`."""
    model_writes([10, 11, EOS])
    body = {"messages": [{"role": "user", "content": "w1"}], "stream": True}
    pieces = deltas(post(serve(), CHAT, body))
    assert [d["role"] for d in pieces if "role" in d] == ["assistant"]


@pytest.mark.parametrize("stream", [False, True])
def test_every_whole_call_before_a_cut_one_is_kept(serve, model_writes, stream):
    """A format without an end marker: the limit cuts the third call."""
    model_writes([TOOL_START, 30, TOOL_START, 32, TOOL_START, 31], finish="length")
    body = chat_body(("good", "other", "bad"), stream=stream)
    answer = post(serve(MistralLike()), CHAT, body)
    messages = deltas(answer) if stream else [answer["choices"][0]["message"]]
    calls = [c for m in messages for c in m.get("tool_calls") or []]
    assert [c["function"]["name"] for c in calls] == ["good", "other"]
    text = "".join(m.get("content") or "" for m in messages)
    assert text == '[TOOL_CALLS]bad[ARGS]{"x":'


class Writing(StubTokenizer):
    """Reads the calls of `parser`; the model can write `text` as one token."""

    def __init__(self, parser, text):
        super().__init__()
        self._words[30] = text
        self.tool_parser = parser.parse_tool_call


def one_call(serve, model_writes, parser, text, schema, *, strict=False):
    """The message the client gets for a call of the tool `f`, whose parameter `x`
    has the schema, in the text of the model."""
    model_writes([TOOL_START, 30, TOOL_END, EOS])
    body = chat_body(["f"])
    parameters = {"type": "object", "properties": {"x": schema}}
    body["tools"][0]["function"] |= {"parameters": parameters, "strict": strict}
    answer = post(serve(Writing(parser, text)), CHAT, body)
    return answer["choices"][0]["message"]


@pytest.mark.parametrize(
    "value, kind",
    [
        ("true", "integer"),
        ("false", "number"),
        ("1.5", "integer"),
        ('{"a": 1}', "string"),
        ("[1]", "string"),
        ("null", "string"),
    ],
)
def test_a_value_of_another_type_stays_what_the_model_said(
    serve, model_writes, value, kind
):
    """Made to fit, the tool would run with something else. A strict tool is not
    called with it."""
    text = f'{{"name": "f", "arguments": {{"x": {value}}}}}'
    asked = (serve, model_writes, json_tools, text, {"type": kind})
    [call] = one_call(*asked)["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"x": json.loads(value)}
    assert "repair_actions" not in call
    message = one_call(*asked, strict=True)
    assert "tool_calls" not in message
    assert message["content"] == f"<tool_call>{text}</tool_call>"


@pytest.mark.parametrize(
    "word, want", [("false", False), ("False", False), ("true", True)]
)
def test_a_boolean_between_tags_is_the_one_the_model_wrote(
    serve, model_writes, word, want
):
    text = f"<function=f>\n<parameter=x>\n{word}\n</parameter>\n</function>"
    schema = {"type": "boolean"}
    message = one_call(serve, model_writes, qwen3_coder, text, schema)
    [call] = message["tool_calls"]
    assert json.loads(call["function"]["arguments"])["x"] is want


@pytest.mark.parametrize(
    "url, body, kind",
    [
        (
            MESSAGES,
            {
                "messages": [{"role": "user", "content": "w1"}],
                "max_tokens": 9,
                "tools": [{"name": "w20", "input_schema": {"type": "object"}}],
                "tool_choice": {"type": "none"},
            },
            "text",
        ),
        (
            RESPONSES,
            {
                "input": "w1",
                "tools": [{"type": "function", "name": "w20"}],
                "tool_choice": "none",
            },
            "message",
        ),
    ],
)
def test_a_call_the_client_wants_none_of_is_text(serve, model_writes, url, body, kind):
    model_writes([TOOL_START, 20, TOOL_END, EOS])
    answer = post(serve(), url, body)
    [item] = answer["content" if url == MESSAGES else "output"]
    assert item["type"] == kind
    text = item["text"] if url == MESSAGES else item["content"][0]["text"]
    assert text == "<tool_call>w20 </tool_call>"


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_before_a_stop_sequence_is_there_to_be_run(serve, model_writes, stream):
    """An agent runs a tool on `tool_use`; after `stop_sequence` it would not."""
    model_writes([TOOL_START, 20, TOOL_END, 11, 12, EOS])
    body = {
        "messages": [{"role": "user", "content": "w1"}],
        "max_tokens": 9,
        "tools": [{"name": "w20", "input_schema": {"type": "object"}}],
        "stop_sequences": ["w11"],
        "stream": stream,
    }
    answer = post(serve(), MESSAGES, body)
    if stream:
        blocks = [
            e["content_block"] for e in answer if e["type"] == "content_block_start"
        ]
        [end] = [e["delta"] for e in answer if e["type"] == "message_delta"]
    else:
        blocks, end = answer["content"], answer
    assert [b["type"] for b in blocks] == ["tool_use"]
    assert end["stop_reason"] == "tool_use" and end["stop_sequence"] is None


def cached_tokens(answer) -> list[object]:
    """What each usage in the answer says of the prompt cache, in the words of its
    API."""
    if isinstance(answer, list):
        return [n for part in answer for n in cached_tokens(part)]
    if not isinstance(answer, dict):
        return []
    names = ("cached_tokens", "cache_read_input_tokens")
    found = [answer[name] for name in names if name in answer]
    return found + cached_tokens(list(answer.values()))


USER = {"messages": [{"role": "user", "content": "w1"}]}
IN_THE_STREAM = {"stream": True, "stream_options": {"include_usage": True}}


@pytest.mark.parametrize(
    "url, body, usages",
    [
        (COMPLETIONS, {"prompt": [1, 2, 3, 4]}, 1),
        (RESPONSES, {"input": "w1"}, 1),
        (COMPLETIONS, {"prompt": [1, 2, 3, 4], **IN_THE_STREAM}, 1),
        (CHAT, {**USER, **IN_THE_STREAM}, 1),
        # In message_start and message_delta.
        (MESSAGES, {**USER, "max_tokens": 9, "stream": True}, 2),
        # In response.created, .in_progress and .completed.
        (RESPONSES, {"input": "w1", "stream": True}, 3),
    ],
)
def test_the_usage_names_what_came_from_the_prompt_cache(
    serve, model_writes, url, body, usages
):
    model_writes([10, EOS], cached=2)
    told = cached_tokens(post(serve(), url, body))
    # As text: 2.0 is no count of tokens.
    assert json.dumps(told) == json.dumps([2] * usages)


@pytest.mark.parametrize(
    "tokens, want", [([10, 11, EOS], "w1 w2 w10 w11 "), ([EOS], "w1 w2 ")]
)
def test_a_streamed_echo_is_the_prompt_once_and_then_the_answer(
    serve, model_writes, tokens, want
):
    model_writes(tokens)
    body = {"prompt": [1, 2], "echo": True, "stream": True}
    chunks = post(serve(), COMPLETIONS, body)
    assert "".join(c["choices"][0]["text"] for c in chunks) == want


def test_a_body_over_the_limit_is_refused_before_it_is_read(serve):
    # The body never comes. A server that reads first gives up after its own
    # timeout, so this one is shorter.
    timeout = server_module.SOCKET_TIMEOUT_S / 2
    port = serve().server_port
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout)) as conn:
        conn.putrequest("POST", MESSAGES)
        conn.putheader("Content-Length", str(server_module.MAX_BODY_BYTES + 1))
        conn.endheaders()
        try:
            response = conn.getresponse()
        except TimeoutError:
            pytest.fail("the server waits for the body")
        error = json.loads(response.read())["error"]
    assert response.status == 413 and error["type"] == "request_too_large"


class Watched(ResultStream):
    """An answer that shows when the server has waited for tokens a few times, and
    when it gives the request up."""

    def __init__(self, request, written, is_endless):
        self.is_given_up = threading.Event()
        super().__init__(request, lambda _: self.is_given_up.set())
        self.is_awaited = threading.Event()
        self.is_over = threading.Event()
        self._is_endless = is_endless
        self._waits = 0
        for token in written:
            self.put(TokenEvent(token, -0.1))

    def next_event(self, timeout=None):
        if self.is_over.is_set():
            return None
        if self._is_endless or not self.ready:
            self._waits += 1
            if self._waits > 3:
                self.is_awaited.set()
        if self._is_endless:
            time.sleep(0.001)
            return TokenEvent(10, -0.1)
        return super().next_event(timeout)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "written, is_endless",
    [([], False), ([10], False), ([], True)],
    ids=["before the first token", "in a silence", "while tokens come"],
)
def test_an_answer_nobody_waits_for_is_given_up(
    serve, engine, monkeypatch, written, is_endless, stream
):
    """Else the model writes up to the limit, and takes the place of others. As long
    as the client is there, the server waits with it."""
    monkeypatch.setattr(server_module, "KEEPALIVE_S", 0.01)
    monkeypatch.setattr(server_module, "DISCONNECT_CHECK_S", 0.0)
    answers = queue.Queue()

    def submit(request):
        answer = Watched(request, written, is_endless)
        answers.put(answer)
        return answer

    monkeypatch.setattr(engine, "submit", submit)
    conn = send(serve(), COMPLETIONS, {"prompt": [1, 2, 3], "stream": stream})
    answer = answers.get(timeout=30)
    try:
        assert answer.is_awaited.wait(30)
        assert not answer.is_given_up.is_set()
        conn.close()
        assert answer.is_given_up.wait(30)
    finally:
        answer.is_over.set()
        conn.close()

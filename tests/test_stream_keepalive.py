"""What a streaming client gets while beam works in silence: events of its own
API, close enough together for a client that times them, and no content."""

import itertools
import json
import queue
import socket
import threading
from types import SimpleNamespace

import pytest

import mlx_beam.server as srv
from mlx_beam.api import messages
from mlx_beam.engine.request import ResultStream, TokenEvent
from tests.stub_tokenizer import EOS, THINK_END, THINK_START, TOOL_END, TOOL_START
from tests.test_server import server  # noqa: F401 - fixture
from tests.test_server import _through_the_sdk_stream_helper, call, sse_payloads

CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"
RESPONSES, COMPLETIONS = "/v1/responses", "/v1/completions"
URLS = (CHAT, MESSAGES, RESPONSES, COMPLETIONS)
OPENAI = (CHAT, COMPLETIONS)

# Codex ends a stream after 300 s without an event. So does Claude Code with
# CLAUDE_ENABLE_BYTE_WATCHDOG=0; by default bytes such as a ping give it 600 s.
CLIENT_GIVES_UP_S = 300.0

USER = [{"role": "user", "content": "w1"}]
SCHEMA = {"type": "object", "properties": {"words": {"type": "string"}}}
BODIES = {
    CHAT: {
        "messages": USER,
        "tools": [
            {"type": "function", "function": {"name": "w20", "parameters": SCHEMA}}
        ],
    },
    MESSAGES: {
        "messages": USER,
        "tools": [{"name": "w20", "input_schema": SCHEMA}],
        "max_tokens": 5000,
    },
    RESPONSES: {
        "input": "w1",
        "tools": [{"type": "function", "name": "w20", "parameters": SCHEMA}],
    },
    COMPLETIONS: {"prompt": [1, 2, 3], "max_tokens": 5000},
}


class Work(ResultStream):
    """Tokens that each take their seconds on a clock the test sets; the
    worker steps once per wait, or not at all when it hangs."""

    def __init__(self, engine, script, cached=0, during_wait=None, backlog=False):
        super().__init__(SimpleNamespace(max_tokens=5000, request_id=0), lambda _: None)
        self._engine, self._script, self._cached = engine, list(script), cached
        self._during_wait, self._backlog = during_wait, backlog
        self._answers = False
        self._left = self._script[0][0]

    @property
    def ready(self):
        return bool(self._script) and (self._backlog or self._left == 0)

    def next_event(self, timeout=None):
        # With a backlog the seconds go by in the server, not in this wait.
        if self._left > timeout and not self._backlog:
            self._left -= timeout
            self._engine.wait(timeout, answers=self._answers)
            if self._during_wait is not None:
                self._during_wait()
            raise queue.Empty
        self._engine.wait(self._left)
        self._answers = True
        self.prompt_cached = self._cached
        _, token = self._script.pop(0)
        self._left = self._script[0][0] if self._script else 0
        finish = None if self._script else "stop"
        return TokenEvent(token=token, logprob=0.0, finish_reason=finish)


class Stepping:
    """The real engine with a clock of its own and `Work` for every request. No
    step ends between the two seconds of `silent`."""

    def __init__(
        self,
        engine,
        script,
        hangs=False,
        steps_per_token=False,
        silent=(0.0, 0.0),
        **work,
    ):
        self._real, self._script, self._work = engine, script, work
        self._hangs, self._steps_per_token = hangs, steps_per_token
        self._silent = silent
        self.now, self.last_step, self.results = 1000.0, 0.0, []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def wait(self, seconds, answers=False):
        self.now += seconds
        begin, end = self._silent
        silent = begin < self.now - 1000.0 < end
        if not (self._hangs or silent or answers and self._steps_per_token):
            self.last_step = self.now

    def submit(self, _request):
        self.results.append(Work(self, self._script, **self._work))
        return self.results[-1]


def on_the_wire(sent):
    payloads = sse_payloads(bytes(sent))
    return [p if p == "[DONE]" else json.loads(p) for p in payloads]


@pytest.fixture
def streamed(server, monkeypatch):  # noqa: F811
    """One streamed request on a set clock: its bytes, and every event with
    the second it went out at, in the order of the wire."""

    def run(url, script, body=None, **engine):
        stepping = Stepping(server.served.engine, script, **engine)
        clock = SimpleNamespace(monotonic=lambda: stepping.now, time=lambda: 0.0)
        out = []
        start_sse = srv.Handler._start_sse

        class Stamped:
            def __init__(self, wfile):
                self._wfile = wfile

            def __getattr__(self, name):
                return getattr(self._wfile, name)

            def write(self, sent):
                at = stepping.now - 1000.0
                out.extend((at, payload) for payload in on_the_wire(sent))
                return self._wfile.write(sent)

        def start(self):
            start_sse(self)
            self.wfile = Stamped(self.wfile)

        with monkeypatch.context() as patch:
            patch.setattr(server.served, "engine", stepping)
            patch.setattr(srv, "time", clock)
            patch.setattr(messages, "time", clock)
            patch.setattr(srv.Handler, "_start_sse", start)
            asked = {**BODIES[url], **(body or {}), "stream": True}
            status, _, raw = call(server, "POST", url, asked)
        assert status == 200, raw
        return raw, out

    return run


PHASE_S = 1500.0


def long_turn():
    """A long prompt, then reasoning, a call after it, a second call with no
    block open, and a text: PHASE_S each but for the text, two seconds a token."""
    slow = [(2.0, 21)] * int(PHASE_S / 2)
    return [
        (PHASE_S, THINK_START),
        *slow,
        (0.0, THINK_END),
        *[(0.0, TOOL_START), (0.0, 20), *slow, (0.0, TOOL_END)] * 2,
        (0.0, 12),
        (0.0, EOS),
    ]


def is_event(payload):
    # Every Anthropic SDK drops a ping before its caller sees it.
    return payload == "[DONE]" or payload.get("type") != "ping"


@pytest.mark.parametrize("url", URLS)
def test_no_silence_is_long_enough_for_a_client_to_give_up(streamed, url):
    omitted = {"thinking": {"type": "adaptive", "display": "omitted"}}
    body = omitted if url == MESSAGES else None
    if url in OPENAI:
        body = {"stream_options": {"include_usage": True}}
    raw, out = streamed(url, long_turn(), body)
    times = [0.0, *(at for at, payload in out if is_event(payload))]
    assert max(b - a for a, b in itertools.pairwise(times)) < CLIENT_GIVES_UP_S
    # It holds until the end of the answer, not until an error.
    _, at_once = streamed(url, [(0.0, token) for _, token in long_turn()], body)
    said, expected = (answer(url, [p for _, p in o]) for o in (out, at_once))
    assert said == expected and times[-1] >= 4 * PHASE_S
    # No line that a parser of events drops, or that a client cannot parse.
    lines = raw.decode().splitlines()
    assert [line for line in lines if line and line[:5] not in ("data:", "event")] == []


def answer(url, payloads):
    """The answer as the client's SDK puts it together, without its ids."""
    payloads = [p for p in payloads if p != "[DONE]"]
    if url == MESSAGES:
        return accumulated(payloads)
    if url == RESPONSES:
        _through_the_sdk_stream_helper(payloads)
        final = payloads[-1]["response"]
        return (
            final["status"],
            final["usage"],
            [
                {k: v for k, v in item.items() if k not in ("id", "call_id")}
                for item in final["output"]
            ],
        )
    if url == COMPLETIONS:
        *chunks, last = payloads
        choices = [chunk["choices"][0] for chunk in chunks]
        text = "".join(choice["text"] for choice in choices)
        return text, choices[-1]["finish_reason"], last["usage"]
    from openai._types import omit
    from openai.lib.streaming.chat import ChatCompletionStreamState
    from openai.types.chat import ChatCompletionChunk

    state = ChatCompletionStreamState(input_tools=omit, response_format=omit)
    for payload in payloads:
        state.handle_chunk(ChatCompletionChunk.model_validate(payload))
    final = state.get_final_completion()
    choice = final.choices[0]
    calls = choice.message.tool_calls or []
    calls = [(c.function.name, c.function.arguments) for c in calls]
    said = choice.message.role, choice.message.content, calls
    return choice.finish_reason, said, final.usage.to_dict()


def accumulated(payloads):
    """Anthropic's rules, as its Python SDK applies them: message_start first
    and once, a delta only in an open block, usage counts replace."""
    message, blocks = None, []
    assert payloads[-1]["type"] == "message_stop"
    for p in payloads:
        kind = p["type"]
        if kind == "ping":
            continue
        assert (message is None) == (kind == "message_start"), kind
        if kind == "message_start":
            message = {"usage": dict(p["message"]["usage"])}
        elif kind == "content_block_start":
            assert p["index"] == len(blocks)
            blocks.append({**p["content_block"], "json": ""})
        elif kind == "content_block_delta":
            assert p["index"] == len(blocks) - 1
            block, delta = blocks[-1], dict(p["delta"])
            of = delta.pop("type").removesuffix("_delta")
            field, value = delta.popitem()
            block_of = {"input_json": "tool_use", "signature": "thinking"}
            assert block["type"] == block_of.get(of, of)
            into = "json" if field == "partial_json" else field
            block[into] += value
        elif kind == "message_delta":
            message.update(p["delta"])
            message["usage"].update(p["usage"])
    for block in blocks:
        block.pop("id", None)
    return message, blocks


def is_for_the_wait(url, payload):
    if payload == "[DONE]":
        return False
    if url == RESPONSES:
        return payload["type"] == "keepalive"
    if url == MESSAGES:
        delta = payload.get("delta", {"": True})
        empty = not any(v for k, v in delta.items() if k != "type")
        return payload["type"] == "ping" or empty
    choice = next(iter(payload["choices"]), {"finish_reason": "usage"})
    return not (choice["finish_reason"] or choice.get("delta") or choice.get("text"))


# What differs from one answer to the next, and the numbers of the events.
OWN = {"id", "item_id", "call_id", "created", "created_at", "sequence_number"}


def without_ids(value):
    if isinstance(value, dict):
        return {k: without_ids(v) for k, v in value.items() if k not in OWN}
    return [without_ids(v) for v in value] if isinstance(value, list) else value


@pytest.mark.parametrize("url", URLS)
def test_a_wait_adds_events_and_changes_no_other(streamed, url):
    body = {"stream_options": {"include_usage": True}} if url in OPENAI else None
    _, waited = streamed(url, long_turn(), body)
    _, at_once = streamed(url, [(0.0, token) for _, token in long_turn()], body)
    # The wait for the prompt and the two calls, one sign of life in 5 s at most.
    assert PHASE_S / 10 < len(waited) - len(at_once) <= 3 * PHASE_S / 5
    waited, at_once = (
        [without_ids(p) for _, p in out if not is_for_the_wait(url, p)]
        for out in (waited, at_once)
    )
    # What went out before the cache was read does not have its counts.
    if url == MESSAGES:
        whole, end = waited[-2].pop("usage"), at_once[-2].pop("usage")
        assert whole == at_once[0]["message"]["usage"] | end
        assert end.keys() == {"output_tokens"}
    if url == RESPONSES:
        for known, unknown in zip(at_once[:2], waited[:2], strict=True):
            assert known["response"].pop("usage")["output_tokens"] == 0
            assert unknown["response"].pop("usage") is None
    assert waited == at_once


def gist(url, payload):
    """An event of a stream in short: its kind, and what it brings."""
    if url in OPENAI:
        [choice] = payload["choices"]
        brings = choice["delta"] if url == CHAT else choice["text"]
        return choice["finish_reason"], without_ids(brings)
    if url == RESPONSES:
        usage = payload.get("response", {}).get("usage") or {}
        return payload["type"], payload.get("delta", usage.get("output_tokens"))
    brings = payload.get("delta") or payload.get("content_block")
    brings = brings or payload.get("message", {}).get("usage")
    return payload["type"], without_ids(brings), payload.get("usage")


CALLED = {"name": "w20", "arguments": '{"words": "w21"}'}
START = {
    "input_tokens": 5,
    "output_tokens": 0,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
}
# The streams of one short turn in which nothing waits.
AS_BEFORE = {
    CHAT: [
        (None, {"role": "assistant", "reasoning": "w10 "}),
        (None, {"tool_calls": [{"index": 0, "type": "function", "function": CALLED}]}),
        (None, {"content": "w12 "}),
        ("tool_calls", {}),
    ],
    COMPLETIONS: [(None, "w10 "), (None, "w12 "), ("stop", "")],
    MESSAGES: [
        ("message_start", START, None),
        ("ping", None, None),
        (
            "content_block_start",
            {"type": "thinking", "thinking": "", "signature": ""},
            None,
        ),
        ("content_block_delta", {"type": "thinking_delta", "thinking": "w10 "}, None),
        ("content_block_stop", None, None),
        ("content_block_start", {"type": "tool_use", "name": "w20", "input": {}}, None),
        (
            "content_block_delta",
            {"type": "input_json_delta", "partial_json": CALLED["arguments"]},
            None,
        ),
        ("content_block_stop", None, None),
        ("content_block_start", {"type": "text", "text": ""}, None),
        ("content_block_delta", {"type": "text_delta", "text": "w12 "}, None),
        ("content_block_stop", None, None),
        (
            "message_delta",
            {"stop_reason": "tool_use", "stop_sequence": None},
            {"output_tokens": 9},
        ),
        ("message_stop", None, None),
    ],
    RESPONSES: [
        ("response.created", 0),
        ("response.in_progress", 0),
        ("response.output_item.added", None),
        ("response.content_part.added", None),
        ("response.reasoning_text.delta", "w10 "),
        ("response.reasoning_text.done", None),
        ("response.content_part.done", None),
        ("response.output_item.done", None),
        ("response.output_item.added", None),
        ("response.function_call_arguments.delta", '{"words": "w21"}'),
        ("response.function_call_arguments.done", None),
        ("response.output_item.done", None),
        ("response.output_item.added", None),
        ("response.content_part.added", None),
        ("response.output_text.delta", "w12 "),
        ("response.output_text.done", None),
        ("response.content_part.done", None),
        ("response.output_item.done", None),
        ("response.completed", 9),
    ],
}


@pytest.mark.parametrize("url", URLS)
def test_a_stream_without_a_wait_is_as_it_was(streamed, url):
    call_of = [TOOL_START, 20, 21, TOOL_END]
    turn = [THINK_START, 10, THINK_END, *call_of, 12, EOS]
    tokens = [10, 12, EOS] if url == COMPLETIONS else turn
    _, out = streamed(url, [(0.0, token) for token in tokens])
    assert [gist(url, p) for _, p in out if p != "[DONE]"] == AS_BEFORE[url]


# A burst whose last tokens give no event, so that the first ones wait for more.
BURSTS = {
    CHAT: [10, TOOL_START, 20],
    MESSAGES: [10, TOOL_START, 20],
    RESPONSES: [10, TOOL_START, 20],
    COMPLETIONS: [10, 11],
}
REST = {COMPLETIONS: [12, EOS]}


@pytest.mark.parametrize("url", URLS)
def test_a_keepalive_does_not_overtake(server, monkeypatch, url):  # noqa: F811
    """On the queue of the engine: the first burst is ready at once, the rest
    comes once a keepalive was due."""
    due = threading.Event()
    keep_alive = srv.Handler._keep_alive

    def was_due(self, result):
        keep_alive(self, result)
        due.set()

    class Bursts(Stepping):
        def submit(self, request):
            result = ResultStream(request, lambda _: None)

            def put(tokens):
                for token in tokens:
                    finish = "stop" if token == EOS else None
                    result.put(TokenEvent(token, -0.1, finish))

            def rest():
                while not due.wait(0.001):
                    self.last_step += 1
                put(REST.get(url, [TOOL_END, 12, EOS]))

            put(BURSTS[url])
            threading.Thread(target=rest, daemon=True).start()
            return result

    monkeypatch.setattr(srv, "KEEPALIVE_S", 0.01)
    monkeypatch.setattr(srv.Handler, "_keep_alive", was_due)
    monkeypatch.setattr(server.served, "engine", Bursts(server.served.engine, []))
    # The stop string holds w11 back until the next token.
    fields = {"stop": ["w11 w13"]} if url == COMPLETIONS else {}
    if url in OPENAI:
        fields["stream_options"] = {"include_usage": True}
    asked = {**BODIES[url], **fields, "stream": True}
    status, _, raw = call(server, "POST", url, asked)
    assert status == 200 and due.is_set()
    wire = on_the_wire(raw)
    if url == RESPONSES:
        numbers = [p["sequence_number"] for p in wire]
        assert numbers == sorted(numbers) and wire[0]["type"] == "response.created"
    if url == CHAT:
        assert wire[0]["choices"][0]["delta"]["role"] == "assistant"
    if url == COMPLETIONS:
        assert wire[0]["choices"][0]["text"] == "w10 "
    # In their order the payloads make one answer: the SDK's helpers refuse another.
    said = json.dumps(answer(url, wire))
    assert said.index("w10 ") < said.index("w12 ")


@pytest.mark.parametrize("url", [CHAT, MESSAGES, RESPONSES])
def test_a_keepalive_does_not_overtake_a_backlog(streamed, url):
    # The queue never runs dry, so only the clock sends what waits.
    call_of = [(0.0, TOOL_START), *[(2.0, 20)] * 8, (0.0, TOOL_END)]
    _, out = streamed(url, [(0.0, 10), *call_of, (0.0, EOS)], backlog=True)
    (at, first), *_ = out
    assert at == 6.0
    if url == CHAT:
        assert first["choices"][0]["delta"]["role"] == "assistant"
    else:
        assert first["type"] in ("message_start", "response.created")


@pytest.mark.parametrize("url", URLS)
def test_nothing_that_is_ready_waits_for_the_next_token(streamed, url):
    # The burst ends with tokens that give no event; the next one takes 3 s.
    burst = [(0.0, token) for token in BURSTS[url]]
    rest = REST.get(url, [TOOL_END, 12, EOS])
    script = [*burst, (3.0, rest[0]), *((0.0, token) for token in rest[1:])]
    fields = {"stop": ["w11 w13"]} if url == COMPLETIONS else {}
    _, out = streamed(url, script, fields)
    assert [at for at, payload in out if "w10 " in json.dumps(payload)][0] == 0.0


def test_a_chat_client_gets_empty_deltas_and_then_the_role(streamed):
    body = {"tools": None, "logprobs": True}
    _, out = streamed(CHAT, [(16.0, 10), (0.0, EOS)], body)
    choices = [p["choices"][0] for _, p in out if p != "[DONE]"]
    assert [c["delta"] for c in choices[:4]] == [
        {},
        {},
        {},
        {"role": "assistant", "content": "w10 "},
    ]
    assert [c["finish_reason"] for c in choices[:4]] == [None] * 4
    assert [c["logprobs"] for c in choices[:3]] == [None] * 3
    assert choices[3]["logprobs"]["content"][0]["token"] == "w10 "


def test_a_keepalive_of_completions_leaves_the_log_probabilities(streamed):
    # w11 may begin the stop string: it waits with its log probability.
    script = [(0.0, 11), (16.0, 12), (0.0, EOS)]
    _, out = streamed(COMPLETIONS, script, {"logprobs": 1, "stop": ["w11 w13"]})
    choices = [p["choices"][0] for _, p in out if p != "[DONE]"]
    assert [c["text"] for c in choices[:4]] == ["", "", "", "w11 w12 "]
    assert [c["logprobs"] for c in choices[:3]] == [None] * 3
    assert choices[3]["logprobs"]["tokens"] == ["w11 ", "w12 "]


def test_a_responses_client_gets_the_lifecycle_and_then_keepalives(streamed):
    script = [(16.0, 10), (0.0, EOS)]
    _, out = streamed(RESPONSES, script, {"tools": []}, cached=2)
    kinds = [p["type"] for _, p in out]
    assert kinds[:5] == [
        "response.created",
        "response.in_progress",
        "keepalive",
        "keepalive",
        "response.output_item.added",
    ]
    assert kinds.count("response.created") == 1
    numbers = [p["sequence_number"] for _, p in out]
    assert numbers == list(range(len(out)))
    # The cache is read after the wait: null until then, as OpenAI sends it.
    usage = [p["response"]["usage"] for _, p in out if "response" in p]
    assert usage[:2] == [None, None]
    details = {"cached_tokens": 2, "cache_write_tokens": 0}
    assert usage[2]["input_tokens_details"] == details


def test_a_messages_client_gets_pings_and_an_event_before_it_gives_up(streamed):
    script = [(600.0, 10), (0.0, EOS)]
    _, out = streamed(MESSAGES, script, {"tools": []}, cached=2)
    waited = [(at, p) for at, p in out if at < 600.0]
    assert [p for at, p in waited if at < 240.0] == [{"type": "ping"}] * 47
    events = [(at, p) for at, p in waited if is_event(p)]
    assert [(at, p["type"]) for at, p in events] == [
        (240.0, "message_start"),
        (480.0, "message_delta"),
    ]
    assert events[1][1]["delta"] == {"stop_reason": None, "stop_sequence": None}
    # Clients that add the usage of every message_delta count the last one alone.
    assert set(events[1][1]["usage"].values()) == {0}
    assert events[1][1]["usage"].keys() == events[0][1]["message"]["usage"].keys()
    # The cache is read after the wait, so the end corrects the start.
    assert events[0][1]["message"]["usage"]["cache_read_input_tokens"] == 0
    usage = [p for _, p in out if p["type"] == "message_delta"][-1]["usage"]
    assert usage["cache_read_input_tokens"] == 2
    started = events[0][1]["message"]["usage"]
    assert usage["input_tokens"] == started["input_tokens"] - 2


def test_a_ping_is_no_event_to_the_clock(streamed):
    # message_start is out when the first token comes, which gives a ping alone.
    script = [(470.0, TOOL_START), (0.0, 20), (470.0, TOOL_END), (0.0, EOS)]
    _, out = streamed(MESSAGES, script)
    times = [0.0, *(at for at, payload in out if is_event(payload))]
    assert max(b - a for a, b in itertools.pairwise(times)) < CLIENT_GIVES_UP_S


def test_a_message_delta_goes_out_only_when_an_event_is_due(streamed):
    # One in the first call; the end of that call is an event, 200 s need no other.
    call_of = [(0.0, TOOL_START), (0.0, 20)]
    script = [*call_of, (300.0, TOOL_END), *call_of, (200.0, TOOL_END), (0.0, EOS)]
    _, out = streamed(MESSAGES, script)
    deltas = [at for at, p in out if p["type"] == "message_delta"]
    assert deltas == [240.0, 500.0]


def test_an_event_that_is_due_goes_out_in_the_middle_of_a_long_step(streamed):
    # The ping at 235 s answers the last step, and the next one ends at 310 s.
    prompt = [(400.0, TOOL_START), (0.0, 20)]
    script = [*prompt, (400.0, TOOL_END), (0.0, EOS)]
    _, out = streamed(MESSAGES, script, silent=(235.0, 310.0))
    events = [(at, p["type"]) for at, p in out if is_event(p)]
    assert events[0] == (240.0, "message_start")
    _, out = streamed(MESSAGES, script, silent=(475.0, 550.0))
    assert [at for at, p in out if p["type"] == "message_delta"][0] == 480.0


@pytest.mark.parametrize("last", [175.0, 10.0])
def test_an_event_that_is_due_does_not_hide_a_hang(streamed, last):
    script = [(400.0, 10), (0.0, EOS)]
    _, out = streamed(MESSAGES, script, silent=(last, 1e9))
    assert [at for at, _ in out if at < 400.0][-1] == last


@pytest.mark.parametrize("seconds", [1.0, 3.0, 4.0, 4.9])
@pytest.mark.parametrize("url", [CHAT, MESSAGES, RESPONSES])
def test_the_silence_counts_from_the_last_event(streamed, url, seconds):
    # The tokens of a call come in the silence; none of them starts it again, and
    # neither does the first one, 2 s behind the last sign of life.
    slow = [(seconds, 21)] * 12
    script = [(12.0, TOOL_START), (0.0, 20), *slow, (0.0, TOOL_END)]
    _, out = streamed(url, [*script, (0.0, EOS)])
    times = [at for at, _ in out]
    longest = max(b - a for a, b in itertools.pairwise(times))
    assert longest == pytest.approx(srv.KEEPALIVE_S, abs=0.001)


@pytest.mark.parametrize("seconds", [3.0, 4.9])
@pytest.mark.parametrize("url", URLS)
def test_a_first_token_without_an_event_ends_no_silence(streamed, url, seconds):
    # Behind the prompt the worker steps once a token; the first one is a step.
    slow = [(seconds, 21)] * 6
    script = [(9.9, TOOL_START), (0.0, 20), *slow, (0.0, TOOL_END), (0.0, EOS)]
    fields = {}
    if url == COMPLETIONS:
        script, fields = [(9.9, 11), (seconds, 12), (0.0, EOS)], {"stop": ["w11 w13"]}
    _, out = streamed(url, script, fields, steps_per_token=True)
    times = [at for at, _ in out]
    assert max(b - a for a, b in itertools.pairwise(times)) <= srv.KEEPALIVE_S + 0.001


@pytest.mark.parametrize("url", URLS)
def test_an_answer_in_one_piece_stays_json(server, monkeypatch, url):  # noqa: F811
    script = [(16.0, TOOL_START), (0.0, 20), (16.0, TOOL_END), (0.0, EOS)]
    stepping = Stepping(server.served.engine, script)
    clock = SimpleNamespace(monotonic=lambda: stepping.now, time=lambda: 0.0)
    monkeypatch.setattr(server.served, "engine", stepping)
    monkeypatch.setattr(srv, "time", clock)
    monkeypatch.setattr(messages, "time", clock)
    status, kind, raw = call(server, "POST", url, BODIES[url])
    assert (status, kind) == (200, "application/json"), raw
    assert json.loads(raw)["usage"] and b"data:" not in raw
    assert stepping.now == 1032.0


@pytest.mark.parametrize("url", URLS)
def test_a_hanging_worker_is_looked_at_once_per_wait(streamed, url):
    waits = []

    def during_wait():
        waits.append(1)
        assert len(waits) <= 20

    script = [(0.0, 10), (0.0, 11), (61.0, 12), (0.0, EOS)]
    streamed(url, script, hangs=True, during_wait=during_wait)
    assert len(waits) == 12


@pytest.mark.parametrize("display", ["omitted", "summarized"])
def test_an_open_block_is_kept_alive_with_empty_deltas(streamed, display):
    body = {"thinking": {"type": "adaptive", "display": display}}
    before = [(0.0, THINK_START), (0.0, 10), (0.0, TOOL_START), (0.0, 20)]
    script = [*before, (16.0, TOOL_END), (0.0, EOS)]
    _, out = streamed(MESSAGES, script, body)
    waited = [p for at, p in out if 0.0 < at < 16.0]
    delta = {"type": "thinking_delta", "thinking": ""}
    assert waited == [{"type": "content_block_delta", "index": 0, "delta": delta}] * 3


@pytest.mark.parametrize("url", URLS)
def test_a_worker_that_hangs_leaves_the_stream_silent(streamed, url):
    _, out = streamed(url, [(1500.0, 10), (0.0, EOS)], hangs=True)
    assert [p for at, p in out if at < 1500.0] == []


@pytest.mark.parametrize("url", URLS)
def test_a_step_whose_output_went_out_is_no_later_sign_of_life(streamed, url):
    script = [(3.0, 10), (61.0, 12), (0.0, EOS)]
    _, out = streamed(url, script, silent=(3.0, 1e9))
    assert [p for at, p in out if 3.0 < at < 64.0] == []


@pytest.mark.parametrize("url", [CHAT, MESSAGES, RESPONSES])
def test_a_step_without_output_is_one_sign_of_life(streamed, url):
    call_of = [(1.0, TOOL_START), (61.0, 20), (0.0, TOOL_END)]
    _, out = streamed(url, [(3.0, 10), *call_of, (0.0, EOS)], silent=(4.0, 1e9))
    assert [at for at, _ in out if 3.0 < at < 65.0] == [8.0]


@pytest.mark.parametrize("url", URLS)
def test_a_client_that_left_is_cancelled(server, monkeypatch, url):  # noqa: F811
    waits, left = [], threading.Event()

    def during_wait():
        waits.append(1)
        if len(waits) == 3:
            client.close()
            left.set()

    script = [(10_000.0, 10), (0.0, EOS)]
    stepping = Stepping(server.served.engine, script, during_wait=during_wait)
    monkeypatch.setattr(server.served, "engine", stepping)
    body = json.dumps({**BODIES[url], "stream": True}).encode()
    client = socket.create_connection(("127.0.0.1", server.server_port), timeout=30)
    head = (
        f"POST {url} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\n\r\n"
    )
    client.sendall(head.encode() + body)
    assert left.wait(30)
    assert stepping.results[0]._cancelled.wait(30)
    assert len(waits) < 2000

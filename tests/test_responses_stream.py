"""The answer of /v1/responses against the types of OpenAI's SDK, and its stream as
the SDKs and the loop of OpenAI's function-calling guide read it."""

import json
import typing

import pytest
from openai._models import construct_type
from openai._types import omit
from openai.lib.streaming.responses._responses import ResponseStreamState
from openai.types.responses import Response, ResponseStreamEvent

from mlx_beam._vendor.mlx_lm.tool_parsers import json_tools
from mlx_beam.api import chat, messages, responses, sealed
from mlx_beam.api.errors import ApiError
from mlx_beam.api.fields import RESPONSES, ignored_fields
from mlx_beam.api.text import ToolCallParser
from mlx_beam.engine.request import TokenEvent
from tests.stub_tokenizer import THINK_END, THINK_START, TOOL_END, TOOL_START
from tests.stub_tokenizer import StubTokenizer as Stub
from tests.test_own_turns import TOKENIZERS, WRITTEN, built
from tests.test_server import call, server, sse_payloads  # noqa: F401 - a fixture

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city"],
}
FUNCTION = {"name": "weather", "parameters": SCHEMA}
WHOLE = '{"name": "weather", "arguments": {"city": "Zürich \\"HB\\"", "days": 2}}'
COERCED = '{"name": "weather", "arguments": {"city": "Oslo", "days": "2"}}'
MENDED = "{'name': 'weather', 'arguments': {'city': 'Oslo'}}"
MISFIT = '{"name": "weather", "arguments": {"days": 2}}'
UNREADABLE = '{"name": "weather", "arguments": [no]}'
TEXT, WHY = "Let me look.", "I need the tool."

# What a model writes, by the kinds of the items that come out.
ANSWERS = {
    "text": ([TEXT], ["message"]),
    "reasoning and text": (
        [THINK_START, WHY, THINK_END, TEXT],
        ["reasoning", "message"],
    ),
    "a call alone": ([TOOL_START, WHOLE, TOOL_END], ["function_call"]),
    "everything": (
        [THINK_START, WHY, THINK_END, TEXT, TOOL_START, WHOLE, TOOL_END],
        ["reasoning", "message", "function_call"],
    ),
    "two calls and text": (
        [*[TOOL_START, WHOLE, TOOL_END] * 2, TEXT],
        ["function_call", "function_call", "message"],
    ),
    "reasoning behind a call": (
        [TOOL_START, WHOLE, TOOL_END, THINK_START, WHY, THINK_END, TEXT],
        ["function_call", "reasoning", "message"],
    ),
    "a call that does not fit": ([TOOL_START, MISFIT, TOOL_END], ["function_call"]),
    "a call nobody can read": ([TOOL_START, UNREADABLE, TOOL_END], ["message"]),
    "a repaired call": ([TOOL_START, COERCED, TOOL_END], ["function_call"]),
    "nothing": ([], []),
}


def written(parts, finish="stop"):
    """A tokenizer whose tokens write `parts`, a text in two halves, and the
    token events."""
    tok = Stub()
    tok.tool_parser = staticmethod(json_tools.parse_tool_call)
    tok.tool_parser_type = "json_tools"
    ids = []
    for part in parts:
        if isinstance(part, str):
            for half in (part[: len(part) // 2], part[len(part) // 2 :]):
                ids.append(10 + len(ids))
                tok._words[ids[-1]] = half
        else:
            ids.append(part)
    events = [TokenEvent(t, -0.1) for t in ids]
    if finish == "stop":
        events.append(TokenEvent(max(tok.eos_token_ids), -0.1, "stop"))
    else:
        events[-1] = TokenEvent(ids[-1], -0.1, finish)
    return tok, events


def answered(parts, finish="stop", **fields):
    """The responder for a request, and the events of the stream as sent."""
    tok, events = written(parts, finish)
    body = {"input": "w1", "tools": [{"type": "function", **FUNCTION}], **fields}
    req = responses.parse_responses_request(body, "m")
    prompt = responses.to_generation_request(tok, req).tokens
    responder = responses.ResponsesResponder(tok, req, prompt)
    return json.loads(json.dumps(list(responder.stream(iter(events), 0))))


def replayed(stream):
    """The items as the events build them, held to what the SDKs hold them to: each
    event names the item and the part that are open, and says at their end what the
    deltas added up to."""
    items, parts, is_open = [], [], False
    for event in stream:
        kind = event["type"]
        if kind == "response.output_item.added":
            assert not is_open and event["output_index"] == len(items)
            item = event["item"]
            assert item.get("status") == "in_progress"
            assert item.get("content", []) == [] and item.get("arguments", "") == ""
            items.append(item)
            parts, is_open = [], True
            continue
        if "output_index" not in event:
            continue
        assert is_open and event["output_index"] == len(items) - 1, kind
        item = items[-1]
        if kind == "response.output_item.done":
            done = event["item"]
            assert done.get("status") in ("completed", "incomplete")
            assert (done["id"], done["type"]) == (item["id"], item["type"])
            if item["type"] == "function_call":
                assert done["arguments"] == item["arguments"]
                assert done["call_id"] == item["call_id"]
            else:
                assert done["content"] == item["content"]
                assert done["content"] + done.get("summary", []) == parts
                assert done.get("summary") == item.get("summary")
            items[-1], is_open = done, False
            continue
        assert event["item_id"] == item["id"], kind
        if kind.startswith("response.function_call_arguments"):
            assert item["type"] == "function_call"
            if kind.endswith(".delta"):
                item["arguments"] += event["delta"]
            else:
                assert event["arguments"] == item["arguments"]
            continue
        of_item = {"message": "output_text", "reasoning": "reasoning_text"}
        held, at, name = item["content"], "content_index", "content_part"
        if "summary_index" in event:
            held, at, name = item["summary"], "summary_index", "reasoning_summary_part"
            of_item = {"reasoning": "summary_text"}
        if kind == f"response.{name}.added":
            assert event[at] == len(held)
            assert event["part"]["type"] == of_item[item["type"]]
            assert event["part"]["text"] == ""
            held.append(event["part"])
            continue
        assert event[at] < len(held), kind
        part = held[event[at]]
        if kind == f"response.{name}.done":
            assert event["part"] == part
            parts.append(part)
            continue
        text = {"summary_text": "reasoning_summary_text"}.get(
            part["type"], part["type"]
        )
        assert kind.startswith(f"response.{text}."), kind
        if kind.endswith(".delta"):
            part["text"] += event["delta"]
        else:
            assert event["text"] == part["text"]
    assert not is_open
    return items


def with_the_loop_of_the_guide(stream):
    """https://developers.openai.com/api/docs/guides/function-calling, "Streaming"."""
    calls = {}
    for payload in stream:
        event = construct_type(type_=ResponseStreamEvent, value=payload)
        if event.type == "response.output_item.added":
            if event.item.type == "function_call":
                calls[event.output_index] = event.item
        elif event.type == "response.function_call_arguments.delta":
            calls[event.output_index].arguments += event.delta
    return [(call.name, call.arguments) for call in calls.values()]


def calls_in(stream):
    output = stream[-1]["response"]["output"]
    return [
        (item["name"], item["arguments"])
        for item in output
        if item["type"] == "function_call"
    ]


@pytest.mark.parametrize("name", ANSWERS)
def test_the_loop_of_the_guide_gets_the_arguments(name):
    parts, kinds = ANSWERS[name]
    stream = answered(parts)
    calls = calls_in(stream)
    assert len(calls) == kinds.count("function_call")
    assert with_the_loop_of_the_guide(stream) == calls


@pytest.mark.parametrize("family, text", [(f, w) for f, w, _ in WRITTEN])
def test_the_arguments_arrive_whatever_format_the_model_writes(family, text):
    tok = TOKENIZERS[family]
    req, prompt = built(tok, "responses")
    ids = tok.encode(text)
    ends = [*[None] * (len(ids) - 1), "stop"]
    events = [TokenEvent(t, -0.1, end) for t, end in zip(ids, ends, strict=True)]
    responder = responses.ResponsesResponder(tok, req, prompt)
    stream = list(responder.stream(iter(events), 0))
    assert calls_in(stream) and with_the_loop_of_the_guide(stream) == calls_in(stream)
    assert replayed(json.loads(json.dumps(stream))) == stream[-1]["response"]["output"]


ENDS = {"stop": "response.completed", "length": "response.incomplete"}


@pytest.mark.parametrize(
    "name, finish",
    # The limit cuts an answer of one token at least.
    [
        (name, end)
        for name in ANSWERS
        for end in ENDS
        if ANSWERS[name][0] or end == "stop"
    ],
)
def test_every_item_is_opened_filled_and_closed(name, finish):
    parts, kinds = ANSWERS[name]
    stream = answered(parts, finish)
    types = [e["type"] for e in stream]
    assert types[:2] == ["response.created", "response.in_progress"]
    assert types[-1] == ENDS[finish]
    assert [e["sequence_number"] for e in stream] == list(range(len(stream)))
    items = replayed(stream)
    assert items == stream[-1]["response"]["output"]
    assert [item["type"] for item in items] == kinds


@pytest.mark.parametrize(
    "parts, finish",
    [
        ([TOOL_START, UNREADABLE, TOOL_END], "stop"),
        ([TOOL_START, '{"name": "no name", "arguments": {}}', TOOL_END], "stop"),
        ([TOOL_START, WHOLE[:-9]], "length"),
    ],
    ids=["cannot be read", "has no name", "cut by the limit"],
)
def test_a_call_that_comes_out_as_text_is_never_a_call_on_the_wire(parts, finish):
    stream = answered(parts, finish)
    assert not [e for e in stream if "function_call" in e["type"]]
    (item,) = replayed(stream)
    assert item["type"] == "message" and item["content"][0]["text"].startswith(
        "<tool_call>"
    )


@pytest.mark.parametrize("first", ["weather", "nope"])
def test_a_second_call_in_the_reasoning_is_still_in_it(first):
    """The first one ends the block for the automaton, but not for the model."""
    calls = [
        (TOOL_START, json.dumps({"name": n, "arguments": {"city": "x"}}), TOOL_END)
        for n in (first, "nope")
    ]
    thought = [THINK_START, WHY, *calls[0], WHY, *calls[1], WHY, THINK_END]
    names = [name for name, *_ in calls_in(answered([*thought, TEXT]))]
    assert names == ["weather"] * (first == "weather")
    names = [name for name, *_ in calls_in(answered([*thought, TEXT, *calls[1]]))]
    assert names[-1:] == ["nope"]


@pytest.mark.parametrize("name, is_call", [("weather", True), ("nope", False)])
def test_in_the_reasoning_only_a_tool_of_the_request_is_called(name, is_call):
    """There a model also writes about calls that it does not make."""
    call = json.dumps({"name": name, "arguments": {"city": "Oslo", "x": 1}})
    stream = answered([THINK_START, WHY, TOOL_START, call, TOOL_END])
    assert bool(calls_in(stream)) is is_call
    stream = answered([THINK_START, WHY, THINK_END, TOOL_START, call, TOOL_END])
    assert calls_in(stream)


@pytest.mark.parametrize(
    "end, status",
    [([], "incomplete"), ([THINK_END], "completed")],
    ids=["cut", "ended"],
)
def test_reasoning_is_incomplete_when_the_limit_cut_it(end, status):
    stream = answered([THINK_START, WHY, *end], "length")
    (item,) = replayed(stream)
    assert item["type"] == "reasoning" and item.get("status") == status
    assert stream[-1]["response"]["status"] == "incomplete"


@pytest.mark.parametrize(
    "family, why",
    [
        ("gpt-oss", "<|channel|>analysis<|message|>I need the tool.<|end|>"),
        ("muse", " to=self<|message|>Plan.<|eom|>"),
        ("gemma", "<|channel>thought\nI need the tool.\n<channel|>"),
    ],
)
def test_reasoning_that_ended_at_the_limit_is_complete(family, why):
    tok = TOKENIZERS[family]
    req, prompt = built(tok, "responses")
    ids = tok.encode(why)
    for cut, status in ((len(ids), "completed"), (len(ids) - 1, "incomplete")):
        events = [TokenEvent(t, -0.1) for t in ids[: cut - 1]]
        events.append(TokenEvent(ids[cut - 1], -0.1, "length"))
        made = responses.ResponsesResponder(tok, req, prompt)
        (item,) = made.complete(iter(events), 0)["output"]
        assert (item["type"], item["status"]) == ("reasoning", status)


def summary_read(stream):
    """What the AI SDK reads of the reasoning: it knows these events alone."""
    return "".join(
        event["delta"]
        for event in stream
        if event["type"] == "response.reasoning_summary_text.delta"
    )


@pytest.mark.parametrize("finish", ENDS)
@pytest.mark.parametrize("asked", ["auto", "concise", "detailed"])
def test_a_client_that_asks_for_a_summary_gets_the_reasoning_there(asked, finish):
    parts, kinds = ANSWERS["everything"]
    for name in ("summary", "generate_summary"):
        stream = answered(parts, finish, reasoning={name: asked})
        items = replayed(stream)
        assert items == stream[-1]["response"]["output"]
        assert [item["type"] for item in items] == kinds
        assert items[0]["summary"] == [{"type": "summary_text", "text": WHY}]
        assert items[0]["content"] == [] and summary_read(stream) == WHY
        assert items[0]["encrypted_content"] == sealed.seal(WHY)
        for event in stream:
            EVENTS[event["type"]].model_validate(event)


@pytest.mark.parametrize("asked", [{}, {"summary": None}, {"effort": True}])
def test_without_the_question_the_reasoning_is_in_the_content(asked):
    stream = answered(ANSWERS["everything"][0], reasoning=asked)
    why = replayed(stream)[0]
    assert why["content"] == [{"type": "reasoning_text", "text": WHY}]
    assert why["summary"] == [] and summary_read(stream) == ""
    assert "encrypted_content" not in why


INCLUDED = {"include": ["reasoning.encrypted_content"]}


@pytest.mark.parametrize(
    "asked", [INCLUDED, {"reasoning": {"summary": "auto"}}], ids=["include", "summary"]
)
@pytest.mark.parametrize("name", ["everything", "reasoning behind a call"])
def test_the_reasoning_comes_back_from_a_client_that_keeps_the_sealed_one(name, asked):
    """Without `store`, the AI SDK leaves out a reasoning item with no
    `encrypted_content`, whatever else is in it."""

    def said(items):
        question = {"role": "user", "content": "w1"}
        return responses.items_to_messages([question, *items], None, [])

    items = answered(ANSWERS[name][0], **asked)[-1]["response"]["output"]
    kept, as_text = [], []
    for item in items:
        why = item["type"] == "reasoning"
        if not why or item.get("encrypted_content"):
            kept.append({**item, "content": None, "summary": []} if why else item)
        text = {"type": "reasoning_text", "text": WHY}
        as_text.append({"type": "reasoning", "content": [text]} if why else item)
    assert said(kept) == said(items) == said(as_text)
    assert WHY in json.dumps(said(kept))


def test_a_sealed_reasoning_that_was_changed_is_refused():
    item = {"type": "reasoning", "encrypted_content": "beam-text:x"}
    with pytest.raises(ApiError, match=r"input\[0\].encrypted_content is not the one"):
        responses.items_to_messages([item], None, [])


@pytest.mark.parametrize(
    "item, read",
    [
        ({"summary": ["a", "b"]}, "a\n\nb"),
        ({"summary": ["a"], "content": None, "encrypted_content": None}, "a"),
        # An item that holds the reasoning itself, open or sealed, has beside it
        # what is no more than a summary.
        ({"summary": ["a"], "content": ["b"]}, "b"),
        ({"summary": ["a"], "encrypted_content": "x"}, None),
        ({"summary": ["a"], "encrypted_content": sealed.seal("b")}, "b"),
        ({"summary": ["a"], "encrypted_content": ""}, "a"),
    ],
    ids=["two parts", "null beside it", "with content", "sealed", "own", "empty"],
)
def test_reasoning_comes_back_in_the_summary(item, read):
    item = {"type": "reasoning", "id": "rs_1", **item}
    for name in ("summary", "content"):
        if item.get(name):
            item[name] = [{"type": name, "text": text} for text in item[name]]
    answer = {"role": "assistant", "content": "hi"}
    question = {"role": "user", "content": "w1"}
    (_, said) = responses.items_to_messages([question, item, answer], None, [])
    assert said.get("reasoning_content") == read


EVENTS = {
    typing.get_args(event.model_fields["type"].annotation)[0]: event
    for event in typing.get_args(typing.get_args(ResponseStreamEvent)[0])
}
# Fields that the types of the SDK for TypeScript require, with null as a value; those
# for Python take a missing one as None.
NULL_IS_A_VALUE = (
    *("access_programs", "error", "incomplete_details", "instructions"),
    *("metadata", "temperature", "top_p"),
)


def check(response):
    Response.model_validate(response)
    assert set(NULL_IS_A_VALUE) <= response.keys()
    assert all({"parameters", "strict"} <= tool.keys() for tool in response["tools"])


@pytest.mark.parametrize("name", ANSWERS)
def test_the_answer_has_every_field_the_sdk_requires(name):
    for event in answered(ANSWERS[name][0]):
        EVENTS[event["type"]].model_validate(event)
        if "response" in event:
            check(event["response"])
    tok, events = written(ANSWERS[name][0])
    req = responses.parse_responses_request({"input": "w1"}, "m")
    prompt = responses.to_generation_request(tok, req).tokens
    whole = responses.ResponsesResponder(tok, req, prompt).complete(iter(events), 1)
    check(whole)
    assert whole["usage"]["input_tokens_details"] == {
        "cached_tokens": 1,
        "cache_write_tokens": 0,
    }


@pytest.mark.parametrize("choice", ["auto", "none"])
@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function", "name": "weather"},
        {"type": "function", **FUNCTION, "strict": True, "description": "x"},
        {"type": "function", "function": {**FUNCTION, "description": "x"}},
    ],
    ids=["a name alone", "every field", "the form of chat completions"],
)
def test_the_tools_in_the_answer_are_the_sdks(tool, choice):
    response = answered([TEXT], tools=[tool], tool_choice=choice)[-1]["response"]
    check(response)
    sent = tool.get("function", tool)
    (shown,) = response["tools"]
    assert shown == {"type": "function", "parameters": None, "strict": None, **sent}


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function", "name": "weather"},
        {"type": "function", **FUNCTION, "description": "x"},
        {"type": "function", **FUNCTION, "strict": True},
        {"type": "function", "function": {"description": "x", **FUNCTION}},
    ],
    ids=["a name alone", "no strict", "strict", "the form of chat completions"],
)
def test_the_tools_of_an_answer_give_the_same_prompt_again(tool):
    tok = TOKENIZERS["text behind the results"]  # its template writes them as JSON
    req, prompt = built(tok, "responses", fields={"tools": [tool]})
    end = TokenEvent(max(tok.eos_token_ids), -0.1, "stop")
    answer = responses.ResponsesResponder(tok, req, prompt).complete(iter([end]), 0)
    shown = answer["tools"]
    assert '"weather"' in tok.decode(prompt) and "null" not in tok.decode(prompt)
    assert built(tok, "responses", fields={"tools": shown})[1] == prompt


def test_a_field_beside_the_function_goes_before_the_one_in_it():
    tok = TOKENIZERS["text behind the results"]
    nested = {**FUNCTION, "description": "in it", "strict": False}
    beside = {"description": "beside it", "strict": True}
    tool = {"type": "function", **beside, "function": nested}
    req, prompt = built(tok, "responses", fields={"tools": [tool]})
    assert req.chat.tools[0]["function"] == {**FUNCTION, **beside}
    assert req.tools == [{"type": "function", **FUNCTION, **beside}]
    assert built(tok, "responses", fields={"tools": req.tools})[1] == prompt


def test_the_schema_of_a_tool_holds_when_the_answers_tools_come_back():
    """`input_schema` in a function is read as its schema, in both requests."""
    tok = TOKENIZERS["text behind the results"]
    tools = [{"type": "function", "function": {"name": "weather"}}]
    tools[0]["function"]["input_schema"] = SCHEMA
    req, prompt = built(tok, "responses", fields={"tools": tools})
    again, second = built(tok, "responses", fields={"tools": req.tools})
    assert prompt == second and '"required"' in tok.decode(prompt)
    assert not list(ignored_fields({"tools": tools}, RESPONSES))
    for sent in (tools, req.tools):
        sent = [{**tool, "strict": True} for tool in sent]
        response = answered([TOOL_START, MISFIT, TOOL_END], tools=sent)[-1]["response"]
        assert [item["type"] for item in response["output"]] == ["message"]
        check(response)


def test_a_field_that_no_function_has_goes_nowhere_and_is_named():
    tok = TOKENIZERS["text behind the results"]
    tools = [{"type": "function", "function": {**FUNCTION, "x-note": "hi"}}]
    req, prompt = built(tok, "responses", fields={"tools": tools})
    again, second = built(tok, "responses", fields={"tools": req.tools})
    assert req.chat.tools == again.chat.tools and prompt == second
    assert "x-note" not in tok.decode(prompt) and "x-note" not in req.tools[0]
    named = [name for name, _ in ignored_fields({"tools": tools}, RESPONSES)]
    assert named == ["tools[].function.x-note"]


@pytest.mark.parametrize("function", ["weather", ["weather"], True])
def test_a_function_that_is_no_object_is_refused(function):
    tool = {"type": "function", **FUNCTION, "function": function}
    with pytest.raises(ApiError, match=r"tools\[0\]\.function must be a JSON object"):
        responses.parse_responses_request({"input": "w1", "tools": [tool]}, "m")


def test_a_null_in_a_tool_is_no_value():
    tok = TOKENIZERS["text behind the results"]
    nulls = {"description": None, "strict": None}
    flat, nested = {"type": "function", **FUNCTION}, dict(FUNCTION, strict=True)
    for plain, sent in (
        (flat, {**flat, **nulls}),
        (flat, {"type": "function", "function": {**FUNCTION, **nulls}}),
        ({**flat, "strict": True}, {"type": "function", **nulls, "function": nested}),
    ):
        want = built(tok, "responses", fields={"tools": [plain]})[1]
        req, prompt = built(tok, "responses", fields={"tools": [sent]})
        assert prompt == want
        assert req.tools[0]["strict"] == plain.get("strict")
    # The error names the schema that was read.
    wrong = {"name": "weather", "parameters": {"required": 1}}
    with pytest.raises(ApiError, match=r"tools\[0\]\.function\.parameters\.required"):
        tool = {"type": "function", "parameters": None, "function": wrong}
        built(tok, "responses", fields={"tools": [tool]})


@pytest.mark.parametrize(
    "error, code",
    [
        # OpenAI sends this one too, though its types do not list it.
        (ApiError("full", code="context_length_exceeded"), "context_length_exceeded"),
        (ApiError("not this value"), "invalid_prompt"),
        (ApiError("boom", status=500, type="server_error"), "server_error"),
        (
            ApiError("dead", status=503, type="server_error", code="engine_dead"),
            "server_error",
        ),
    ],
    ids=["context", "refused", "failure", "engine"],
)
def test_a_failed_response_has_a_code_of_the_reference(error, code):
    tok, _ = written([TEXT])
    req = responses.parse_responses_request({"input": "w1"}, "m")
    events = responses.ResponsesResponder(tok, req, [6, 1, 7]).failed(error)
    assert [e["sequence_number"] for e in events] == [0, 1, 2, 3]
    failed, last = events[-2:]
    assert failed["response"]["error"] == {"code": code, "message": error.message}
    if code != "context_length_exceeded":
        EVENTS[failed["type"]].model_validate(failed)
    # The error event names the server's own code.
    EVENTS[last["type"]].model_validate(last)
    assert last["code"] == (error.code or error.type)


def test_the_stream_helper_of_the_sdk_reads_the_arguments_as_they_come():
    state = ResponseStreamState(input_tools=omit, text_format=omit)
    seen, final = [], None
    for payload in answered(ANSWERS["everything"][0]):
        for event in state.handle_event(
            construct_type(type_=ResponseStreamEvent, value=payload)
        ):
            if event.type == "response.function_call_arguments.delta":
                seen.append(event.snapshot)
            if event.type == "response.completed":
                final = event.response
    assert seen and seen[-1] == final.output[-1].arguments
    assert json.loads(seen[-1]) == {"city": 'Zürich "HB"', "days": 2}


TOOLS = {
    "chat": {"type": "function", "function": FUNCTION},
    "messages": {"name": "weather", "input_schema": SCHEMA},
    "responses": {"type": "function", **FUNCTION},
}
QUESTION = [{"role": "user", "content": "w1"}]
APIS = {
    "chat": (chat.parse_chat_request, chat.ChatResponder, "messages"),
    "messages": (
        messages.parse_messages_request,
        messages.MessagesResponder,
        "messages",
    ),
    "responses": (
        responses.parse_responses_request,
        responses.ResponsesResponder,
        "input",
    ),
}
REPAIRS = [["days: str -> integer"], None, ["json repaired"]]


def sent_by(api, calls, stream, finish="stop"):
    """What an API sends for these calls and a text behind them: its events, or the one
    answer."""
    parse, responder, key = APIS[api]
    parts = [p for call in calls for p in (TOOL_START, call, TOOL_END)]
    tok, events = written([*parts, TEXT], finish)
    body = {key: QUESTION, "tools": [TOOLS[api]], "stream": stream}
    if api == "messages":
        body["max_tokens"] = 9
    made = responder(tok, parse(body, "m"), [6, 1, 7])
    if stream:
        return json.loads(json.dumps(list(made.stream(iter(events), 0))))
    return [json.loads(json.dumps(made.complete(iter(events), 0)))]


@pytest.mark.parametrize("finish", ENDS)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_messages_say_at_the_answer_what_was_repaired(stream, finish):
    sent = sent_by("messages", [COERCED, WHOLE, MENDED], stream, finish)
    if stream:
        blocks = [e["content_block"] for e in sent if "content_block" in e]
        (delta,) = [e["delta"] for e in sent if e["type"] == "message_delta"]
    else:
        blocks, delta = sent[0]["content"], sent[0]
    calls = [block["id"] for block in blocks if block["type"] == "tool_use"]
    want = [
        {"tool_use_id": call_id, "actions": actions}
        for call_id, actions in zip(calls, REPAIRS, strict=True)
        if actions
    ]
    assert delta["stop_reason"] == {"stop": "tool_use", "length": "max_tokens"}[finish]
    assert delta.get("repair_actions") == want
    # A client sends the blocks back, maybe to a server that refuses the field.
    assert "repair_actions" not in json.dumps(blocks)


@pytest.mark.parametrize("finish", ENDS)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_responses_say_at_the_answer_what_was_repaired(stream, finish):
    sent = sent_by("responses", [COERCED, WHOLE, MENDED], stream, finish)
    response = sent[-1]["response"] if stream else sent[0]
    assert f"response.{response['status']}" == ENDS[finish]
    output = response["output"]
    calls = [item["call_id"] for item in output if item["type"] == "function_call"]
    want = [
        {"call_id": call_id, "actions": actions}
        for call_id, actions in zip(calls, REPAIRS, strict=True)
        if actions
    ]
    assert response.get("repair_actions") == want
    items = [e["item"] for e in sent if "item" in e] + response["output"]
    assert "repair_actions" not in json.dumps(items)
    read = construct_type(type_=Response, value=response)
    assert read.repair_actions == want


def test_a_failed_response_says_what_was_repaired_before():
    tok, events = written([TOOL_START, COERCED, TOOL_END, TEXT])
    body = {"input": "w1", "tools": [TOOLS["responses"]]}
    req = responses.parse_responses_request(body, "m")
    responder = responses.ResponsesResponder(tok, req, [6, 1, 7])
    stream = responder.stream(iter(events), 0)
    while next(stream)["type"] != "response.output_text.delta":
        pass
    failed = responder.failed(ApiError("boom", status=500, type="server_error"))[-2]
    (repair,) = failed["response"].get("repair_actions", [None])
    call = failed["response"]["output"][0]
    assert repair == {"call_id": call["call_id"], "actions": REPAIRS[0]}


@pytest.mark.parametrize("calls", [[COERCED], [WHOLE]], ids=["repaired", "as written"])
@pytest.mark.parametrize("api", ["messages", "responses"])
def test_a_stream_that_fails_says_what_was_repaired_before(
    server, monkeypatch, api, calls  # noqa: F811
):
    import mlx_beam.server as srv

    tok, events = written([p for c in calls for p in (TOOL_START, c, TOOL_END)])

    def failing(self, first, result, comment=True):
        yield from events[:-1]
        raise RuntimeError("boom")

    monkeypatch.setattr(srv.Handler, "_events", failing)
    monkeypatch.setattr(server.served, "tokenizer", tok)
    body = {APIS[api][2]: QUESTION, "tools": [TOOLS[api]], "stream": True}
    if api == "messages":
        body["max_tokens"] = 9
    raw = call(server, "POST", f"/v1/{api}", body)[2]
    sent = [json.loads(payload) for payload in sse_payloads(raw)]
    assert sent[-1]["type"] == "error"
    if api == "messages":
        last, id_field = sent[-1], "tool_use_id"
        assert (
            last["error"]["type"] == "api_error" and "boom" in last["error"]["message"]
        )
        ids = [e["content_block"]["id"] for e in sent if "content_block" in e]
    else:
        last, id_field = sent[-2]["response"], "call_id"
        ids = [item["call_id"] for item in last["output"]]
    want = [{id_field: ids[0], "actions": REPAIRS[0]}] if calls == [COERCED] else None
    assert last.get("repair_actions") == want


def answered_with_an_error(api, sent):
    """The next request of the client, which cannot do what the calls of `sent` say."""
    if api == "chat":
        turn = sent["choices"][0]["message"]
        ids = [c["id"] for c in turn["tool_calls"]]
        results = [{"role": "tool", "tool_call_id": i, "content": "w7"} for i in ids]
        return [*QUESTION, turn, *results]
    if api == "messages":
        ids = [b["id"] for b in sent["content"] if b["type"] == "tool_use"]
        error = {"type": "tool_result", "is_error": True, "content": "w7"}
        results = [{**error, "tool_use_id": i} for i in ids]
        answer = {"role": "assistant", "content": sent["content"]}
        return [*QUESTION, answer, {"role": "user", "content": results}]
    ids = [i["call_id"] for i in sent["output"] if i["type"] == "function_call"]
    error = {"type": "function_call_output", "output": "w7"}
    return [*QUESTION, *sent["output"], *({**error, "call_id": i} for i in ids)]


@pytest.mark.parametrize("api", APIS)
def test_a_call_that_does_not_fit_comes_back_with_the_error(api):
    """The server takes each call that it sent, and the model sees what went wrong."""
    unknown = '{"name": "nope", "arguments": {"city": "Oslo", "n": "1"}}'
    (sent,) = sent_by(api, [MISFIT, unknown], False)
    assert "nope" in json.dumps(sent) and sent != sent_by(api, [], False)[0]
    parse, _, key = APIS[api]
    body = {key: answered_with_an_error(api, sent), "tools": [TOOLS[api]]}
    if api == "messages":
        body["max_tokens"] = 9
    req = parse(body, "m")
    turns = (req if api == "chat" else req.chat).messages
    calls = [c["function"] for m in turns for c in m.get("tool_calls") or ()]
    assert [c["name"] for c in calls] == ["weather", "nope"]
    values = [c["arguments"] for c in calls]
    values = [json.loads(v) if isinstance(v, str) else v for v in values]
    assert values == [{"days": 2}, {"city": "Oslo", "n": "1"}]
    assert [m["role"] for m in turns].count("tool") == 2


@pytest.mark.parametrize("api", APIS)
def test_the_call_of_a_strict_tool_is_held_to_its_schema(api, monkeypatch):
    tool = TOOLS[api]
    where = tool["function"] if api == "chat" else tool
    strict = {**where, "strict": True}
    monkeypatch.setitem(
        TOOLS, api, {**tool, "function": strict} if api == "chat" else strict
    )
    (sent,) = sent_by(api, [MISFIT], False)
    assert json.dumps(MISFIT)[1:-1] in json.dumps(sent)


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("api", APIS)
def test_an_answer_without_a_repair_says_nothing_of_one(api, stream, caplog):
    caplog.set_level("INFO", logger="mlx_beam.api")
    assert "repair" not in json.dumps(sent_by(api, [WHOLE], stream))
    assert not caplog.messages


@pytest.mark.parametrize("api", APIS)
def test_the_log_names_each_repair(api, caplog):
    caplog.set_level("INFO", logger="mlx_beam.api")
    (sent,) = sent_by(api, [COERCED, WHOLE, MENDED], False)
    repaired = [m for m in caplog.messages if "repaired" in m]
    assert len(repaired) == 2
    assert all("'weather'" in m for m in repaired)
    assert "days: str -> integer" in repaired[0] and "json repaired" in repaired[1]
    ids = [m.split("'")[1] for m in repaired]
    assert all(call_id in json.dumps(sent) for call_id in ids)


def test_the_log_of_a_repair_is_one_short_line(caplog):
    """The model can write the id of a call, and the client the names."""
    caplog.set_level("INFO", logger="mlx_beam.api")
    long = "said\n" * 200
    schema = {"properties": {long: {"type": "integer"}}}
    tools = [{"type": "function", "function": {"name": long, "parameters": schema}}]
    parser = ToolCallParser(json_tools.parse_tool_call, tools, False)
    made = {"name": long, "arguments": {long: "2"}}
    parser._parser = lambda text, tools: {**made, "id": long}
    (one,), _ = parser([("", True)])
    assert one["id"] == long and one["repair_actions"]
    (line,) = [m for m in caplog.messages if "repaired" in m]
    assert len(line) < 1300 and "\n" not in line


def test_a_call_that_comes_out_as_text_is_not_logged_as_repaired(caplog):
    """Both calls of one block fail with the second one."""
    caplog.set_level("INFO", logger="mlx_beam.api")
    tok, events = written([TOOL_START, COERCED, TOOL_END])
    calls = [json.loads(COERCED), json.loads(MISFIT)]
    tok.tool_parser = staticmethod(lambda text, tools: json.loads(json.dumps(calls)))
    body = {"input": "w1", "tools": [{**TOOLS["responses"], "strict": True}]}
    req = responses.parse_responses_request(body, "m")
    made = responses.ResponsesResponder(tok, req, [6, 1, 7])
    out = made.complete(iter(events), 0)
    assert [item["type"] for item in out["output"]] == ["message"]
    assert "repair_actions" not in out
    assert not [m for m in caplog.messages if "repaired" in m]


def test_the_note_on_a_repair_does_not_reach_the_template():
    (sent,) = sent_by("chat", [COERCED], False)
    turn = sent["choices"][0]["message"]
    assert turn["tool_calls"][0]["repair_actions"] == REPAIRS[0]
    result = {"role": "tool", "tool_call_id": turn["tool_calls"][0]["id"]}
    body = {"messages": [*QUESTION, turn, {**result, "content": "sunny"}]}
    req = chat.parse_chat_request(body, "m")
    assert "repair_actions" not in json.dumps(req.messages)
    assert req.messages[1]["tool_calls"][0]["function"]["arguments"]["days"] == 2

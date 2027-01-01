"""The API layer without a model: parsing, prompt building, text assembly."""

import json
from collections import deque
from dataclasses import replace

import pytest

from mlx_beam._vendor.mlx_lm.tool_parsers import json_tools
from mlx_beam.api import chat, completions, messages, responses
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.text import TextAssembler, initial_state
from mlx_beam.engine import Engine
from mlx_beam.engine.request import TokenEvent
from mlx_beam.engine.thinking import ReasoningLimits, ThinkingBudget
from mlx_beam.families import Markers
from mlx_beam.families.gpt_oss import GPT_OSS
from tests.stub_tokenizer import (
    ASST,
    CHANNEL_CLOSE,
    CHANNEL_OPEN,
    EOS,
    FS,
    LABEL,
    LABEL_SPACED,
    MSG,
    NEWLINE,
    SELF,
    THINK_END,
    THINK_START,
    TO,
    TOOL_END,
    TOOL_START,
    XTML_CLOSE,
    XTML_OPEN,
    XTML_SEP,
    XTML_THINK,
    ChannelStubTokenizer,
    MuseStubTokenizer,
    StubDetokenizer,
    StubTokenizer,
    XtmlStubTokenizer,
    pair,
)
from tests.test_quantized_kv import tiny_llama
from tests.test_thinking import Steps
from tests.tracked import limits_for, tracked_events

# Gemma 4's channel with the close the budget forces (line break, marker,
# blank line); the opener goes through and the block is closed at once.
CHANNEL = ReasoningLimits(
    start=(CHANNEL_OPEN,),
    end=(CHANNEL_CLOSE,),
    close=(NEWLINE, CHANNEL_CLOSE, NEWLINE, NEWLINE),
    mask_opener=False,
)
# A channel the budget closed at once, as the stream carries it.
GHOST = [CHANNEL_OPEN, LABEL, NEWLINE, CHANNEL_CLOSE, NEWLINE, NEWLINE]
# A prompt that ends with the template's closed, empty channel.
CLOSED = [6, 1, 7, CHANNEL_OPEN, LABEL, NEWLINE, CHANNEL_CLOSE]


def events(ids, finish="stop"):
    out = [TokenEvent(t, -0.1) for t in ids]
    if finish == "stop":
        out.append(TokenEvent(EOS, -0.1, "stop"))
    else:
        out[-1] = TokenEvent(ids[-1], -0.1, "length")
    return out


ASKED = {"messages": [{"role": "user", "content": "w1"}]}
SURFACES = {
    "chat": (chat, chat.parse_chat_request, ASKED),
    "messages": (messages, messages.parse_messages_request, ASKED),
    "responses": (responses, responses.parse_responses_request, {"input": "w1"}),
    "completions": (
        completions,
        completions.parse_completion_request,
        {"prompt": "w1"},
    ),
}


@pytest.mark.parametrize("surface", SURFACES)
def test_an_answer_without_a_limit_has_room_for_reasoning(surface):
    """The same on each endpoint, and what the context leaves where that is less."""
    api, parse, body = SURFACES[surface]
    tok, engine = StubTokenizer(), Engine(tiny_llama(), max_context=100)
    request = api.to_generation_request(tok, parse(body, "m"))
    assert request.max_tokens == 32768
    assert engine.admit(request)[0] == 100 - len(request.tokens)
    defaults = RequestDefaults.resolve(flags={"max_completion_tokens": 64})
    request = api.to_generation_request(tok, parse(body, "m", defaults))
    assert request.max_tokens == engine.admit(request)[0] == 64


def test_chat_request_defaults_and_limits():
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    assert req.max_tokens == chat.DEFAULTS.max_completion_tokens and req.model == "m"
    # mlx-lm's defaults: greedy unless the client or a flag says otherwise.
    assert req.sampling.temperature == 0.0 and req.sampling.top_p == 1.0
    req = chat.parse_chat_request(
        {
            "messages": [{"role": "user", "content": "w1"}],
            "max_completion_tokens": 7,
            "temperature": 0,
            "top_k": -1,
            "stop": "w9",
            "presence_penalty": 0.5,
        },
        "m",
    )
    assert req.max_tokens == 7 and req.sampling.top_k == 0 and req.stop == ["w9"]
    assert req.sampling.presence_penalty == 0.5


@pytest.mark.parametrize(
    "body, param",
    [
        ({"messages": []}, "messages"),
        ({"messages": [{"content": "x"}]}, "messages"),
        (
            {"messages": [{"role": "user", "content": "x"}], "temperature": 3},
            "temperature",
        ),
        ({"messages": [{"role": "user", "content": "x"}], "n": 2}, "n"),
        (
            {"messages": [{"role": "user", "content": "x"}], "top_logprobs": 2},
            "top_logprobs",
        ),
        (
            {"messages": [{"role": "user", "content": "x"}], "xtc_threshold": 0.7},
            "xtc_threshold",
        ),
        ({"messages": [{"role": "user", "content": "x"}], "stop": 3}, "stop"),
    ],
)
def test_chat_request_rejections(body, param):
    with pytest.raises(ApiError) as exc:
        chat.parse_chat_request(body, "m")
    assert exc.value.param == param and exc.value.status == 400


def test_image_parts_name_the_missing_extra():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "w1"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            }
        ]
    }
    with pytest.raises(ApiError) as exc:
        chat.parse_chat_request(body, "m")
    assert exc.value.code == "extra_not_installed" and "vision" in exc.value.message


def test_tool_call_arguments_reach_the_template_as_a_mapping():
    """The wire carries arguments as a JSON string and content as null; the
    Qwen3.8 template raises on a string, others trim the content."""

    def call(args):
        return {
            "id": "call_1",
            "type": "function",
            "function": {"name": "f", "arguments": args},
        }

    body = {
        "messages": [
            {"role": "user", "content": "w1"},
            {"role": "assistant", "content": None, "tool_calls": [call('{"a": 1}')]},
            {"role": "tool", "tool_call_id": "call_1", "content": "w2"},
            {"role": "assistant", "content": None, "tool_calls": [call("")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "w3"},
            {"role": "assistant", "content": None, "tool_calls": [call({"b": 2})]},
            {"role": "tool", "tool_call_id": "call_1", "content": "w4"},
        ]
    }
    req = chat.parse_chat_request(body, "m")
    turns = [m for m in req.messages if m.get("tool_calls")]
    assert [t["content"] for t in turns] == ["", "", ""]
    assert [t["tool_calls"][0]["function"]["arguments"] for t in turns] == [
        {"a": 1},
        {},
        {"b": 2},
    ]
    # The request body is left as the client sent it.
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    for bad in ("{not json", "[1, 2]", 3):
        body["messages"][1]["tool_calls"][0]["function"]["arguments"] = bad
        with pytest.raises(ApiError) as exc:
            chat.parse_chat_request(body, "m")
        assert exc.value.param == "messages" and "arguments" in exc.value.message


def test_chat_prompt_goes_through_the_template():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {
            "messages": [
                {"role": "system", "content": "w1"},
                {"role": "user", "content": "w2 w3"},
            ]
        },
        "m",
    )
    gen = chat.to_generation_request(tok, req)
    assert gen.tokens == [2, 5, 1, 6, 2, 3, 7]
    assert (EOS,) in gen.stop_sequences


def test_roles_outside_the_format_are_400s():
    with pytest.raises(ApiError) as e:
        chat.parse_chat_request(
            {"messages": [{"role": "moderator", "content": "w1"}]}, "m"
        )
    assert "system, developer, user, assistant, tool" in e.value.message
    with pytest.raises(ApiError):
        responses.parse_responses_request(
            {"input": [{"type": "message", "role": "moderator", "content": "w1"}]},
            "m",
        )


def test_developer_reaches_the_template_the_way_it_takes_it():
    """The stub's template knows no developer role: the message renders as
    system, for chat and for responses alike, and the store boundaries
    see the same prompt."""
    tok = StubTokenizer()
    as_dev = chat.parse_chat_request(
        {
            "messages": [
                {"role": "developer", "content": "w1"},
                {"role": "user", "content": "w2"},
            ]
        },
        "m",
    )
    as_sys = chat.parse_chat_request(
        {
            "messages": [
                {"role": "system", "content": "w1"},
                {"role": "user", "content": "w2"},
            ]
        },
        "m",
    )
    assert as_dev.messages[0]["role"] == "developer"
    dev, sys_ = chat.to_generation_request(tok, as_dev), chat.to_generation_request(
        tok, as_sys
    )
    assert dev.tokens == sys_.tokens == [2, 5, 1, 6, 2, 7]
    assert dev.system_end == sys_.system_end
    body = {
        "input": [
            {"type": "message", "role": "developer", "content": "w1"},
            {"type": "message", "role": "user", "content": "w2"},
        ]
    }
    resp = responses.parse_responses_request(body, "m")
    assert resp.chat.messages[0]["role"] == "developer"
    assert responses.to_generation_request(tok, resp).tokens == dev.tokens


def test_assembler_routes_reasoning_content_and_tool_calls():
    tok = StubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], tools=[{"type": "function"}])
    ids = [THINK_START, 10, 11, THINK_END, 12, TOOL_START, 20, 21, TOOL_END]
    content = reasoning = ""
    tool_calls = []
    finish = None
    for ev in events(ids):
        d = asm.feed(ev)
        content += d.content
        reasoning += d.reasoning
        tool_calls += d.tool_calls
        finish = d.finish_reason or finish
    assert reasoning == "w10 w11 "
    assert content == "w12 "
    assert tool_calls and tool_calls[0]["function"]["name"] == "w20"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"words": "w21"}
    assert finish == "tool_calls"


def test_assembler_length_flushes_and_stop_hides_the_eos():
    tok = StubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    deltas = [asm.feed(e) for e in events([10, 11], finish="length")]
    assert "".join(d.content for d in deltas) == "w10 w11 "
    assert deltas[-1].finish_reason == "length"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    deltas = [asm.feed(e) for e in events([10])]
    assert (
        "".join(d.content for d in deltas) == "w10 "
        and deltas[-1].finish_reason == "stop"
    )


def test_chat_responder_shapes():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {
            "messages": [{"role": "user", "content": "w1"}],
            "stream_options": {"include_usage": True},
        },
        "m",
    )
    gen = chat.to_generation_request(tok, req)
    out = chat.ChatResponder(tok, req, gen.tokens).complete(events([10, 11]), cached=2)
    assert out["object"] == "chat.completion"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "w10 w11 "}
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"]["completion_tokens"] == 3
    assert out["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
    req.stream = True
    chunks = list(
        chat.ChatResponder(tok, req, gen.tokens).stream(events([10, 11]), cached=0)
    )
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": "w10 "}
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == [] and "usage" in chunks[-1]


def test_completions_accept_token_ids_and_echo():
    tok = StubTokenizer()
    req = completions.parse_completion_request(
        {"prompt": [1, 2, 3], "echo": True, "max_tokens": 2}, "m"
    )
    gen = completions.to_generation_request(tok, req)
    assert gen.tokens == [1, 2, 3]
    out = completions.CompletionResponder(tok, req, gen.tokens).complete(
        events([10, 11], "length"), 0
    )
    assert out["choices"][0]["text"] == "w1 w2 w3 w10 w11 "
    assert out["choices"][0]["finish_reason"] == "length"
    with pytest.raises(ApiError):
        completions.parse_completion_request({"prompt": [1, "x"]}, "m")


def test_responses_items_become_messages_and_back():
    tok = StubTokenizer()
    body = {
        "instructions": "w1",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "w2"}],
            },
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "w9"}],
            },
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "w20",
                "arguments": "{}",
            },
            {"type": "function_call_output", "call_id": "c1", "output": "w3"},
        ],
        "tools": [{"type": "function", "name": "w20", "parameters": {}}],
        "max_output_tokens": 5,
    }
    req = responses.parse_responses_request(body, "m")
    roles = [m["role"] for m in req.chat.messages]
    assert roles == ["system", "user", "assistant", "tool"]
    # The reasoning the client handed back rides on the turn it preceded.
    assert req.chat.messages[2]["reasoning_content"] == "w9"
    assert req.instructions == "w1" and req.tool_choice == "auto"
    assert req.chat.tools == [
        {"type": "function", "function": {"name": "w20", "parameters": {}}}
    ]
    gen = responses.to_generation_request(tok, req)
    out = responses.ResponsesResponder(tok, req, gen.tokens).complete(
        events([THINK_START, 10, THINK_END, 11, TOOL_START, 20, 21, TOOL_END]), 0
    )
    kinds = [item["type"] for item in out["output"]]
    assert kinds == ["reasoning", "message", "function_call"]
    assert out["output"][1]["content"][0]["text"] == "w11 "
    assert out["output"][2]["name"] == "w20" and out["status"] == "completed"
    assert out["usage"]["input_tokens"] == len(gen.tokens)
    assert out["instructions"] == "w1"


def test_responses_refuse_state_and_hosted_tools():
    with pytest.raises(ApiError) as exc:
        responses.parse_responses_request(
            {"input": "w1", "previous_response_id": "resp_x"}, "m"
        )
    assert "full input" in exc.value.message
    with pytest.raises(ApiError) as exc:
        responses.parse_responses_request(
            {"input": "w1", "tools": [{"type": "file_search"}]}, "m"
        )
    assert exc.value.code == "unsupported"


def test_responses_stream_events():
    tok = StubTokenizer()
    req = responses.parse_responses_request({"input": "w1", "stream": True}, "m")
    gen = responses.to_generation_request(tok, req)
    evs = list(
        responses.ResponsesResponder(tok, req, gen.tokens).stream(events([10, 11]), 0)
    )
    types = [e["type"] for e in evs]
    assert types[0] == "response.created" and types[-1] == "response.completed"
    assert types.count("response.output_text.delta") == 2
    assert evs[-1]["response"]["output"][0]["content"][0]["text"] == "w10 w11 "


def test_text_level_stop_word_ends_the_stream():
    # The engine matches stop words on token ids; the text match catches a
    # word whose tokenization differs and ends the stream instead of hiding it.
    tok = StubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["w11"])
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (10, 11, 12)]
    assert deltas[0].content == "w10 "
    assert deltas[1].finish_reason == "stop" and deltas[1].content == ""
    assert asm.stopped and deltas[2].empty() and deltas[2].finish_reason is None


# Words no stop string's ids name, so only the text match can end the answer.
TEXT_ONLY_WORDS = {30: "ab", 31: "cd", 32: "abcd"}


@pytest.mark.parametrize(
    "prompt, stops, ids, content, shown",
    [
        ([], ["abcx", "bcd"], [10, 30, 31], "w10 a", [True, True, False]),
        ([], ["abc"], [10, 30, 31], "w10 ", [True, False, False]),
        ([], ["bc"], [10, 32], "w10 a", [True, True]),
        ([THINK_START], ["abc"], [30, 31], "", [False, False]),
    ],
    ids=[
        "held-in-part-shown",
        "held-all-stop",
        "inside-the-last-token",
        "behind-the-prompt-s-opener",
    ],
)
def test_a_stop_word_only_the_text_finds_books_every_token(
    prompt, stops, ids, content, shown
):
    """The text match ends the answer: the tokens held for the stop word and
    the one that completes it are booked - the completions endpoint lists
    all of them; the last one is shown if its own text came out before the
    word."""
    tok = StubTokenizer()
    for t, word in TEXT_ONLY_WORDS.items():
        tok._words[t] = word
    assert not any(tok.encode(s) for s in stops)
    prompt = [6, 1, 7, *prompt]
    asm = TextAssembler(
        tok, prompt_tokens=prompt, stop_words=stops, route_thinking=False
    )
    evs = [TokenEvent(t, -0.1) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == content
    assert deltas[-1].finish_reason == "stop"
    assert asm.pending_events == list(zip(evs, shown, strict=True))


@pytest.mark.parametrize(
    "prompt, route, stops, words, finish, text, shown",
    [
        ([], False, ["abcdx", "cde"], ["ab", "cd", "ef"], None, "ab", [1, 0, 0]),
        ([], False, ["abcdefx", "bcdef!"], ["a", "bc", "def!"], None, "a", [1, 0, 0]),
        ([], False, ["\nUser:"], ["x", "\n\n", "User", ":"], None, "x\n", [1, 1, 0, 0]),
        ([], False, ["STOP"], ["xS", "TO", "P"], None, "x", [1, 0, 0]),
        ([], False, ["abx", "cd"], ["ab", "cd"], None, "ab", [1, 0]),
        ([], False, ["bc"], ["abcd"], "length", "a", [1]),
        (
            [THINK_START],
            False,
            ["abcdx", "cde"],
            ["ab", "cd", "ef"],
            None,
            "<think>ab",
            [1, 0, 0],
        ),
        ([THINK_START], True, ["STOP"], ["x</think>hiSTOP"], None, "hi|x", [1]),
        ([THINK_START], True, ["STOP"], ["</think", ">aSTOP"], None, "a|", [0, 1]),
        (
            [THINK_START],
            False,
            ["STOP"],
            ["</think", ">aSTOP"],
            None,
            "<think></think>a",
            [1, 1],
        ),
        ([THINK_START], True, ["STOP"], ["</thi", "nk>hiSTOP"], None, "hi|", [0, 1]),
        ([THINK_START], True, ["cd"], ["</thi", "nk>xy cd"], None, "xy |", [0, 1]),
        (
            [THINK_START],
            True,
            ["STOP"],
            ["STO", "x</think>hiSTOP"],
            None,
            "hi|STOx",
            [0, 1],
        ),
    ],
    ids=[
        "a-token-inside-a-stop",
        "a-token-inside-a-longer-stop",
        "a-word-of-the-stop",
        "the-rest-of-a-booked-token",
        "a-token-that-is-the-stop",
        "cut-by-the-length",
        "behind-the-prompt-s-opener",
        "routed-block-end-in-the-token",
        "routed-block-end-split",
        "unrouted-block-end-split",
        "routed-block-end-split-in-the-marker",
        "routed-block-end-then-a-space",
        "routed-held-before-the-block-end",
    ],
)
def test_each_token_held_for_a_text_stop_has_its_own_verdict(
    prompt, route, stops, words, finish, text, shown
):
    """A token is shown when its own text came out before the stop string:
    not one whose text lies in the string, and not one whose text went to the
    reasoning."""
    tok = StubTokenizer()
    ids = list(range(30, 30 + len(words)))
    for t, word in zip(ids, words, strict=True):
        tok._words[t] = word
    assert not any(tok.encode(s) for s in stops)
    asm = TextAssembler(
        tok, prompt_tokens=[6, 1, 7, *prompt], stop_words=stops, route_thinking=route
    )
    evs = [TokenEvent(t, -0.1, finish if t == ids[-1] else None) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    content = "".join(d.content for d in deltas)
    reasoning = "".join(d.reasoning for d in deltas)
    assert (content if not route else f"{content}|{reasoning}") == text
    assert deltas[-1].finish_reason == "stop" and asm.stopped
    assert asm.pending_events == list(zip(evs, map(bool, shown), strict=True))


def test_non_finite_numbers_are_rejected():
    with pytest.raises(ApiError) as exc:
        chat.parse_chat_request(
            {
                "messages": [{"role": "user", "content": "x"}],
                "temperature": float("nan"),
            },
            "m",
        )
    assert exc.value.param == "temperature"


def test_responses_stream_has_the_item_and_part_events():
    tok = StubTokenizer()
    req = responses.parse_responses_request(
        {
            "input": "w1",
            "stream": True,
            "tools": [{"type": "function", "name": "w20", "parameters": {}}],
        },
        "m",
    )
    gen = responses.to_generation_request(tok, req)
    evs = list(
        responses.ResponsesResponder(tok, req, gen.tokens).stream(
            events([THINK_START, 10, THINK_END, 11, TOOL_START, 20, 21, TOOL_END]), 0
        )
    )
    types = [e["type"] for e in evs]
    for needed in (
        "response.in_progress",
        "response.reasoning_text.delta",
        "response.content_part.added",
        "response.output_text.delta",
        "response.content_part.done",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ):
        assert needed in types, needed
    final = evs[-1]["response"]
    assert [i["type"] for i in final["output"]] == [
        "reasoning",
        "message",
        "function_call",
    ]
    assert [e["sequence_number"] for e in evs] == list(range(len(evs)))


def texts(asm, evs):
    """(reasoning, content) once `evs` went through `asm`."""
    deltas = [asm.feed(e) for e in evs]
    return "".join(d.reasoning for d in deltas), "".join(d.content for d in deltas)


def assembled(asm, ids, finish="stop"):
    return texts(asm, events(ids, finish))


@pytest.mark.parametrize("label", [LABEL, LABEL_SPACED])
def test_a_channel_is_thinking_whatever_token_its_label_comes_as(label):
    # Gemma 4's template writes `<|channel>thought`; after a tool response
    # the model opens the channel itself and writes the label as another
    # token (` thought`). The marker is the channel, the label up to the
    # line end belongs to it - neither is text.
    tok = ChannelStubTokenizer()
    ids = [CHANNEL_OPEN, label, NEWLINE, 10, 11, CHANNEL_CLOSE, 12]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    assert texts(asm, tracked_events(limits_for(tok, [6, 1, 7]), ids)) == (
        "w10 w11 ",
        "w12 ",
    )
    # Marker, label and line end count like any opener's tokens.
    assert asm.reasoning_tokens == 5
    # Routing off: the client gets the block as the model wrote it.
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], route_thinking=False)
    reasoning, content = assembled(asm, ids)
    assert reasoning == ""
    assert content == "<|channel>" + tok.decode([label]) + "\nw10 w11 <channel|>w12 "


def test_a_channel_closed_on_its_label_line_is_an_empty_block():
    tok = ChannelStubTokenizer()
    ids = [CHANNEL_OPEN, LABEL, CHANNEL_CLOSE, 12]
    assert assembled(TextAssembler(tok, prompt_tokens=[6, 1, 7]), ids) == ("", "w12 ")
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], route_thinking=False)
    assert assembled(asm, ids) == ("", "<|channel>thought<channel|>w12 ")


@pytest.mark.parametrize("route", [True, False])
def test_a_label_and_its_line_end_in_one_segment_are_still_the_opener(route):
    # The automaton reports one text per segment and the state after it;
    # a detokenizer may hand the label and the line end over together.
    tok = ChannelStubTokenizer()
    tok._words[40] = "thought\n"
    tok._words[41] = "thought\nw10 "
    for merged, rest in ((40, "w10 "), (41, "")):
        ids = [CHANNEL_OPEN, merged] + ([10] if rest else []) + [CHANNEL_CLOSE, 11]
        asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], route_thinking=route)
        got = assembled(asm, ids)
        if route:
            assert got == ("w10 ", "w11 ")
        else:
            assert got == ("", "<|channel>thought\nw10 <channel|>w11 ")


def test_a_stop_word_inside_the_label_leaves_no_label_behind():
    tok = ChannelStubTokenizer()
    for stop, ids in (
        ("ught", [CHANNEL_OPEN, LABEL]),
        ("w1", [CHANNEL_OPEN, LABEL, 10]),
    ):
        asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=[stop])
        assert assembled(asm, ids) == ("", "")


@pytest.mark.parametrize("route", [True, False])
def test_a_stop_word_after_the_label_end_in_one_segment_keeps_the_text_before_it(
    route,
):
    # Label, line end, reasoning and the stop word in one segment: the label
    # goes, the reasoning before the stop stays.
    tok = ChannelStubTokenizer()
    tok._words[40] = "thought\nhello STOP"
    asm = TextAssembler(
        tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"], route_thinking=route
    )
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (CHANNEL_OPEN, 40)]
    got = "".join(d.reasoning for d in deltas), "".join(d.content for d in deltas)
    if route:  # no text of the answer
        assert got == ("hello STOP", "") and not asm.stopped
        return
    assert got == ("", "<|channel>thought\nhello ")
    assert asm.stopped and deltas[-1].finish_reason == "stop"


@pytest.mark.parametrize(
    "tail, generated",
    [
        ([CHANNEL_OPEN], [LABEL, NEWLINE, 10, CHANNEL_CLOSE, 11]),
        ([CHANNEL_OPEN, LABEL], [NEWLINE, 10, CHANNEL_CLOSE, 11]),
    ],
)
def test_a_prompt_that_ends_inside_the_label_starts_in_the_label(tail, generated):
    tok = ChannelStubTokenizer()
    prompt = [6, 1, 7] + tail
    assert initial_state(tok, prompt)[0] == "label"
    assert chat.reasoning_limits(tok, prompt, 100).seeded
    assert assembled(TextAssembler(tok, prompt_tokens=prompt), generated) == (
        "w10 ",
        "w11 ",
    )
    asm = TextAssembler(tok, prompt_tokens=prompt, route_thinking=False)
    assert assembled(asm, generated) == ("", "<|channel>thought\nw10 <channel|>w11 ")


def test_a_channel_the_prompt_opened_continues_as_thinking():
    tok = ChannelStubTokenizer()
    prompt = [6, 1, 7, CHANNEL_OPEN, LABEL, NEWLINE]
    ids = [10, CHANNEL_CLOSE, 11]
    assert assembled(TextAssembler(tok, prompt_tokens=prompt), ids) == ("w10 ", "w11 ")
    asm = TextAssembler(tok, prompt_tokens=prompt, route_thinking=False)
    assert assembled(asm, ids) == ("", "<|channel>thought\nw10 <channel|>w11 ")


def test_a_stray_end_marker_after_a_closed_channel_is_cut():
    # The model writes the channel's head without the opener (the budget
    # left it no room): the end marker that follows is no text.
    tok = ChannelStubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=CLOSED)
    evs = tracked_events(limits_for(tok, CLOSED), [CHANNEL_CLOSE, 10, 11])
    assert texts(asm, evs) == ("", "w10 w11 ")
    assert asm.reasoning_tokens == 0
    # Streaming: no chunk carries the marker.
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}], "stream": True}, "m"
    )
    prompt = chat.to_generation_request(tok, req).tokens + CLOSED[3:]
    chunks = chat.ChatResponder(tok, req, prompt).stream(
        tracked_events(limits_for(tok, prompt), [CHANNEL_CLOSE, 10, 11]), cached=0
    )
    deltas = [c["choices"][0]["delta"].get("content", "") for c in chunks]
    assert "".join(deltas) == "w10 w11 "


def test_a_stray_end_marker_mid_answer_is_cut():
    tok = ChannelStubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = tracked_events(limits_for(tok, [6, 1, 7]), [10, CHANNEL_CLOSE, 11])
    assert texts(asm, evs) == ("", "w10 w11 ")


def test_a_channel_the_model_opens_after_a_closed_one_is_thinking():
    tok = ChannelStubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=CLOSED)
    ids = [CHANNEL_OPEN, LABEL, NEWLINE, 20, CHANNEL_CLOSE, 10]
    assert texts(asm, tracked_events(limits_for(tok, CLOSED), ids)) == ("w20 ", "w10 ")
    assert asm.reasoning_tokens == 4


def test_the_raw_endpoint_keeps_the_stray_marker():
    tok = ChannelStubTokenizer()
    asm = TextAssembler(
        tok,
        prompt_tokens=CLOSED,
        route_thinking=False,
        tools_enabled=False,
        lead=False,
        raw=True,
    )
    assert assembled(asm, [CHANNEL_CLOSE, 10])[1].startswith("<channel|>")


def test_the_channel_stub_derives_the_policy():
    assert limits_for(ChannelStubTokenizer(), [6, 1, 7], 0).mask_opener is False
    assert limits_for(StubTokenizer(), [6, 1, 7], 0).mask_opener is True


def test_a_cut_channel_label_counts_what_the_budget_booked():
    tok = ChannelStubTokenizer()
    # Room to think: a channel cut inside its label is cut thinking.
    limits = limits_for(tok, [6, 1, 7], 10)
    tracker = ThinkingBudget(limits)
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    ids = [CHANNEL_OPEN, LABEL]
    texts(asm, tracked_events(limits, ids, finish="length", tracker=tracker))
    assert tracker.reasoning_tokens == 2 == asm.reasoning_tokens
    assert asm.thinking_truncated and not asm.response_truncated
    # No room: the opener goes through unmasked and the block is
    # suppressed - cut by the length limit, it is a cut answer.
    limits = limits_for(tok, [6, 1, 7], 0)
    tracker = ThinkingBudget(limits)
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    texts(asm, tracked_events(limits, ids, finish="length", tracker=tracker))
    assert tracker.reasoning_tokens == 0
    assert asm.reasoning_tokens == 0
    assert not asm.thinking_truncated and asm.response_truncated


def test_a_harmony_head_cut_before_its_end_counts_nothing():
    # The automaton of a labelled family with limits in Harmony's form:
    # the budget books a head at its end only.
    tok = ChannelStubTokenizer()
    limits = ReasoningLimits(
        start=(CHANNEL_OPEN,),
        end=(CHANNEL_CLOSE,),
        close=(NEWLINE, CHANNEL_CLOSE),
        max_tokens=10,
        labels=((LABEL,),),
        label_end=(NEWLINE,),
    )
    for finish, cut in (("length", True), ("stop", False)):
        tracker = ThinkingBudget(limits)
        asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
        evs = tracked_events(
            limits, [CHANNEL_OPEN, LABEL], finish=finish, tracker=tracker
        )
        texts(asm, evs)
        assert asm.reasoning_tokens == 0 == tracker.reasoning_tokens, finish
        assert not asm.thinking_truncated and asm.response_truncated is cut, finish


def _block_with_a_call(tools_enabled, **kw):
    """A think block the model leaves through a tool call, the end marker
    written after the call: (events, deltas, assembler)."""
    tok = StubTokenizer()
    asm = TextAssembler(
        tok,
        prompt_tokens=[6, 1, 7],
        tools=[{"type": "function"}],
        tools_enabled=tools_enabled,
        **kw,
    )
    ids = [THINK_START, 10, TOOL_START, 20, TOOL_END, 11, THINK_END, 12]
    evs = tracked_events(limits_for(tok, [6, 1, 7], tools=tools_enabled), ids)
    return evs, [asm.feed(e) for e in evs], asm


def test_a_tool_call_inside_a_think_block_ends_the_block():
    evs, deltas, asm = _block_with_a_call(tools_enabled=True)
    assert "".join(d.reasoning for d in deltas) == "w10 "
    calls = [c for d in deltas for c in d.tool_calls]
    assert [c["function"]["name"] for c in calls] == ["w20"]
    # The end marker after the call stands outside a block: cut.
    assert "".join(d.content for d in deltas) == "w11 w12 "
    # The opener and `10`: the count stops before the call's opener.
    assert asm.reasoning_tokens == 2 == sum(e.reasoning_counted for e in evs)


def test_tool_markers_inside_a_block_are_text_without_tools():
    evs, deltas, asm = _block_with_a_call(tools_enabled=False)
    reasoning = "".join(d.reasoning for d in deltas)
    assert reasoning == "w10 <tool_call>w20 </tool_call>w11 "
    assert "".join(d.content for d in deltas) == "w12 "
    assert not [c for d in deltas for c in d.tool_calls]
    assert asm.reasoning_tokens == 6 == sum(e.reasoning_counted for e in evs)


def test_a_stray_end_marker_after_a_call_is_shown_when_the_opener_was():
    """Reasoning not routed apart: the client got the block's opener in the
    text, so the end marker the model writes after the call goes there
    too - the text stays balanced."""
    evs, deltas, asm = _block_with_a_call(tools_enabled=True, route_thinking=False)
    assert "".join(d.content for d in deltas) == "<think>w10 w11 </think>w12 "
    calls = [c for d in deltas for c in d.tool_calls]
    assert [c["function"]["name"] for c in calls] == ["w20"]
    assert not any(d.reasoning for d in deltas)
    # The marker is in the content, so its token's log probability is too.
    assert asm.pending_events[6] == (evs[6], True)


@pytest.mark.parametrize(
    "ids, content",
    [
        (
            [CHANNEL_OPEN, LABEL, NEWLINE, 10, TOOL_START, 20, TOOL_END, 11]
            + [CHANNEL_CLOSE, 12],
            "<|channel>thought\nw10 w11 <channel|>w12 ",
        ),
        (
            [CHANNEL_OPEN, LABEL, TOOL_START, 20, TOOL_END, 11, CHANNEL_CLOSE, 12],
            "<|channel>thoughtw11 <channel|>w12 ",
        ),
    ],
)
def test_a_channels_end_marker_after_a_call_is_shown_when_the_opener_was(ids, content):
    """The channel's opener goes out with its label: the end marker the
    model writes after a call that ended the block balances it too."""
    tok = ChannelStubTokenizer()
    asm = TextAssembler(
        tok, prompt_tokens=[6, 1, 7], tools=[{"type": "function"}], route_thinking=False
    )
    evs = tracked_events(limits_for(tok, [6, 1, 7], tools=True), ids)
    deltas = [asm.feed(e) for e in evs]
    assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == ["w20"]
    assert "".join(d.content for d in deltas) == content
    end = ids.index(CHANNEL_CLOSE)
    assert asm.pending_events[end] == (evs[end], True)


@pytest.mark.parametrize(
    "tok, prompt, ids, content",
    [
        (StubTokenizer, [THINK_START], [11, 21, 22], "w11 "),
        (ChannelStubTokenizer, [CHANNEL_OPEN], [11, 21, 22], "w11 "),
        (
            ChannelStubTokenizer,
            [CHANNEL_OPEN, LABEL],
            [CHANNEL_OPEN, LABEL, NEWLINE, 10, CHANNEL_CLOSE, 12],
            "<|channel>thought\nw10 <channel|>w12 ",
        ),
    ],
)
def test_a_block_the_prompt_opened_and_a_call_ended_at_once_stays_unshown(
    tok, prompt, ids, content
):
    """Reasoning not routed apart: the opener the prompt wrote goes out
    with the block's first text. A call as the first token leaves no block
    to show - the opener does not come out at a stop word or a later block."""
    tok = tok()
    prompt = [6, 1, 7] + prompt
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=[{"type": "function"}],
        route_thinking=False,
        stop_words=["w21"],
    )
    ids = [TOOL_START, 20, TOOL_END] + ids
    evs = tracked_events(limits_for(tok, prompt, tools=True), ids)
    deltas = [asm.feed(e) for e in evs]
    assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == ["w20"]
    assert "".join(d.content for d in deltas) == content
    assert not any(d.reasoning for d in deltas)


TEXTUAL_OPENERS = [["<tool", "_call>"], ["<tool_call>"]]


@pytest.mark.parametrize(
    "tok, prompt",
    [
        (StubTokenizer, [THINK_START]),
        (ChannelStubTokenizer, [CHANNEL_OPEN]),
        (ChannelStubTokenizer, [CHANNEL_OPEN, LABEL]),
    ],
)
@pytest.mark.parametrize("opener", TEXTUAL_OPENERS, ids=["two-part", "one-part"])
def test_the_prompt_s_opener_waits_for_text_before_a_textual_call(tok, prompt, opener):
    """Reasoning not routed apart, the call's opener written as text: the
    opener the prompt wrote goes out with the block's first text, not with
    a token the automaton holds as the possible start of the call."""
    tok = tok()
    words = {30 + i: w for i, w in enumerate(opener)}
    for t, w in words.items():
        tok._words[t] = w
    prompt = [6, 1, 7] + prompt
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=[{"type": "function"}],
        route_thinking=False,
        stop_words=["w21"],
    )
    ids = [*words, 20, TOOL_END, 11, 21, 22]
    evs = tracked_events(limits_for(tok, prompt, tools=True), ids)
    deltas = [asm.feed(e) for e in evs]
    assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == ["w20"]
    assert "".join(d.content for d in deltas) == "w11 "


@pytest.mark.parametrize(
    "tok, prompt, close, opened",
    [
        (StubTokenizer, [THINK_START], THINK_END, "<think>"),
        (ChannelStubTokenizer, [CHANNEL_OPEN], CHANNEL_CLOSE, "<|channel>"),
    ],
)
def test_the_prompt_s_opener_comes_before_held_text_a_marker_releases(
    tok, prompt, close, opened
):
    """Reasoning not routed apart: text held as the possible start of a
    call goes out behind the opener the prompt wrote, when the block's end
    or a call's opener releases it."""
    tok = tok()
    tok._words[30], tok._words[31] = "<tool", "x<tool_call>"
    prompt = [6, 1, 7] + prompt
    for ids, content, called in (
        ([30, close, 11], f"{opened}<tool{tok._words[close]}w11 ", []),
        ([30, 31, 20, TOOL_END, 11], f"{opened}<toolxw11 ", ["w20"]),
        (
            [30, 31, 20, TOOL_END, close, 11],
            f"{opened}<toolx{tok._words[close]}w11 ",
            ["w20"],
        ),
    ):
        asm = TextAssembler(
            tok,
            prompt_tokens=prompt,
            tools=[{"type": "function"}],
            route_thinking=False,
        )
        evs = tracked_events(limits_for(tok, prompt, tools=True), ids)
        deltas = [asm.feed(e) for e in evs]
        assert "".join(d.content for d in deltas) == content
        assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == called


@pytest.mark.parametrize(
    "tok, prompt",
    [
        (StubTokenizer, [THINK_START]),
        (ChannelStubTokenizer, [CHANNEL_OPEN, LABEL]),
    ],
)
@pytest.mark.parametrize(
    "words", [["<tool", "_call>fX"], ["<tool", "x<tool_call>fX"]], ids=["empty", "text"]
)
def test_a_call_begun_before_a_stop_ends_no_block_the_prompt_opened(tok, prompt, words):
    """Reasoning not routed apart: a call that begins in the token of a stop
    string ends the block the prompt opened, as without the stop - no end
    marker the model did not write, and no opener without the block's
    text."""
    tok = tok()
    tok._words[30], tok._words[31] = words
    prompt = [6, 1, 7] + prompt
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=[{"type": "function"}],
        route_thinking=False,
        stop_words=["X"],
    )
    evs = tracked_events(limits_for(tok, prompt, tools=True), [30, 31], finish=None)
    content = "".join(asm.feed(e).content for e in evs)
    assert tok.think_end not in content
    assert content.startswith(tok.think_start) == (words[1] != "_call>fX")


OPENED = dict(prompt_tokens=[6, 1, 7, THINK_START], route_thinking=False)
# As /v1/completions configures the assembler.
RAW = dict(OPENED, tools_enabled=False, lead=False, raw=True)
LABELLED = dict(prompt_tokens=[6, 1, 7, CHANNEL_OPEN, LABEL], route_thinking=False)


@pytest.mark.parametrize(
    "tok, config, words, content",
    [
        (StubTokenizer, OPENED, ["</think>abX"], "<think></think>ab"),
        (StubTokenizer, OPENED, ["</think>X"], "<think></think>"),
        (StubTokenizer, OPENED, ["</thi", "nk>X"], "<think></think>"),
        (StubTokenizer, OPENED, ["w10 ", "</think>X"], "<think>w10 </think>"),
        (StubTokenizer, RAW, ["w10 ", "</think>X"], "w10 </think>"),
        (
            ChannelStubTokenizer,
            LABELLED,
            ["<channel|>X"],
            "<|channel>thought<channel|>",
        ),
    ],
    ids=[
        "text-then-stop",
        "stop-right-after",
        "stop-right-after-a-split-end",
        "after-the-block-s-text",
        "completions",
        "after-a-label",
    ],
)
def test_a_block_that_ends_before_a_stop_in_one_token_shows_its_end(
    tok, config, words, content
):
    """Reasoning not routed apart: a token that ends the block and runs
    into a stop string shows the block's end, as when the stream ends
    there; the tokens that wrote the end are content."""
    tok = tok()
    ids = list(range(30, 30 + len(words)))
    for t, word in zip(ids, words, strict=True):
        tok._words[t] = word
    # A longer stop string that the text does not end with cuts nothing.
    stops = ["X", "Observation:"]
    assert not any(tok.encode(s) for s in stops)
    asm = TextAssembler(tok, stop_words=stops, **config)
    evs = [TokenEvent(t, -0.1) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == content
    assert deltas[-1].finish_reason == "stop"
    assert asm.pending_events == [(e, True) for e in evs]


@pytest.mark.parametrize(
    "prompt, ids, stops, content, shown",
    [
        ([6, 1, 7, THINK_START], [10, 30], ["</think>X", "X"], "<think>w10 ", False),
        ([6, 1, 7, THINK_START], [30], ["</think>X", "X"], "", False),
        ([6, 1, 7, THINK_START], [10, 31], ["k>abX", "X"], "<think>w10 </thin", True),
        ([6, 1, 7, THINK_START], [10, 30], ["k>X", "X"], "<think>w10 </thin", True),
        ([6, 1, 7, THINK_START], [10, 30], ["0 </think>X", "X"], "<think>w1", False),
        (
            [6, 1, 7, THINK_START],
            [10, 30],
            ["0 </think>X", "", "X"],
            "<think>w1",
            False,
        ),
        ([6, 1, 7, THINK_START], [37], ["y</think>X", "X"], "", False),
        ([6, 1, 7, THINK_START], [10, 38], ["</think>X", "XY"], "<think>w10 ", False),
        ([6, 1, 7, THINK_START], [10, 30], ["k>", "X"], "<think>w10 </thin", True),
        (
            [6, 1, 7, THINK_START],
            [10, 30],
            ["k>", "</think>X", "X"],
            "<think>w10 </thin",
            True,
        ),
        (
            [6, 1, 7, THINK_START],
            [10, 30],
            ["0 </think>X", "k>X", "X"],
            "<think>w1",
            False,
        ),
        ([6, 1, 7, THINK_START], [36, 31], ["k>abX", "X"], "<think><</thin", True),
        ([6, 1, 7], [36, 31], ["X", "k>abX"], "<ab", True),
        (
            [6, 1, 7, THINK_START],
            [32, 33, 20, TOOL_END, 30],
            ["</think>X", "X"],
            "<think><toolx",
            False,
        ),
        (
            [6, 1, 7, THINK_START],
            [32, 33, 20, TOOL_END, 37],
            ["y</think>X", "X"],
            "<think><toolx",
            False,
        ),
        (
            [6, 1, 7],
            [TOOL_START, 34, 35],
            ["</tool_call>X", "X"],
            "<tool_call>bad ",
            False,
        ),
        (
            [6, 1, 7],
            [TOOL_START, 34, 35],
            [" </tool_call>X", "X"],
            "<tool_call>bad",
            False,
        ),
        (
            [6, 1, 7, THINK_START],
            [10, TOOL_START, 20, TOOL_END, 31],
            ["k>abX", "X"],
            "<think>w10 </thin",
            True,
        ),
    ],
    ids=[
        "after-text",
        "right-away",
        "inside-the-marker",
        "inside-the-marker-right-before-it",
        "before-the-marker",
        "an-empty-stop-string",
        "before-the-marker-on-the-first-token",
        "ends-before-the-match",
        "ends-with-the-marker",
        "the-first-to-end",
        "the-longest-that-ends-first",
        "inside-after-a-held-text",
        "behind-a-stray-end",
        "after-a-call",
        "before-a-stray-end-after-a-call",
        "a-call-s-end",
        "before-a-call-s-end",
        "inside-a-shown-stray-end",
    ],
)
def test_a_stop_string_that_holds_an_end_marker_cuts_it(
    prompt, ids, stops, content, shown
):
    """Reasoning not routed apart: the stop string that ends first at an
    end marker's end or behind it, the longest there, ends the text where
    it begins - in the marker, the part before it is text, before the
    marker the text is cut. A call cut there is not closed."""
    tok = PickyTokenizer()
    words = ["</think>X", "</think>abX", "<tool", "x<tool_call>", "bad "]
    words += ["</tool_call>X", "<", "y</think>X", "</think>XY", "<tool_call>X"]
    for t, word in enumerate(words, start=30):
        tok._words[t] = word
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=[{"type": "function"}],
        route_thinking=False,
        stop_words=stops,
    )
    evs = [TokenEvent(t, -0.1) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == content
    assert asm.stopped_word == stops[0]
    assert asm.pending_events[-1] == (evs[-1], shown)


def test_a_stop_string_in_a_shown_stray_end_marker_token_cuts_it():
    """A block with a call in it: its end marker is in the content, so what the
    stop string leaves of it is too."""
    tok = PickyTokenizer()
    tok._words[10], tok._words[30] = "good x", "abX"
    tok.marker_tokens = {THINK_END: "</think>", TOOL_END: "</tool_call>"}
    ids = [10, TOOL_START, 10, TOOL_END, THINK_END, 30]
    asm = TextAssembler(
        tok,
        prompt_tokens=[6, 1, 7, THINK_START],
        tools=[{"type": "function"}],
        route_thinking=False,
        stop_words=["k>abX"],
    )
    evs = [TokenEvent(t, -0.1) for t in ids]
    assert "".join(asm.feed(e).content for e in evs) == "<think>good x</thin"
    shown = [True, False, False, False, True, False]
    assert asm.pending_events == list(zip(evs, shown, strict=True))


@pytest.mark.parametrize(
    "config, ids, stops, content",
    [
        (RAW, [10, 31], ["k>abX", "X"], "w10 </thin"),
        (RAW, [10, 30], ["</think>X", "X"], "w10 "),
    ],
    ids=["inside-the-marker", "whole-marker"],
)
def test_a_stop_string_in_an_end_marker_cuts_the_raw_text(config, ids, stops, content):
    """On /v1/completions a marker is text as any other."""
    tok = PickyTokenizer()
    tok._words[30], tok._words[31] = "</think>X", "</think>abX"
    asm = TextAssembler(tok, stop_words=stops, **config)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids]
    assert "".join(d.content for d in deltas) == content
    assert asm.stopped_word == stops[0]


@pytest.mark.parametrize(
    "prompt, route, ids, word",
    [
        ([6, 1, 7, THINK_START], True, [30], "</think>X"),
        ([6, 1, 7], False, [TOOL_START, 20, 30], "</tool_call>X"),
        ([6, 1, 7], False, [10, 30], "</think>X"),
    ],
    ids=["routed-apart", "a-call-s-end", "a-stray-end"],
)
def test_an_end_marker_before_a_stop_that_is_not_content_is_not_listed(
    prompt, route, ids, word
):
    """The token of an end marker that runs into a stop string counts as
    shown only where the marker goes to the content: not when reasoning is
    routed apart, not at a call's end, not at an end marker the text cuts."""
    tok = StubTokenizer()
    tok._words[30] = word
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=[{"type": "function"}],
        route_thinking=route,
        stop_words=["X"],
    )
    evs = [TokenEvent(t, -0.1) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    assert "</" not in "".join(d.content for d in deltas)
    assert asm.pending_events[-1] == (evs[-1], False)


def test_an_end_marker_after_a_call_shows_before_a_stop_as_without_it():
    """Reasoning not routed apart: after a call in a block the prompt
    opened, the block's end runs into a stop string in one token; it shows
    as when the stream goes on behind it, and its token is content."""
    tok = StubTokenizer()
    tok._words[30], tok._words[31], tok._words[32] = (
        "<tool",
        "x<tool_call>",
        "</think>X",
    )
    prompt = [6, 1, 7, THINK_START]
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=[{"type": "function"}],
        route_thinking=False,
        stop_words=["X"],
    )
    ids = [30, 31, 20, TOOL_END, 32]
    evs = tracked_events(limits_for(tok, prompt, tools=True), ids, finish=None)
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == "<think><toolx</think>"
    assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == ["w20"]
    assert asm.pending_events[-1] == (evs[-1], True)


def test_a_call_that_ends_before_a_stop_in_one_token_is_closed():
    """A call whose end marker runs into a stop string in one token ended:
    refused, it goes back as text with its end, as when the stream goes on."""
    tok = PickyTokenizer()
    tok._words[10], tok._words[30] = "bad ", "</tool_call>X"
    asm = TextAssembler(tok, prompt_tokens=[], stop_words=["X"], tools=[])
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (TOOL_START, 10, 30)]
    assert "".join(d.content for d in deltas) == "<tool_call>bad </tool_call>"
    assert deltas[-1].finish_reason == "stop"
    # Closed, it gets the repair: a trailing comma is mended.
    tok = StubTokenizer()
    tok.tool_parser = staticmethod(json_tools.parse_tool_call)
    tok.tool_parser_type = "json_tools"
    tok._words[10] = '{"name": "weather", "arguments": {"city": "Oslo",}}'
    tok._words[30] = "</tool_call>X"
    tools = [{"type": "function", "function": {"name": "weather"}}]
    asm = TextAssembler(tok, prompt_tokens=[], stop_words=["X"], tools=tools)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (TOOL_START, 10, 30)]
    (call,) = [c for d in deltas for c in d.tool_calls]
    assert json.loads(call["function"]["arguments"]) == {"city": "Oslo"}
    assert call["repair_actions"] == ["json repaired"]


@pytest.mark.parametrize("tools", [None, [{"type": "function"}]], ids=["", "tools"])
@pytest.mark.parametrize(
    "first", ["eos", "stop-word"], ids=["eos-first", "stop-word-first"]
)
@pytest.mark.parametrize(
    "tok, opened",
    [
        (StubTokenizer, [THINK_START]),
        (ChannelStubTokenizer, [CHANNEL_OPEN]),
        (ChannelStubTokenizer, [CHANNEL_OPEN, LABEL]),
    ],
    ids=["think", "channel", "channel-label"],
)
def test_an_answer_that_ends_on_its_first_token_shows_no_opener(
    tools, first, tok, opened
):
    """Reasoning not routed apart: an answer that ends on its first token
    shows nothing of the block the prompt opened, whether the end is the
    EOS token or a stop string the text finds."""
    tok = tok()
    prompt = [6, 1, 7, *opened]
    stops = ["w11"] if first == "stop-word" else None
    asm = TextAssembler(
        tok, prompt_tokens=prompt, tools=tools, route_thinking=False, stop_words=stops
    )
    event = TokenEvent(EOS, -0.1, "stop") if first == "eos" else TokenEvent(11, -0.1)
    delta = asm.feed(event)
    assert delta.content == "" and delta.finish_reason == "stop"


class _BracketThinkTokenizer(StubTokenizer):
    """A marker pair that does not begin with `<`."""

    think_markers = pair("think", "[THINK]", "[/THINK]")
    think_start = "[THINK]"
    think_end = "[/THINK]"

    def __init__(self):
        super().__init__()
        self._words[THINK_START] = "[THINK]"
        self._words[THINK_END] = "[/THINK]"
        self._ids = {w.strip(): t for t, w in enumerate(self._words)}


def test_a_stray_end_marker_is_cut_whatever_the_pair_looks_like():
    tok = _BracketThinkTokenizer()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], tools=[{"type": "function"}])
    ids = [THINK_START, 10, TOOL_START, 20, TOOL_END, 11, THINK_END, 12]
    evs = tracked_events(limits_for(tok, [6, 1, 7], tools=True), ids)
    assert texts(asm, evs) == ("w10 ", "w11 w12 ")
    assert asm.reasoning_tokens == 2


@pytest.mark.parametrize("route", [True, False])
def test_an_end_marker_without_a_block_is_cut(route):
    """No opener was shown, so the marker closes nothing the client saw:
    cut in both modes. The raw endpoint keeps what the model wrote."""
    tok = StubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], route_thinking=route)
    evs = tracked_events(limits_for(tok, [6, 1, 7]), [10, THINK_END, 11])
    assert texts(asm, evs) == ("", "w10 w11 ")
    asm = TextAssembler(
        tok,
        prompt_tokens=[6, 1, 7],
        route_thinking=False,
        tools_enabled=False,
        lead=False,
        raw=True,
    )
    assert assembled(asm, [10, THINK_END, 11]) == ("", "w10 </think>w11 ")


def test_a_closed_block_leaves_a_later_end_marker_to_the_answer():
    """The model writes about its markers. One that came behind a call, or
    behind a close that the budget forced, can be the block's own."""
    ids = [THINK_START, 10, THINK_END, 11, THINK_END, 12]
    asm = TextAssembler(StubTokenizer(), prompt_tokens=[6, 1, 7])
    assert assembled(asm, ids) == ("w10 ", "w11 </think>w12 ")
    asm = TextAssembler(StubTokenizer(), prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(t, -0.1, forced=i == 2) for i, t in enumerate(ids)]
    assert texts(asm, evs) == ("w10 ", "w11 w12 ")
    asm = TextAssembler(StubTokenizer(), prompt_tokens=[6, 1, 7], tools=[])
    ids = [THINK_START, 10, TOOL_START, 20, TOOL_END, 11, THINK_END, 12]
    assert assembled(asm, ids) == ("w10 ", "w11 w12 ")


def _held_bracket_channel():
    tok = ChannelStubTokenizer()
    tok._words[30] = "<"
    return tok


def test_text_held_before_a_channel_opener_stays_the_answers():
    """A `<` the automaton held back as the possible start of the opener is
    the answer's text; the label begins after the opener."""
    tok = _held_bracket_channel()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    ids = [30, CHANNEL_OPEN, LABEL, NEWLINE, 10, CHANNEL_CLOSE, 11]
    evs = tracked_events(limits_for(tok, [6, 1, 7], 10), ids)
    assert texts(asm, evs) == ("w10 ", "<w11 ")
    assert asm.reasoning_tokens == 4
    # Logprobs: the held token is content, the opener's is not.
    assert asm.pending_events[:2] == [(evs[0], True), (evs[1], False)]


def test_text_held_before_a_suppressed_opener_stays():
    tok = _held_bracket_channel()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = tracked_events(replace(CHANNEL, max_tokens=0), [30] + GHOST + [11])
    assert texts(asm, evs) == ("", "<w11 ")
    assert asm.reasoning_tokens == 0
    assert asm.pending_events[:2] == [(evs[0], True), (evs[1], False)]


@pytest.mark.parametrize("family", ["channel", "xtml"])
def test_a_stop_string_in_a_suppressed_block_ends_nothing(family):
    """Nothing of the block is text of the answer."""
    if family == "channel":
        tok, block = ChannelStubTokenizer(), [CHANNEL_OPEN, LABEL, 30]
        limits = replace(CHANNEL, max_tokens=0)
        tok._words[30] = "\naSTOP"
    else:
        tok, block = XtmlStubTokenizer(), [XTML_OPEN, XTML_THINK, XTML_SEP, 30]
        limits = limits_for(tok, [6, 1, 7], 0)
        tok._words[30] = "aSTOP"
    tok._words[33] = "\n"
    evs = tracked_events(limits, [33, *block], finish=None)
    assert evs[-1].suppressed
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"])
    assert texts(asm, evs) == ("", "\n") and not asm.stopped
    assert asm.pending_events == [(e, e is evs[0]) for e in evs]


def test_text_a_stop_string_holds_before_a_suppressed_block_stays():
    """The answer's text before the block comes out with the opener, the
    block does not."""
    tok, limits = ChannelStubTokenizer(), replace(CHANNEL, max_tokens=0)
    ids = [12, *GHOST, 11]
    evs = tracked_events(limits, ids)
    stop = tok.decode([12, GHOST[0]]) + "Q"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=[stop])
    assert texts(asm, evs) == ("", "w12 w11 ")
    assert [e.token for e, shown in asm.pending_events if shown] == [12, 11]


@pytest.mark.parametrize("stop", [None, "\nQ", "\n"])
def test_what_the_close_of_a_suppressed_block_writes_never_shows(stop):
    """Also where a stop string begins like it."""
    tok = StubTokenizer()
    tok._words[33] = "\n"
    close = (THINK_END, 33)
    limits = ReasoningLimits(
        start=(THINK_START,),
        end=close[:1],
        close=close,
        mask_opener=False,
        max_tokens=0,
    )
    evs = tracked_events(limits, [THINK_START, 10, *close, 11])
    assert [e.suppressed for e in evs] == [True] * 4 + [False] * 2
    stops = [stop] if stop else None
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=stops)
    assert texts(asm, evs) == ("", "w11 ") and not asm.stopped
    assert [e.token for e, shown in asm.pending_events if shown] == [11]


def test_a_hidden_character_that_two_tokens_wrote_is_one():
    """Each of them has the whole character as its text."""
    asm = TextAssembler(ChannelStubTokenizer(), prompt_tokens=[6, 1, 7])
    assert asm._route and asm._decided == 0
    halves = [TokenEvent(token, -0.1, suppressed=True) for token in (30, 31)]
    asm._spans += [(half, 0, 1) for half in halves]
    asm._spans.append((TokenEvent(11, -0.1), 1, 3))
    parts = list(asm._by_writer("\N{LLAMA}Hi", opens=False))
    assert parts == [("\N{LLAMA}", True), ("Hi", False)]


def test_text_in_the_token_of_a_suppressed_opener_stays():
    """What stands in front of the opener is the answer's."""
    tok = StubTokenizer()
    tok._words[33] = "\n<think>"
    limits = ReasoningLimits(
        start=(33,),
        end=(THINK_END,),
        close=(THINK_END,),
        mask_opener=False,
        max_tokens=0,
    )
    evs = tracked_events(limits, [33, 10, THINK_END, 11])
    assert [e.suppressed for e in evs] == [True] * 3 + [False] * 2
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    assert texts(asm, evs) == ("", "\nw11 ")


def test_the_tail_of_a_suppressed_block_is_no_content():
    """The budget closes the block at once and forces a line break behind
    the end marker: none of it is shown, so none of its tokens is listed."""
    tok = StubTokenizer()
    tok._words[30] = "\n\n"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    ids = [THINK_START, THINK_END, 30, 11]
    evs = [TokenEvent(t, -0.1, suppressed=t != 11) for t in ids]
    assert texts(asm, evs) == ("", "w11 ")
    assert [shown for _, shown in asm.pending_events] == [False, False, False, True]


@pytest.mark.parametrize(
    "inside, hidden",
    [
        ([THINK_START, THINK_END, TOOL_END], [THINK_START, THINK_END]),
        ([THINK_START, THINK_END], [THINK_START, THINK_END]),
        ([THINK_START, TOOL_END], [THINK_START, TOOL_END]),
    ],
    ids=["closed", "cut", "closed-in-the-block"],
)
def test_a_suppressed_opener_inside_a_refused_call_goes_back_with_it(inside, hidden):
    """Written inside a call the opener is the call's text, also when the
    budget closes the block it sees there: the call goes back whole."""
    tok = PickyTokenizer()
    tok._words[10] = "bad "
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    ids = [TOOL_START, 10, *inside]
    evs = [TokenEvent(t, -0.1, suppressed=t in hidden) for t in ids[:-1]]
    evs.append(TokenEvent(ids[-1], -0.1, "length", suppressed=ids[-1] in hidden))
    assert texts(asm, evs) == (
        "",
        "<tool_call>bad " + "".join(tok._words[t] for t in inside),
    )
    assert asm.pending_events == [(e, True) for e in evs]


def test_a_marker_of_several_tokens_the_limit_cut_is_no_text():
    tok = XtmlStubTokenizer()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = tracked_events(None, [10, XTML_OPEN], finish="length")
    assert texts(asm, evs) == ("", "w10 ")
    assert [shown for _, shown in asm.pending_events] == [True, False]


def test_a_call_cut_in_its_end_marker_keeps_the_marker_s_start():
    """The text of a call that does not go out is what the model wrote."""
    tok = XtmlStubTokenizer()
    tok.tool_call_end = "<|close|>tools<|sep|>"
    tok.tool_parser = json.loads  # the text is no JSON: no call
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = tracked_events(None, [TOOL_START, 10, XTML_CLOSE], finish="length")
    assert texts(asm, evs) == ("", "<tool_call>w10 <|close|>")
    assert all(shown for _, shown in asm.pending_events)


def test_a_suppressed_channel_is_no_reasoning_on_chat():
    tok = ChannelStubTokenizer()
    limits = replace(CHANNEL, max_tokens=0)
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    gen = chat.to_generation_request(tok, req)
    out = chat.ChatResponder(tok, req, gen.tokens).complete(
        tracked_events(limits, GHOST + [10]), cached=0
    )
    details = out["usage"]["completion_tokens_details"]
    assert details["reasoning_tokens"] == 0
    assert not details["thinking_truncated"]
    msg = out["choices"][0]["message"]
    assert msg["content"] == "w10 " and "reasoning" not in msg
    req.stream = True
    chunks = list(
        chat.ChatResponder(tok, req, gen.tokens).stream(
            tracked_events(limits, GHOST + [10]), cached=0
        )
    )
    assert not any("<channel|>" in json.dumps(c) for c in chunks)
    assert (
        "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "w10 "
    )


def test_a_suppressed_channel_is_no_reasoning_on_messages():
    tok = ChannelStubTokenizer()
    limits = replace(CHANNEL, max_tokens=0)
    req = messages.parse_messages_request(
        {"max_tokens": 16, "messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    gen = messages.to_generation_request(tok, req)
    evs = tracked_events(limits, GHOST + [10])
    final = messages.MessagesResponder(tok, req, gen.tokens).complete(evs, 0)
    assert final["content"] == [{"type": "text", "text": "w10 "}]
    assert not any("reasoning" in k for k in final["usage"])
    assert final["usage"]["output_tokens"] == len(evs)


def test_a_suppressed_channel_is_no_reasoning_on_responses():
    tok = ChannelStubTokenizer()
    limits = replace(CHANNEL, max_tokens=0)
    req = responses.parse_responses_request({"input": "w1"}, "m")
    gen = responses.to_generation_request(tok, req)
    final = responses.ResponsesResponder(tok, req, gen.tokens).complete(
        tracked_events(limits, GHOST + [10]), 0
    )
    assert final["usage"]["output_tokens_details"]["reasoning_tokens"] == 0
    assert final["status"] == "completed"
    assert [i["type"] for i in final["output"]] == ["message"]
    assert final["output"][0]["content"][0]["text"] == "w10 "


def test_the_channel_family_is_inferred_on_the_marker_alone():
    from mlx_beam._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper

    class Gemmaish:
        """What the wrapper reads: a vocabulary with the channel markers."""

        eos_token_id = 1
        # Gemma 4's template takes the switch; the marker alone would be
        # no capability (see the Granite-shaped case below).
        chat_template = "{{ messages }}{% if enable_thinking %}{% endif %}"
        _vocab = {
            "<eos>": 1,
            "<|channel>": 5,
            "<channel|>": 6,
            "thought": 7,
            "\n": 8,
            "a": 9,
            ",": 10,
            "b": 11,
        }

        def get_vocab(self):
            return self._vocab

        def __len__(self):
            return max(self._vocab.values()) + 1

        def encode(self, text, add_special_tokens=False):
            if text.strip(" ") == "\n\n":
                return [8, 8]
            return [self._vocab[t] for t in text.replace(" ", "").split(",") if t]

        def decode(self, ids, **kw):
            names = {v: k for k, v in self._vocab.items()}
            return "".join(names.get(i, "") for i in ids)

        def apply_chat_template(self, messages, **kw):
            return [9]

    tok = TokenizerWrapper(Gemmaish())
    assert tok.think_start == "<|channel>" and tok.think_start_tokens == (5,)
    assert tok.think_end == "<channel|>" and tok.think_end_tokens == (6,)
    assert tok.think_markers.openers == ("<|channel>",)
    assert tok.think_markers.label_end == "\n"
    # The engine's budget matches the opener on that one token too.
    limits = chat.reasoning_limits(tok, [9], 100)
    assert limits.start == (5,) and limits.end == (6,)

    class Qwenish(Gemmaish):
        _vocab = {
            "<eos>": 1,
            "<think>": 5,
            "</think>": 6,
            "\n": 8,
            "a": 9,
            ",": 10,
            "b": 11,
        }

    tok = TokenizerWrapper(Qwenish())
    assert tok.think_start == "<think>" and tok.think_markers.label_end is None
    assert tok.has_thinking and tok.thinking_switch == "template"

    class Graniteish(Qwenish):
        """<think> in the vocabulary, a template that knows nothing of it:
        the model never thinks, and health must not say it can."""

        chat_template = "{{ messages }}"

    tok = TokenizerWrapper(Graniteish())
    assert tok.think_start == "<think>"  # the markers are still known
    assert not tok.has_thinking and tok.thinking_switch is None
    assert chat.reasoning_limits(tok, [9], 100) is None

    class Distilled(Qwenish):
        """A template that opens <think> itself: the model always thinks,
        there is no switch."""

        chat_template = "{{ messages }}<think>\n"

    tok = TokenizerWrapper(Distilled())
    assert tok.has_thinking and tok.thinking_switch is None


def word_tokenizer(marks=(), template=None):
    """The wrapper over a real word-level tokenizer: `marks` are tokens of
    their own, any other text splits into words and punctuation. A mark that is a
    word is one of the vocabulary."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from mlx_beam._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper

    words = ("<unk>", "<eos>", "<", ">", "</", "think", "hi", *marks)
    backend = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, "<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.add_special_tokens([m for m in marks if not m.isalpha()])
    hf = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>"
    )
    hf.chat_template = template
    return TokenizerWrapper(hf)


def test_a_past_tool_call_renders_through_the_deepseek_renderer():
    # The API hands the arguments of a past call to a renderer as a mapping,
    # and this renderer is Python: it takes no variable it does not know. It
    # writes the tools into a system message.
    from mlx_beam._vendor.mlx_lm.chat_templates import deepseek_v32

    class Rendered:
        has_chat_template = has_tool_calling = True
        has_thinking = False
        think_markers = Markers()
        chat_template = think_start = think_end = None
        tool_call_start = tool_call_end = None
        structural_markers = ()

        def apply_chat_template(self, messages, tokenize=True, **kwargs):
            self.text = deepseek_v32.apply_chat_template(messages, **kwargs)
            return list(range(len(self.text))) if tokenize else self.text

    call = {"name": "weather", "arguments": '{"city": "Paris"}'}
    body = {
        "messages": [
            {"role": "system", "content": "brief"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sun"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}},
            }
        ],
        "chat_template_kwargs": {"not_a_variable": 1},
    }
    tok = Rendered()
    assert chat.build_prompt(tok, chat.parse_chat_request(body, "m"))
    assert "weather" in tok.text and "Paris" in tok.text and "sun" in tok.text


def prompt_for(tok, **fields):
    body = {"messages": [{"role": "user", "content": "hi"}], **fields}
    return chat.build_prompt(tok, chat.parse_chat_request(body, "m"))


BRACKETS = ("[THINK]", "[/THINK]")
USER = "{{ messages[-1]['content'] }}"


def test_the_bracket_pair_is_a_think_family_behind_the_same_gate():
    """mlx-lm reads `[THINK]` / `[/THINK]` from a vocabulary as it reads
    `<think>`. The pair alone is no capability; a template that takes the
    switch makes it one."""
    tok = word_tokenizer(BRACKETS)
    assert (tok.think_start, tok.think_end) == BRACKETS
    assert tok.think_markers.name == "think" and len(tok.think_start_tokens) == 1
    assert not tok.has_thinking and tok.thinking_switch is None
    chat.no_switch(tok, "chat")

    tok = word_tokenizer(BRACKETS, USER)
    assert tok.think_start == "[THINK]" and not tok.has_thinking
    assert chat.reasoning_limits(tok, prompt_for(tok), 100) is None
    assert prompt_for(tok, enable_thinking=False) == prompt_for(tok)

    tok = word_tokenizer(BRACKETS, USER + "{% if enable_thinking %} [THINK]{% endif %}")
    assert tok.has_thinking and tok.thinking_switch == "template"
    opener = tok.think_start_tokens[0]
    assert prompt_for(tok, enable_thinking=True)[-1] == opener
    assert opener not in prompt_for(tok, enable_thinking=False)


def test_a_template_that_tests_thinking_takes_the_switch_under_that_name():
    """A template with `thinking is defined` and no `enable_thinking`: the
    request's switch reaches it as `thinking`, on and off."""
    tok = word_tokenizer(
        ("<think>", "</think>"),
        USER + "{% if thinking is defined and thinking %} <think>{% endif %}",
    )
    assert tok.has_thinking and tok.thinking_switch == "template"
    opener = tok.think_start_tokens[0]
    on = prompt_for(tok, enable_thinking=True)
    assert on[-1] == opener and initial_state(tok, on)[0] == "reasoning"
    off = prompt_for(tok, enable_thinking=False)
    assert opener not in off and initial_state(tok, off) == ("normal", "")


def test_think_markers_a_template_writes_as_text_open_a_block():
    """No `<think>` token in the vocabulary, and a template that opens the
    block in the generation prompt: the markers are several ordinary
    tokens, the prompt ends inside the block, and there is no switch."""
    tok = word_tokenizer(
        template=USER + "{% if add_generation_prompt %} <think>{% endif %}"
    )
    assert (tok.think_start, tok.think_end) == ("<think>", "</think>")
    assert tok.think_markers.name == "think" and len(tok.think_start_tokens) == 3
    assert tok.has_thinking and tok.thinking_switch is None
    prompt = prompt_for(tok)
    assert initial_state(tok, prompt)[0] == "reasoning"
    limits = chat.reasoning_limits(tok, prompt, 100)
    assert limits.start == tok.think_start_tokens and limits.seeded
    assert limits.end == tok.think_end_tokens and len(limits.end) == 3
    with pytest.raises(ApiError, match="cannot switch its reasoning off"):
        prompt_for(tok, enable_thinking=False)


def test_a_template_that_only_names_a_marker_opens_no_block():
    """`<think>` read from the template's text, and the bracket pair: a
    template names them where it handles the thinking of a past message or
    tells the model how to write it, and that opens nothing. Such a model
    reports no thinking and a request with thinking off is answered; the
    block is the model's when the generation prompt ends inside it."""
    past = (
        "{% for m in messages %}{% if m['thinking'] %}[THINK] {{ m['thinking'] }}"
        " [/THINK] {% endif %}{{ m['content'] }} {% endfor %}"
    )
    named = (
        word_tokenizer(
            template="{% for m in messages %}"
            "{{ m['content'].split('<think>')[0] }} {% endfor %}"
        ),
        word_tokenizer(template="Reason after <think> . " + USER),
        word_tokenizer(BRACKETS, past),
        word_tokenizer(BRACKETS, "Reason between [THINK] and [/THINK] . " + USER),
    )
    for tok in named:
        assert tok.think_start in ("<think>", "[THINK]")
        assert not tok.has_thinking and tok.thinking_switch is None
        prompt = prompt_for(tok, enable_thinking=False)
        assert prompt == prompt_for(tok)
        assert chat.reasoning_limits(tok, prompt, 100) is None

    opened = word_tokenizer(
        BRACKETS, USER + "{% if add_generation_prompt %} [THINK]{% endif %}"
    )
    assert opened.has_thinking and opened.thinking_switch is None
    assert initial_state(opened, prompt_for(opened))[0] == "reasoning"
    with pytest.raises(ApiError, match="cannot switch its reasoning off"):
        prompt_for(opened, enable_thinking=False)


def test_reasoning_tokens_are_counted():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    gen = chat.to_generation_request(tok, req)
    out = chat.ChatResponder(tok, req, gen.tokens).complete(
        tracked_events(gen.reasoning, [THINK_START, 10, 11, THINK_END, 12]), cached=0
    )
    assert out["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3
    assert out["choices"][0]["message"]["reasoning"] == "w10 w11 "


def test_stop_word_inside_the_last_token_keeps_nothing_behind_it():
    # finish_reason "length" flushes the buffer - but not the tail behind a
    # stop word that already matched.
    tok = StubTokenizer()
    tok._words[1] = "hello STOPtail"
    asm = TextAssembler(tok, prompt_tokens=[2], stop_words=["STOP"])
    d = asm.feed(TokenEvent(1, -0.1, "length"))
    assert d.content == "hello " and d.finish_reason == "stop"


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("kind", ["chat", "completions", "responses"])
def test_responders_stop_reading_after_a_text_level_stop(kind, streaming):
    tok = StubTokenizer()
    tok._words[1] = "hello STOPtail"
    seen = []

    def engine_events():
        for i in range(4):
            seen.append(i)
            yield TokenEvent(1 if i == 0 else 3, -0.1, "length" if i == 3 else None)

    if kind == "chat":
        req = chat.parse_chat_request(
            {
                "messages": [{"role": "user", "content": "w2"}],
                "stop": "STOP",
                "stream": streaming,
            },
            "m",
        )
        responder = chat.ChatResponder(tok, req, [2])
    elif kind == "completions":
        req = completions.parse_completion_request(
            {"prompt": [2], "stop": "STOP", "stream": streaming}, "m"
        )
        responder = completions.CompletionResponder(tok, req, [2])
    else:
        req = responses.parse_responses_request(
            {"input": "w2", "stream": streaming}, "m"
        )
        responder = responses.ResponsesResponder(tok, req, [2])
        # Responses has no stop words; end the stream with the assembler's own
        # stop instead so the loop behaviour is what is tested.
        responder.assembler = TextAssembler(tok, prompt_tokens=[2], stop_words=["STOP"])
    if streaming:
        list(responder.stream(engine_events(), 0))
    else:
        responder.complete(engine_events(), 0)
    assert seen == [0], seen


@pytest.mark.parametrize(
    "field, keys",
    [
        ("reasoning", ["reasoning"]),
        ("reasoning_content", ["reasoning_content"]),
        ("both", ["reasoning", "reasoning_content"]),
    ],
)
def test_reasoning_field_names_the_thinking(field, keys):
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    gen = chat.to_generation_request(tok, req)
    out = chat.ChatResponder(tok, req, gen.tokens, reasoning_field=field).complete(
        events([THINK_START, 10, THINK_END, 11]), cached=0
    )
    msg = out["choices"][0]["message"]
    assert msg["content"] == "w11 "
    assert {k: v for k, v in msg.items() if k.startswith("reasoning")} == {
        k: "w10 " for k in keys
    }
    req.stream = True
    chunks = list(
        chat.ChatResponder(tok, req, gen.tokens, reasoning_field=field).stream(
            events([THINK_START, 10, THINK_END, 11]), cached=0
        )
    )
    first = chunks[0]["choices"][0]["delta"]
    assert all(first[k] == "w10 " for k in keys) and "content" not in first


def test_reasoning_field_none_leaves_the_markers_in_the_content():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    gen = chat.to_generation_request(tok, req)
    out = chat.ChatResponder(tok, req, gen.tokens, reasoning_field="none").complete(
        tracked_events(gen.reasoning, [THINK_START, 10, THINK_END, 11]), cached=0
    )
    msg = out["choices"][0]["message"]
    assert msg["content"] == "<think>w10 </think>w11 "
    assert not any(k.startswith("reasoning") for k in msg)
    # The automaton runs in every mode; only the routing follows the switch.
    assert out["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2
    with pytest.raises(ValueError):
        chat.ChatResponder(tok, req, gen.tokens, reasoning_field="thoughts")


def test_reasoning_field_none_shows_a_think_block_the_prompt_opened():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    # Qwen-style: the template ends the prompt with the open marker, the
    # model never emits it, so a client parsing the text would miss it.
    prompt = chat.to_generation_request(tok, req).tokens + [THINK_START]
    limits = limits_for(tok, prompt)
    assert limits.seeded
    out = chat.ChatResponder(tok, req, prompt, reasoning_field="none").complete(
        tracked_events(limits, [10, THINK_END, 11]), cached=0
    )
    assert out["choices"][0]["message"]["content"] == "<think>w10 </think>w11 "
    assert out["usage"]["completion_tokens_details"]["reasoning_tokens"] == 1
    req.stream = True
    chunks = list(
        chat.ChatResponder(tok, req, prompt, reasoning_field="none").stream(
            tracked_events(limits, [10, THINK_END, 11]), cached=0
        )
    )
    assert chunks[0]["choices"][0]["delta"]["content"] == "<think>w10 "
    # The block closes on the very first token: the opener still goes first.
    out = chat.ChatResponder(tok, req, prompt, reasoning_field="none").complete(
        tracked_events(limits, [THINK_END, 11]), cached=0
    )
    assert out["choices"][0]["message"]["content"] == "<think></think>w11 "
    # Routed, the same prompt yields the reasoning field, no marker anywhere.
    out = chat.ChatResponder(tok, req, prompt).complete(
        tracked_events(limits, [10, THINK_END, 11]), cached=0
    )
    msg = out["choices"][0]["message"]
    assert msg["reasoning"] == "w10 " and msg["content"] == "w11 "


def test_request_defaults_precedence(tmp_path):
    from mlx_beam.api.defaults import RequestDefaults

    (tmp_path / "generation_config.json").write_text(
        '{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "do_sample": true}'
    )
    d = RequestDefaults.resolve(tmp_path, flags={"top_p": 0.95, "temp": None})
    assert (d.temperature, d.top_p, d.top_k, d.min_p) == (0.7, 0.95, 20, 0.0)
    assert d.sources["temperature"] == "generation_config.json"
    assert d.sources["top_p"] == "flag" and d.sources["min_p"] == "mlx-lm"
    # A request still wins over every server-side default.
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}], "temperature": 0.1},
        "m",
        d,
    )
    assert req.sampling.temperature == 0.1 and req.sampling.top_p == 0.95
    # do_sample false is the author saying greedy, whatever temperature says.
    (tmp_path / "generation_config.json").write_text(
        '{"temperature": 0.7, "do_sample": false}'
    )
    assert RequestDefaults.resolve(tmp_path).temperature == 0.0
    # No file, no flags: mlx-lm's numbers.
    assert RequestDefaults.resolve(tmp_path / "missing").describe()["top_k"] == {
        "value": 0,
        "source": "mlx-lm",
    }
    # A file that cannot be read is not the same as none.
    (tmp_path / "generation_config.json").write_text('{"temperature": 0.7')
    with pytest.raises(ValueError, match="generation_config.json is not JSON"):
        RequestDefaults.resolve(tmp_path)
    # A default a request could not ask for is refused at start, not later
    # on every request that leaves the field to the server.
    (tmp_path / "generation_config.json").write_text('{"temperature": 3.0}')
    with pytest.raises(ValueError, match="generation_config.json: temperature is 3.0"):
        RequestDefaults.resolve(tmp_path)
    with pytest.raises(ValueError, match="top_p from flag"):
        RequestDefaults.resolve(tmp_path / "missing", flags={"top_p": 1.5})
    # What a request may not ask for is no default either: a number that
    # is not one, and a penalty the request parser calls not positive.
    with pytest.raises(ValueError, match="temperature from flag"):
        RequestDefaults.resolve(
            tmp_path / "missing", flags={"temperature": float("nan")}
        )
    with pytest.raises(ValueError, match="repetition_penalty from flag"):
        RequestDefaults.resolve(tmp_path / "missing", flags={"repetition_penalty": 0.0})
    (tmp_path / "generation_config.json").write_text('{"repetition_penalty": 0}')
    with pytest.raises(ValueError, match="config.json: repetition_penalty is 0; "):
        RequestDefaults.resolve(tmp_path)


def test_logit_bias_values_are_bounded_numbers():
    for bad in ({"1": "nan"}, {"1": "inf"}, {"1": 1e6}, {"1": True}):
        with pytest.raises(ApiError) as exc:
            chat.parse_chat_request(
                {"messages": [{"role": "user", "content": "w1"}], "logit_bias": bad},
                "m",
            )
        assert exc.value.param == "logit_bias", bad
    with pytest.raises(ApiError) as exc:
        chat.parse_chat_request(
            {"messages": [{"role": "user", "content": "w1"}], "n": True}, "m"
        )
    assert exc.value.param == "n"


def test_seed_and_xtc_reach_the_engine_request():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {
            "messages": [{"role": "user", "content": "w1"}],
            "seed": 42,
            "xtc_probability": 0.5,
            "presence_penalty": 0.5,
            "presence_context_size": 7,
        },
        "m",
    )
    gen = chat.to_generation_request(tok, req)
    assert gen.sampling.seed == 42 and gen.sampling.presence_context_size == 7
    # XTC may not cut the eos or the newline; the tokenizer says which ids.
    assert EOS in gen.sampling.xtc_special_tokens
    plain = chat.to_generation_request(
        tok, chat.parse_chat_request({"messages": req.messages}, "m")
    )
    assert plain.sampling.xtc_special_tokens == () and plain.sampling.seed is None


def test_chat_logprobs_carry_text_bytes_and_alternatives():
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {
            "messages": [{"role": "user", "content": "w1"}],
            "logprobs": True,
            "top_logprobs": 2,
        },
        "m",
    )
    gen = chat.to_generation_request(tok, req)
    assert gen.top_logprobs == 2
    evs = [
        TokenEvent(10, -0.1, None, ((10, -0.1), (11, -2.5))),
        TokenEvent(11, -0.3, None, ((11, -0.3), (10, -1.0))),
        TokenEvent(EOS, -0.1, "stop", ((EOS, -0.1), (10, -3.0))),
    ]
    out = chat.ChatResponder(tok, req, gen.tokens).complete(iter(evs), cached=0)
    content = out["choices"][0]["logprobs"]["content"]
    assert [c["token"] for c in content] == ["w10 ", "w11 "]  # no stop token
    assert content[0]["bytes"] == list(b"w10 ")
    assert [t["token"] for t in content[0]["top_logprobs"]] == ["w10 ", "w11 "]
    req.stream = True
    chunks = list(chat.ChatResponder(tok, req, gen.tokens).stream(iter(evs), cached=0))
    streamed = [c for ch in chunks for c in ch["choices"][0]["logprobs"]["content"]]
    assert [c["token"] for c in streamed] == [c["token"] for c in content]
    # Without the flag the field stays away entirely.
    req.logprobs = False
    out = chat.ChatResponder(tok, req, gen.tokens).complete(iter(evs), cached=0)
    assert "logprobs" not in out["choices"][0]


def test_completions_logprobs_use_the_legacy_columns():
    tok = StubTokenizer()
    req = completions.parse_completion_request(
        {"prompt": "w1", "logprobs": 1, "max_tokens": 2}, "m"
    )
    gen = completions.to_generation_request(tok, req)
    assert gen.top_logprobs == 1
    evs = [
        TokenEvent(10, -0.1, None, ((10, -0.1),)),
        TokenEvent(11, -0.3, "length", ((12, -0.2),)),
    ]
    out = completions.CompletionResponder(tok, req, gen.tokens).complete(iter(evs), 0)
    lp = out["choices"][0]["logprobs"]
    assert lp["tokens"] == ["w10 ", "w11 "] and lp["token_logprobs"] == [-0.1, -0.3]
    assert lp["top_logprobs"] == [{"w10 ": -0.1}, {"w12 ": -0.2}]
    assert lp["text_offset"] == [0, 4]
    with pytest.raises(ApiError):
        completions.parse_completion_request({"prompt": "w1", "logprobs": 21}, "m")


def test_server_template_args_are_overridden_by_the_request():
    from mlx_beam.api.defaults import RequestDefaults

    d = RequestDefaults.resolve(
        flags={"chat_template_args": {"enable_thinking": False, "lang": "de"}}
    )
    msgs = [{"role": "user", "content": "w1"}]
    req = chat.parse_chat_request({"messages": msgs}, "m", d)
    assert req.template_kwargs == {"enable_thinking": False, "lang": "de"}
    req = chat.parse_chat_request(
        {"messages": msgs, "chat_template_kwargs": {"enable_thinking": True}}, "m", d
    )
    assert req.template_kwargs == {"enable_thinking": True, "lang": "de"}
    # A plain server keeps sending nothing extra.
    assert chat.parse_chat_request({"messages": msgs}, "m").template_kwargs == {}


def test_a_forced_close_keeps_a_replacement_char_of_the_vocabulary():
    # The close cuts no character, so a U+FFFD in the block is text.
    tok = StubTokenizer()
    tok._words[40] = "�\n"
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}]}, "m"
    )
    gen = chat.to_generation_request(tok, req)
    evs = [
        TokenEvent(THINK_START, -0.1),
        TokenEvent(10, -0.1),
        TokenEvent(40, 0.0, forced=True),
        TokenEvent(THINK_END, 0.0, forced=True),
        TokenEvent(11, -0.1),
        TokenEvent(EOS, -0.1, "stop"),
    ]
    out = chat.ChatResponder(tok, req, gen.tokens).complete(iter(evs), cached=0)
    msg = out["choices"][0]["message"]
    assert msg["reasoning"] == "w10 \ufffd\n" and msg["content"] == "w11 "
    req.stream = True
    chunks = list(chat.ChatResponder(tok, req, gen.tokens).stream(iter(evs), cached=0))
    joined = "".join(c["choices"][0]["delta"].get("reasoning", "") for c in chunks)
    assert joined == "w10 \ufffd\n"
    # In none mode the same text sits in the content, markers and all.
    out = chat.ChatResponder(tok, req, gen.tokens, reasoning_field="none").complete(
        iter(evs), cached=0
    )
    assert out["choices"][0]["message"]["content"] == "<think>w10 \ufffd\n</think>w11 "
    # The model's own U+FFFD, not forced, is left alone.
    evs[2] = TokenEvent(40, -0.1)
    out = chat.ChatResponder(tok, req, gen.tokens).complete(iter(evs), cached=0)
    assert out["choices"][0]["message"]["reasoning"] == "w10 �\n"


class PickyTokenizer(StubTokenizer):
    """A tool parser that rejects calls whose name starts with 'bad'."""

    @staticmethod
    def tool_parser(text: str, tools):
        name, _, rest = text.strip().partition(" ")
        if name.startswith("bad") or not name:
            raise ValueError(f"no such tool: {name!r}")
        return {"name": name, "arguments": {"words": rest.strip()}}


@pytest.mark.parametrize(
    "ids, kw, content, reasoning, shown",
    [
        ([30], {"route_thinking": False}, "<think>ab", "", [1]),
        ([31], {"route_thinking": False}, "<think>", "", [1]),
        ([32], {"raw": True, "route_thinking": False}, "x</think>ab", "", [1]),
        ([TOOL_START, 34, 35], {}, "<tool_call>bad </tool_call>ab", "", [1, 1, 1]),
    ],
    ids=[
        "a-block-opener",
        "a-block-opener-alone",
        "a-marker-of-the-raw-text",
        "the-end-of-a-refused-call",
    ],
)
def test_a_stop_string_behind_a_marker_in_its_token_ends_the_text_there(
    ids, kw, content, reasoning, shown
):
    """The marker counts as it does without the stop string: the text
    behind it is the state's it leads to, up to the stop string."""
    tok = PickyTokenizer()
    tok._words[30:36] = [
        "<think>abSTOP",
        "<think>STOP",
        "x</think>abSTOP",
        "",
        "bad ",
        "</tool_call>abSTOP",
    ]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"], **kw)
    evs = [TokenEvent(t, -0.1) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == content
    assert "".join(d.reasoning for d in deltas) == reasoning
    assert deltas[-1].finish_reason == "stop" and asm.stopped_word == "STOP"
    assert asm.pending_events == list(zip(evs, map(bool, shown), strict=True))


def test_the_text_behind_a_refused_call_s_end_marker_follows_the_call():
    """One token ends the call and starts the answer: the call that goes
    back as text stands before that answer."""
    tok = PickyTokenizer()
    tok._words[30], tok._words[31] = "bad ", "</tool_call>answer"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    content = "".join(
        asm.feed(TokenEvent(t, -0.1)).content for t in (10, TOOL_START, 30, 31)
    )
    assert content == "w10 <tool_call>bad </tool_call>answer"


class _CallsWithoutEndTokenizer(PickyTokenizer):
    """Mistral's shape: a call runs to the next opener or the end."""

    tool_call_end = ""
    tool_call_end_tokens = ()

    @staticmethod
    def tool_parser(text: str, tools):
        if TOOL_WORD in text:
            raise ValueError("two calls in one text")
        return PickyTokenizer.tool_parser(text, tools)


TOOL_WORD = "<tool_call>"


def test_the_tokens_behind_the_last_call_that_parses_are_the_refused_ones():
    """Of calls without an end marker the parser reads the first ones and
    gives the rest back: the tokens of the rest are content, the parsed
    calls' are not."""
    tok = _CallsWithoutEndTokenizer()
    tok._words[30], tok._words[31], tok._words[32] = "good ", "x<tool", "_call>bad y"
    ids = [10, TOOL_START, 30, 31, 32, EOS]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(t, -0.1, "stop" if t == EOS else None) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == "w10 <tool_call>bad y"
    assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == ["good"]
    shown = [True, False, False, True, True, False]
    assert asm.pending_events == list(zip(evs, shown, strict=True))


def _tool_events(*blocks, finish="stop"):
    """Token events for tool blocks; each block is a list of word ids."""
    out = []
    for words in blocks:
        out += [TokenEvent(TOOL_START, -0.1)]
        out += [TokenEvent(w, -0.1) for w in words]
        out += [TokenEvent(TOOL_END, -0.1)]
    if finish == "stop":
        out.append(TokenEvent(EOS, -0.1, "stop"))
    else:
        out[-1] = TokenEvent(out[-1].token, -0.1, "length")
    return out


def _chat(tok, stream=False):
    req = chat.parse_chat_request(
        {
            "messages": [{"role": "user", "content": "w1"}],
            # The names the stub parsers produce: a call to a tool the
            # request did not declare is the model's text, not a call.
            "tools": [
                {"type": "function", "function": {"name": n}}
                for n in ("w10", "w20", "good", "other", "bad")
            ],
            "stream": stream,
        },
        "m",
    )
    return req, chat.to_generation_request(tok, req).tokens


def test_a_tool_call_that_does_not_parse_comes_back_as_text():
    tok = PickyTokenizer()
    tok._words[20] = "bad "
    req, prompt = _chat(tok)
    out = chat.ChatResponder(tok, req, prompt).complete(_tool_events([20, 11]), 0)
    choice = out["choices"][0]
    # No call was made, so no call is reported; the client sees the text.
    assert choice["finish_reason"] == "stop"
    assert "tool_calls" not in choice["message"]
    assert choice["message"]["content"] == "<tool_call>bad w11 </tool_call>"


@pytest.mark.parametrize("fragment", ["<", "</", "</thi"])
def test_a_marker_prefix_held_back_before_the_close_stays_in_the_block(fragment):
    """Text that could have begun the end marker is held back; when the
    real marker arrives it is released with it - and belongs to the block
    it was written in, not to the answer that follows the marker."""
    tok = StubTokenizer()
    tok._words[10] = "private "
    tok._words[11] = fragment
    tok._words[12] = "answer"
    asm = TextAssembler(tok, prompt_tokens=[])
    deltas = [
        asm.feed(TokenEvent(t, -0.1, "length" if t == 12 else None))
        for t in (THINK_START, 10, 11, THINK_END, 12)
    ]
    assert "".join(d.reasoning for d in deltas) == "private " + fragment
    assert "".join(d.content for d in deltas) == "answer"
    # With routing off the block goes back verbatim, the fragment before
    # its marker.
    asm = TextAssembler(tok, prompt_tokens=[], route_thinking=False)
    deltas = [
        asm.feed(TokenEvent(t, -0.1, "length" if t == 12 else None))
        for t in (THINK_START, 10, 11, THINK_END, 12)
    ]
    assert "".join(d.content for d in deltas) == (
        "<think>private " + fragment + "</think>answer"
    )


def test_text_around_a_marker_in_one_segment_goes_to_both_sides():
    """One decoded segment can carry text, a marker and more text: the
    text before the marker is the old state's, the text after it the
    new state's - for the opener, the close and a tool call alike."""
    tok = StubTokenizer()
    tok._words[10] = "\n<think>b"
    tok._words[11] = "c</think>d"
    tok._words[12] = "e<tool_call>f "
    tok._words[13] = "g</tool_call>h"
    asm = TextAssembler(tok, prompt_tokens=[], tools=[])
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (10, 11, 12, 13)]
    assert [d.content for d in deltas] == ["\n", "d", "e", "h"]
    assert [d.reasoning for d in deltas] == ["b", "c", "", ""]
    call = deltas[-1].tool_calls[0]["function"]
    assert call["name"] == "f" and json.loads(call["arguments"]) == {"words": "g"}


def test_the_raw_endpoint_keeps_structural_markers():
    """/v1/completions returns what the model wrote: a frame marker the
    automaton tracks is put back where it was cut."""
    tok = StubTokenizer()
    tok.structural_markers = ("<frame>",)
    tok._words[10] = "<frame>"
    tok._words[11] = "assistant"
    asm = TextAssembler(
        tok,
        prompt_tokens=[],
        tools_enabled=False,
        route_thinking=False,
        lead=False,
        raw=True,
    )
    deltas = [
        asm.feed(TokenEvent(t, -0.1, "length" if t == 11 else None)) for t in (10, 11)
    ]
    assert "".join(d.content for d in deltas) == "<frame>assistant"
    # Chat keeps cutting it.
    asm = TextAssembler(tok, prompt_tokens=[], route_thinking=False)
    deltas = [
        asm.feed(TokenEvent(t, -0.1, "length" if t == 11 else None)) for t in (10, 11)
    ]
    assert "".join(d.content for d in deltas) == "assistant"


def test_the_stream_sends_what_the_tool_opener_released():
    """Text the automaton held back before a tool opener (a `<` that could
    have begun a marker, or the rest of the segment the opener sits in)
    comes out with the opener - after which the assembler is inside the
    call. The stream must send that delta like the whole answer keeps it;
    the call's own text stays held until it parsed."""
    for words, expected in (
        ({10: "Look <tool_call>good ", 11: "x</tool_call>"}, "Look "),
        ({10: "Look <", 11: "<tool_call>good ", 12: "x</tool_call>"}, "Look <"),
    ):
        tok = StubTokenizer()
        for t, w in words.items():
            tok._words[t] = w
        ids = sorted(words)
        for stream in (False, True):
            req, prompt = _chat(tok, stream=stream)
            events = [TokenEvent(t, -0.1) for t in ids] + [
                TokenEvent(EOS, -0.1, "stop")
            ]
            responder = chat.ChatResponder(tok, req, prompt)
            if stream:
                chunks = list(responder.stream(iter(events), 0))
                deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
                content = "".join(d.get("content", "") for d in deltas)
                calls = [c for d in deltas for c in d.get("tool_calls", [])]
            else:
                out = responder.complete(iter(events), 0)
                content = out["choices"][0]["message"]["content"]
                calls = out["choices"][0]["message"]["tool_calls"]
            assert content == expected, (words, stream)
            assert [c["function"]["name"] for c in calls] == ["good"], (words, stream)


def test_a_marker_prefix_held_back_before_a_tool_call_stays_in_the_block():
    """The think block may end in a tool call (the automaton knows the
    transition): what the block held back before the opener is the
    block's reasoning, not the answer's text."""
    tok = StubTokenizer()
    tok._words[10] = "private <"
    tok._words[11] = "search x"
    tok._words[12] = "done"
    asm = TextAssembler(tok, prompt_tokens=[], tools=[])
    deltas = [
        asm.feed(TokenEvent(t, -0.1, "length" if t == 12 else None))
        for t in (THINK_START, 10, TOOL_START, 11, TOOL_END, 12)
    ]
    assert "".join(d.reasoning for d in deltas) == "private <"
    assert "".join(d.content for d in deltas) == "done"
    call = [c for d in deltas for c in d.tool_calls][0]["function"]
    assert call["name"] == "search" and json.loads(call["arguments"]) == {"words": "x"}


@pytest.mark.parametrize("text", ["<frame><", "<frame>x<", "<frame></thi"])
@pytest.mark.parametrize("finish", ["length", "stop"])
def test_the_raw_endpoint_keeps_what_the_end_flushed_after_a_marker(text, finish):
    """A marker's possible start held back at the end of the stream is the
    model's text and is flushed - also when the last segment carried a
    structural marker, which the raw endpoint puts back from the pieces."""
    tok = StubTokenizer()
    tok.structural_markers = ("<frame>",)
    tok._words[10] = text
    asm = TextAssembler(
        tok,
        prompt_tokens=[],
        tools_enabled=False,
        route_thinking=False,
        lead=False,
        raw=True,
    )
    # A stop that is a stop word's last token (not an eos) goes through
    # the detokenizer like a length cut; the token here is no eos.
    d = asm.feed(TokenEvent(10, -0.1, finish))
    assert d.content == text


def test_a_stop_word_inside_a_tool_call_ends_only_the_text_of_a_refused_one():
    """The arguments of a call are no text of the answer; a call that does not
    parse is."""
    ids = (TOOL_START, 10, 11, TOOL_END, 12)
    tok, picky = StubTokenizer(), PickyTokenizer()
    tok._words[10], picky._words[10] = "search ", "bad "
    tok._words[11] = picky._words[11] = "beforeSTOPafter"
    asm = TextAssembler(tok, prompt_tokens=[], stop_words=["STOP"], tools=[])
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids]
    [call] = [c for d in deltas for c in d.tool_calls]
    arguments = json.loads(call["function"]["arguments"])
    assert arguments == {"words": "beforeSTOPafter"} and not asm.stopped
    asm = TextAssembler(picky, prompt_tokens=[], stop_words=["STOP"], tools=[])
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids]
    assert "".join(d.content for d in deltas) == "<tool_call>bad before"
    assert asm.stopped_word == "STOP" and deltas[3].finish_reason == "stop"


@pytest.mark.parametrize(
    "stop, words, content, stopped",
    [
        # Its first character came with an earlier token.
        ("\n\n", ["Paragraph\n", "\n", "rest"], "Paragraph", True),
        ("###", ["a #", "#", "#"], "a ", True),
        ("  ", [" ", " \nb"], "", True),
        # A held character counts once.
        ("aab", ["xa", "b", "c"], "xabc", False),
        ("  x", ["a ", "x"], "a x", False),
    ],
)
def test_a_stop_word_begun_in_an_earlier_token_matches_as_written(
    stop, words, content, stopped
):
    tok = StubTokenizer()
    for i, word in enumerate(words):
        tok._words[40 + i] = word
    asm = TextAssembler(tok, prompt_tokens=[], stop_words=[stop])
    ids = list(range(40, 40 + len(words)))
    assert assembled(asm, ids) == ("", content)
    assert asm.stopped is stopped


def test_valid_calls_survive_next_to_an_invalid_one():
    tok = PickyTokenizer()
    tok._words[20] = "bad "
    req, prompt = _chat(tok)
    out = chat.ChatResponder(tok, req, prompt).complete(
        _tool_events([10, 11], [20, 12], [10, 13]), 0
    )
    choice = out["choices"][0]
    names = [c["function"]["name"] for c in choice["message"]["tool_calls"]]
    assert names == ["w10", "w10"] and choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "<tool_call>bad w12 </tool_call>"


def test_a_call_cut_by_the_length_limit_keeps_its_text_and_reason():
    tok = PickyTokenizer()
    tok._words[20] = "bad "
    req, prompt = _chat(tok)
    evs = _tool_events([20, 11], finish="length")[:-1]
    evs[-1] = TokenEvent(11, -0.1, "length")
    out = chat.ChatResponder(tok, req, prompt).complete(iter(evs), 0)
    choice = out["choices"][0]
    assert choice["finish_reason"] == "length" and "tool_calls" not in choice["message"]
    assert choice["message"]["content"] == "<tool_call>bad w11 "
    # Streamed: the same text arrives as a content chunk, no tool-call chunk.
    req.stream = True
    chunks = list(chat.ChatResponder(tok, req, prompt).stream(iter(evs), 0))
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert (
        content == "<tool_call>bad w11 "
        and chunks[-1]["choices"][0]["finish_reason"] == "length"
    )
    assert not any("tool_calls" in c["choices"][0]["delta"] for c in chunks)


class MistralLike(StubTokenizer):
    """Mistral's shape: a start marker, no end marker, several calls in a row."""

    tool_call_start = "[TOOL_CALLS]"
    tool_call_end = ""

    def __init__(self):
        super().__init__()
        self._words[TOOL_START] = "[TOOL_CALLS]"
        self._words[30] = 'good[ARGS]{"x": 1}'
        self._words[31] = 'bad[ARGS]{"x":'
        self._words[32] = 'other[ARGS]{"y": 2}'

    @staticmethod
    def tool_parser(text, tools):
        from mlx_beam._vendor.mlx_lm.tool_parsers import mistral

        return mistral.parse_tool_call(text, tools)


def test_mistral_calls_before_a_cut_are_kept_and_the_cut_one_is_text():
    tok = MistralLike()
    req, prompt = _chat(tok)
    # good, then a second call cut by the length limit.
    evs = [
        TokenEvent(TOOL_START, -0.1),
        TokenEvent(30, -0.1),
        TokenEvent(TOOL_START, -0.1),
        TokenEvent(31, -0.1, "length"),
    ]
    out = chat.ChatResponder(tok, req, prompt).complete(iter(evs), 0)
    choice = out["choices"][0]
    assert [c["function"]["name"] for c in choice["message"]["tool_calls"]] == ["good"]
    assert choice["message"]["content"] == '[TOOL_CALLS]bad[ARGS]{"x":'
    assert choice["finish_reason"] == "length"
    # Two complete calls, ended by the eos: both parsed, a tool-call turn.
    evs = [
        TokenEvent(TOOL_START, -0.1),
        TokenEvent(30, -0.1),
        TokenEvent(TOOL_START, -0.1),
        TokenEvent(32, -0.1),
        TokenEvent(EOS, -0.1, "stop"),
    ]
    out = chat.ChatResponder(tok, req, prompt).complete(iter(evs), 0)
    choice = out["choices"][0]
    assert [c["function"]["name"] for c in choice["message"]["tool_calls"]] == [
        "good",
        "other",
    ]
    assert (
        choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    )


def test_mistral_marker_inside_a_json_string_is_not_a_call():
    """A quoted "[TOOL_CALLS]…" in an argument must never become a call of
    its own, and the complete call that holds it must survive a later cut."""
    tok = MistralLike()
    quoted = "Example: [TOOL_CALLS]example_action[ARGS]{}"
    tok._words[33] = "write[ARGS]" + json.dumps({"content": quoted})
    tools = [
        {"type": "function", "function": {"name": n}}
        for n in ("write", "example_action", "bad")
    ]
    for stream in (False, True):
        req, prompt = _chat(tok, stream=stream)
        req.tools = tools
        evs = [
            TokenEvent(TOOL_START, -0.1),
            TokenEvent(33, -0.1),
            TokenEvent(TOOL_START, -0.1),
            TokenEvent(31, -0.1, "length"),
        ]
        responder = chat.ChatResponder(tok, req, prompt)
        if stream:
            chunks = list(responder.stream(iter(evs), 0))
            calls = [
                c
                for ch in chunks
                for c in ch["choices"][0]["delta"].get("tool_calls", [])
            ]
            text = "".join(
                ch["choices"][0]["delta"].get("content", "") for ch in chunks
            )
            finish = chunks[-1]["choices"][0]["finish_reason"]
        else:
            msg = responder.complete(iter(evs), 0)["choices"][0]
            calls, text, finish = (
                msg["message"]["tool_calls"],
                msg["message"]["content"],
                msg["finish_reason"],
            )
        assert [c["function"]["name"] for c in calls] == ["write"]
        assert json.loads(calls[0]["function"]["arguments"]) == {"content": quoted}
        assert text == '[TOOL_CALLS]bad[ARGS]{"x":' and finish == "length"


def test_a_parser_result_json_cannot_carry_comes_back_as_text():
    """The Qwen parser evaluates literals; a set or bytes is a Python value
    JSON has no form for. That is an unreadable call, not a 500."""

    class SetTokenizer(StubTokenizer):
        @staticmethod
        def tool_parser(text, tools):
            return {"name": "f", "arguments": {"x": {1, 2}}}

    tok = SetTokenizer()
    req, prompt = _chat(tok)
    out = chat.ChatResponder(tok, req, prompt).complete(_tool_events([10]), 0)
    choice = out["choices"][0]
    assert "tool_calls" not in choice["message"] and choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == "<tool_call>w10 </tool_call>"


class ByteTokenizer(StubTokenizer):
    """The stub vocabulary as raw bytes, detokenized by mlx-lm's real BPE or
    SPM detokenizer: token 40 is the first byte of a cut character, token 10
    a complete U+FFFD, token 41 a newline."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.raw = [w.encode() for w in self._words]
        self.raw[10] = "�".encode()
        self.raw[40] = b"\xe2"
        self.raw[41] = b"\n"
        self.raw[42] = b" <"

    def __len__(self):
        return len(self.raw)

    def convert_ids_to_tokens(self, ids):
        from mlx_beam._vendor.mlx_lm.tokenizer_utils import _byte_decoder

        if self.kind == "bpe":
            to_char = {v: k for k, v in _byte_decoder().items()}
            return ["".join(to_char[b] for b in self.raw[t]) for t in ids]
        return [
            f"<0x{self.raw[t][0]:02X}>" if t == 40 else self.raw[t].decode()
            for t in ids
        ]

    @property
    def detokenizer(self):
        from mlx_beam._vendor.mlx_lm import tokenizer_utils as tu

        cls = {"bpe": tu.BPEStreamingDetokenizer, "spm": tu.SPMStreamingDetokenizer}
        return cls[self.kind](self)


class EuroTokenizer(ByteTokenizer):
    """A euro sign in three tokens: 40, 43 and 44, one byte each."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.raw[43] = b"\x82"
        self.raw[44] = b"\xac"

    def decode(self, ids) -> str:
        return b"".join(self.raw[t] for t in ids).decode(errors="replace")

    def convert_ids_to_tokens(self, ids):
        if self.kind == "bpe":
            return super().convert_ids_to_tokens(ids)
        return [
            f"<0x{self.raw[t][0]:02X}>" if t in (40, 43, 44) else self.raw[t].decode()
            for t in ids
        ]


@pytest.mark.parametrize("tools", [False, True], ids=["no-tools", "tools"])
@pytest.mark.parametrize("kind", ["bpe", "spm"])
def test_the_budget_lets_the_model_finish_a_character_before_the_close(kind, tools):
    tok = EuroTokenizer(kind)
    req, prompt = _chat(tok)
    limits = limits_for(tok, prompt, max_tokens=5, tools=tools)
    assert bool(limits.tool_start) is tools
    wishes = [THINK_START, 20, 21, 40, 43, 44, 22, 23, 24, 25, 26]
    tracker = ThinkingBudget(limits)
    ids = Steps(tracker, wishes, prompt=prompt[-1:]).run(10)
    out = chat.ChatResponder(tok, req, prompt).complete(
        iter(tracked_events(limits, ids)), 0
    )
    message = out["choices"][0]["message"]
    assert message["reasoning"].startswith("w20 w21 \u20ac"), message
    assert "\ufffd" not in message["reasoning"] + message["content"]
    # The byte that finished the character counts as reasoning: one over.
    assert tracker.reasoning_tokens == 6


def with_euro_bytes(family):
    """A stub of `family` whose words are raw bytes, read by mlx-lm's BPE
    detokenizer, with a euro sign in three tokens: 24, 25 and 26."""

    class EuroBytes(family):
        def __init__(self):
            super().__init__()
            self.raw = [w.encode() for w in self._words]
            self.raw[24:27] = [b"\xe2", b"\x82", b"\xac"]

        def __len__(self):
            return len(self.raw)

        def decode(self, ids) -> str:
            return b"".join(self.raw[t] for t in ids).decode(errors="replace")

        def convert_ids_to_tokens(self, ids):
            from mlx_beam._vendor.mlx_lm.tokenizer_utils import _byte_decoder

            to_char = {v: k for k, v in _byte_decoder().items()}
            return ["".join(to_char[b] for b in self.raw[t]) for t in ids]

        @property
        def detokenizer(self):
            from mlx_beam._vendor.mlx_lm import tokenizer_utils as tu

            return tu.BPEStreamingDetokenizer(self)

    return EuroBytes()


# Per family: the stub, the prompt, the opener the model writes and the
# budget that runs out right after the euro sign's first byte.
EURO_FAMILIES = {
    "think": (StubTokenizer, [6, 1, 7], [THINK_START], 4),
    "xtml": (XtmlStubTokenizer, [6, 1, 7], [XTML_OPEN, XTML_THINK, XTML_SEP], 4),
    "channel": (ChannelStubTokenizer, [6, 1, 7], [CHANNEL_OPEN, LABEL, NEWLINE], 7),
    "muse": (MuseStubTokenizer, [6, 1, 7, FS, ASST], [TO, SELF, MSG], 5),
}


@pytest.mark.parametrize("route", [True, False], ids=["routed", "inline"])
@pytest.mark.parametrize("over", [False, True], ids=["character", "into-the-close"])
@pytest.mark.parametrize("family", list(EURO_FAMILIES))
def test_a_stop_string_matches_the_character_the_close_waited_for(family, over, route):
    """The budget runs out inside a character; the close waits for it, so a
    stop string on the character, or on it and the close, matches where the
    block is in the answer."""
    stub, prompt, opener, budget = EURO_FAMILIES[family]
    tok = with_euro_bytes(stub)
    limits = replace(limits_for(tok, prompt), max_tokens=budget)
    wishes = [*opener, 20, 21, 24, 25, 26, 22, 23, 10, 11, 12, 13]
    tracker = ThinkingBudget(limits)
    ids = Steps(tracker, wishes, prompt=prompt[-1:]).run(12)
    # The two bytes after the first went over the budget.
    assert tracker.reasoning_tokens == budget + 2
    at = len(opener) + 5
    assert ids[:at] == wishes[:at] and ids[at] == limits.close[0], ids
    stop = "\u20ac" + (tok.decode(list(limits.close))[0] if over else "")
    asm = TextAssembler(
        tok, prompt_tokens=prompt, stop_words=[stop], route_thinking=route
    )
    reasoning = content = ""
    for event in tracked_events(limits, ids, eos=EOS):
        delta = asm.feed(event)
        reasoning, content = reasoning + delta.reasoning, content + delta.content
        if delta.finish_reason:
            break
    assert delta.finish_reason == "stop" and asm.stopped != route
    if route:
        assert reasoning.startswith("w20 w21 \u20ac")
    else:
        assert (reasoning, content) == ("", tok.decode(opener) + "w20 w21 ")


@pytest.mark.parametrize("route", [True, False], ids=["routed", "inline"])
@pytest.mark.parametrize("family", list(EURO_FAMILIES))
def test_a_stop_token_after_the_close_keeps_the_character_it_waited_for(family, route):
    """The request ends on a stop token id, with no stop string in the text,
    right after the close: the character the close waited for stays whole."""
    stub, prompt, opener, budget = EURO_FAMILIES[family]
    tok = with_euro_bytes(stub)
    limits = replace(limits_for(tok, prompt), max_tokens=budget)
    wishes = [*opener, 20, 21, 24, 25, 26, 22, 23, 10, 11, 12, 13, 14, 15]
    tracker = ThinkingBudget(limits)
    ids = Steps(tracker, wishes, prompt=prompt[-1:]).run(14)
    # The two bytes after the first went over the budget.
    assert tracker.reasoning_tokens == budget + 2
    end = len(opener) + 5 + len(limits.close)
    assert ids[end - len(limits.close) : end] == list(limits.close), ids
    asm = TextAssembler(tok, prompt_tokens=prompt, route_thinking=route)
    deltas = [asm.feed(e) for e in tracked_events(limits, ids[:end], eos=EOS)]
    assert deltas[-1].finish_reason == "stop" and not asm.stopped
    reasoning = "".join(d.reasoning for d in deltas)
    content = "".join(d.content for d in deltas)
    if route:
        # What the close writes before its end marker stays in the block.
        lead = list(limits.close[: limits.close.index(limits.end[0])])
        assert (reasoning, content) == ("w20 w21 \u20ac" + tok.decode(lead), "")
    else:
        assert content.startswith(tok.decode(opener) + "w20 w21 \u20ac"), content
        assert "\ufffd" not in content


@pytest.mark.parametrize("kind", ["bpe", "spm"])
def test_an_invalid_byte_before_the_close_stays_as_the_model_wrote_it(kind):
    """A lone continuation byte opens no character: the close does not wait,
    and the U+FFFD it shows is the model's, not a cut character."""
    tok = EuroTokenizer(kind)
    req, prompt = _chat(tok)
    limits = limits_for(tok, prompt, max_tokens=4)
    wishes = [THINK_START, 20, 21, 43, 22, 23, 24, 25, 26]
    ids = Steps(ThinkingBudget(limits), wishes, prompt=prompt[-1:]).run(8)
    assert ids[:4] == wishes[:4] and ids[4] == limits.close[0], ids
    out = chat.ChatResponder(tok, req, prompt).complete(
        iter(tracked_events(limits, ids)), 0
    )
    assert out["choices"][0]["message"]["reasoning"] == "w20 w21 \ufffd", out


@pytest.mark.parametrize("kind", ["bpe", "spm"])
def test_forced_close_keeps_a_real_replacement_char(kind):
    tok = ByteTokenizer(kind)
    req, prompt = _chat(tok)
    evs = [
        TokenEvent(THINK_START, -0.1),
        TokenEvent(10, -0.1),
        TokenEvent(41, 0.0, forced=True),
        TokenEvent(THINK_END, 0.0, forced=True),
        TokenEvent(11, -0.1),
        TokenEvent(EOS, -0.1, "stop"),
    ]
    out = chat.ChatResponder(tok, req, prompt).complete(iter(evs), 0)
    assert out["choices"][0]["message"]["reasoning"] == "�\n"


@pytest.mark.parametrize("route", [True, False], ids=["routed", "inline"])
@pytest.mark.parametrize("kind", ["bpe", "spm"])
def test_a_stop_at_the_forced_close_keeps_a_real_replacement_char(kind, route):
    """The forced close's first token is the stop string: a U+FFFD the
    model wrote stays."""
    tok = ByteTokenizer(kind)
    asm = TextAssembler(
        tok, prompt_tokens=[6, 1, 7], stop_words=["</think>"], route_thinking=route
    )
    evs = [
        TokenEvent(THINK_START, -0.1),
        TokenEvent(10, -0.1),
        TokenEvent(THINK_END, 0.0, "stop", forced=True),
    ]
    deltas = [asm.feed(e) for e in evs]
    text = "".join(d.reasoning if route else d.content for d in deltas)
    assert text == ("\ufffd" if route else "<think>\ufffd")
    assert deltas[-1].finish_reason == "stop"


def test_text_held_back_at_the_eos_is_not_lost():
    """A ' <' the automaton keeps as a possible marker start, and a lone
    space the detokenizer holds, are the model's text when the eos comes."""
    tok = ByteTokenizer("bpe")
    req, prompt = _chat(tok)
    evs = [TokenEvent(11, -0.1), TokenEvent(42, -0.1), TokenEvent(EOS, -0.1, "stop")]
    out = chat.ChatResponder(tok, req, prompt).complete(iter(evs), 0)
    assert out["choices"][0]["message"]["content"] == "w11  <"


def test_completions_return_the_raw_text_markers_and_tool_blocks_included():
    tok = StubTokenizer()
    req = completions.parse_completion_request({"prompt": [1, 2]}, "m")
    ids = [THINK_START, 10, THINK_END, 11, TOOL_START, 20, 21, TOOL_END, 12]
    out = completions.CompletionResponder(tok, req, [1, 2]).complete(events(ids), 0)
    choice = out["choices"][0]
    assert (
        choice["text"] == "<think>w10 </think>w11 <tool_call>w20 w21 </tool_call>w12 "
    )
    assert choice["finish_reason"] == "stop"


def test_chat_without_tools_on_offer_keeps_a_tool_block_as_text():
    tok = StubTokenizer()
    req, prompt = _chat(tok)
    req.tools = None
    out = chat.ChatResponder(tok, req, prompt).complete(_tool_events([20, 21]), 0)
    choice = out["choices"][0]
    assert "tool_calls" not in choice["message"] and choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == "<tool_call>w20 w21 </tool_call>"


def test_responses_items_that_interleave_get_their_own_ids_and_text():
    """Text, a call, then text again is three items with three ids; the
    second message holds only its own text, and complete() agrees with the
    final stream event."""
    tok = PickyTokenizer()
    tok._words[20] = "bad "
    body = {
        "input": "w1",
        "stream": True,
        "tools": [{"type": "function", "name": "w10", "parameters": {}}],
    }
    req = responses.parse_responses_request(body, "m")
    gen = responses.to_generation_request(tok, req)

    def evs():
        return iter(
            [TokenEvent(12, -0.1)] + _tool_events([10, 11], [20, 13], finish="stop")
        )

    stream = list(responses.ResponsesResponder(tok, req, gen.tokens).stream(evs(), 0))
    output = stream[-1]["response"]["output"]
    assert [i["type"] for i in output] == ["message", "function_call", "message"]
    assert output[0]["id"] != output[2]["id"]
    assert output[0]["content"][0]["text"] == "w12 "
    assert output[2]["content"][0]["text"] == "<tool_call>bad w13 </tool_call>"
    done = [e for e in stream if e["type"] == "response.output_text.done"]
    assert [e["text"] for e in done] == ["w12 ", "<tool_call>bad w13 </tool_call>"]
    assert all("logprobs" in e for e in done)
    args_done = [
        e for e in stream if e["type"] == "response.function_call_arguments.done"
    ]
    assert args_done[0]["name"] == "w10"
    req.chat.stream = False
    whole = responses.ResponsesResponder(tok, req, gen.tokens).complete(evs(), 0)

    def strip(items):
        return [
            {k: v for k, v in i.items() if k not in ("id", "call_id")} for i in items
        ]

    assert strip(whole["output"]) == strip(output)


@pytest.mark.parametrize(
    "body, param",
    [
        (
            {"messages": [{"role": "user", "content": "x"}], "response_format": "json"},
            "response_format",
        ),
        (
            {"messages": [{"role": "user", "content": "x"}], "stream_options": [1]},
            "stream_options",
        ),
        (
            {
                "messages": [{"role": "user", "content": "x"}],
                "chat_template_kwargs": "a",
            },
            "chat_template_kwargs",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
            "messages",
        ),
    ],
)
def test_wrongly_shaped_nested_fields_are_400s_not_500s(body, param):
    with pytest.raises(ApiError) as exc:
        chat.parse_chat_request(body, "m")
    assert exc.value.status == 400 and exc.value.param == param


@pytest.mark.parametrize("surface", ["chat", "completions", "messages"])
def test_the_stop_strings_of_a_request_have_a_size(surface):
    field = "stop_sequences" if surface == "messages" else "stop"

    def parse(stop):
        turns = [{"role": "user", "content": "w1"}]
        body = {"messages": turns, "max_tokens": 1, field: stop}
        if surface == "completions":
            return completions.parse_completion_request(
                {"prompt": "w1", field: stop}, "m"
            )
        if surface == "messages":
            return messages.parse_messages_request(body, "m").chat
        return chat.parse_chat_request(body, "m")

    most = 16 * 1024
    for fits in (["x" * most], ["x"] * most):
        assert parse([*fits, ""]).stop == fits
    for too_much in (["x" * (most + 1)], ["x"] * (most + 1)):
        with pytest.raises(ApiError, match=str(most)) as exc:
            parse(too_much)
        assert exc.value.status == 400 and exc.value.param == field


def test_a_request_lets_go_of_all_that_only_its_prompt_needs():
    mine = "a text of the client"
    given = {"note": mine, "thinking_budget": mine}
    body = {"messages": [{"role": "user", "content": mine}]}
    req = chat.parse_chat_request({**body, "chat_template_kwargs": given}, "m")
    assert mine in repr(vars(req))
    req.let_go()
    assert mine not in repr(vars(req))


def test_the_metadata_of_a_response_has_a_size():
    def parse(metadata):
        body = {"input": "w1", "metadata": metadata}
        return responses.parse_responses_request(body, "m").metadata

    full = {f"{i:064}": "x" * 512 for i in range(16)}
    assert parse(full) == full and parse(None) == {}
    for bad in (
        {**full, "one more": ""},
        {"x" * 65: ""},
        {"name": "x" * 513},
        {"name": 5},
        {"name": {"in": "it"}},
    ):
        with pytest.raises(ApiError, match="takes strings alone, 16 at most") as exc:
            parse(bad)
        assert exc.value.status == 400 and exc.value.param == "metadata"


def test_responses_and_completions_reject_wrong_shapes_and_suffix():
    for body, param in (
        ({"input": "w1", "metadata": "x"}, "metadata"),
        ({"input": "w1", "text": "abc"}, "text"),
        ({"input": "w1", "text": {"format": "json"}}, "text"),
        (
            {
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": 1}]}
                ]
            },
            "input",
        ),
    ):
        with pytest.raises(ApiError) as exc:
            responses.parse_responses_request(body, "m")
        assert exc.value.status == 400 and exc.value.param == param, body
    with pytest.raises(ApiError) as exc:
        completions.parse_completion_request({"prompt": "w1", "suffix": "w2"}, "m")
    assert exc.value.param == "suffix"
    with pytest.raises(ApiError) as exc:
        completions.parse_completion_request({"prompt": "w1", "stream_options": 3}, "m")
    assert exc.value.param == "stream_options"


def test_completions_stream_usage_rides_on_a_choiceless_last_chunk():
    tok = StubTokenizer()
    req = completions.parse_completion_request(
        {"prompt": [1, 2], "stream": True, "stream_options": {"include_usage": True}},
        "m",
    )
    chunks = list(
        completions.CompletionResponder(tok, req, [1, 2]).stream(events([10, 11]), 0)
    )
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 3
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert all("usage" not in c for c in chunks[:-1])


def test_a_cut_mistral_json_list_comes_back_as_text_not_as_a_quoted_call():
    tok = MistralLike()
    quoted = "Example: example_action[ARGS]{}"
    tok._words[34] = (
        '[{"name": "write", "arguments": {"content": "' + quoted + '"}}, '
        '{"name": "bad", "arguments":'
    )
    tools = [
        {"type": "function", "function": {"name": n}}
        for n in ("write", "example_action", "bad")
    ]
    for stream in (False, True):
        req, prompt = _chat(tok, stream=stream)
        req.tools = tools
        evs = [TokenEvent(TOOL_START, -0.1), TokenEvent(34, -0.1, "length")]
        responder = chat.ChatResponder(tok, req, prompt)
        if stream:
            chunks = list(responder.stream(iter(evs), 0))
            calls = [
                c
                for ch in chunks
                for c in ch["choices"][0]["delta"].get("tool_calls", [])
            ]
            text = "".join(
                ch["choices"][0]["delta"].get("content", "") for ch in chunks
            )
        else:
            msg = responder.complete(iter(evs), 0)["choices"][0]["message"]
            calls, text = msg.get("tool_calls", []), msg["content"]
        assert not calls and text.startswith("[TOOL_CALLS][{")


def test_responses_cut_message_item_is_incomplete_on_the_wire_already():
    """The status an item is sent with is the status it keeps; a client
    that stores items as their done events arrive must not see completed
    for a message the final response calls incomplete."""
    tok = StubTokenizer()
    req = responses.parse_responses_request({"input": "w1", "stream": True}, "m")
    gen = responses.to_generation_request(tok, req)
    wire = [
        json.loads(json.dumps(e))  # as the handler serialises, event by event
        for e in responses.ResponsesResponder(tok, req, gen.tokens).stream(
            iter([TokenEvent(10, -0.1, "length")]), 0
        )
    ]
    done = next(e["item"] for e in wire if e["type"] == "response.output_item.done")
    final = wire[-1]["response"]
    assert done["status"] == final["output"][0]["status"] == "incomplete"
    assert wire[-1]["type"] == "response.incomplete"


@pytest.mark.parametrize("content", [42, [{"type": "reasoning_text", "text": 42}]])
def test_a_badly_shaped_reasoning_input_item_is_a_400(content):
    with pytest.raises(ApiError) as exc:
        responses.parse_responses_request(
            {
                "input": [
                    {"type": "reasoning", "content": content},
                    {"role": "assistant", "content": "w2"},
                ]
            },
            "m",
        )
    assert exc.value.status == 400 and exc.value.param == "input"


def test_responses_cut_tail_next_to_a_recovered_call_is_the_incomplete_item():
    """A block with a complete call and a cut-off second one yields the call
    as completed and the tail as a message that is incomplete - on the wire
    and in the final response, in that order."""
    tok = MistralLike()
    tok._words[35] = 'good[ARGS]{"x": 1}[TOOL_CALLS]bad[ARGS]{"x":'
    body = {
        "input": "w1",
        "stream": True,
        "tools": [{"type": "function", "name": n} for n in ("good", "bad")],
    }
    req = responses.parse_responses_request(body, "m")
    gen = responses.to_generation_request(tok, req)
    evs = [TokenEvent(TOOL_START, -0.1), TokenEvent(35, -0.1, "length")]
    wire = [
        json.loads(json.dumps(e))
        for e in responses.ResponsesResponder(tok, req, gen.tokens).stream(iter(evs), 0)
    ]
    items = [e["item"] for e in wire if e["type"] == "response.output_item.done"]
    assert [i["type"] for i in items] == ["function_call", "message"]
    assert items[0]["name"] == "good" and items[0]["status"] == "completed"
    assert items[1]["status"] == "incomplete"
    assert items[1]["content"][0]["text"] == '[TOOL_CALLS]bad[ARGS]{"x":'
    final = wire[-1]["response"]
    assert final["status"] == "incomplete"
    assert [i["status"] for i in final["output"]] == ["completed", "incomplete"]
    req.chat.stream = False
    whole = responses.ResponsesResponder(tok, req, gen.tokens).complete(iter(evs), 0)
    assert [i["status"] for i in whole["output"]] == ["completed", "incomplete"]


def test_a_multi_token_stop_sequence_leaves_no_prefix_behind():
    # What may begin the stop string is held; the engine knows nothing of it.
    tok = StubTokenizer()
    for stream in (False, True):
        req = chat.parse_chat_request(
            {
                "messages": [{"role": "user", "content": "w1"}],
                "stop": "w20 w34",
                "stream": stream,
            },
            "m",
        )
        gen = chat.to_generation_request(tok, req)
        assert gen.stop_sequences == [(EOS,)]
        ev = [TokenEvent(20, -0.1), TokenEvent(34, -0.1), TokenEvent(35, -0.1)]
        responder = chat.ChatResponder(tok, req, gen.tokens)
        if stream:
            chunks = list(responder.stream(iter(ev), 0))
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        else:
            text = responder.complete(iter(ev), 0)["choices"][0]["message"]["content"]
        assert not text
    # A prefix before an eos is text the model said; so is one cut by length.
    for ev in (
        [TokenEvent(20, -0.1), TokenEvent(EOS, -0.1, "stop")],
        [TokenEvent(20, -0.1, "length")],
    ):
        asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["w20 w34"])
        assert "".join(asm.feed(e).content for e in ev) == "w20 "


class _ByteTokenizer(StubTokenizer):
    """Three tokens carry the bytes of one character (E2 82 AC = the euro
    sign); the real byte-level detokenizer holds them until it completes."""

    has_thinking = False
    has_tool_calling = False

    def __init__(self):
        super().__init__()
        self.raw = [w.encode() for w in self._words]
        self.raw[40], self.raw[41], self.raw[42] = b"\xe2", b"\x82", b"\xac"

    def __len__(self):
        return len(self.raw)

    def convert_ids_to_tokens(self, ids):
        from mlx_beam._vendor.mlx_lm.tokenizer_utils import _byte_decoder

        to_char = {v: k for k, v in _byte_decoder().items()}
        return ["".join(to_char[b] for b in self.raw[t]) for t in ids]

    def decode(self, ids):
        return b"".join(self.raw[t] for t in ids).decode("utf-8", "replace")

    @property
    def detokenizer(self):
        from mlx_beam._vendor.mlx_lm.tokenizer_utils import BPEStreamingDetokenizer

        return BPEStreamingDetokenizer(self)


@pytest.mark.parametrize("stream", [False, True])
def test_logprobs_keep_the_byte_tokens_of_a_character(stream):
    tok = _ByteTokenizer()
    req = chat.parse_chat_request(
        {
            "messages": [{"role": "user", "content": "w1"}],
            "logprobs": True,
            "stream": stream,
        },
        "m",
    )
    ev = [
        TokenEvent(40, -0.1),
        TokenEvent(41, -0.2),
        TokenEvent(42, -0.3),
        TokenEvent(EOS, -0.4, "stop"),
    ]
    responder = chat.ChatResponder(tok, req, [1])
    if stream:
        chunks = list(responder.stream(iter(ev), 0))
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        entries = [e for c in chunks for e in c["choices"][0]["logprobs"]["content"]]
    else:
        choice = responder.complete(iter(ev), 0)["choices"][0]
        content = choice["message"]["content"]
        entries = choice["logprobs"]["content"]
    assert content == "€"
    assert [e["logprob"] for e in entries] == [-0.1, -0.2, -0.3]


def _detokenizer_of(kind, tok):
    from mlx_beam._vendor.mlx_lm import tokenizer_utils as tu

    return {
        "bpe": lambda: tu.BPEStreamingDetokenizer(tok),
        "spm": lambda: tu.SPMStreamingDetokenizer(tok),
        "spm-no-trim": lambda: tu.SPMStreamingDetokenizer(tok, trim_space=False),
        "bytes": lambda: tu.BytePieceStreamingDetokenizer(tok, tok.raw.__getitem__),
        "naive": lambda: tu.NaiveStreamingDetokenizer(tok),
    }[kind]()


class _AnyDetokenizer(_ByteTokenizer):
    """The byte vocabulary read by each of mlx-lm's detokenizers."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def convert_ids_to_tokens(self, ids):
        if not self.kind.startswith("spm"):
            return super().convert_ids_to_tokens(ids)
        return [
            (
                f"<0x{self.raw[t][0]:02X}>"
                if self.raw[t] > b"\x7f"
                else self.raw[t].decode().replace(" ", "\u2581")
            )
            for t in ids
        ]

    @property
    def detokenizer(self):
        return _detokenizer_of(self.kind, self)


DETOKENIZERS = ["bpe", "spm", "bytes", "naive"]


@pytest.mark.parametrize("kind", DETOKENIZERS)
@pytest.mark.parametrize("marked", [False, True], ids=["plain", "marker-tokens"])
@pytest.mark.parametrize(
    "words, stops, content, shown",
    [
        ([b"x", b"\xe2", b"\x82", b"\xac", b"STOP"], ["STOP"], "x€", [1, 1, 1, 1, 0]),
        ([b"x", b"\xe2", b"\x82", b"\xac", b"STOP"], ["€S"], "x", [1, 0, 0, 0, 0]),
        ([b"x", b"\xe2", b"STOP"], ["STOP"], "x\ufffd", [1, 1, 0]),
        ([b"x", b" ", b" ", b"STOP"], [" STOP"], "x ", [1, 1, 0, 0]),
        ([b"x ", b"STOP"], ["STOP"], "x ", [1, 0]),
        ([b"x", b" \xef\xbf\xbd", b"STOP"], ["STOP"], "x \ufffd", [1, 1, 0]),
    ],
    ids=[
        "a-character",
        "a-character-in-the-stop",
        "an-unfinished-character",
        "one-of-two-spaces",
        "a-space-behind-a-word",
        "a-replacement-character",
    ],
)
def test_text_the_detokenizer_held_is_its_own_token_s_at_a_text_stop(
    kind, marked, words, stops, content, shown
):
    """What a detokenizer waits with - the bytes of a character, a space -
    comes out with a later token; it stays the text of the tokens that
    wrote it, whichever detokenizer reads them."""
    tok = _AnyDetokenizer(kind)
    if marked:
        tok.marker_tokens = {THINK_END: "</think>"}
    ids = list(range(50, 50 + len(words)))
    for t, raw in zip(ids, words, strict=True):
        tok.raw[t] = raw
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=stops)
    evs = [TokenEvent(t, -0.1) for t in ids]
    assert "".join(asm.feed(e).content for e in evs) == content
    assert asm.stopped
    assert asm.pending_events == list(zip(evs, map(bool, shown), strict=True))


@pytest.mark.parametrize(
    "kind, character",
    [
        ("bpe", [b" \xef", b"\xbf\xbd"]),
        ("bytes", [b" \xef", b"\xbf\xbd"]),
        ("spm", [b"\xef", b"\xbf", b"\xbd"]),
        ("naive", [b" \xef", b"\xbf\xbd"]),
    ],
)
def test_a_replacement_character_in_several_tokens_is_the_text_of_each(kind, character):
    """U+FFFD the model wrote, not one that stands for a cut character: the
    token that finishes it has text of its own."""
    tok = _AnyDetokenizer(kind)
    words = [b"x", *character, b"y", b"STOP"]
    ids = list(range(50, 50 + len(words)))
    for t, raw in zip(ids, words, strict=True):
        tok.raw[t] = raw
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"])
    evs = [TokenEvent(t, -0.1) for t in ids]
    written = b"".join(words[:-1]).decode()
    assert "".join(asm.feed(e).content for e in evs) == written
    assert asm.pending_events == [(e, e is not evs[-1]) for e in evs]


@pytest.mark.parametrize("kind", ["bpe", "bytes"])
def test_a_token_that_also_begins_the_next_character_finishes_its_own(kind):
    tok = _AnyDetokenizer(kind)
    tok.raw[50:54] = [b"x", b" \xef", b"\xbf\xbd\xe2", b"\x82\xac"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["\u20ac"])
    evs = [TokenEvent(t, -0.1) for t in range(50, 54)]
    assert "".join(asm.feed(e).content for e in evs) == "x \ufffd" and asm.stopped
    assert [shown for _, shown in asm.pending_events] == [True, True, True, False]


class _CountedDeque(deque):
    """Counts the items read by index."""

    read = 0

    def __getitem__(self, i):
        self.read += 1
        return super().__getitem__(i)

    def __iter__(self):
        for item in super().__iter__():
            self.read += 1
            yield item


class _SpaceCleaner(_AnyDetokenizer):
    """A vocabulary whose `decode` drops the space before a comma, as
    `clean_up_tokenization_spaces` does."""

    def __init__(self):
        super().__init__("naive")
        self.raw[60] = b"a ,b"

    def encode(self, text, add_special_tokens=False):
        return [60] if text == "a ,b" else super().encode(text, add_special_tokens)

    def decode(self, ids):
        return super().decode(ids).replace(" ,", ",")


def test_a_held_space_the_tokenizer_drops_takes_no_text_from_the_next_token():
    tok = _SpaceCleaner()
    tok.raw[50:53] = [b"a ", b",", b" b"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(50, -0.1), TokenEvent(51, -0.1), TokenEvent(52, -0.1, "length")]
    assert "".join(asm.feed(e).content for e in evs) == "a, b"
    assert asm.pending_events == [(e, True) for e in evs]


def test_a_refused_call_keeps_every_opener_the_model_wrote():

    class Refuses(StubTokenizer):
        @staticmethod
        def tool_parser(text, tools):
            raise ValueError("no call")

    tok = Refuses()
    ids = [TOOL_START, TOOL_START, 10, TOOL_END]
    tok._words[10] = "bad "
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], tools=[{"type": "function"}])
    evs = [TokenEvent(t, -0.1) for t in ids]
    written = "<tool_call><tool_call>bad </tool_call>"
    assert "".join(asm.feed(e).content for e in evs) == written
    assert asm.pending_events == [(e, True) for e in evs]


@pytest.mark.filterwarnings("error")
def test_the_assembly_of_text_raises_no_warning():
    tok = _AnyDetokenizer("bpe")
    tok.raw[50:52] = [b"a ", b"b"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["Q"])
    evs = [TokenEvent(50, -0.1), TokenEvent(51, -0.1, "length")]
    assert "".join(asm.feed(e).content for e in evs) == "a b"


def test_a_word_mark_written_in_bytes_and_cut_at_the_start_is_in_no_text():
    """SentencePiece drops the space the output starts with: the tokens that
    wrote its bytes have no text."""
    tok = _AnyDetokenizer("spm")
    tok.raw[50:55] = [b"\xe2", b"\x96", b"\x81", b"a", b"b"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["b"])
    evs = [TokenEvent(t, -0.1) for t in range(50, 55)]
    assert "".join(asm.feed(e).content for e in evs) == "a"
    assert [shown for _, shown in asm.pending_events] == [False] * 3 + [True, False]


def test_a_dropped_space_moves_only_the_tokens_behind_it():
    """A long call holds all its tokens: each space the tokenizer drops in it
    looks at the last ones, not at all of them."""
    tok = _SpaceCleaner()
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    spans = [(object(), i, i + 1) for i in range(5)]
    asm._spans = _CountedDeque(spans)
    asm._drop(3, 1)
    assert asm._spans.read == 3
    kept = [(start, end) for _, start, end in asm._spans]
    assert kept == [(0, 1), (1, 2), (2, 3), (3, 3), (3, 4)]


@pytest.mark.parametrize("words", [[b"a", b" "], [b"a ", b""]], ids=["space", "empty"])
def test_a_token_whose_space_the_tokenizer_drops_is_in_no_text(words):
    """Nor is a token without text behind the space; the next token keeps its
    own."""
    tok = _SpaceCleaner()
    tok.raw[50:54] = [*words, b",", b"b"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(t, -0.1, "length" if t == 53 else None) for t in range(50, 54)]
    assert "".join(asm.feed(e).content for e in evs) == "a,b"
    assert [shown for _, shown in asm.pending_events] == [True, False, True, True]


@pytest.mark.parametrize("kind", DETOKENIZERS)
@pytest.mark.parametrize(
    "words, finish, content, shown",
    [
        ([b"x", b"\xe2", b"\x82"], "length", "x", [1, 0, 0]),
        ([b"x", b"\xe2", b"\xe2"], "length", "x\ufffd", [1, 1, 0]),
        ([b"x", b"\xf0", b"\x9f", b"\x98", b"STOP"], None, "x\ufffd", [1, 1, 1, 1, 0]),
    ],
    ids=["cut", "begun-again", "stopped"],
)
def test_each_token_of_an_unfinished_character_is_in_its_text(
    kind, words, finish, content, shown
):
    """U+FFFD stands for all the bytes of the character, whichever token wrote
    them. One that the output ends in is no text."""
    tok = _AnyDetokenizer(kind)
    ids = list(range(50, 50 + len(words)))
    for t, raw in zip(ids, words, strict=True):
        tok.raw[t] = raw
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"])
    evs = [TokenEvent(t, -0.1) for t in ids[:-1]] + [TokenEvent(ids[-1], -0.1, finish)]
    assert "".join(asm.feed(e).content for e in evs) == content
    assert asm.pending_events == list(zip(evs, map(bool, shown), strict=True))


@pytest.mark.parametrize("kind", ["bpe", "bytes"])
def test_a_token_that_ends_a_cut_character_before_a_stop_string_is_in_its_text(kind):
    tok = _AnyDetokenizer(kind)
    tok.raw[50:53] = [b"x", b"\xe2", b"\x82STOP"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"])
    evs = [TokenEvent(t, -0.1) for t in (50, 51, 52)]
    assert "".join(asm.feed(e).content for e in evs) == "x\ufffd"
    assert asm.pending_events == [(e, True) for e in evs]


@pytest.mark.parametrize("kind", DETOKENIZERS)
def test_a_detokenizer_names_what_it_holds_back(kind):
    """The text it waits with and whether an unfinished character follows;
    nothing once it is finalized."""
    tok = _AnyDetokenizer(kind)
    tok.raw[50], tok.raw[51] = b"x", b"\xe2"
    detok = tok.detokenizer
    held = []
    for token in (50, 51):
        detok.add_token(token)
        assert detok.text == "x"
        held.append(detok.held)
    detok.finalize()
    assert detok.text == "x\ufffd"
    assert [*held, detok.held] == [("", False), ("", True), ("", False)]


@pytest.mark.parametrize(
    "kind, content", [("bpe", "x"), ("spm", "x"), ("spm-no-trim", " x")]
)
def test_a_space_the_detokenizer_drops_at_the_start_is_no_content(kind, content):
    tok = _AnyDetokenizer(kind)
    tok.raw[50], tok.raw[51] = b" ", b"x"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(50, -0.1), TokenEvent(51, -0.1, "length")]
    assert "".join(asm.feed(e).content for e in evs) == content
    assert asm.pending_events == [(evs[0], content != "x"), (evs[1], True)]


@pytest.mark.parametrize(
    "kind, content",
    [("bpe", "\ufffd"), ("spm", "\ufffd"), ("spm-no-trim", " \ufffd")],
)
def test_a_replacement_character_held_at_the_start_is_its_own_token_s(kind, content):
    """The token waits as the start of a character might; its space is
    dropped where the tokenizer drops it from any first token."""
    tok = _AnyDetokenizer(kind)
    tok.raw[50], tok.raw[51] = " \ufffd".encode(), b"STOP"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"])
    evs = [TokenEvent(50, -0.1), TokenEvent(51, -0.1)]
    assert "".join(asm.feed(e).content for e in evs) == content
    assert asm.pending_events == [(evs[0], True), (evs[1], False)]


@pytest.mark.parametrize("kind", DETOKENIZERS)
def test_a_hidden_marker_takes_no_text_from_the_token_held_before_it(kind):
    tok = _AnyDetokenizer(kind)
    tok.has_thinking = True
    tok.raw[50], tok.raw[51] = " \ufffd".encode(), b"y"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    ids = [10, 50, THINK_END, 51]
    evs = [TokenEvent(t, -0.1) for t in ids]
    assert texts(asm, evs) == ("", "w10  \ufffdy")
    shown = [True, True, False, True]
    assert asm.pending_events == list(zip(evs, shown, strict=True))


def test_a_token_without_text_is_no_content():
    tok = StubTokenizer()
    tok._words[30], tok._words[31], tok._words[32] = "<", "", "b"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(t, -0.1) for t in (30, 31, 32)]
    assert "".join(asm.feed(e).content for e in evs) == "<b"
    assert [shown for _, shown in asm.pending_events] == [True, False, True]


@pytest.mark.parametrize("kind", DETOKENIZERS)
@pytest.mark.parametrize(
    "words, finish, content, shown",
    [
        ([b"\xe2", b"", b"\x82", b"\xac"], None, "\u20ac", [1, 0, 1, 1]),
        ([b"x", b"\xe2", b""], "length", "x", [1, 0, 0]),
    ],
    ids=["whole", "cut"],
)
def test_a_token_without_text_inside_a_character_is_no_content(
    kind, words, finish, content, shown
):
    tok = _AnyDetokenizer(kind)
    ids = list(range(50, 50 + len(words)))
    for t, word in zip(ids, words, strict=True):
        tok.raw[t] = word
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(t, -0.1, finish if t == ids[-1] else None) for t in ids]
    assert "".join(asm.feed(e).content for e in evs) == content
    assert asm.pending_events == list(zip(evs, map(bool, shown), strict=True))


@pytest.mark.parametrize("suppressed", [False, True])
def test_a_block_that_ends_and_begins_again_in_one_token_stays_reasoning(suppressed):
    tok = StubTokenizer()
    tok._words[30] = "x</think><think>y"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7, THINK_START])
    event = TokenEvent(30, -0.1, "length", suppressed=suppressed)
    delta = asm.feed(event)
    assert (delta.content, delta.reasoning) == ("", "" if suppressed else "xy")
    assert asm.pending_events == [(event, False)]


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_an_answer_that_ends_with_a_line_break_has_its_last_line_once(finish):
    """The naive detokenizer keeps the text of the line it reads."""
    tok = _AnyDetokenizer("naive")
    tok.raw[50:52] = [b"Hello", b"\n"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(50, -0.1), TokenEvent(51, -0.1)]
    evs.append(
        TokenEvent(tok.encode("w3")[0] if finish == "length" else EOS, -0.1, finish)
    )
    content = "".join(asm.feed(e).content for e in evs)
    assert content.count("Hello\n") == 1


def test_a_character_that_begins_behind_a_line_break_in_one_token():
    """The naive detokenizer starts a new line there, and loses the bytes."""
    tok = _AnyDetokenizer("naive")
    tok.raw[50:52] = [b"x\n\xe2\x82", b"\xac!"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7])
    evs = [TokenEvent(50, -0.1), TokenEvent(51, -0.1, "length")]
    content = "".join(asm.feed(e).content for e in evs)
    assert content == "x\n\ufffd!"
    assert asm.pending_events == [(evs[0], True), (evs[1], True)]


@pytest.mark.parametrize("prompt", [b"Say", b" ", b"\xe2", b"\n", None])
@pytest.mark.parametrize("kind", DETOKENIZERS)
def test_the_raw_text_keeps_the_space_it_starts_with(kind, prompt):
    """It goes on from the prompt, whatever the prompt ends in. A prompt of a
    control token alone has no text to go on from."""
    tok = _AnyDetokenizer(kind)
    tok.all_special_ids = [49]
    tok.raw[49:53] = [prompt or b"<s>", b" there", b" ", b"now"]
    if prompt is not None:
        tok.all_special_ids = []
    body = {"prompt": [49], "logprobs": 0, "max_tokens": 9}
    req = completions.parse_completion_request(body, "m")
    responder = completions.CompletionResponder(tok, req, [49])
    evs = [TokenEvent(t, -0.1) for t in (50, 51, 52)]
    choice = responder.complete(iter([*evs, TokenEvent(EOS, -0.1, "stop")]), 0)
    choice = choice["choices"][0]
    drops = prompt is None and kind in ("bpe", "spm")
    assert choice["text"] == (" there now".removeprefix(" ") if drops else " there now")
    if not drops:
        offsets = choice["logprobs"]["text_offset"]
        spelled = [
            choice["text"][a:b] for a, b in zip(offsets, offsets[1:], strict=False)
        ]
        assert spelled[:3] == choice["logprobs"]["tokens"][:3]


@pytest.mark.parametrize("kind", ["bpe", "spm", "bytes"])
@pytest.mark.parametrize("raw", [False, True], ids=["chat", "raw"])
@pytest.mark.parametrize(
    "words, stop, content, shown",
    [
        ([b" The", b" end"], " The", "", [0]),
        ([b" ", b"The", b" end"], " The", "", [0, 0]),
        ([b" Th", b"at", b" ok"], " The", " That ok", [1, 1, 1]),
        ([b" Th"], " The", " Th", [1]),
        ([b" A", b" The"], " The", " A", [1, 0]),
        ([b"The", b" end"], " The", "The end", [1, 1]),
    ],
    ids=["one", "two", "begun", "cut", "later", "no space"],
)
def test_a_stop_string_can_begin_with_the_first_space(
    kind, raw, words, stop, content, shown
):
    """Two of the detokenizers drop it from the text; the model wrote it."""
    tok = _AnyDetokenizer(kind)
    tok.all_special_ids = [49]
    tok.raw[49:53] = [b"<s>", *words, *[b"!"] * (3 - len(words))]
    asm = TextAssembler(tok, prompt_tokens=[49], stop_words=[stop], raw=raw)
    got = ""
    for token in [*range(50, 50 + len(words)), EOS]:
        end = "stop" if token == EOS else None
        got += asm.feed(TokenEvent(token, -0.1, end)).content
    assert got == (content if kind == "bytes" else content.removeprefix(" "))
    assert asm.stopped == (content in ("", " A"))
    known = [known for _, known in asm.pending_events]
    assert known[: len(shown)] == [bool(k) for k in shown]


@pytest.mark.parametrize("prompt", [[49], [49, 51], [48, 51], [49, 51, 51]])
@pytest.mark.parametrize("kind", DETOKENIZERS)
def test_the_space_of_the_prompt_begins_no_stop_string(kind, prompt):
    """A token of a word has it, or it is a token of its own, also behind a marker."""
    tok = _AnyDetokenizer(kind)
    tok.all_special_ids = [48]
    tok.raw[48:52] = [b"<s>", b" Say", b"The", b" "]
    asm = TextAssembler(tok, prompt_tokens=prompt, stop_words=[" The"], raw=True)
    evs = [TokenEvent(50, -0.1), TokenEvent(EOS, -0.1, "stop")]
    assert "".join(asm.feed(e).content for e in evs) == "The" and not asm.stopped


@pytest.mark.parametrize("kind", DETOKENIZERS)
def test_a_space_behind_that_of_the_prompt_is_text(kind):
    tok = _AnyDetokenizer(kind)
    tok.all_special_ids = []
    tok.raw[49:52] = [b"Say", b" ", b" The"]
    asm = TextAssembler(tok, prompt_tokens=[49, 50], raw=True)
    evs = [TokenEvent(51, -0.1), TokenEvent(EOS, -0.1, "stop")]
    assert "".join(asm.feed(e).content for e in evs) == " The"


@pytest.mark.parametrize("kind", DETOKENIZERS)
def test_an_answer_that_goes_on_keeps_the_space_it_starts_with(kind):
    tok = _AnyDetokenizer(kind)
    tok.all_special_ids = []
    tok.raw[49:52] = [b"Say", b" there", b" now"]
    asm = TextAssembler(tok, prompt_tokens=[49], goes_on=True)
    text = "".join(asm.feed(TokenEvent(t, -0.1)).content for t in (50, 51))
    assert text + asm.feed(TokenEvent(EOS, -0.1, "stop")).content == " there now"


@pytest.mark.parametrize("kind", DETOKENIZERS)
def test_a_prompt_with_an_id_of_no_token_is_left_to_the_engine(kind):
    """It refuses the request; the text is not read before that."""
    tok = _AnyDetokenizer(kind)
    req = completions.parse_completion_request({"prompt": [9999]}, "m")
    assert completions.CompletionResponder(tok, req, [9999]).echo_text == ""


def test_the_naive_detokenizer_decodes_the_line_once_per_token():
    """Also while it holds a character back: the line grows with the answer."""
    tok = _AnyDetokenizer("naive")
    tok.raw[50:53] = [b"\xe2", b"\x82", b"\xac"]
    lines = []
    decode = tok.decode
    tok.decode = lambda ids, **kw: lines.append(len(ids)) or decode(ids, **kw)
    detok = tok.detokenizer
    lines.clear()
    for i in range(30):
        detok.add_token(50 + i % 3)
        assert detok.last_segment == ("\u20ac" if i % 3 == 2 else "")
    assert [n for n in lines if n > 1] == list(range(2, 31))


def test_a_token_is_booked_with_the_chunk_its_first_text_goes_out_in():
    """The rest of its text may wait for a stop string: the chunk that shows
    the first part carries the token's log probability."""
    tok = StubTokenizer()
    tok._words[30], tok._words[31] = "xST", "y"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"])
    evs = [TokenEvent(t, -0.1) for t in (30, 31)]
    assert asm.feed(evs[0]).content == "x"
    assert asm.pending_events == [(evs[0], True)]
    assert asm.feed(evs[1]).content == "STy"
    assert asm.pending_events == [(evs[0], True), (evs[1], True)]


@pytest.mark.parametrize("kind", DETOKENIZERS)
@pytest.mark.parametrize(
    "stop, content, shown",
    [("\ufffdS", "x\ufffd", [1, 1, 0, 0]), ("S", "x\ufffd\ufffd", [1, 1, 1, 0])],
    ids=["at-the-second", "behind-both"],
)
def test_each_of_two_unfinished_characters_is_its_own_token_s(
    stop, content, shown, kind
):
    """Two lead bytes are two U+FFFD: a stop string that begins at the second
    leaves the first one's token alone in the content."""
    tok = _AnyDetokenizer(kind)
    tok.raw[50], tok.raw[51], tok.raw[52] = b"x", b"\xe2", b"STOP"
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=[stop])
    evs = [TokenEvent(t, -0.1) for t in (50, 51, 51, 52)]
    assert "".join(asm.feed(e).content for e in evs) == content and asm.stopped
    assert asm.pending_events == list(zip(evs, map(bool, shown), strict=True))


def test_a_space_the_detokenizer_held_is_its_own_token_s_at_a_text_stop():
    """BPE waits with a lone space until the next token: released with the
    token that completes a stop string, it is the space token's text, not
    that token's."""
    tok = _ByteTokenizer()
    tok.raw[50], tok.raw[51], tok.raw[52] = b"x", b" ", b"STOP"
    assert not tok.encode("STOP")
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["STOP"])
    evs = [TokenEvent(t, -0.1) for t in (50, 51, 52)]
    content = "".join(asm.feed(e).content for e in evs)
    assert content == "x " and asm.stopped
    assert asm.pending_events == list(zip(evs, [True, True, False], strict=True))


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize(
    "ids, stops, content",
    [
        ([TOOL_START, 10, 11, TOOL_END], ["STOP"], "<tool_call>bad before"),
        ([TOOL_START, 10, 12, 13, TOOL_END], ["STOP"], "<tool_call>bad before"),
        ([TOOL_START, 10, 12, TOOL_END, EOS], None, "<tool_call>bad be</tool_call>"),
        ([TOOL_START, 10, 12], None, "<tool_call>bad be"),
    ],
    ids=["stop", "stop-in-a-held-token", "closed", "cut-by-the-length"],
)
def test_logprobs_list_the_tokens_of_a_call_that_goes_back_as_text(
    stream, ids, stops, content
):
    """A call the parser rejects goes back into the content: each token
    whose text it shows is listed, the eos token is not."""
    tok = PickyTokenizer()
    tok._words[10] = "bad "
    tok._words[11] = "beforeSTOPafter"
    tok._words[12] = "be"
    tok._words[13] = "foreSTOPafter"
    body = {
        "messages": [{"role": "user", "content": "w1"}],
        "logprobs": True,
        "stream": stream,
        "tools": [{"type": "function", "function": {"name": "good"}}],
    }
    if stops:
        body["stop"] = stops
    req = chat.parse_chat_request(body, "m")
    last = "stop" if ids[-1] == EOS else (None if stops else "length")
    events = [
        TokenEvent(t, -0.1 * (i + 1), last if i == len(ids) - 1 else None)
        for i, t in enumerate(ids)
    ]
    responder = chat.ChatResponder(tok, req, [1])
    if stream:
        choices = [c["choices"][0] for c in responder.stream(iter(events), 0)]
        got = "".join(c["delta"].get("content") or "" for c in choices)
        entries = [
            e for c in choices if c.get("logprobs") for e in c["logprobs"]["content"]
        ]
    else:
        choice = responder.complete(iter(events), 0)["choices"][0]
        got = choice["message"]["content"]
        entries = choice["logprobs"]["content"]
    assert got == content
    hidden = {EOS, TOOL_END} if stops else {EOS}  # behind the stop string
    listed = [e.logprob for e in events if e.token not in hidden]
    assert [e["logprob"] for e in entries] == listed


def test_responses_take_a_null_tool_choice_as_auto():
    # Clients send the default explicitly as null; that is not a choice.
    req = responses.parse_responses_request({"input": "w1", "tool_choice": None}, "m")
    assert req.tool_choice == "auto"


def test_logprobs_book_a_held_prefix_with_the_token_that_releases_it():
    """A token the automaton holds back as the possible start of a stop
    word is content once the word does not come; the eos token itself is
    never content, even when its arrival flushes held text."""
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {
            "messages": [{"role": "user", "content": "w1"}],
            "logprobs": True,
            "stop": "w10 w11",
        },
        "m",
    )
    responder = chat.ChatResponder(tok, req, [1])
    # w10 is held (prefix of the stop word), w12 releases both.
    ev = [TokenEvent(10, -0.1), TokenEvent(12, -0.2), TokenEvent(EOS, -0.3, "stop")]
    choice = responder.complete(iter(ev), 0)["choices"][0]
    assert choice["message"]["content"] == "w10 w12 "
    assert [e["logprob"] for e in choice["logprobs"]["content"]] == [-0.1, -0.2]
    # Held at the end: the eos flushes w10 as content, but is none itself.
    responder = chat.ChatResponder(tok, req, [1])
    ev = [TokenEvent(10, -0.1), TokenEvent(EOS, -0.3, "stop")]
    choice = responder.complete(iter(ev), 0)["choices"][0]
    assert choice["message"]["content"] == "w10 "
    assert [e["logprob"] for e in choice["logprobs"]["content"]] == [-0.1]


@pytest.mark.parametrize("stream", [False, True])
def test_logprobs_follow_the_routing_of_the_text(stream):
    """`logprobs.content` describes the content's tokens: what a block's
    end marker released belongs to the block, the marker to nobody, and
    text held back before a tool call's opener to the answer - the same
    verdicts the text got, not the state the step ended in."""
    tok = StubTokenizer()
    tok._words[10] = "private "
    tok._words[11] = "<"
    tok._words[12] = "answer"
    tok._words[13] = "Look"
    tok._words[14] = "good "
    tok._words[15] = "x"
    tools = [{"type": "function", "function": {"name": "good"}}]
    body = {
        "messages": [{"role": "user", "content": "w1"}],
        "logprobs": True,
        "stream": stream,
        "tools": tools,
    }
    req = chat.parse_chat_request(body, "m")

    def run(ids):
        events = [TokenEvent(t, -0.1 * (i + 1)) for i, t in enumerate(ids)]
        events.append(TokenEvent(EOS, -0.9, "stop"))
        responder = chat.ChatResponder(tok, req, [1])
        if stream:
            choices = [c["choices"][0] for c in responder.stream(iter(events), 0)]
            content = "".join(c["delta"].get("content", "") for c in choices)
            entries = [e for c in choices for e in c["logprobs"]["content"]]
        else:
            choice = responder.complete(iter(events), 0)["choices"][0]
            content = choice["message"]["content"]
            entries = choice["logprobs"]["content"]
        return content, [e["token"] for e in entries]

    # A fragment held back inside the block, released by the end marker.
    assert run([THINK_START, 10, 11, THINK_END, 12]) == ("answer", ["answer"])
    # Nothing held: the marker alone is no content either.
    assert run([THINK_START, 10, THINK_END, 12]) == ("answer", ["answer"])
    # Held back before a tool opener as a possible marker: the answer's.
    assert run([13, 11, TOOL_START, 14, 15, TOOL_END]) == ("Look<", ["Look", "<"])
    # The fragment held from a token already booked for its released part:
    # the opener that releases it is no content for that.
    tok._words[16] = "Look <"
    assert run([16, TOOL_START, 14, 15, TOOL_END]) == ("Look <", ["Look <"])
    # A lone space the detokenizer holds back until the next token (BPE
    # waits with it) is released by the opener: the space's, not the opener's.
    tok = _HoldingTokenizer()
    tok._words[13] = "Look"
    tok._words[14] = "good "
    tok._words[15] = "x"
    tok._words[17] = " "
    assert run([13, 17, TOOL_START, 14, 15, TOOL_END]) == ("Look ", ["Look", " "])


class _HoldingDetokenizer(StubDetokenizer):
    """A segment that is a lone space is held until the next token."""

    def __init__(self, words):
        super().__init__(words)
        self._pending = ""

    @property
    def last_segment(self) -> str:
        segment = self._pending + super().last_segment
        if segment == " ":
            self._pending = segment
            return ""
        self._pending = ""
        return segment

    @property
    def held(self) -> tuple[str, bool]:
        return self._pending, False


class _HoldingTokenizer(StubTokenizer):
    @property
    def detokenizer(self):
        return _HoldingDetokenizer(self._words)


def test_logprobs_with_routing_off_cover_the_block_the_client_sees():
    """With `--reasoning-field none` the block goes out as written - its
    markers, its label, its text; their tokens are then content, with
    their logprobs, and only the eos is left out."""
    tok = ChannelStubTokenizer()
    tok._words[10] = "private "
    tok._words[12] = "answer"
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}], "logprobs": True}, "m"
    )
    events = [
        TokenEvent(t, -0.1)
        for t in (CHANNEL_OPEN, LABEL, NEWLINE, 10, CHANNEL_CLOSE, 12)
    ]
    events.append(TokenEvent(EOS, -0.9, "stop"))
    responder = chat.ChatResponder(tok, req, [1], reasoning_field="none")
    choice = responder.complete(iter(events), 0)["choices"][0]
    assert choice["message"]["content"] == "<|channel>thought\nprivate <channel|>answer"
    assert [e["token"] for e in choice["logprobs"]["content"]] == [
        "<|channel>",
        "thought",
        "\n",
        "private ",
        "<channel|>",
        "answer",
    ]
    # Routed, none of the block is content.
    responder = chat.ChatResponder(tok, req, [1])
    choice = responder.complete(iter(events), 0)["choices"][0]
    assert choice["message"]["content"] == "answer"
    assert [e["token"] for e in choice["logprobs"]["content"]] == ["answer"]


class _SharedEndTokenizer(ChannelStubTokenizer):
    """Harmony's shape: the block's end marker also ends every message,
    and a label names the channel - `analysis` reasons, `thought` answers."""

    think_markers = replace(
        GPT_OSS.markers,
        start="<|channel>",
        end="<channel|>",
        openers=("<|channel>",),
        label_end="\n",
        calls_via_label=False,
        frame=None,
    )
    structural_markers = ("<channel|>",)

    def __init__(self):
        super().__init__()
        self._words[18] = "analysis"


def test_a_message_end_after_a_call_is_cut_though_the_opener_was_shown():
    """The end marker also ends every message: after a block the prompt
    opened and a call ended, with the opener in the content, the marker
    at the message's end is still the message's - cut."""
    tok = _SharedEndTokenizer()
    prompt = [6, 1, 7, CHANNEL_OPEN, 18, NEWLINE]
    asm = TextAssembler(
        tok, prompt_tokens=prompt, tools=[{"type": "function"}], route_thinking=False
    )
    ids = [10, TOOL_START, 20, TOOL_END, 12, CHANNEL_CLOSE]
    deltas = [asm.feed(e) for e in events(ids)]
    assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == ["w20"]
    assert "".join(d.content for d in deltas) == "<|channel>analysis\nw10 w12 "


def test_a_message_end_after_a_call_is_cut_before_a_stop_too():
    """As without a stop: the marker that runs into the stop string in one
    token ends the message, and is cut."""
    tok = _SharedEndTokenizer()
    tok._words[30] = "<channel|>X"
    prompt = [6, 1, 7, CHANNEL_OPEN, 18, NEWLINE]
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=[{"type": "function"}],
        route_thinking=False,
        stop_words=["X"],
    )
    ids = [10, TOOL_START, 20, TOOL_END, 12, 30]
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids]
    assert [c["function"]["name"] for d in deltas for c in d.tool_calls] == ["w20"]
    assert "".join(d.content for d in deltas) == "<|channel>analysis\nw10 w12 "


def test_logprobs_tell_a_block_end_from_a_message_end():
    """The same marker closes the block (put back into the content with
    routing off) and the message (cut in every mode): judged by the
    transition. A label's end is read from the text: the header is the
    label's, never the answer's."""
    tok = _SharedEndTokenizer()
    tok._words[10] = "private "
    tok._words[12] = "answer"
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}], "logprobs": True}, "m"
    )
    ids = (
        CHANNEL_OPEN,
        18,
        NEWLINE,
        10,
        CHANNEL_CLOSE,
        CHANNEL_OPEN,
        LABEL,
        NEWLINE,
        12,
    )
    events = [TokenEvent(t, -0.1) for t in ids] + [
        TokenEvent(CHANNEL_CLOSE, -0.2),
        TokenEvent(EOS, -0.9, "stop"),
    ]
    responder = chat.ChatResponder(tok, req, [1], reasoning_field="none")
    choice = responder.complete(iter(events), 0)["choices"][0]
    content = "<|channel>analysis\nprivate <channel|><|channel>thought\nanswer"
    assert choice["message"]["content"] == content
    assert [e["token"] for e in choice["logprobs"]["content"]] == [
        "<|channel>",
        "analysis",
        "\n",
        "private ",
        "<channel|>",
        "<|channel>",
        "thought",
        "\n",
        "answer",
    ]
    responder = chat.ChatResponder(tok, req, [1])
    choice = responder.complete(iter(events), 0)["choices"][0]
    assert choice["message"]["content"] == "answer"
    assert choice["message"]["reasoning"] == "private "
    assert [e["token"] for e in choice["logprobs"]["content"]] == ["answer"]


def test_completions_do_not_repeat_the_opener_the_prompt_ends_with():
    # The raw prompt already carries `<think>`; the completion is what the
    # model wrote after it, not the opener again.
    tok = StubTokenizer()
    req = completions.parse_completion_request(
        {"prompt": [6, 1, 7, THINK_START], "max_tokens": 4}, "m"
    )
    responder = completions.CompletionResponder(tok, req, req.prompt)
    out = responder.complete(events([10, THINK_END, 11]), 0)
    assert out["choices"][0]["text"] == "w10 </think>w11 "


def test_a_marker_inside_a_user_message_does_not_open_the_assistant_state():
    """A `<think>` the user wrote (code, a question about the token) is
    text; only the assistant's own frame seeds the reasoning state."""
    tok = StubTokenizer()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w2 <think> w3"}]}, "m"
    )
    gen = chat.to_generation_request(tok, req)
    assert THINK_START in gen.tokens and req.assistant_start == len(gen.tokens) - 1
    assert gen.reasoning is not None and not gen.reasoning.seeded
    responder = chat.ChatResponder(tok, req, gen.tokens)
    out = responder.complete(events([10, 11]), 0)["choices"][0]["message"]
    assert out["content"] == "w10 w11 " and not out.get("reasoning")


def test_logprob_bytes_of_a_byte_level_token_are_its_own():
    tok = _ByteTokenizer()
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "w1"}], "logprobs": True}, "m"
    )
    ev = [
        TokenEvent(40, -0.1),
        TokenEvent(41, -0.2),
        TokenEvent(42, -0.3),
        TokenEvent(EOS, -0.4, "stop"),
    ]
    choice = chat.ChatResponder(tok, req, [1]).complete(iter(ev), 0)["choices"][0]
    assert [e["bytes"] for e in choice["logprobs"]["content"]] == [
        [0xE2],
        [0x82],
        [0xAC],
    ]


def test_logprob_bytes_of_a_sentencepiece_byte_token_are_its_hex():
    """A SentencePiece tokenizer names a byte token `<0xE2>`: the byte is
    the hex, not the ASCII of the name."""
    from mlx_beam.api.text import logprob_entry

    class Spm(StubTokenizer):
        def convert_ids_to_tokens(self, ids):
            return ["<0xE2>" if i == 40 else self._words[i] for i in ids]

        def decode(self, ids):
            return "".join("\ufffd" if i == 40 else self._words[i] for i in ids)

    entry = logprob_entry(Spm(), TokenEvent(40, -0.1))
    assert entry["bytes"] == [0xE2]


def test_a_value_below_a_floor_says_at_least():
    """A field with a floor and no ceiling: the refusal names the floor,
    not a ceiling of None."""
    with pytest.raises(ApiError) as e:
        chat.parse_chat_request(
            {
                "messages": [{"role": "user", "content": "w1"}],
                "max_reasoning_tokens": -1,
            },
            "m",
        )
    assert "max_reasoning_tokens must be at least 0" in str(e.value)
    assert "None" not in str(e.value)
    assert e.value.param == "max_reasoning_tokens"

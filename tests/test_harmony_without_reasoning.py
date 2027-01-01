"""gpt-oss (Harmony) reasons in a message of its own and has no switch for it:
a request that switches the reasoning off, or leaves it no room for a block, is
refused with the way out, as on Muse (tests/test_families.py)."""

import copy
import json
import threading

import pytest

from mlx_beam.api import chat, messages
from mlx_beam.api.default_request import check_default_request
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.text import initial_state
from mlx_beam.engine import Engine
from mlx_beam.engine.thinking import ThinkingBudget
from mlx_beam.server import BeamServer, Served
from tests.test_families import (
    ANSWER,
    DEFAULTS,
    HARMONY,
    HARMONY_SPECIALS,
    MUSE,
    MUSE_SPECIALS,
    RESERVE,
    TEXT,
    TOOLS,
    FakeHF,
    _follow,
    _generation,
    _no_block,
    _request,
    wrapper,
)
from tests.test_quantized_kv import tiny_llama
from tests.test_server import call
from tests.test_thinking import Steps

# The channel's marker, the label, its end and one free token.
SMALLEST = 4
# The first limit a reserve of 512 leaves a block: the close's six tokens beside
# the budget.
ROOM = 512 + 6 + SMALLEST
# With tools the close ends behind the frame, three tokens, and leaves room for
# a second block: its head of three tokens and the whole close.
ROOM_WITH_TOOLS = 512 + 3 + (3 + 6) + SMALLEST
TOOLED = {
    "chat": TOOLS,
    "messages": [{"name": "get_weather", "input_schema": {"type": "object"}}],
    "responses": [{"type": "function", **TOOLS[0]["function"]}],
}
WITH_AND_WITHOUT_TOOLS = pytest.mark.parametrize(
    "tools", [False, True], ids=["plain", "tools"]
)
OFF_BY_DEFAULT = RequestDefaults.resolve(
    flags={"chat_template_args": {"enable_thinking": False}}
)
# A request that asks for the reasoning, per surface.
ASKS = [
    ("chat", {"reasoning_effort": "low"}),
    ("chat", {"reasoning": {"effort": "high"}}),
    ("chat", {"enable_thinking": True}),
    ("responses", {"reasoning": {"effort": "low"}}),
    ("responses", {"enable_thinking": True}),
    ("messages", {"thinking": {"type": "enabled"}}),
    ("messages", {"thinking": {"type": "adaptive"}}),
]


def _flags(**flags):
    return RequestDefaults.resolve(flags=flags)


def _with(surface, fields, tools):
    return {**fields, "tools": TOOLED[surface]} if tools else fields


def _off(surface, fields, defaults=DEFAULTS, tools=False):
    """The 400 for thinking off."""
    with pytest.raises(ApiError) as e:
        _generation(HARMONY, surface, _with(surface, fields, tools), defaults)
    assert e.value.status == 400 and e.value.code is None
    assert str(e.value).startswith("this model cannot switch its reasoning off")
    return e.value


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize(
    "fields",
    [
        *({"enable_thinking": v} for v in (False, 0, 0.0, "false", "No", "off", "f")),
        *({"reasoning_effort": v} for v in ("none", "off", "false")),
        *({"reasoning": {"effort": v}} for v in ("none", "off", "false")),
        {"chat_template_kwargs": {"enable_thinking": False}},
        {"enable_thinking": False, "reasoning_effort": "low"},
        {"enable_thinking": False, "max_reasoning_tokens": 100},
    ],
    ids=str,
)
def test_chat_refuses_reasoning_off(fields, tools):
    err = _off("chat", fields, tools=tools)
    assert err.param == "enable_thinking"
    assert "ask for less with reasoning_effort: low" in str(err)
    assert f"max_reasoning_tokens of at least {SMALLEST}" in str(err)


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize(
    "fields",
    [
        *({"reasoning": {"effort": v}} for v in ("none", "off", "false")),
        {"enable_thinking": False},
    ],
    ids=str,
)
def test_responses_refuses_reasoning_off(fields, tools):
    err = _off("responses", fields, tools=tools)
    assert err.param == "reasoning.effort"
    assert "ask for less with reasoning.effort: low" in str(err)
    assert f"max_reasoning_tokens of at least {SMALLEST}" in str(err)


@WITH_AND_WITHOUT_TOOLS
def test_messages_refuses_reasoning_off_and_so_does_its_token_count(tools):
    fields = _with("messages", {"thinking": {"type": "disabled"}}, tools)
    err = _off("messages", fields)
    assert err.param == "thinking"
    # The two have no effect beside thinking disabled.
    enabled = "send thinking: {type: enabled} and "
    assert f"{enabled}ask for less with output_config.effort: low or" in str(err)
    assert f"thinking.budget_tokens of at least {SMALLEST}" in str(err)
    for more in ({}, {"budget_tokens": SMALLEST}):
        way = {"thinking": {"type": "enabled", **more}}
        way["output_config"] = {"effort": "low"}
        assert _generation(HARMONY, "messages", _with("messages", way, tools)).tokens
    with pytest.raises(ApiError) as counted:
        messages.count_tokens(HARMONY, _request("messages", fields))
    assert str(counted.value) == str(err)


@pytest.mark.parametrize(
    "surface, switch, bound",
    [
        ("chat", "enable_thinking: true", "max_reasoning_tokens"),
        ("messages", "thinking: {type: enabled}", "thinking.budget_tokens"),
        ("responses", "enable_thinking: true", "max_reasoning_tokens"),
    ],
)
@WITH_AND_WITHOUT_TOOLS
def test_reasoning_off_by_default_is_refused_and_names_the_switch(
    surface, switch, bound, tools
):
    """The server starts; a bound of the request's own lifts the default, and
    so does a level, also among the template's kwargs."""
    check_default_request(HARMONY, OFF_BY_DEFAULT)
    err = _off(surface, {}, OFF_BY_DEFAULT, tools)
    assert "the server's default switches it off" in str(err)
    assert f"switch it on with {switch}" in str(err)
    # The effort of Messages asks for no thinking.
    assert ("effort: low" in str(err)) is (surface != "messages")
    assert f"{bound} of at least {SMALLEST} bounds the reasoning" in str(err)
    limited, _, _ = _follow(surface, {}, f"give {bound} at least 100")
    if surface != "messages":
        fields = _with(surface, limited, tools)
        gen = _generation(HARMONY, surface, fields, OFF_BY_DEFAULT)
        assert gen.reasoning.max_tokens == 100
    if surface == "chat":
        level = {"chat_template_kwargs": {"reasoning_effort": "low"}}
        fields = _with(surface, level, tools)
        gen = _generation(HARMONY, surface, fields, OFF_BY_DEFAULT)
        assert initial_state(HARMONY, gen.tokens) == ("frame", "")


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize("surface, fields", ASKS, ids=str)
@pytest.mark.parametrize(
    "defaults", [OFF_BY_DEFAULT, _flags(max_reasoning_tokens=0)], ids=["off", "zero"]
)
def test_a_request_that_asks_for_the_reasoning_lifts_the_default(
    defaults, surface, fields, tools
):
    gen = _generation(HARMONY, surface, _with(surface, fields, tools), defaults)
    assert gen.reasoning.max_tokens is None
    assert initial_state(HARMONY, gen.tokens) == ("frame", "")


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize("bound", range(SMALLEST))
@pytest.mark.parametrize(
    "surface, carrier, name",
    [
        ("chat", "max_reasoning_tokens", "max_reasoning_tokens"),
        ("chat", "thinking_token_budget", "max_reasoning_tokens"),
        ("chat", "reasoning.max_tokens", "max_reasoning_tokens"),
        ("responses", "max_reasoning_tokens", "max_reasoning_tokens"),
        ("responses", "reasoning.max_tokens", "max_reasoning_tokens"),
        ("messages", "thinking.budget_tokens", "thinking.budget_tokens"),
    ],
)
def test_a_bound_below_the_smallest_block_is_refused(
    surface, carrier, name, bound, tools
):
    on = {"thinking": {"type": "enabled"}} if surface == "messages" else {}
    fields, _, _ = _follow(surface, on, f"give {carrier} at least {bound}")
    fields = _with(surface, fields, tools)
    err = _no_block(HARMONY, surface, fields)
    assert err.param == name and err.code is None
    assert f"takes {SMALLEST} tokens: a budget of {bound} holds none" in str(err)
    assert f"give {name} at least {SMALLEST}" in str(err)
    served, _, _ = _follow(surface, fields, err)
    gen = _generation(HARMONY, surface, served)
    assert gen.reasoning.max_tokens == SMALLEST


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize("effort", [None, "low"])
@pytest.mark.parametrize("surface", list(ANSWER))
def test_a_reserve_that_leaves_no_block_is_refused(surface, effort, tools):
    """Without a limit the reserve of 512 has room beside it."""
    name = ANSWER[surface]
    asked = {}
    if effort and surface != "messages":
        key = "reasoning_effort" if surface == "chat" else "reasoning"
        asked = {key: effort if surface == "chat" else {"effort": effort}}
    room = ROOM_WITH_TOOLS if tools else ROOM
    if surface != "messages":
        gen = _generation(HARMONY, surface, _with(surface, asked, tools), RESERVE)
        assert gen.reasoning.max_tokens > 1000 * SMALLEST
    for limit in ({name: 64}, {name: room - 1}):
        fields = _with(surface, {**asked, **limit}, tools)
        err = _no_block(HARMONY, surface, fields, RESERVE)
        assert err.param == name and err.code is None
        assert f"give {name} at least {room}" in str(err)
        served, _, _ = _follow(surface, fields, err)
        gen = _generation(HARMONY, surface, served, RESERVE)
        assert gen.reasoning.max_tokens == SMALLEST
        if surface == "messages":
            continue
        lowered, _, _ = _follow(surface, fields, err, lower=True)
        gen = _generation(HARMONY, surface, lowered, RESERVE)
        assert gen.reasoning.max_tokens >= SMALLEST


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize("room", [ROOM - 1, 300], ids=["block", "reserve"])
def test_a_context_that_leaves_no_block_is_refused_as_too_long(room, tools):
    """Where the reserve itself does not fit too."""
    fields = _with("chat", {"max_completion_tokens": 4000}, tools)
    prompt = len(chat.build_prompt(HARMONY, _request("chat", fields, text=TEXT)))
    context = prompt + room
    err = _no_block(HARMONY, "chat", fields, RESERVE, context, TEXT)
    assert err.code == "context_length_exceeded" and err.param is None
    needed = ROOM_WITH_TOOLS if tools else ROOM
    assert f"shorten the prompt to leave {needed} tokens in the context" in str(err)
    shorter = " ".join(TEXT.split(" ")[: room - needed])
    gen = _generation(HARMONY, "chat", fields, RESERVE, context, shorter)
    assert gen.reasoning.max_tokens == SMALLEST


@WITH_AND_WITHOUT_TOOLS
def test_a_default_budget_of_zero_is_refused_until_a_request_asks(tools):
    zero = _flags(max_reasoning_tokens=0)
    check_default_request(HARMONY, zero)
    for surface, param in (
        ("chat", "enable_thinking"),
        ("messages", "thinking"),
        ("responses", "reasoning.effort"),
    ):
        err = _no_block(HARMONY, surface, _with(surface, {}, tools), zero)
        assert err.param == param
        assert "the server's default switches it off" in str(err)
    enough = _with("chat", {"max_reasoning_tokens": SMALLEST}, tools)
    assert _generation(HARMONY, "chat", enough, zero).reasoning.max_tokens == SMALLEST


@pytest.mark.parametrize("value", [1, 2, 3])
def test_a_default_budget_below_the_smallest_block_stops_the_start(value):
    with pytest.raises(ValueError, match=f"max_reasoning_tokens at least {SMALLEST}"):
        check_default_request(HARMONY, _flags(max_reasoning_tokens=value))
    check_default_request(HARMONY, _flags(max_reasoning_tokens=SMALLEST))


@WITH_AND_WITHOUT_TOOLS
def test_the_refusals_lead_to_a_served_request(tools):
    """Off with too small a limit: first the refusal of off, then the one of
    the room with every cause in it. A level beside off changes nothing."""
    fields = {"enable_thinking": False, ANSWER["chat"]: 64, "max_reasoning_tokens": 1}
    fields = _with("chat", fields, tools)
    _off("chat", {**fields, "reasoning_effort": "low"}, RESERVE)
    err = _off("chat", fields, RESERVE)
    del fields["enable_thinking"]
    assert "reasoning_effort: low" in str(err)
    fields["reasoning_effort"] = "low"
    err = _no_block(HARMONY, "chat", fields, RESERVE)
    assert "a budget of 1 holds none, and the answer's reserve" in str(err)
    fields, _, _ = _follow("chat", fields, err)
    gen = _generation(HARMONY, "chat", fields, RESERVE)
    assert gen.reasoning.max_tokens == SMALLEST


@pytest.fixture(scope="module")
def harmony_server():
    engine = Engine(tiny_llama()).start()
    httpd = BeamServer(Served(engine, HARMONY, "tiny"), "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    engine.stop()


@pytest.mark.parametrize(
    "path, body, param",
    [
        ("chat/completions", {"enable_thinking": False}, "enable_thinking"),
        ("chat/completions", {"max_reasoning_tokens": 0}, "max_reasoning_tokens"),
        ("responses", {"reasoning": {"effort": "none"}}, "reasoning.effort"),
        ("messages", {"thinking": {"type": "disabled"}}, None),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_the_refusal_is_a_json_body_before_the_first_event(
    harmony_server, path, body, param, stream
):
    turn = [{"role": "user", "content": "hi"}]
    said = {"input": "hi"} if path == "responses" else {"messages": turn}
    if path == "messages":
        said["max_tokens"] = 64
    status, kind, raw = call(
        harmony_server, "POST", f"/v1/{path}", {**said, **body, "stream": stream}
    )
    assert status == 400 and kind.startswith("application/json"), raw
    error = json.loads(raw)["error"]
    assert error["type"] == "invalid_request_error"
    assert "cannot switch its reasoning off" in error["message"]
    if param:
        assert error["param"] == param


def test_health_names_no_switch(harmony_server):
    _, _, raw = call(harmony_server, "GET", "/health")
    markers = json.loads(raw)["reasoning"]
    assert markers["family"] == "harmony" and markers["switch"] is None
    assert "answer_opener_tokens" not in markers


# -- what stays ----------------------------------------------------------------


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize("surface, fields", [("chat", {}), *ASKS], ids=str)
def test_the_reasoning_on_leaves_the_head_to_the_model(surface, fields, tools):
    gen = _generation(HARMONY, surface, _with(surface, fields, tools))
    assert gen.reasoning.max_tokens is None
    assert initial_state(HARMONY, gen.tokens) == ("frame", "")


class Opens(FakeHF):
    """The model's template with a generation prompt that goes on in the head."""

    HEAD = ""

    def __init__(self, specials, template):
        text = f"{{%- if add_generation_prompt -%}}\n<|start|>assistant{self.HEAD}"
        plain = "{%- if add_generation_prompt -%}\n<|start|>assistant"
        assert template.count(plain) == 1
        super().__init__(specials, template.replace(plain, text))


class EndsInALineBreak(Opens):
    HEAD = "{{- '\\n' -}}"


def _always(cls):
    """`cls` with a template that writes its generation prompt in any case."""

    class Always(cls):
        def __init__(self, specials, template):
            super().__init__(specials, template)
            asked = "{%- if add_generation_prompt -%}"
            assert self.chat_template.count(asked) == 1
            self.chat_template = self.chat_template.replace(asked, "{%- if true -%}")

    return Always


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize(
    "cls, end",
    [(EndsInALineBreak, "assistant\n"), (_always(Opens), "assistant")],
    ids=["line-break", "always"],
)
def test_a_template_with_another_end_that_opens_nothing_is_refused_too(cls, end, tools):
    """The model writes the head, whatever the prompt's last token is."""
    tok = wrapper(HARMONY_SPECIALS, "gpt-oss-20b", cls=cls)
    assert tok.decode(_generation(tok, "chat", {}).tokens).endswith(end)
    err = _no_block(tok, "chat", _with("chat", {"max_reasoning_tokens": 0}, tools))
    assert f"give max_reasoning_tokens at least {SMALLEST}" in str(err)
    with pytest.raises(ApiError, match=f"of at least {SMALLEST}"):
        _generation(tok, "chat", _with("chat", {"enable_thinking": False}, tools))
    with pytest.raises(ValueError, match=f"max_reasoning_tokens at least {SMALLEST}"):
        check_default_request(tok, _flags(max_reasoning_tokens=2))


class OpensTheAnswer(Opens):
    HEAD = "<|channel|>final<|message|>"


class OpensTheBlock(Opens):
    HEAD = "<|channel|>analysis<|message|>"


class OpensTheHead(Opens):
    HEAD = "<|channel|>"


OPENS = pytest.mark.parametrize(
    "cls, state",
    [
        (OpensTheAnswer, "normal"),
        (OpensTheBlock, "reasoning"),
        (OpensTheHead, "label"),
    ],
)


@WITH_AND_WITHOUT_TOOLS
@pytest.mark.parametrize("value", range(SMALLEST))
@pytest.mark.parametrize("wrote", ["when-asked", "always"])
@OPENS
def test_a_template_that_opens_the_message_itself_takes_any_budget(
    cls, state, wrote, value, tools
):
    cls = _always(cls) if wrote == "always" else cls
    tok = wrapper(HARMONY_SPECIALS, "gpt-oss-20b", cls=cls)
    fields = _with("chat", {"max_reasoning_tokens": value}, tools)
    assert _generation(tok, "chat", fields).reasoning.max_tokens == value
    check_default_request(tok, _flags(max_reasoning_tokens=value))


HISTORY = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "Bye"},
    {"role": "user", "content": "again"},
]


@pytest.mark.parametrize(
    "specials, template, cls",
    [
        (HARMONY_SPECIALS, "gpt-oss-20b", Opens),
        (HARMONY_SPECIALS, "gpt-oss-20b", OpensTheAnswer),
        (HARMONY_SPECIALS, "gpt-oss-20b", OpensTheBlock),
        (MUSE_SPECIALS, "muse-glimmer-30b", FakeHF),
    ],
    ids=["head", "answer", "block", "muse"],
)
def test_the_message_begins_at_its_frame_also_when_the_template_always_writes_it(
    specials, template, cls
):
    """Not at the frame of an earlier answer, and with the frame itself."""
    begins = []
    for tokenizer in (cls, _always(cls)):
        tok = wrapper(specials, template, cls=tokenizer)
        req = chat.parse_chat_request({"messages": HISTORY}, "m")
        prompt = chat.build_prompt(tok, req)
        frame = tok._tokenizer.encode("<|start|>assistant")
        assert prompt[req.assistant_start :][: len(frame)] == frame
        begins.append(req.assistant_start)
    assert begins[0] == begins[1] > len(prompt) // 2


@OPENS
def test_beam_adds_nothing_to_the_prompt_a_template_opened(cls, state):
    tok = wrapper(HARMONY_SPECIALS, "gpt-oss-20b", cls=cls)
    plain = _generation(tok, "chat", {}).tokens
    assert _generation(tok, "chat", {"max_reasoning_tokens": 0}).tokens == plain
    assert initial_state(tok, plain)[0] == state


def test_a_raw_prompt_that_ends_in_the_answer_starts_in_it():
    prompt = HARMONY._tokenizer.encode(
        "<|start|>user<|message|>hi<|end|><|start|>assistant<|channel|>final<|message|>"
    )
    assert initial_state(HARMONY, prompt) == ("normal", "")


def test_the_reasoning_label_is_masked_once_the_budget_is_used_up():
    gen = _generation(HARMONY, "chat", {"max_reasoning_tokens": SMALLEST})
    ids = HARMONY._tokenizer.encode
    head, close = list(ids("<|channel|>analysis<|message|>")), list(gen.reasoning.close)
    again = list(ids("<|start|>assistant")) + head
    tracker = ThinkingBudget(gen.reasoning)
    wishes = head + [50] * (len(close) + 1) + again
    Steps(tracker, wishes, 300).run(len(head) + 1 + len(close))
    assert tracker._block and tracker._cut == tuple(head[:2])


def test_muse_answers_as_before():
    fields = {"enable_thinking": False}
    with pytest.raises(ApiError) as e:
        _generation(MUSE, "chat", copy.deepcopy(fields))
    assert str(e.value) == (
        "this model cannot switch its reasoning off: the chat template has no "
        "switch for it; ask for less with reasoning_effort: low or bound it with "
        "max_reasoning_tokens of at least 3, or start the server with "
        "--compatibility-mode reasoning, which lets the model think as little as it can"
    )

"""A client learns when the server cannot do what a field asks for: a 400 with
the reason, on every API. A field no API has is ignored and named in the log."""

import http.client
import json
import threading
import typing

import pytest

from mlx_beam._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_beam._vendor.mlx_lm.tool_parsers import json_tools
from mlx_beam.api import chat, completions, messages, responses
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.engine import Engine
from mlx_beam.server import BeamServer, Served
from tests.test_api import word_tokenizer
from tests.test_harmony_without_reasoning import HARMONY
from tests.test_quantized_kv import tiny_llama
from tests.test_request_values import VALUES

CHAT, COMPLETIONS = "/v1/chat/completions", "/v1/completions"
MESSAGES, RESPONSES = "/v1/messages", "/v1/responses"
COUNT = "/v1/messages/count_tokens"

MARKS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "low", "high", "none")
LEVELS = ("moderate", "brief")
TURNS = "{% for m in messages %}{{ m.content }} {% endfor %}"
TOOLS = "{% for t in tools or [] %}{{ t | tojson }}{% endfor %}"
THINK = (
    "{{ reasoning_effort or '' }} <think>"
    "{% if enable_thinking is false %}</think>{% endif %}"
)

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
FUNCTION = {"name": "f", "description": "hi", "parameters": SCHEMA}
USER = [{"role": "user", "content": "hi"}]
BODIES = {
    CHAT: {"messages": USER, "max_tokens": 1},
    COMPLETIONS: {"prompt": "hi", "max_tokens": 1},
    MESSAGES: {"messages": USER, "max_tokens": 1},
    COUNT: {"messages": USER, "max_tokens": 1},
    RESPONSES: {"input": "hi", "max_output_tokens": 1},
}
OFFERED = {
    CHAT: [{"type": "function", "function": FUNCTION}],
    MESSAGES: [{"name": "f", "description": "hi", "input_schema": SCHEMA}],
    COUNT: [{"name": "f", "description": "hi", "input_schema": SCHEMA}],
    RESPONSES: [{"type": "function", **FUNCTION}],
}
WITH_A_TEMPLATE = [CHAT, MESSAGES, RESPONSES]


def tokenizer(template: str, parses_calls: bool = True) -> TokenizerWrapper:
    inner = word_tokenizer(MARKS + LEVELS, template)._tokenizer
    if not parses_calls:
        return TokenizerWrapper(inner)
    return TokenizerWrapper(
        inner,
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        tool_parser=json_tools.parse_tool_call,
    )


@pytest.fixture(scope="module")
def engine():
    engine = Engine(tiny_llama(), max_context=512).start()
    yield engine
    engine.stop()


@pytest.fixture
def serve(engine):
    started = []

    def start(tok) -> BeamServer:
        httpd = BeamServer(Served(engine, tok, "tiny"), "127.0.0.1", 0)
        # The time shutdown takes, once per test.
        threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
        started.append(httpd)
        return httpd

    yield start
    for httpd in started:
        httpd.shutdown()


@pytest.fixture
def server(serve):
    return serve(tokenizer(TURNS + TOOLS + THINK))


def post(server, url: str, body: dict) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    conn.request("POST", url, body=json.dumps(body).encode())
    answer = conn.getresponse()
    raw = answer.read()
    conn.close()
    if answer.getheader("Content-Type") == "text/event-stream":
        return answer.status, {}
    return answer.status, json.loads(raw)


def refusal(server, url: str, body: dict) -> str:
    status, out = post(server, url, body)
    assert status == 400, out
    return out["error"]["message"]


REFUSED = {
    CHAT: {
        "audio": {"voice": "x", "format": "wav"},
        "function_call": {"name": "f"},
        "functions": [FUNCTION],
        "modalities": ["text", "audio"],
        "moderation": {"model": "x"},
        "n": 2,
        "prediction": {"type": "content", "content": "hi"},
        "prompt_cache_options.mode": "explicit",
        "prompt_cache_options.prewarm": True,
        "service_tier": "priority",
        "store": True,
        "stream_options.include_obfuscation": True,
        "verbosity": "low",
        "web_search_options": {},
    },
    COMPLETIONS: {
        "best_of": 2,
        "n": 2,
        "stream_options.include_obfuscation": True,
        "suffix": "hi",
    },
    MESSAGES: {
        "container": "x",
        "thinking.display": "updates",
        "diagnostics": {"previous_message_id": None},
        "fallbacks": [{"model": "x"}],
        "inference_geo": "us",
        "mcp_servers": [{"url": "x"}],
        "output_config.task_budget": {"type": "tokens", "total": 9},
        "resumption": {"type": "enabled"},
        "service_tier": "priority",
        "speed": "fast",
        "thread": {"type": "create"},
    },
    RESPONSES: {
        "background": True,
        "context_management": [{"type": "compaction"}],
        "conversation": "x",
        "moderation": {"model": "x"},
        "previous_response_id": "x",
        "prompt": {"id": "x"},
        "reasoning.context": "all_turns",
        "reasoning.mode": "pro",
        "service_tier": "flex",
        "store": True,
        "stream_options.include_obfuscation": True,
        "text.verbosity": "high",
        "top_logprobs": 2,
        "truncation": "auto",
    },
}


def nested(path: str, value) -> dict:
    for name in reversed(path.split(".")):
        value = {name: value}
    return value


@pytest.mark.parametrize(
    "url, path, value",
    [(url, path, value) for url, f in REFUSED.items() for path, value in f.items()],
)
def test_a_field_the_server_cannot_serve_is_refused_with_the_reason(
    server, url, path, value
):
    message = refusal(server, url, {**BODIES[url], **nested(path, value)})
    named, _, reason = message.partition(" is not supported: ")
    assert named.split(":")[0] == path and reason


SERVED = {
    CHAT: {
        "function_call": "none",
        "functions": [],
        "metadata": {"a": "b"},
        "modalities": ["text"],
        "n": 1,
        "parallel_tool_calls": True,
        "prompt_cache_key": "x",
        "prompt_cache_options": {"mode": "implicit"},
        "prompt_cache_retention": "in_memory",
        "response_format": {"type": "text"},
        "safety_identifier": "x",
        "service_tier": "auto",
        "store": False,
        "tool_choice": "auto",
        "user": "x",
        "verbosity": "medium",
    },
    COMPLETIONS: {"best_of": 1, "n": 1, "suffix": "", "user": "x"},
    MESSAGES: {
        "cache_control": {"type": "ephemeral"},
        "context_management": {"edits": []},
        "mcp_servers": [],
        "metadata": {"user_id": "x"},
        "output_config": {"effort": "low"},
        "resumption": {"type": "disabled"},
        "service_tier": "standard_only",
        "speed": "standard",
        "thinking": {"type": "adaptive", "display": "omitted"},
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": False},
        "user_profile_id": "x",
        "workspace_id": "x",
    },
    RESPONSES: {
        "background": False,
        "include": [],
        "max_tool_calls": 3,
        "metadata": {"a": "b"},
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "prompt_cache_key": "x",
        "reasoning": {"effort": "low", "summary": "auto"},
        "service_tier": "default",
        "store": False,
        "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "tool_choice": "auto",
        "top_logprobs": 0,
        "truncation": "disabled",
    },
}


@pytest.mark.parametrize("url", SERVED)
def test_a_value_that_asks_for_what_the_server_does_is_no_error(server, url, caplog):
    tools = {"tools": OFFERED[url]} if url in OFFERED else {}
    with caplog.at_level("WARNING"):
        status, out = post(server, url, {**BODIES[url], **tools, **SERVED[url]})
        assert status == 200, out
        nulls = dict.fromkeys(SERVED[url])
        status, out = post(server, url, {**BODIES[url], **tools, **nulls})
        assert status == 200, out
    assert "is ignored" not in caplog.text


@pytest.mark.parametrize("has_tools", [False, True])
@pytest.mark.parametrize(
    "url, field",
    [
        (CHAT, {"parallel_tool_calls": False}),
        (RESPONSES, {"parallel_tool_calls": False}),
        (
            MESSAGES,
            {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
        ),
    ],
)
def test_one_call_per_turn_is_served(server, url, field, has_tools, caplog):
    tools = {"tools": OFFERED[url]} if has_tools else {}
    with caplog.at_level("WARNING"):
        status, out = post(server, url, {**BODIES[url], **field, **tools})
    assert status == 200, out
    assert not named(caplog)


@pytest.mark.parametrize("sent, told", [(False, False), (True, True), (None, True)])
def test_responses_says_whether_a_turn_has_more_than_one_call(server, sent, told):
    body = {**BODIES[RESPONSES], "parallel_tool_calls": sent}
    assert post(server, RESPONSES, body)[1]["parallel_tool_calls"] is told


def test_a_field_of_another_endpoint_that_asks_for_the_usual_is_not_named(
    server, caplog
):
    with caplog.at_level("WARNING"):
        for field in ({"n": 1}, {"store": False}, {"parallel_tool_calls": True}):
            assert post(server, MESSAGES, {**BODIES[MESSAGES], **field})[0] == 200
    assert not named(caplog)


@pytest.mark.parametrize(
    "url, field, said",
    [
        (CHAT, {"parallel_tool_calls": "no"}, "parallel_tool_calls must be true or"),
        (RESPONSES, {"parallel_tool_calls": "no"}, "parallel_tool_calls must be true"),
        (
            MESSAGES,
            {"tool_choice": {"type": "auto", "disable_parallel_tool_use": "x"}},
            "tool_choice.disable_parallel_tool_use must be true or false",
        ),
        (
            MESSAGES,
            {"output_config": {"format": "json"}},
            "output_config.format must be a JSON object",
        ),
    ],
)
def test_a_value_of_the_wrong_type_is_refused_by_its_field(server, url, field, said):
    assert refusal(server, url, {**BODIES[url], **field}).startswith(said)


@pytest.mark.parametrize("server", [{}, {"enable_thinking": False}], ids=str)
def test_a_thinking_without_a_type_leaves_the_default(server):
    """The Vercel AI SDK sends one with the binding alone."""
    tok = tokenizer(TURNS + THINK)
    defaults = RequestDefaults(chat_template_args=server)
    thinking = {"block_binding": {"prefix_mismatch_behavior": "error"}}
    want = prompt(tok, MESSAGES, defaults)
    assert prompt(tok, MESSAGES, defaults, thinking=thinking) == want
    said = "thinking.type must be enabled, adaptive or disabled"
    for wrong in ({"type": "on"}, {"budget_tokens": 5}):
        with pytest.raises(ApiError, match=said):
            prompt(tok, MESSAGES, thinking=wrong)


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
def test_the_effort_word_of_the_server_is_read_as_that_of_a_request(url):
    tok = tokenizer(TURNS + "{{ reasoning_effort or '' }} " + THINK)
    for sent, word in (("HIGH", "high"), (True, "xhigh")):
        defaults = RequestDefaults(chat_template_args={"reasoning_effort": sent})
        req = PARSERS[url](BODIES[url], "m", defaults)
        chat.build_prompt(tok, req := getattr(req, "chat", req))
        assert req.template_kwargs["reasoning_effort"] == word


def test_the_old_form_of_a_call_is_refused(server):
    call = {"name": "f", "arguments": "{}"}
    turn = {"role": "assistant", "content": None, "function_call": call}
    status, out = post(server, CHAT, {**BODIES[CHAT], "messages": [*USER, turn]})
    said = "messages[1].function_call is not supported: send tool_calls instead"
    assert (status, out["error"]["message"]) == (400, said)
    # The field of the request, as for every other error in a message.
    assert out["error"]["param"] == "messages"
    # The OpenAI SDK writes the null into a turn it sends back.
    turn = {"role": "assistant", "content": "hi", "function_call": None}
    body = {**BODIES[CHAT], "messages": [*USER, turn, *USER]}
    assert post(server, CHAT, body)[0] == 200


@pytest.mark.parametrize("url", BODIES)
def test_an_empty_list_asks_for_no_part_of_a_response(server, url, caplog):
    with caplog.at_level("WARNING"):
        assert post(server, url, {**BODIES[url], "include": []})[0] == 200
    assert named(caplog) == []


def test_an_unserved_part_of_a_response_is_refused(server):
    asked = {"include": ["reasoning.encrypted_content", "message.output_text.logprobs"]}
    message = refusal(server, RESPONSES, {**BODIES[RESPONSES], **asked})
    assert "'message.output_text.logprobs' is not supported" in message


@pytest.mark.parametrize(
    "url, option, value",
    [
        (CHAT, "defer_loading", True),
        (MESSAGES, "input_examples", [{"a": "b"}]),
        (MESSAGES, "defer_loading", True),
        (RESPONSES, "defer_loading", True),
        (RESPONSES, "output_schema", SCHEMA),
    ],
)
def test_an_option_of_a_tool_that_the_server_cannot_serve_is_refused(
    server, url, option, value
):
    tool = {**OFFERED[url][0], option: value}
    message = refusal(server, url, {**BODIES[url], "tools": [tool]})
    named, _, reason = message.partition(" is not supported: ")
    assert named.split(":")[0] == f"tools[0].{option}" and reason


@pytest.mark.parametrize("url", [CHAT, RESPONSES])
@pytest.mark.parametrize("option", ["defer_loading", "strict"])
def test_a_tool_in_the_form_of_chat_has_the_same_rules(server, url, option, caplog):
    tool = {"type": "function", "function": {**FUNCTION, option: True}}
    status, out = post(server, url, {**BODIES[url], "tools": [tool]})
    if option == "strict":
        assert status == 200
        assert '"tools[].function.strict" is ignored' in caplog.text
    else:
        assert status == 400
        said = f"tools[0].function.{option}: true is not supported: "
        assert out["error"]["message"].startswith(said)


@pytest.mark.parametrize(
    "url, field",
    [
        (CHAT, "response_format"),
        (MESSAGES, "output_config.format"),
        (MESSAGES, "output_format"),
        (RESPONSES, "text.format"),
    ],
)
def test_an_answer_held_to_a_schema_is_refused_alike(server, url, field):
    # A client looks for the field or the word structured, then asks without a schema.
    for asked in ({"type": "json_schema", "schema": SCHEMA}, {"type": "json_object"}):
        message = refusal(server, url, {**BODIES[url], **nested(field, asked)})
        assert message.startswith(f"{field} needs the 'structured' extra")
    free = nested(field, {"type": "text"})
    assert post(server, url, {**BODIES[url], **free})[0] == 200


def test_log_probabilities_of_the_prompt_are_refused(server):
    body = {**BODIES[COMPLETIONS], "echo": True}
    assert "echo with logprobs" in refusal(server, COMPLETIONS, {**body, "logprobs": 0})
    assert post(server, COMPLETIONS, body)[0] == 200


@pytest.mark.parametrize("url", [CHAT, COMPLETIONS, MESSAGES, RESPONSES])
def test_a_count_is_not_cut_to_a_whole_number(server, url):
    name = "max_output_tokens" if url == RESPONSES else "max_tokens"
    message = refusal(server, url, {**BODIES[url], name: 1.9})
    assert message == f"{name} must be a whole number"
    assert post(server, url, {**BODIES[url], name: 1.0})[0] == 200


def test_a_null_text_is_no_word():
    said = [{"type": "text", "text": None}, {"type": "thinking", "thinking": None}]
    result = {"type": "tool_result", "tool_use_id": "c", "content": said[:1]}
    body = {
        "system": said[:1],
        "messages": [
            {"role": "assistant", "content": said},
            {"role": "user", "content": [result]},
        ],
    }
    parsed = messages.parse_messages_request(body, "m").chat.messages
    assert "None" not in json.dumps(parsed) and "null" not in json.dumps(parsed)


# -- tools ------------------------------------------------------------------


TOOL_SHOWN = "{% if show_tools %}" + TOOLS + "{% endif %}"
REFUSES_A_PROBE = (
    "{% if messages | length < 3 %}{{ raise_exception('too short') }}{% endif %}"
)


def test_an_argument_of_the_template_may_be_what_shows_the_tools(serve):
    server = serve(tokenizer(TURNS + TOOL_SHOWN + THINK))
    body = {**BODIES[CHAT], "tools": OFFERED[CHAT]}
    assert "its chat template leaves them out" in refusal(server, CHAT, body)
    shown = {"chat_template_kwargs": {"show_tools": True}}
    assert post(server, CHAT, {**body, **shown})[0] == 200


@pytest.mark.parametrize("shows", [True, False])
def test_a_template_that_refuses_the_probes_proves_no_tools(serve, shows):
    template = REFUSES_A_PROBE + TURNS + (TOOLS if shows else "") + THINK
    server = serve(tokenizer(template))
    assert server.served.capabilities()["tools"] is False
    # The conversation itself decides.
    turns = [*USER, {"role": "assistant", "content": "hi"}, *USER]
    body = {**BODIES[CHAT], "messages": turns, "tools": OFFERED[CHAT]}
    if shows:
        assert post(server, CHAT, body)[0] == 200
    else:
        assert "leaves them out" in refusal(server, CHAT, body)
    assert "too short" in refusal(server, CHAT, {**body, "messages": USER})


@pytest.mark.parametrize("url", OFFERED)
@pytest.mark.parametrize(
    "template, parses", [(TURNS + THINK, True), (TURNS + TOOLS + THINK, False)]
)
def test_tools_for_a_model_that_takes_none_are_refused(serve, url, template, parses):
    server = serve(tokenizer(template, parses))
    body = {**BODIES[url], "tools": OFFERED[url]}
    assert "this model takes no tools" in refusal(server, url, body)
    none = "none" if url in (CHAT, RESPONSES) else {"type": "none"}
    assert post(server, url, {**body, "tool_choice": none})[0] == 200
    assert post(server, url, {**body, "tools": []})[0] == 200
    assert server.served.capabilities()["tools"] is False


LEAVES_OUT = {
    "an option": ("hide_tools is not defined", {"hide_tools": True}, 1),
    "a later turn": ("messages | length < 3", {}, 3),
    "an effort": ("reasoning_effort != 'low'", {"reasoning_effort": "low"}, 1),
}


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@pytest.mark.parametrize("case", LEAVES_OUT)
def test_tools_that_the_prompt_of_this_request_leaves_out_are_refused(serve, url, case):
    """The template writes them for the plainest conversation."""
    shown, kwargs, count = LEAVES_OUT[case]
    tok = tokenizer(TURNS + "{% if " + shown + " %}" + TOOLS + "{% endif %}" + THINK)
    server = serve(tok)
    assert server.served.capabilities()["tools"] is True
    offered = {**BODIES[url], "tools": OFFERED[url]}
    assert post(server, url, offered)[0] == 200
    # The conversation has the definition too, and still the model lacks the tool.
    quoted = {"role": "user", "content": json.dumps(OFFERED[CHAT])}
    turns = [quoted, {"role": "assistant", "content": "hi"}, quoted][:count]
    body = {**offered, "input" if url == RESPONSES else "messages": turns}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    message = refusal(server, url, body)
    assert "leaves the tools out of this conversation" in message
    del body["tools"]
    assert post(server, url, body)[0] == 200


def test_the_refusal_names_the_message_that_the_tools_stand_in(serve):
    """Mistral's templates write them in front of the last user message."""
    in_front = "{% if messages | selectattr('role', 'equalto', 'user') | list %}"
    server = serve(tokenizer(TURNS + in_front + TOOLS + "{% endif %}" + THINK))
    body = {**BODIES[CHAT], "tools": OFFERED[CHAT]}
    assert post(server, CHAT, body)[0] == 200
    body["messages"] = [{"role": "system", "content": "hi"}]
    assert "may need a system or a user message" in refusal(server, CHAT, body)


def test_a_template_that_leaves_out_one_of_the_tools_is_refused(serve):
    some = "{% for t in tools or [] if not t.function.hidden %}{{ t | tojson }}"
    server = serve(tokenizer(TURNS + some + "{% endfor %}" + THINK))
    one, other = OFFERED[CHAT][0], {**FUNCTION, "name": "hi", "hidden": True}
    body = {**BODIES[CHAT], "tools": [one]}
    assert post(server, CHAT, body)[0] == 200
    body["tools"] = [one, {"type": "function", "function": other}]
    assert "leaves the tools out" in refusal(server, CHAT, body)


AN_IMAGE = '{% if \'"type": "image"\' in messages | tojson %}'


@pytest.mark.parametrize(
    "front, shown",
    [
        ("", AN_IMAGE + "{% else %}" + TOOLS + "{% endif %}"),
        # As a renderer in code, which takes an image only with its pixels.
        (
            AN_IMAGE + "{{ raise_exception('text only') }}{% endif %}",
            "{% if hide_tools is not defined %}" + TOOLS + "{% endif %}",
        ),
    ],
    ids=["for an image", "by an option"],
)
def test_tools_that_a_prompt_with_an_image_leaves_out_are_refused(front, shown):
    from tests.stub_tokenizer import StubTokenizer
    from tests.test_vision_core import FakeFrontend

    tok = tokenizer(front + TURNS + shown + THINK)
    frontend = FakeFrontend(StubTokenizer())
    url = {"url": "data:image/png;base64,iVBORw0KGgo="}
    parts = [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": url}]
    body = {"messages": [{"role": "user", "content": parts}], "tools": OFFERED[CHAT]}
    if front:
        req = chat.parse_chat_request(body, "m", vision=True)
        assert chat.build_prompt(tok, req, frontend)
        body["chat_template_kwargs"] = {"hide_tools": True}
    builds = frontend.builds
    req = chat.parse_chat_request(body, "m", vision=True)
    with pytest.raises(ApiError, match="leaves the tools out") as refused:
        chat.build_prompt(tok, req, frontend)
    assert refused.value.param == "tools" and frontend.builds == builds


def test_tools_that_a_template_writes_into_the_system_message_need_one(serve):
    shown = "{% if messages[0].role == 'system' %}" + TOOLS + "{% endif %}"
    server = serve(tokenizer(TURNS + shown + THINK))
    body = {**BODIES[CHAT], "tools": OFFERED[CHAT]}
    assert "leaves the tools out of this conversation" in refusal(server, CHAT, body)
    turns = [{"role": "system", "content": "hi"}, *USER]
    assert post(server, CHAT, {**body, "messages": turns})[0] == 200
    assert server.served.capabilities()["tools"] is True


# -- the arguments of the chat template ---------------------------------------


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@pytest.mark.parametrize(
    "name, value",
    [
        ("chat_template", "{{ messages }}"),
        ("return_dict", True),
        ("add_generation_prompt", False),
        ("continue_final_message", True),
        ("tokenize", False),
        ("truncation", True),
        ("max_length", 3),
        ("padding", "max_length"),
        ("return_tensors", "np"),
        ("tokenizer_kwargs", {"return_tensors": "np"}),
        ("processor_kwargs", {"return_tensors": "np"}),
        ("sanitize_control_tokens", False),
        ("tools", [FUNCTION]),
        ("bos_token", ""),
        ("eos_token", "x"),
        ("unk_token", "x"),
        ("sep_token", "x"),
        ("pad_token", "x"),
        ("cls_token", "x"),
        ("mask_token", "x"),
        ("audio_kwargs", "x"),
        ("images_kwargs", {"do_resize": False}),
        ("videos_kwargs", {"fps": 1}),
        ("text_kwargs", {"padding": True}),
    ],
)
def test_a_setting_of_the_renderer_is_no_template_argument(server, url, name, value):
    body = {**BODIES[url], "chat_template_kwargs": {name: value}}
    message = refusal(server, url, body)
    assert message.startswith(
        f"chat_template_kwargs.{name} is a setting of the renderer"
    )


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
def test_a_special_token_of_one_tokenizer_is_no_template_argument(url):
    tok = tokenizer("{{ image_token }} " + TURNS)
    assert prompt(tok, url, chat_template_kwargs={"image_token": "hi"}) == "hi hi"
    tok._tokenizer._set_model_specific_special_tokens({"image_token": "<think>"})
    assert prompt(tok, url) == "<think> hi"
    with pytest.raises(ApiError, match="kwargs.image_token is a setting of the") as e:
        prompt(tok, url, chat_template_kwargs={"image_token": "hi"})
    assert (e.value.status, e.value.param) == (400, "chat_template_kwargs")
    assert prompt(tok, url, chat_template_kwargs={"image_token": None})


def test_a_setting_that_asks_for_what_the_server_does_is_no_error(server):
    usual = {
        "add_generation_prompt": True,
        "continue_final_message": False,
        "return_dict": False,
        "padding": False,
        "tokenizer_kwargs": {},
        "images_kwargs": {},
        "tokenize": True,
        "tools": [],
    }
    for url in WITH_A_TEMPLATE:
        body = {**BODIES[url], "chat_template_kwargs": usual}
        assert post(server, url, body)[0] == 200


def test_an_argument_a_later_renderer_adds_is_refused_too(server, monkeypatch):
    from transformers import PreTrainedTokenizerBase

    from mlx_beam.api import reasoning

    def later(self, conversation, chat_template=None, a_new_setting=False, **kwargs):
        raise AssertionError("no request reaches this renderer")

    reasoning.render_settings.cache_clear()
    monkeypatch.setattr(PreTrainedTokenizerBase, "apply_chat_template", later)
    try:
        body = {**BODIES[CHAT], "chat_template_kwargs": {"a_new_setting": True}}
        assert "chat_template_kwargs.a_new_setting is" in refusal(server, CHAT, body)
    finally:
        reasoning.render_settings.cache_clear()


def test_a_renderer_in_python_takes_its_variables_alone():
    """Whatever else its functions take changes no prompt: it is refused, or it
    is left out as a template leaves out a variable it does not read."""
    import importlib
    import inspect
    import pkgutil

    from mlx_beam._vendor.mlx_lm import chat_templates

    turns = [{"role": "system", "content": "a"}, *USER]
    # What the server itself hands to a renderer.
    own = {"messages", "tools", "add_generation_prompt", "continue_final_message"}
    renderers = 0
    for found in pkgutil.iter_modules(chat_templates.__path__):
        module = importlib.import_module(f"{chat_templates.__name__}.{found.name}")
        render = getattr(module, "apply_chat_template", None)
        if render is None:
            continue
        renderers += 1
        plain = render(turns, add_generation_prompt=True)
        functions = [f for _, f in inspect.getmembers(module, inspect.isfunction)]
        names = {n for f in functions for n in inspect.signature(f).parameters}
        for name in names - own - set(module.VARIABLES) - {"kwargs"}:
            for value in (False, "chat", [{"role": "user", "content": "INJECTED"}]):
                try:
                    got = render(turns, add_generation_prompt=True, **{name: value})
                except ValueError as e:
                    assert f"{name} is a setting of the renderer" in str(e)
                else:
                    assert got == plain, name
    assert renderers


def test_a_setting_of_a_renderer_in_python_is_a_400():
    from mlx_beam._vendor.mlx_lm.chat_templates import deepseek_v32

    inner = word_tokenizer(MARKS, TURNS)._tokenizer
    tok = TokenizerWrapper(inner, chat_template=deepseek_v32.apply_chat_template)
    assert prompt(tok, CHAT)
    for args in ({"add_default_bos_token": False}, {"context": USER}):
        said = f"^chat_template_kwargs.{[*args][0]} is a setting"
        with pytest.raises(ApiError, match=said) as refused:
            prompt(tok, CHAT, chat_template_kwargs=args)
        assert refused.value.status == 400
    assert prompt(tok, CHAT, chat_template_kwargs={"drop_thinking": False})


def test_the_wrapper_refuses_an_output_it_does_not_give():
    from mlx_beam._vendor.mlx_lm.chat_templates import deepseek_v32

    inner = word_tokenizer(MARKS, TURNS)._tokenizer
    renderer = deepseek_v32.apply_chat_template
    python = TokenizerWrapper(inner, chat_template=renderer)
    for tok in (TokenizerWrapper(inner), python):
        ids = tok.apply_chat_template(USER, return_dict=False)
        assert ids == tok.apply_chat_template(USER) and isinstance(ids, list)
        with pytest.raises(ValueError, match="return_dict"):
            tok.apply_chat_template(USER, return_dict=True)


PARSERS = {
    CHAT: chat.parse_chat_request,
    MESSAGES: messages.parse_messages_request,
    RESPONSES: responses.parse_responses_request,
}


def prompt(tok, url: str, defaults: RequestDefaults | None = None, **fields) -> str:
    req = PARSERS[url]({**BODIES[url], **fields}, "m", defaults or RequestDefaults())
    return tok.decode(chat.build_prompt(tok, getattr(req, "chat", req)))


OFF = [
    {"enable_thinking": False},
    {"enable_thinking": "false"},
    {"enable_thinking": "no"},
    {"enable_thinking": 0},
    {"thinking": False},
    {"reasoning_effort": "none"},
    {"reasoning_effort": "off"},
]


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@pytest.mark.parametrize("args", OFF, ids=str)
def test_a_thinking_switch_acts_among_the_template_arguments_as_a_field(url, args):
    tok = tokenizer(TURNS + THINK)
    off = prompt(tok, CHAT, enable_thinking=False)
    assert "</think>" in off and "</think>" not in prompt(tok, CHAT)
    assert prompt(tok, url, chat_template_kwargs=args) == off
    server = RequestDefaults(chat_template_args=args)
    assert prompt(tok, url, server) == off
    # The request's own word goes before the server's.
    on = {"chat_template_kwargs": {"enable_thinking": "true"}}
    assert prompt(tok, url, server, **on) == prompt(tok, CHAT)


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@pytest.mark.parametrize("args", OFF, ids=str)
def test_a_model_without_a_switch_refuses_off_among_the_template_arguments(url, args):
    with pytest.raises(ApiError, match="cannot switch its reasoning off"):
        prompt(HARMONY, url, chat_template_kwargs=args)


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
def test_an_effort_word_acts_among_the_template_arguments_as_a_field(url):
    tok = tokenizer(TURNS + THINK)
    high = prompt(tok, CHAT, reasoning_effort="high")
    assert "high" in high
    assert prompt(tok, url, chat_template_kwargs={"reasoning_effort": "HIGH"}) == high
    # A word asks for thinking, which lifts a server default.
    off = RequestDefaults(chat_template_args={"enable_thinking": False})
    asked = {"chat_template_kwargs": {"reasoning_effort": "high"}}
    assert prompt(tok, url, off, **asked) == high
    if url == MESSAGES:
        # Its own field goes before both, and the effort beside it stands back.
        asked["output_config"] = {"effort": "low"}
        assert prompt(tok, url, off, **asked) == high
        asked["thinking"] = {"type": "disabled"}
        without = prompt(tok, CHAT, enable_thinking=False)
        assert prompt(tok, url, **asked) == prompt(tok, url, off, **asked) == without


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@pytest.mark.parametrize(
    "args, said",
    [
        ({"enable_thinking": "maybe"}, "chat_template_kwargs.enable_thinking must be"),
        (
            {"reasoning_effort": "banana"},
            "unknown chat_template_kwargs.reasoning_effort 'banana'",
        ),
        ({"enable_thinking": True, "thinking": False}, "contradict each other"),
        ({"documents": "x"}, "chat_template_kwargs.documents must be a list of"),
        ({"documents": ["x"]}, "chat_template_kwargs.documents must be a list of"),
    ],
)
def test_a_template_argument_that_cannot_be_read_is_refused(server, url, args, said):
    body = {**BODIES[url], "chat_template_kwargs": args}
    assert said in refusal(server, url, body)


def test_the_effort_of_messages_reaches_the_template():
    tok = tokenizer(TURNS + THINK)
    high = prompt(tok, CHAT, reasoning_effort="high")
    effort = {"output_config": {"effort": "high"}}
    assert prompt(tok, MESSAGES, **effort) == high
    thinking = {"type": "adaptive"}
    assert prompt(tok, MESSAGES, thinking=thinking, **effort) == high
    # Without reasoning there is nothing the word could steer.
    off = prompt(tok, MESSAGES, thinking={"type": "disabled"}, **effort)
    assert off == prompt(tok, CHAT, enable_thinking=False)
    with pytest.raises(ApiError, match="unknown output_config.effort 'banana'"):
        prompt(tok, MESSAGES, output_config={"effort": "banana"})


@pytest.mark.parametrize("server", [{}, *OFF[:1], *OFF[-2:]], ids=str)
@pytest.mark.parametrize(
    "thinking, thinks",
    [
        (None, None),
        ({"type": "disabled"}, False),
        ({"type": "adaptive"}, True),
        ({"type": "enabled", "budget_tokens": 5}, True),
    ],
    ids=str,
)
def test_on_messages_thinking_says_whether_and_the_effort_how_much(
    server, thinking, thinks
):
    tok = tokenizer(TURNS + THINK)
    body = {**BODIES[MESSAGES], "output_config": {"effort": "high"}}
    body["thinking"] = thinking
    defaults = RequestDefaults(chat_template_args=server, max_reasoning_tokens=0)
    req = messages.parse_messages_request(body, "m", defaults).chat
    assert req.thinking_requested is thinks
    if thinks is None:
        # Nothing asked for: the server decides, or else the template.
        thinks = not server
    want = {"reasoning_effort": "high"} if thinks else {"enable_thinking": False}
    assert tok.decode(chat.build_prompt(tok, req)) == prompt(tok, CHAT, **want)
    # Nor does the word lift a budget of zero.
    if req.thinking_requested is None:
        req = messages.parse_messages_request(body, "m", defaults).chat
        generation = chat.to_generation_request(tok, req, defaults, 512)
        assert "</think>" in tok.decode(generation.tokens)


CHECKED = (
    "{% if reasoning_effort is defined and reasoning_effort not in "
    "['low', 'moderate', 'brief'] %}{{ raise_exception('no such level') }}{% endif %}"
)


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@pytest.mark.parametrize("word", LEVELS)
def test_a_level_that_only_the_template_knows_is_taken(url, word):
    # "brief" is no word any other template is known to have.
    knows, any_word = tokenizer(TURNS + CHECKED + THINK), tokenizer(TURNS + THINK)
    fields = [{"chat_template_kwargs": {"reasoning_effort": word}}]
    fields.append(
        {"output_config": {"effort": word}}
        if url == MESSAGES
        else {"reasoning": {"effort": word}}
    )
    for asked in fields:
        assert f"hi {word} <think>" in prompt(knows, url, **asked)
        # A template that checks no word does not know this one.
        with pytest.raises(ApiError, match=f"^unknown .*effort '{word}'"):
            prompt(any_word, url, **asked)
    server = RequestDefaults(chat_template_args={"reasoning_effort": word})
    assert f"hi {word} <think>" in prompt(knows, url, server)
    with pytest.raises(ApiError, match="^unknown .*effort 'banana'"):
        prompt(knows, url, chat_template_kwargs={"reasoning_effort": "banana"})
    # A word that another one replaces is judged too.
    both = {"reasoning_effort": word}
    if url != MESSAGES:
        assert prompt(knows, url, **both, chat_template_kwargs=both)
        with pytest.raises(ApiError, match="^unknown reason.*effort 'banana'"):
            both["reasoning_effort"] = "low"
            wrong = {"reasoning_effort": "banana"}
            prompt(knows, url, **wrong, chat_template_kwargs=both)


def test_a_word_a_template_refuses_in_its_own_words_finds_the_next_level():
    check = "{% if reasoning_effort not in ['low', 'high'] %}"
    check += "{{ raise_exception('no such level') }}{% endif %}"
    tok = tokenizer(TURNS + check + THINK)
    high = prompt(tok, CHAT, reasoning_effort="high")
    for word in ("medium", "max"):
        assert prompt(tok, CHAT, NEAREST, reasoning_effort=word) == high
        among = {"chat_template_kwargs": {"reasoning_effort": word}}
        assert prompt(tok, CHAT, NEAREST, **among) == high


NEAREST = RequestDefaults(compatibility_mode="reasoning")
PICKY = (
    "{% if tools and reasoning_effort in ['low', 'medium', 'moderate'] %}"
    "{{ raise_exception('no such reasoning effort') }}{% endif %}"
)


def test_a_word_that_a_template_refuses_only_beside_tools_finds_the_next_level():
    """The levels are read without tools, so the prompt itself is tried again."""
    tok, offered = tokenizer(TURNS + TOOLS + PICKY + THINK), OFFERED[CHAT]
    assert " low <think>" in prompt(tok, CHAT, reasoning_effort="low")
    asked = {"tools": offered, "reasoning_effort": "low"}
    req = chat.parse_chat_request({**BODIES[CHAT], **asked}, "m", NEAREST)
    ids = chat.build_prompt(tok, req)
    # The ones above go before the ones below.
    assert req.template_kwargs["reasoning_effort"] == "high"
    assert req.adjusted == {"reasoning_effort": "high"}
    with pytest.raises(
        ApiError, match="^reasoning_effort: the chat template refuses low"
    ):
        prompt(tok, CHAT, **asked)
    high = {"tools": offered, "reasoning_effort": "high"}
    assert tok.decode(ids) == prompt(tok, CHAT, **high)
    # The level that renders has to show the tools too.
    shown = "{% if reasoning_effort != 'high' %}" + TOOLS + "{% endif %}"
    with pytest.raises(ApiError, match="leaves the tools out"):
        prompt(tokenizer(TURNS + shown + PICKY + THINK), CHAT, NEAREST, **asked)


def test_a_switch_reaches_an_image_prompt_under_both_names():
    from tests.stub_tokenizer import StubTokenizer
    from tests.test_vision_core import FakeFrontend

    tok = StubTokenizer()
    front = FakeFrontend(tok)
    seen, build = [], front.build

    def spy(turns, images, template_kwargs, max_image_tokens=None):
        seen.append(template_kwargs)
        return build(turns, images, template_kwargs, max_image_tokens)

    front.build = spy
    url = {"url": "data:image/png;base64,iVBORw0KGgo="}
    turn = {"role": "user", "content": [{"type": "image_url", "image_url": url}]}
    server = RequestDefaults(chat_template_args={"thinking": True})
    body = {"messages": [turn], "max_tokens": 1, "enable_thinking": False}
    req = chat.parse_chat_request(body, "m", server, vision=True)
    chat.build_prompt(tok, req, front)
    assert seen[-1]["thinking"] is seen[-1]["enable_thinking"] is False


# -- the log ------------------------------------------------------------------


def named(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "is ignored" in r.getMessage()]


@pytest.mark.parametrize("url", BODIES)
def test_a_field_no_api_has_is_ignored_and_named_once(server, url, caplog):
    body = {**BODIES[url], "made_up": 1, "line\nbreak": 1}
    with caplog.at_level("WARNING"):
        for _ in range(3):
            status, out = post(server, url, body)
            assert status == 200, out
    said = named(caplog)
    assert len(said) == 2
    assert '"made_up" is ignored: it is unknown' in said[0]
    assert '"line\\nbreak"' in said[1] and "\n" not in said[1]


def test_a_client_cannot_fill_the_log_with_names(server, caplog):
    many = {f"made_up_{i}": 1 for i in range(5000)}
    with caplog.at_level("WARNING"):
        post(server, CHAT, {**BODIES[CHAT], "x" * 100_000: 1})
        for _ in range(2):
            assert post(server, CHAT, {**BODIES[CHAT], **many})[0] == 200
        said = named(caplog)
        assert len(said) == 100 and max(map(len, said)) < 200
        caplog.clear()
        # What the server knows is still named, each field once.
        strict = {**FUNCTION, "strict": True}
        known = {"tools": [{"type": "function", "function": strict}]}
        known["stop_sequences"] = ["x"]
        for _ in range(2):
            assert post(server, CHAT, {**BODIES[CHAT], **many, **known})[0] == 200
    assert [line.split('"')[1] for line in named(caplog)] == [
        "tools[].function.strict",
        "stop_sequences",
    ]


def test_the_log_says_once_that_it_names_no_more(server, caplog):
    many = {f"made_up_{i}": 1 for i in range(300)}
    with caplog.at_level("WARNING"):
        for _ in range(2):
            assert post(server, CHAT, {**BODIES[CHAT], **many})[0] == 200
    assert len([r for r in caplog.records if "names no more" in r.getMessage()]) == 1


def test_a_field_of_a_text_part_that_changes_nothing_is_named(server, caplog):
    hints = {"cache_control": {"type": "ephemeral"}, "prompt_cache_breakpoint": True}
    part = {"type": "text", "text": "hi", **hints, "made_up": 1}
    body = {**BODIES[CHAT], "messages": [{"role": "user", "content": [part]}]}
    with caplog.at_level("WARNING"):
        assert post(server, CHAT, body)[0] == 200
    [line] = named(caplog)
    assert '"messages[].content[].made_up" is ignored: it is unknown' in line


@pytest.mark.parametrize("url", [CHAT, RESPONSES])
def test_a_term_for_the_prompt_cache_is_served_and_named(server, url, caplog):
    asked = {"prompt_cache_retention": "24h", "prompt_cache_options": {"ttl": "30m"}}
    with caplog.at_level("WARNING"):
        assert post(server, url, {**BODIES[url], **asked})[0] == 200
    said = named(caplog)
    assert len(said) == 2
    assert all("keeps an entry until it needs the room" in line for line in said)


# The tiny model then writes nothing but "hi".
SAYS_HI = {"max_tokens": 6, "logit_bias": {"6": 100}}
OPENS_THINKING = "{% if add_generation_prompt %}" + THINK + "{% endif %}"


def test_the_log_says_that_no_summary_of_the_thinking_is_sent(serve, caplog):
    server = serve(tokenizer(TURNS + OPENS_THINKING))
    for display, lines in (("omitted", 0), ("summarized", 1)):
        thinking = {"type": "adaptive", "display": display}
        with caplog.at_level("WARNING"):
            for _ in range(2):
                body = {**BODIES[MESSAGES], **SAYS_HI, "thinking": thinking}
                status, out = post(server, MESSAGES, body)
                assert status == 200, out
        assert len(named(caplog)) == lines
    [block] = out["content"]
    assert block["type"] == "thinking" and block["thinking"].split() == ["hi"] * 6
    assert "the server sends the reasoning as the model wrote it" in named(caplog)[0]


@pytest.mark.parametrize("stream", [False, True])
def test_an_omitted_thinking_never_stands_in_the_text(engine, stream):
    """The server can leave the reasoning in the text of its answers."""
    tok = tokenizer(TURNS + OPENS_THINKING)
    served = Served(engine, tok, "tiny", reasoning_field="none")
    httpd = BeamServer(served, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    try:
        for display, kinds in (("omitted", {"thinking"}), ("summarized", {"text"})):
            thinking = {"type": "adaptive", "display": display}
            body = {**BODIES[MESSAGES], **SAYS_HI, "thinking": thinking}
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port)
            asked = json.dumps({**body, "stream": stream})
            conn.request("POST", MESSAGES, body=asked.encode())
            raw = conn.getresponse().read().decode()
            conn.close()
            if stream:
                events = [
                    json.loads(line[6:])
                    for line in raw.splitlines()
                    if line.startswith("data: ")
                ]
                starts = [e for e in events if e["type"] == "content_block_start"]
                blocks = [e["content_block"] for e in starts]
                texts = [e["delta"] for e in events if "delta" in e]
                words = "".join(d.get("thinking", "") for d in texts)
            else:
                blocks = json.loads(raw)["content"]
                words = "".join(b.get("thinking", "") for b in blocks)
            assert {b["type"] for b in blocks} == kinds
            assert not words
    finally:
        httpd.shutdown()


def test_an_option_nobody_reads_is_named_by_its_path(server, caplog):
    with caplog.at_level("WARNING"):
        body = {**BODIES[CHAT], "reasoning": {"enabled": True, "effort": "low"}}
        assert post(server, CHAT, body)[0] == 200
    assert ['"reasoning.enabled"' in said for said in named(caplog)] == [True]


ELSEWHERE = [
    (COMPLETIONS, "max_completion_tokens", 5, "calls it max_tokens"),
    (COMPLETIONS, "reasoning_effort", "low", "does not have it"),
    (MESSAGES, "stop", "x", "calls it stop_sequences"),
    (MESSAGES, "enable_thinking", False, "calls it thinking.type"),
    (MESSAGES, "max_reasoning_tokens", 5, "calls it thinking.budget_tokens"),
    (MESSAGES, "n", 2, "does not have it"),
    (MESSAGES, "best_of", 2, "does not have it"),
    (MESSAGES, "parallel_tool_calls", False, "disable_parallel_tool_use"),
    (RESPONSES, "max_tokens", 5, "calls it max_output_tokens"),
    (RESPONSES, "stop", "x", "does not have it"),
    (RESPONSES, "response_format", {"type": "json_object"}, "calls it text.format"),
    (CHAT, "stop_sequences", ["x"], "calls it stop"),
    (RESPONSES, "thinking", {"type": "enabled"}, "calls it reasoning.effort"),
]


@pytest.mark.parametrize("url, field, value, said", ELSEWHERE)
def test_a_field_of_another_endpoint_is_served_and_named_with_its_place(
    server, url, field, value, said, caplog
):
    with caplog.at_level("WARNING"):
        for sent in (value, value, None):
            assert post(server, url, {**BODIES[url], field: sent})[0] == 200
    [line] = named(caplog)
    assert line.startswith(f'{url}: request field "{field}" is ignored: this endpoint')
    assert said in line


def test_a_field_is_named_on_each_endpoint_that_has_another_name_for_it(server, caplog):
    with caplog.at_level("WARNING"):
        for url in (MESSAGES, RESPONSES):
            body = {**BODIES[url], "max_completion_tokens": 5, "made_up": 1}
            assert post(server, url, body)[0] == 200
    assert len([s for s in named(caplog) if "max_completion_tokens" in s]) == 2
    assert len([s for s in named(caplog) if "made_up" in s]) == 1


@pytest.mark.parametrize("detail, lines", [("low", 1), ("high", 1), ("auto", 0)])
def test_the_detail_of_an_image_is_named_in_the_log(detail, lines, caplog):
    from mlx_beam.api import fields

    data = "data:image/png;base64,iVBORw0KGgo="
    part = {"type": "image_url", "image_url": {"url": data, "detail": detail}}
    item = {"type": "input_image", "image_url": data, "detail": detail}
    output = {"type": "function_call_output", "call_id": "c", "output": [item]}
    for body, table in (
        ({"messages": [{"role": "user", "content": [part]}]}, fields.CHAT),
        ({"input": [{"role": "user", "content": [item]}]}, fields.RESPONSES),
        ({"input": [output]}, fields.RESPONSES),
    ):
        noted = list(fields.ignored_fields(body, table))
        assert len(noted) == lines
        assert all(path.endswith(".detail") for path, _ in noted)


@pytest.mark.parametrize("summary", ["concise", "detailed"])
def test_a_summary_of_the_reasoning_is_the_reasoning_itself(server, summary, caplog):
    body = {**BODIES[RESPONSES], "reasoning": {"summary": summary}}
    with caplog.at_level("WARNING"):
        assert post(server, RESPONSES, body)[0] == 200
    [line] = named(caplog)
    assert '"reasoning.summary" is ignored: the summary is the whole reasoning' in line


def noted(url: str, field: str, value, *path) -> list[str]:
    """The paths the log names for `field` of an entry of the conversation; `path`
    leads from the entry to where the field stands."""
    from mlx_beam.api import fields

    entry = {field: value}
    for name in reversed(path):
        entry = {name: [entry]}
    table, where = {
        MESSAGES: (fields.MESSAGES, "messages"),
        RESPONSES: (fields.RESPONSES, "input"),
    }[url]
    return [name for name, _ in fields.ignored_fields({where: [entry]}, table)]


SEALED = "beam-text:aGk="


@pytest.mark.parametrize(
    "field, value, usual",
    [
        ("citations", [{"type": "char_location"}], []),
        ("caller", {"type": "code_execution_20260120"}, {"type": "direct"}),
        ("toolset_name", "x", None),
        ("status", "failed", "completed"),
        ("is_error", True, False),
        ("transformations", {"oversized_image": "error"}, {}),
        ("data", "x", None),
        ("signature", "x", ""),
        ("signature", "x", SEALED),
        ("made_up", 1, None),
    ],
)
def test_a_field_of_a_block_that_changes_nothing_is_named(field, value, usual):
    said = [f"messages[].content[].{field}"]
    assert noted(MESSAGES, field, value, "content") == said
    # An unknown one is named with any value.
    left = said if field == "made_up" else []
    assert noted(MESSAGES, field, usual, "content") == left


@pytest.mark.parametrize(
    "path, field, value, usual",
    [
        (["content"], "annotations", [{"type": "url_citation"}], []),
        (["content"], "logprobs", [{"token": "x"}], []),
        (["output"], "file_id", "x", None),
        ([], "async", True, False),
        ([], "caller", {"type": "program"}, {"type": "direct"}),
        ([], "encrypted_content", "x", None),
        ([], "phase", "commentary", None),
    ],
)
def test_a_field_of_an_item_that_changes_nothing_is_named(path, field, value, usual):
    said = ".".join(["input[]", *(f"{name}[]" for name in path), field])
    assert noted(RESPONSES, field, value, *path) == [said]
    assert noted(RESPONSES, field, usual, *path) == []


EMPTY = [{}, {"content": []}, {"content": [{"type": "reasoning_text", "text": ""}]}]


@pytest.mark.parametrize("empty", EMPTY, ids=str)
def test_a_reasoning_item_without_a_text_is_named(server, empty, caplog):
    from mlx_beam.api import fields

    item = {"type": "reasoning", "id": "x", "summary": [], **empty}
    answer = {"role": "assistant", "content": "hi"}
    body = {**BODIES[RESPONSES], "input": [*USER, item, answer, *USER]}
    assert post(server, RESPONSES, body)[0] == 200
    said = "\n".join(named(caplog))
    assert '"input[]" is ignored: a reasoning item without a text' in said
    # With a text it is read, and a sealed one is named by its field.
    read = {"content": [{"type": "reasoning_text", "text": "hi"}]}
    sealed = {"encrypted_content": "x"}
    summary = {"summary": [{"type": "summary_text", "text": "hi"}]}
    for held, names in (
        (read, []),
        (summary, []),
        (sealed, ["input[].encrypted_content"]),
        ({"encrypted_content": SEALED}, []),
        ({"encrypted_content": SEALED, **summary}, []),
        ({**read, **summary}, ["input[].summary"]),
    ):
        body["input"][1] = {**item, **held}
        ignored = fields.ignored_fields(body, fields.RESPONSES)
        assert [name for name, _ in ignored] == names


def test_the_reasoning_of_another_server_is_served_and_named(server, caplog):
    turns = [
        {"type": "thinking", "thinking": "", "signature": "x"},
        {"type": "redacted_thinking", "data": "x"},
        {"type": "text", "text": "hi"},
    ]
    chat = [*USER, {"role": "assistant", "content": turns}, *USER]
    item = {"type": "reasoning", "id": "x", "encrypted_content": "x"}
    item["summary"] = [{"type": "summary_text", "text": "hi"}]
    answer = {"role": "assistant", "content": "hi"}
    items = {"input": [*USER, item, answer, *USER]}
    with caplog.at_level("WARNING"):
        for _ in range(2):
            body = {**BODIES[MESSAGES], "messages": chat}
            assert post(server, MESSAGES, body)[0] == 200
            assert post(server, RESPONSES, {**BODIES[RESPONSES], **items})[0] == 200
    said = [line.split('"')[1] for line in named(caplog)]
    assert said == [
        "messages[].content[].signature",
        "messages[].content[].data",
        "input[].summary",
        "input[].encrypted_content",
    ]


def test_a_context_edit_that_takes_nothing_out_is_served(server, caplog):
    kept = [{"type": "clear_thinking_20251015", "keep": keep} for keep in ("all",)]
    kept.append({"type": "clear_thinking_20251015", "keep": {"type": "all"}})
    with caplog.at_level("WARNING"):
        for edit in kept:
            body = {**BODIES[MESSAGES], "context_management": {"edits": [edit]}}
            assert post(server, MESSAGES, body)[0] == 200
    [line] = named(caplog)
    assert "the chat template may leave out the reasoning of earlier turns" in line
    for edit in (
        {"type": "clear_thinking_20251015"},
        {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns"}},
        {"type": "clear_tool_uses_20250919", "keep": "all"},
        {"type": "compact_20260112"},
    ):
        body = {**BODIES[MESSAGES], "context_management": {"edits": [edit]}}
        assert "never shortens the input" in refusal(server, MESSAGES, body)


# -- what clients send on their own ---------------------------------------------


def test_the_fields_a_coding_agent_sends_on_its_own_are_served(server, caplog):
    cached = {"cache_control": {"type": "ephemeral"}}
    calls = [{"type": "tool_use", "id": "c", "name": "f", "input": {}}]
    failed = [{"type": "tool_result", "tool_use_id": "c", "is_error": True}]
    body = {
        "max_tokens": 1,
        "stream": True,
        "metadata": {"user_id": "x"},
        "system": [{"type": "text", "text": "hi", **cached}],
        "thinking": {"type": "adaptive", "display": "omitted"},
        "output_config": {"effort": "high"},
        "tools": OFFERED[MESSAGES],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi", **cached}]},
            {"role": "assistant", "content": calls},
            {"role": "user", "content": failed},
        ],
    }
    with caplog.at_level("WARNING"):
        for _ in range(2):
            assert post(server, MESSAGES, body)[0] == 200
    [said] = named(caplog)
    assert '"messages[].content[].is_error" is ignored: the model reads' in said


def test_what_an_sdk_sets_on_a_stream_with_tools_is_served(server, caplog):
    """The Vercel AI SDK sets both on its own and stops at a 400."""
    tool = {**OFFERED[MESSAGES][0], "eager_input_streaming": True}
    binding = {"prefix_mismatch_behavior": "error"}
    asked = {
        "stream": True,
        "tools": [tool],
        "thinking": {"type": "adaptive", "block_binding": binding},
    }
    with caplog.at_level("WARNING"):
        for _ in range(2):
            assert post(server, MESSAGES, {**BODIES[MESSAGES], **asked})[0] == 200
    said = [line.split('"')[1] for line in named(caplog)]
    assert said == ["tools[].eager_input_streaming", "thinking.block_binding"]


@pytest.mark.parametrize("url", [CHAT, MESSAGES, RESPONSES])
def test_a_strict_tool_is_served_and_named_once(server, url, caplog):
    tool = json.loads(json.dumps(OFFERED[url][0]))
    (tool["function"] if url == CHAT else tool)["strict"] = True
    with caplog.at_level("WARNING"):
        for _ in range(2):
            body = {**BODIES[url], "tools": [tool, tool]}
            assert post(server, url, body)[0] == 200
    [said] = named(caplog)
    assert "a call is checked for the types and the required fields" in said


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("url", [CHAT, RESPONSES])
def test_responses_say_that_the_usage_has_the_reasoning(server, url, stream):
    """Codex adds its own estimate of the reasoning in the history elsewise."""
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    conn.request("POST", url, body=json.dumps({**BODIES[url], "stream": stream}))
    answer = conn.getresponse()
    answer.read()
    conn.close()
    said = answer.getheader("x-reasoning-included")
    assert (answer.status, said) == (200, "true" if url == RESPONSES else None)


def test_the_fields_an_agent_sends_to_responses_are_served(server, caplog):
    body = {
        "model": "tiny",
        "instructions": "hi",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": 1,
        "parallel_tool_calls": True,
        "prompt_cache_key": "x",
        "reasoning": {"effort": "medium", "summary": "auto"},
        "store": False,
        "tool_choice": "auto",
        "tools": [{**OFFERED[RESPONSES][0], "strict": False}],
    }
    with caplog.at_level("WARNING"):
        for _ in range(2):
            status, out = post(server, RESPONSES, body)
            assert status == 200, out
    assert named(caplog) == []


def test_a_reference_to_an_earlier_answer_is_refused_with_what_to_do(server):
    """The Vercel AI SDK sends one for each earlier text and reasoning, unless
    `store` is false."""
    status, first = post(server, RESPONSES, {**BODIES[RESPONSES], **SAYS_HI})
    [item] = first["output"]
    turns = [*USER, {"type": "item_reference", "id": item["id"]}, *USER]
    status, out = post(server, RESPONSES, {**BODIES[RESPONSES], "input": turns})
    assert (status, out["error"]["param"]) == (400, "input")
    assert out["error"]["message"] == (
        "input[1]: item_reference is not supported: this server keeps no state; send "
        "store: false, and a client that sends references sends the items themselves"
    )
    # What it sends then.
    kept = [*USER, {"role": "assistant", "content": "hi"}, *USER]
    body = {**BODIES[RESPONSES], "input": kept, "store": False}
    assert post(server, RESPONSES, body)[0] == 200


def test_the_calls_of_the_openai_sdk_pass(server, caplog):
    import openai
    from pydantic import BaseModel

    class f(BaseModel):
        a: str

    url = f"http://127.0.0.1:{server.server_port}/v1"
    client = openai.OpenAI(base_url=url, api_key="x", max_retries=0)
    tools = [openai.pydantic_function_tool(f)]
    asked = {"model": "tiny", "messages": USER, "max_tokens": 1}
    with caplog.at_level("WARNING"):
        client.chat.completions.create(**asked)
        list(client.chat.completions.create(**asked, stream=True))
        with client.chat.completions.stream(**asked) as stream:
            stream.until_done()
        client.completions.create(model="tiny", prompt="hi", max_tokens=1)
        client.responses.create(model="tiny", input="hi", max_output_tokens=1)
        with client.responses.stream(
            model="tiny", input="hi", max_output_tokens=1
        ) as stream:
            stream.until_done()
        assert not named(caplog)
        # The helper makes the tool strict.
        client.chat.completions.create(**asked, tools=tools)
    assert ['"tools[].function.strict"' in said for said in named(caplog)] == [True]


# -- the tables ---------------------------------------------------------------


def test_every_parameter_of_the_openai_sdk_has_a_rule():
    from openai.types import completion_create_params
    from openai.types.chat import completion_create_params as chat_params
    from openai.types.responses import response_create_params

    from mlx_beam.api import fields

    for params, table in (
        (chat_params.CompletionCreateParamsStreaming, fields.CHAT),
        (completion_create_params.CompletionCreateParamsStreaming, fields.COMPLETIONS),
        (response_create_params.ResponseCreateParamsStreaming, fields.RESPONSES),
    ):
        for name in typing.get_type_hints(params):
            assert name in table
            assert "this endpoint" not in getattr(table[name], "why", "")


def test_every_field_of_an_item_of_the_openai_sdk_has_a_rule():
    from openai.types import responses as items
    from openai.types.responses import response_input_item_param as inputs

    from mlx_beam.api import fields

    item = fields.RESPONSES["input"][0]
    for params, table in (
        (inputs.Message, item),
        (inputs.FunctionCallOutput, item),
        (items.EasyInputMessageParam, item),
        (items.ResponseOutputMessageParam, item),
        (items.ResponseFunctionToolCallParam, item),
        (items.ResponseReasoningItemParam, item),
        (items.ResponseInputTextParam, item["content"][0]),
        (items.ResponseInputImageParam, item["content"][0]),
        (items.ResponseOutputTextParam, item["content"][0]),
    ):
        assert typing.get_type_hints(params).keys() - table.keys() == set()


# The parameters of the Messages API, its beta ones included, as Anthropic's API
# reference and the types of its SDK list them (2026-12-24); no SDK is installed.
ANTHROPIC = {
    "": """max_tokens messages model billing_policy cache_control compaction container
    context_management diagnostics fallback_credit_token fallbacks inference_geo
    mcp_servers metadata output_config output_format resumption
    server_timeout_minutes service_tier speed stop_sequences stream system
    temperature thinking thread tool_choice tools top_k top_p user_profile_id
    workspace_id""",
    "output_config": "effort format task_budget",
    "thinking": "type budget_tokens display block_binding",
    "tool_choice": "type name disable_parallel_tool_use",
    "tools": """type name description input_schema cache_control allowed_callers
    defer_loading eager_input_streaming input_examples strict""",
    "system": "type text cache_control citations",
}
# The fields of the content blocks that the server takes, from the same reference.
BLOCKS = {
    "text": "text cache_control citations",
    "image": "source cache_control transformations",
    "thinking": "thinking signature",
    "redacted_thinking": "data",
    "tool_use": "id input name cache_control caller toolset_name",
    "tool_result": """tool_use_id cache_control content is_error status
    toolset_name""",
}


@pytest.mark.parametrize("part", ANTHROPIC)
def test_every_parameter_of_the_anthropic_api_has_a_rule(part):
    from mlx_beam.api import fields

    table = fields.MESSAGES[part] if part else fields.MESSAGES
    table = table[0] if isinstance(table, list) else table
    assert set(ANTHROPIC[part].split()) - table.keys() == set()
    if not part:
        # A rule of its own, not the one for the fields of another endpoint.
        for name in ANTHROPIC[part].split():
            assert "this endpoint" not in getattr(table[name], "why", "")


@pytest.mark.parametrize("kind", BLOCKS)
def test_every_field_of_a_block_of_the_anthropic_api_has_a_rule(kind):
    from mlx_beam.api import fields

    [block] = fields.MESSAGES["messages"][0]["content"]
    names = {"type", *BLOCKS[kind].split()}
    assert names - block.keys() == set()
    if kind in ("text", "image"):
        assert names - block["content"][0].keys() == set()


def paths(table: dict, prefix: tuple = ()):
    for name, rule in table.items():
        if name == "*":
            continue
        yield (*prefix, name)
        if isinstance(rule, list):
            yield from paths(rule[0], (*prefix, name, None))
            for kind, own in rule[1].items() if len(rule) > 1 else ():
                yield from paths(own, (*prefix, name, {"type": kind}))
        elif isinstance(rule, dict):
            yield from paths(rule, (*prefix, name))


def test_no_value_of_a_field_in_the_tables_is_the_servers_error():
    from mlx_beam.api import fields

    for url, parse, table in (
        (CHAT, chat.parse_chat_request, fields.CHAT),
        (COMPLETIONS, completions.parse_completion_request, fields.COMPLETIONS),
        (MESSAGES, messages.parse_messages_request, fields.MESSAGES),
        (RESPONSES, responses.parse_responses_request, fields.RESPONSES),
    ):
        for path in paths(table):
            for value in VALUES.values():
                body = value
                for name in reversed(path[1:]):
                    if isinstance(name, str):
                        body = {name: body}
                    else:  # the type of the object in a list
                        body = [{**name, **body} if name else body]
                body = {**BODIES[url], path[0]: body}
                try:
                    parse(body, "tiny")
                except ApiError as e:
                    assert e.status == 400 and len(e.message) < 1100
                else:
                    for name, why in fields.ignored_fields(body, table):
                        assert name and why


def test_no_field_a_parser_reads_is_called_unknown():
    from mlx_beam.api import fields

    class Watched(dict):
        asked: set = set()

        def get(self, key, default=None):
            self.asked.add(key)
            return super().get(key, default)

    for url, parse, table in (
        (CHAT, chat.parse_chat_request, fields.CHAT),
        (COMPLETIONS, completions.parse_completion_request, fields.COMPLETIONS),
        (MESSAGES, messages.parse_messages_request, fields.MESSAGES),
        (RESPONSES, responses.parse_responses_request, fields.RESPONSES),
    ):
        Watched.asked = set()
        parse(Watched(BODIES[url]), "tiny")
        assert Watched.asked - table.keys() == set()

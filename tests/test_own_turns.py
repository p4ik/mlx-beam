"""What the server sent out comes back as the turn the model wrote: the prompt of
the next step begins with the prompt of this one and the model's own output."""

import importlib
import json
import logging
import time
from types import SimpleNamespace

import pytest
from openai._models import construct_type
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.responses import Response

from mlx_beam._vendor.mlx_lm import tokenizer_utils
from mlx_beam.api import chat, messages, responses, sealed, turns
from mlx_beam.api.errors import ApiError
from mlx_beam.cli import log_template_edits
from mlx_beam.engine.request import TokenEvent
from mlx_beam.families import edit_template
from mlx_beam.server import Served
from tests.test_families import (
    HARMONY_SPECIALS,
    MUSE_CALL,
    MUSE_SPECIALS,
    TOOLS,
    JinjaHF,
    _split_specials,
    chat_template,
)
from tests.test_renderer import tekken, tekken_folder  # noqa: F401 - fixtures
from tests.test_system_inside import models  # noqa: F401 - a fixture

NO_ENGINE = SimpleNamespace(health=dict, max_context=None, max_prompt_tokens=None)

GEMMA_SPECIALS = (
    *("<|channel>", "<channel|>", "<|turn>", "<turn|>", '<|"|>'),
    *("<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"),
)


class CharHF(JinjaHF):
    """A token for each special and for each other character, so that a prompt
    reads as the text it was rendered from."""

    def encode(self, text, add_special_tokens=False):
        pieces = _split_specials(text, self._specials)
        words = [w for p in pieces for w in ([p] if p in self._specials else p)]
        return [self._vocab.setdefault(w, len(self._vocab) + 1) for w in words]

    def decode(self, ids, **kw):
        back = {i: t for t, i in self._vocab.items()}
        return "".join(back.get(i, "?") for i in ids)


def tokenizer(specials, template, *ends):
    hf = CharHF(specials, template)
    name = tokenizer_utils._infer_tool_parser(hf)
    parser = importlib.import_module(f"mlx_beam._vendor.mlx_lm.tool_parsers.{name}")
    tok = tokenizer_utils.TokenizerWrapper(
        hf,
        eos_token_ids=[hf._vocab[end] for end in ends],
        tool_parser=parser.parse_tool_call,
        tool_call_start=parser.tool_call_start,
        tool_call_end=parser.tool_call_end,
    )
    tok._tool_parser_type = name
    return tok


# A template that writes a turn's text behind the results of its calls and ends
# the turn there, and one that takes no text beside a call and reasoning.
TURNS = (
    "{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}{% if m.role == 'user' %}<|turn>user\n{{ m.content }}"
    "<turn|>\n{% elif m.role == 'assistant' %}<|turn>model\n"
    "{% if REFUSES and m.reasoning and m.content and m.tool_calls %}"
    "{{ raise_exception('Pass one of them.') }}{% endif %}"
    "{% if m.reasoning %}<|channel>thought\n{{ m.reasoning }}\n<channel|>{% endif %}"
    "{% if REFUSES %}{{ m.content }}{% endif %}"
    "{% for c in m.tool_calls or [] %}<|tool_call>call:{{ c.function.name + '{' }}"
    '{% for k, v in c.function.arguments.items() %}{{ k }}:<|"|>{{ v }}<|"|>'
    "{% endfor %}{{ '}<tool_call|>' }}{% endfor %}"
    "{% if m.tool_calls %}{% for r in messages[loop.index:] if r.role == 'tool' %}"
    "<|tool_response>{{ r.content }}<tool_response|>{% endfor %}{% endif %}"
    "{% if not REFUSES %}{{ m.content }}{% endif %}"
    "{% if m.content or not m.tool_calls %}<turn|>\n{% endif %}{% endif %}{% endfor %}"
    "{% if add_generation_prompt and messages[-1].role == 'user' %}<|turn>model\n"
    "{% endif %}{% if enable_thinking %}{% endif %}"
)
GEMMA_ENDS = ("<turn|>", "<|tool_response>")
TOKENIZERS = {
    "gpt-oss": tokenizer(
        HARMONY_SPECIALS, chat_template("gpt-oss-20b"), "<|call|>", "<|return|>"
    ),
    "muse": tokenizer(MUSE_SPECIALS, chat_template("muse-glimmer-30b"), "<|eot|>"),
    "muse 1.5": tokenizer(
        MUSE_SPECIALS, chat_template("muse-glimmer-1.5-30b"), "<|eot|>"
    ),
    "gemma": tokenizer(GEMMA_SPECIALS, chat_template("gemma-4-12b"), *GEMMA_ENDS),
    "gemma, earlier": tokenizer(
        GEMMA_SPECIALS, chat_template("gemma-4-12b-earlier"), *GEMMA_ENDS
    ),
    "text behind the results": tokenizer(
        GEMMA_SPECIALS, TURNS.replace("REFUSES", "false"), *GEMMA_ENDS
    ),
    "no text beside a call": tokenizer(
        GEMMA_SPECIALS, TURNS.replace("REFUSES", "true"), *GEMMA_ENDS
    ),
}

FUNCTION = TOOLS[0]["function"]
QUESTION = {"role": "user", "content": "Weather?"}
NEXT = {"role": "user", "content": "And now?"}
APIS = {
    "chat": (
        chat,
        chat.parse_chat_request,
        chat.ChatResponder,
        {"messages": [QUESTION], "tools": TOOLS},
    ),
    "messages": (
        messages,
        messages.parse_messages_request,
        messages.MessagesResponder,
        {
            "max_tokens": 99,
            "messages": [QUESTION],
            "tools": [
                {
                    "name": FUNCTION["name"],
                    "description": FUNCTION["description"],
                    "input_schema": FUNCTION["parameters"],
                }
            ],
        },
    ),
    "responses": (
        responses,
        responses.parse_responses_request,
        responses.ResponsesResponder,
        {"input": [QUESTION], "tools": [{"type": "function", **FUNCTION}]},
    ),
}
every_api = pytest.mark.parametrize("api", APIS)


def thinks(tok):
    """The field that switches thinking on, for a template that reads it: without
    it Gemma's begins the turn with an empty block."""
    reads = "enable_thinking" in (tok.chat_template or "")
    return {"chat_template_kwargs": {"enable_thinking": True}} if reads else {}


def built(tok, api, turns=(), fields=()):
    """The parsed request with these turns behind the question, and its prompt."""
    module, parse, _, body = APIS[api]
    key = "input" if api == "responses" else "messages"
    body = {**body, **thinks(tok), **dict(fields), key: [QUESTION, *turns]}
    req = parse(json.loads(json.dumps(body)), "m")
    return req, module.to_generation_request(tok, req).tokens


def answered(tok, api, written, finish="stop", fields=(), **kw):
    """The response to a model that writes `written` behind the question."""
    req, prompt = built(tok, api, fields=fields)
    ids = tok.encode(written)
    ends = [*[None] * (len(ids) - 1), finish]
    events = [TokenEvent(t, -0.1, end) for t, end in zip(ids, ends, strict=True)]
    return APIS[api][2](tok, req, prompt, **kw).complete(iter(events), 0)


def returned(api, out, as_sent_by_sdk=False):
    """The response as the turns a client sends back, with the calls' results."""
    result = {"content": "sunny"}
    if api == "chat":
        turn = out["choices"][0]["message"]
        if as_sent_by_sdk:
            read = construct_type(type_=ChatCompletion, value=out)
            turn = read.choices[0].message.model_dump(mode="json")
        ids = [c["id"] for c in turn.get("tool_calls") or []]
        return [turn, *({"role": "tool", "tool_call_id": i, **result} for i in ids)]
    if api == "messages":
        ids = [b["id"] for b in out["content"] if b["type"] == "tool_use"]
        blocks = [{"type": "tool_result", "tool_use_id": i, **result} for i in ids]
        turn = {"role": "assistant", "content": out["content"]}
        return [turn, *([{"role": "user", "content": blocks}] if ids else [])]
    items = out["output"]
    if as_sent_by_sdk:
        read = construct_type(type_=Response, value=out)
        items = [item.model_dump(mode="json") for item in read.output]
    ids = [item["call_id"] for item in items if item["type"] == "function_call"]
    kind = "function_call_output"
    return [*items, *({"type": kind, "call_id": i, "output": "sunny"} for i in ids)]


def shown(tok, api, turns, fields=()):
    """The prompt's text behind the question."""
    before = tok.decode(built(tok, api, fields=fields)[1])
    text = tok.decode(built(tok, api, turns, fields)[1])
    assert text.startswith(before)
    return text[len(before) :]


ON = "<|end|><|start|>assistant"
WHY = "<|channel|>analysis<|message|>I need the tool."
NOTE = "<|channel|>commentary<|message|>Let me look."
CALL = (
    " to=functions.get_weather<|channel|>commentary json<|message|>"
    '{"city": "Oslo"}<|call|>'
)
EOM = "<|eom|><|start|>assistant"
MUSE_WHY, MUSE_NOTE = " to=self<|message|>Plan.", " to=commentary<|message|>I look."
MUSE_CALLS = f" to=get_weather<|message|>{MUSE_CALL}"
GEMMA_WHY = "<|channel>thought\nI need the tool.\n<channel|>"
GEMMA_CALL = '<|tool_call>call:get_weather{city:<|"|>Oslo<|"|>}<tool_call|>'

# What a model writes in front of its result, by whether the parts stand in the
# order that a chat message has: reasoning, text, calls.
WRITTEN = [
    ("gpt-oss", WHY + ON + CALL, True),
    ("gpt-oss", NOTE + ON + CALL, True),
    ("gpt-oss", WHY + ON + NOTE + ON + CALL, True),
    ("gpt-oss", NOTE + ON + WHY + ON + CALL, False),
    ("gpt-oss", WHY + ON + NOTE + ON + WHY + ON + NOTE + ON + CALL, False),
    ("muse", MUSE_WHY + EOM + MUSE_CALLS + "<|eot|>", True),
    (
        "muse",
        MUSE_WHY + EOM + " to=user<|message|>I look." + EOM + MUSE_CALLS + "<|eot|>",
        True,
    ),
    ("muse 1.5", MUSE_NOTE + EOM + MUSE_CALLS + "<|eot|>", True),
    ("muse 1.5", MUSE_WHY + EOM + MUSE_NOTE + EOM + MUSE_CALLS + "<|eot|>", True),
    ("muse 1.5", MUSE_NOTE + EOM + MUSE_NOTE + EOM + MUSE_CALLS + "<|eot|>", False),
    (
        "muse 1.5",
        MUSE_WHY + EOM + MUSE_CALLS + EOM + MUSE_NOTE + EOM + MUSE_CALLS + "<|eot|>",
        False,
    ),
    (
        "muse 1.5",
        MUSE_WHY + EOM + MUSE_CALLS + EOM + MUSE_WHY + EOM + MUSE_CALLS + "<|eot|>",
        False,
    ),
    ("muse 1.5", MUSE_CALLS + EOM + MUSE_NOTE + "<|eot|>", False),
    (
        "muse 1.5",
        MUSE_WHY + EOM + MUSE_CALLS + EOM + MUSE_NOTE + "<|eot|>",
        False,
    ),
    *(
        (family, written + GEMMA_CALL + "<|tool_response>", True)
        for family in ("gemma", "gemma, earlier")
        for written in (
            GEMMA_WHY,
            "Let me look.",
            GEMMA_WHY + "Let me look." + GEMMA_CALL,
        )
    ),
]


# A chat message has no order to tell, and Anthropic's blocks go back as they came.
SENT_BACK = [
    (family, written, api, by_sdk)
    for family, written, is_chat_order in WRITTEN
    for api, by_sdk in (
        *([("chat", False), ("chat", True)] if is_chat_order else []),
        *(("messages", False), ("responses", False), ("responses", True)),
    )
]


@pytest.mark.parametrize("family, written, api, by_sdk", SENT_BACK)
def test_a_turn_of_a_tool_loop_comes_back_as_the_model_wrote_it(
    family, written, api, by_sdk
):
    tok = TOKENIZERS[family]
    turn = returned(api, answered(tok, api, written), by_sdk)
    seen = shown(tok, api, turn)
    end = next((e for e in ("<|eot|>", "<|tool_response>") if written.endswith(e)), "")
    assert seen.startswith(written.removesuffix(end))
    assert "sunny" in seen[len(written) - len(end) :]


@pytest.mark.parametrize("by_sdk", [False, True])
@pytest.mark.parametrize(
    "family, written", {family: written for family, written, _ in WRITTEN}.items()
)
def test_a_call_in_a_namespace_comes_back_as_the_model_wrote_it(
    family, written, by_sdk
):
    tok = TOKENIZERS[family]
    member = {"type": "function", **FUNCTION, "name": "weather"}
    group = {
        "type": "namespace",
        "name": "get",
        "description": "Now.",
        "tools": [member],
    }
    fields = {"tools": [group]}
    written = written.replace("get_weather", "get__weather")
    turn = returned(
        "responses", answered(tok, "responses", written, fields=fields), by_sdk
    )
    calls = [item for item in turn if item["type"] == "function_call"]
    assert {(c["namespace"], c["name"]) for c in calls} == {("get", "weather")}
    seen = shown(tok, "responses", turn, fields)
    end = next((e for e in ("<|eot|>", "<|tool_response>") if written.endswith(e)), "")
    assert seen.startswith(written.removesuffix(end)) and "sunny" in seen


@every_api
@pytest.mark.parametrize("family", ["gemma", "gemma, earlier"])
def test_a_tool_loop_of_gemma_that_nobody_asked_to_think(family, api):
    """The prompt then begins the turn with an empty block, which the template
    writes for no earlier turn; behind it each step begins as the last one ended."""
    tok, off = TOKENIZERS[family], {"chat_template_kwargs": {}}
    empty = "<|channel>thought\n<channel|>"
    asked = tok.decode(built(tok, api, fields=off)[1])
    assert asked.endswith(empty)
    so_far, steps = asked.removesuffix(empty), []
    for i, said in enumerate(("Let me look.", "Once more.")):
        call = ("call", f"call0000{i}", "get_weather")
        steps += turn_of(api, ("text", said), call)
        steps += results_of(api, **{call[1]: "sunny"})
        prompt = tok.decode(built(tok, api, steps, off)[1])
        assert prompt.startswith(so_far + said + GEMMA_CALL)
        assert prompt.endswith("<tool_response|>") and empty not in prompt
        so_far = prompt


@every_api
@pytest.mark.parametrize(
    "family, note, answer, as_answered",
    [
        (
            "gpt-oss",
            NOTE + ON,
            "<|channel|>final<|message|>Sunny.<|return|>",
            "<|end|>",
        ),
        ("muse 1.5", MUSE_NOTE + EOM, " to=user<|message|>Sunny.<|eot|>", "<|eot|>"),
    ],
)
def test_a_note_in_front_of_the_answer_stays_a_note(
    family, note, answer, as_answered, api
):
    """On chat both are in one text, which is the answer."""
    tok = TOKENIZERS[family]
    turn = returned(api, answered(tok, api, note + answer))
    seen = shown(tok, api, [*turn, NEXT])
    written = note + answer[: answer.rindex("<")] + as_answered
    if api == "chat":
        said = note.split("<|message|>")[1].split("<")[0]
        assert f"{said}\nSunny.{as_answered}" in seen and note not in seen
    else:
        assert seen.startswith(written)


@every_api
def test_reasoning_goes_once_the_turn_is_answered_and_the_note_stays(api):
    """As the authors' renderer does it."""
    tok = TOKENIZERS["gpt-oss"]
    turn = returned(api, answered(tok, api, WHY + ON + NOTE + ON + CALL))
    done = {"role": "assistant", "content": "Sunny."}
    seen = shown(tok, api, [*turn, done, NEXT])
    assert seen.startswith(NOTE + ON + CALL) and WHY not in seen
    assert "<|channel|>final<|message|>Sunny.<|end|>" in seen


@every_api
@pytest.mark.parametrize("why", [GEMMA_WHY, ""], ids=["reasoning", "no reasoning"])
def test_a_template_that_refuses_the_text_gets_it_behind_the_reasoning(why, api):
    tok = TOKENIZERS["no text beside a call"]
    written = f"{why}Let me look.{GEMMA_CALL}<|tool_response>"
    seen = shown(tok, api, returned(api, answered(tok, api, written)))
    if not why:
        assert seen.startswith(written.removesuffix("<|tool_response>"))
        return
    joined = "I need the tool.\n\nLet me look."
    head = f"<|channel>thought\n{joined}\n<channel|>{GEMMA_CALL}"
    assert seen == f"{head}<|tool_response>sunny<tool_response|>"


@every_api
@pytest.mark.parametrize("why", [GEMMA_WHY, ""], ids=["reasoning", "no reasoning"])
@pytest.mark.parametrize("family", ["gemma, earlier", "text behind the results"])
def test_text_in_front_of_a_call_stays_once_the_turn_is_answered(family, why, api):
    """These templates write no reasoning of a turn that has its answer, so the
    text is not put there."""
    tok = TOKENIZERS[family]
    written = f"{why}Let me look.{GEMMA_CALL}<|tool_response>"
    turn = returned(api, answered(tok, api, written))
    done = {"role": "assistant", "content": "Sunny."}
    seen = shown(tok, api, [*turn, done, NEXT])
    assert seen.count("Let me look.") == 1
    if family == "gemma, earlier":
        result = "<|tool_response>response:get_weather"
        assert seen.startswith(f"Let me look.{GEMMA_CALL}{result}")
        assert "<tool_response|>Sunny.<turn|>" in seen


@every_api
@pytest.mark.parametrize("note", [(("text", "I look."),), ()], ids=["note", "none"])
def test_a_turn_of_gemma_ends_behind_a_result_when_the_user_goes_on(note, api):
    """As Claude Code sends a reminder beside a result. Both templates of the
    authors write the same."""
    call = ("call", "call00001", "get_weather")
    turn = [*turn_of(api, *note, call), *results_of(api, call00001="sunny")]
    seen = [
        shown(TOKENIZERS[f], api, [*turn, NEXT]) for f in ("gemma", "gemma, earlier")
    ]
    assert seen[0] == seen[1] and "<tool_response|><turn|>\n<|turn>user" in seen[1]
    on = [shown(TOKENIZERS[f], api, turn) for f in ("gemma", "gemma, earlier")]
    assert on[0].startswith(on[1]) and on[1].endswith("<tool_response|>")


def turn_of(api, *parts):
    """A turn of the assistant's as a client sends it: ("text", text), ("why",
    reasoning) or ("call", id, name)."""
    if api == "chat":
        turn = {"role": "assistant", "content": None}
        for kind, value, *name in parts:
            if kind == "call":
                function = {"name": name[0], "arguments": '{"city": "Oslo"}'}
                call = {"id": value, "type": "function", "function": function}
                turn.setdefault("tool_calls", []).append(call)
            else:
                turn["content" if kind == "text" else "reasoning"] = value
        return [turn]
    out = []
    for kind, value, *name in parts:
        if api == "messages":
            block = {
                "text": {"type": "text", "text": value},
                "why": {"type": "thinking", "thinking": value, "signature": ""},
                "call": {"type": "tool_use", "id": value, "input": {"city": "Oslo"}},
            }[kind]
            out.append({**block, **({"name": name[0]} if name else {})})
        elif kind == "why":
            content = [{"type": "reasoning_text", "text": value}]
            out.append({"type": "reasoning", "content": content})
        elif kind == "text":
            out.append({"type": "message", "role": "assistant", "content": value})
        else:
            call = {"name": name[0], "arguments": '{"city": "Oslo"}'}
            out.append({"type": "function_call", "call_id": value, **call})
    return [{"role": "assistant", "content": out}] if api == "messages" else out


def results_of(api, **outputs):
    """The results of the calls with these ids."""
    if api == "chat":
        return [
            {"role": "tool", "tool_call_id": i, "content": o}
            for i, o in outputs.items()
        ]
    if api == "messages":
        blocks = [
            {"type": "tool_result", "tool_use_id": i, "content": o}
            for i, o in outputs.items()
        ]
        return [{"role": "user", "content": blocks}]
    kind = "function_call_output"
    return [{"type": kind, "call_id": i, "output": o} for i, o in outputs.items()]


@every_api
@pytest.mark.parametrize(
    "family, head",
    [
        ("gpt-oss", "<|start|>functions.{} to=assistant"),
        ("muse", "<|start|>tool {}<|message|>"),
        ("muse 1.5", "<|start|>tool {}<|message|>"),
    ],
)
def test_each_result_is_named_after_its_own_call(family, head, api):
    """Two tools in one turn, their results in another order."""
    tok = TOKENIZERS[family]
    turn = turn_of(api, ("call", "call00001", "clock"), ("call", "call00002", "rain"))
    results = results_of(api, call00002="wet", call00001="noon")
    seen = shown(tok, api, [*turn, *results])
    wet, noon = (seen.index(head.format(name)) for name in ("rain", "clock"))
    assert wet < seen.index("wet") < noon < seen.index("noon")


@pytest.mark.parametrize("ids", [(None, None), ("", ""), ("same", "same")])
@pytest.mark.parametrize("family", ["gpt-oss", "muse", "muse 1.5"])
def test_a_result_keeps_the_name_the_client_gave_it(family, ids):
    """Without an id of its own nothing else tells which call it is."""
    calls = [
        {"type": "function", "function": {"name": n, "arguments": "{}"}}
        | ({} if i is None else {"id": i})
        for i, n in zip(ids, ("rain", "clock"), strict=True)
    ]
    results = [
        {"role": "tool", "name": n, "content": c}
        | ({} if i is None else {"tool_call_id": i})
        for i, n, c in zip(ids, ("rain", "clock"), ("wet", "noon"), strict=True)
    ]
    turn = {"role": "assistant", "content": None, "tool_calls": calls}
    seen = shown(TOKENIZERS[family], "chat", [turn, *results])
    head = "functions.{} to=" if family == "gpt-oss" else "<|start|>tool {}<|message|>"
    order = (head.format("rain"), "wet", head.format("clock"), "noon")
    places = [seen.find(words) for words in order]
    assert -1 not in places and places == sorted(places)


@pytest.mark.parametrize("own", ["clock", "Rain today <beta>"])
@pytest.mark.parametrize("family", ["gpt-oss", "muse", "muse 1.5"])
def test_the_id_of_the_call_names_the_result(family, own):
    """Not the client's word, which stands in the head of a message."""
    tok = TOKENIZERS[family]
    turn = turn_of("chat", ("call", "call00001", "rain"))
    [result] = results_of("chat", call00001="wet")
    plain = shown(tok, "chat", [*turn, result])
    assert shown(tok, "chat", [*turn, {**result, "name": own}]) == plain
    assert "rain" in plain


@pytest.mark.parametrize("family", ["gpt-oss", "muse"])
def test_a_name_that_no_function_has_is_left_out(family):
    """Without an id: the template goes on as if there was none."""
    tok = TOKENIZERS[family]
    [turn] = turn_of("chat", ("call", "call00001", "rain"))
    result = {"role": "tool", "content": "wet"}
    named = {**result, "name": "Rain today <beta>"}
    # The template of Muse takes a result without a call, too.
    for ahead in ([turn], [])[: 1 + (family == "muse")]:
        prompt = built(tok, "chat", [*ahead, named])[1]
        assert prompt == built(tok, "chat", [*ahead, result])[1]
        assert "wet" in tok.decode(prompt) and "today" not in tok.decode(prompt)


@pytest.mark.parametrize("ids", [(None, None), ("", ""), ("same", "same")])
@pytest.mark.parametrize("family", ["gpt-oss", "muse", "muse 1.5"])
def test_a_result_that_nothing_names_belongs_to_the_call_at_its_place(family, ids):
    """As other servers wrote it: two calls at once, without ids that tell."""
    calls = [
        {"type": "function", "function": {"name": n, "arguments": "{}"}}
        | ({} if i is None else {"id": i})
        for i, n in zip(ids, ("rain", "clock"), strict=True)
    ]
    results = [
        {"role": "tool", "content": c} | ({} if i is None else {"tool_call_id": i})
        for i, c in zip(ids, ("wet", "noon"), strict=True)
    ]
    turn = {"role": "assistant", "content": None, "tool_calls": calls}
    seen = shown(TOKENIZERS[family], "chat", [turn, *results])
    head = "functions.{} to=" if family == "gpt-oss" else "<|start|>tool {}<|message|>"
    order = (head.format("rain"), "wet", head.format("clock"), "noon")
    places = [seen.find(words) for words in order]
    assert -1 not in places and places == sorted(places)


@pytest.mark.parametrize("asks", [False, True], ids=["one loop", "a question between"])
@pytest.mark.parametrize("family", ["gpt-oss", "muse", "muse 1.5"])
def test_an_id_that_each_turn_begins_again_names_the_tool_of_its_turn(family, asks):
    tok, messages = TOKENIZERS[family], []
    for tool, output in (("rain", "wet"), ("clock", "noon")):
        messages += turn_of("chat", ("call", "call_0", tool))
        messages += results_of("chat", call_0=output)
        messages += [NEXT] if asks else []
    seen = shown(tok, "chat", messages)
    head = "functions.{} to=" if family == "gpt-oss" else "<|start|>tool {}<|message|>"
    order = (head.format("rain"), "wet", head.format("clock"), "noon")
    places = [seen.find(words) for words in order]
    assert -1 not in places and places == sorted(places)


@pytest.mark.parametrize("ids", [False, True], ids=["no ids", "the same id"])
@pytest.mark.parametrize("asks", [False, True], ids=["one loop", "a question between"])
@pytest.mark.parametrize("family", ["gpt-oss", "muse", "muse 1.5"])
def test_a_call_without_a_result_moves_no_name(family, asks, ids):
    """The user broke in, or the client lost a result: the next turn counts its
    calls from the start."""

    def call(tool):
        function = {"name": tool, "arguments": "{}"}
        return {"type": "function", "function": function} | (
            {"id": "call_0"} if ids else {}
        )

    def turn(*tools):
        calls = [call(tool) for tool in tools]
        return {"role": "assistant", "content": None, "tool_calls": calls}

    result = {"role": "tool"} | ({"tool_call_id": "call_0"} if ids else {})
    lost = [turn("rain"), NEXT] if asks else [turn("rain", "wind")]
    lost += [] if asks else [{**result, "content": "wet"}]
    seen = shown(
        TOKENIZERS[family],
        "chat",
        [*lost, turn("clock"), {**result, "content": "noon"}],
    )
    head = "functions.{} to=" if family == "gpt-oss" else "<|start|>tool {}<|message|>"
    at = seen.find(head.format("clock"))
    assert -1 < at < seen.find("noon")
    assert not any(head.format(tool) in seen[at:] for tool in ("rain", "wind"))


@pytest.mark.parametrize("name", [*TOKENIZERS, "qwen4", "mistral-common"])
def test_the_empty_fields_of_the_sdk_change_no_prompt(models, name):  # noqa: F811
    """`model_dump()` writes null for every field that the answer did not have."""
    tok = TOKENIZERS.get(name) or models[name]
    plain = {"role": "assistant", "content": "Yes."}
    want = built(tok, "chat", [plain, NEXT])[1]
    dumped = ChatCompletionMessage(**plain).model_dump()
    assert {k for k, v in dumped.items() if v is None} >= {"tool_calls", "refusal"}
    others = {"tool_calls": [], "annotations": [], "reasoning": None, "thinking": None}
    for turn in (dumped, {**plain, "tool_calls": []}, {**dumped, **others}):
        assert built(tok, "chat", [turn, NEXT])[1] == want


@pytest.mark.parametrize("family", ["gpt-oss", "muse 1.5", "gemma"])
def test_a_sentence_in_blocks_with_citations_is_one_text(family):
    """Anthropic splits a text where a source begins; this server never does, so
    blocks without one are messages of their own."""
    source = [{"type": "char_location", "cited_text": "4 %"}]
    blocks = [
        {"type": "text", "text": "As reported, "},
        {"type": "text", "text": "sales rose by 4 %", "citations": source},
        {"type": "text", "text": ", and "},
        {"type": "text", "text": "costs fell", "citations": source},
        {"type": "text", "text": "."},
    ]
    turn = {"role": "assistant", "content": blocks}
    seen = shown(TOKENIZERS[family], "messages", [turn, NEXT])
    assert seen.count("As reported, sales rose by 4 %, and costs fell.") == 1
    assert "commentary" not in seen


@pytest.mark.parametrize("api", ["messages", "responses"])
def test_two_texts_behind_a_call_are_two_notes(api):
    call = ("call", "call00001", "get_weather")
    turn = turn_of(api, call, ("text", "One."), ("text", "Two."))
    turn += results_of(api, call00001="sunny")
    seen = shown(TOKENIZERS["gpt-oss"], api, turn)
    notes = [f"<|channel|>commentary<|message|>{t}<|end|>" for t in ("One.", "Two.")]
    assert all(note in seen for note in notes) and "sunny" in seen
    seen = shown(TOKENIZERS["muse 1.5"], api, turn)
    assert " to=commentary<|message|>Two.<|eom|>" in seen
    if api == "responses":  # one place for both, with a break between
        seen = shown(TOKENIZERS["gemma"], api, turn)
        assert "One.\nTwo." in seen and "sunny" in seen


@pytest.mark.parametrize("api", ["messages", "responses"])
@pytest.mark.parametrize("family", ["gemma", "gemma, earlier"])
def test_text_between_two_calls_of_gemma_goes_in_front_of_them(family, api):
    """The template has no place between calls that wait for their results, and the
    marker behind the last call ends the model's output."""
    first, second = (("call", f"call0000{i}", "get_weather") for i in (1, 2))
    turn = turn_of(api, first, ("text", "And there."), second)
    seen = shown(
        TOKENIZERS[family],
        api,
        [*turn, *results_of(api, call00001="wet", call00002="dry")],
    )
    result = (
        '<|tool_response>response:get_weather{{value:<|"|>{}<|"|>}}<tool_response|>'
    )
    results = result.format("wet") + result.format("dry")
    assert seen.startswith("And there." + GEMMA_CALL * 2 + results)


@every_api
@pytest.mark.parametrize("why", [(("why", "Hm."),), ()], ids=["reasoning", "none"])
def test_text_behind_a_call_is_no_answer(why, api):
    """The turn waits for the result, so the text is a note to the user."""
    call = ("call", "call00001", "get_weather")
    turn = turn_of(api, *why, call, ("text", "I look."))
    seen = shown(
        TOKENIZERS["gpt-oss"], api, [*turn, *results_of(api, call00001="sunny")]
    )
    note = "<|channel|>commentary<|message|>I look.<|end|>"
    assert note in seen and "sunny" in seen and "final" not in seen


@every_api
def test_reasoning_that_no_template_writes_is_no_turn(models, api):  # noqa: F811
    """This format has no reasoning, and refuses a turn without anything."""
    tok = models["mistral-common"]
    seen = tok.decode(built(tok, api, [*turn_of(api, ("why", "Hm.")), NEXT])[1])
    assert "Weather?" in seen and "And now?" in seen and "Hm." not in seen


@every_api
def test_text_about_the_marker_of_a_block_stays_text(models, api):  # noqa: F811
    tok = models["qwen4"]
    said = "<think> is a tag that opens a block."
    seen = tok.decode(built(tok, api, [*turn_of(api, ("text", said)), NEXT])[1])
    assert said in seen


@every_api
@pytest.mark.parametrize(
    "said",
    [
        "See <|channel|>final<|message|>X",
        "Write to=me <|channel|>analysis<|message|>X",
        "Write to=me <|channel|>final<|message|>X",
    ],
)
def test_a_message_head_in_an_answer_is_refused(said, api):
    """As the authors' template does; text of a call that did not go out as one
    is let through (`test_an_answer_without_a_call_that_went_out_is_taken_back`)."""
    tok = TOKENIZERS["gpt-oss"]
    with pytest.raises(ApiError, match="channel"):
        built(tok, api, [*turn_of(api, ("text", said)), NEXT])


def test_a_text_the_template_drops_is_left_out_and_logged(caplog):
    """It writes the call alone and says nothing."""
    drops = TURNS.replace("REFUSES", "false").replace(
        "{{ m.content }}{% endif %}{% if m.content or",
        "{% if not m.tool_calls %}{{ m.content }}{% endif %}{% endif %}{% if m.content or",
    )
    drops = drops.replace("{% if m.reasoning %}", "{% if false %}")
    tok = tokenizer(GEMMA_SPECIALS, drops, *GEMMA_ENDS)
    with caplog.at_level("WARNING"):
        places = turns.describe(tok)
    assert set(places.values()) == {"left out, the template takes none"}
    assert "comes back into the prompt without the text" in caplog.text


def test_a_text_that_goes_out_as_reasoning_is_logged(caplog):
    tok = tokenizer(GEMMA_SPECIALS, TURNS.replace("REFUSES", "true"), *GEMMA_ENDS)
    with caplog.at_level("WARNING"):
        places = turns.describe(tok)
    assert places["with_reasoning"] == turns.AS_REASONING
    assert "comes back with its text as reasoning" in caplog.text


def in_step(seconds, n):
    """Whether four times the length takes four times the time, not sixteen.

    A busy machine can slow one try down, so one good try of five is enough."""
    return any(seconds(4 * n) < 9 * seconds(n) for _ in range(5))


def test_reading_a_text_back_takes_time_in_step_with_its_length():
    tok = TOKENIZERS["gpt-oss"]
    text = "<|channel|>final<|message|>" + " " * 100_000 + "x"
    began = time.process_time()
    turns.for_template(tok, [QUESTION, {"role": "assistant", "content": text}], {})
    assert time.process_time() - began < 5  # 25 s where each space starts a search


@pytest.mark.parametrize("family", ["gpt-oss", "muse 1.5"])
def test_many_heads_in_a_text_are_read_in_step_with_their_number(family):
    tok = TOKENIZERS[family]
    opener = "<|channel|>" if family == "gpt-oss" else " to="

    def seconds(heads):
        text = f"{opener}self<|message|>a" * heads
        took = []
        for _ in range(3):
            began = time.process_time()
            turns.for_template(tok, [{"role": "assistant", "content": text}], {})
            took.append(time.process_time() - began)
        return min(took)

    seconds(50)
    assert in_step(seconds, 3000)


@pytest.mark.parametrize("key", ["channel", "holds_call_text"])
def test_a_client_does_not_set_the_keys_of_the_edits(key):
    """Only the edited template reads them; it writes a head in a text as one."""
    value = "commentary" if key == "channel" else True
    said = "Yes." if key == "channel" else "A <|channel|>final<|message|> B"
    turn = {"role": "assistant", "content": said}
    tok = TOKENIZERS["gpt-oss"]

    def answer(turn):
        try:
            return shown(tok, "chat", [turn, NEXT])
        except ApiError as e:
            return e.status, e.message

    plain = answer(turn)
    assert answer({**turn, key: value}) == plain
    assert (plain[0] == 400) == (key == "holds_call_text")


@pytest.mark.parametrize("fields", [{"recipient": "self"}, {"end_turn": False}])
@pytest.mark.parametrize("family", ["muse", "muse 1.5"])
def test_a_client_does_not_say_which_part_of_a_turn_a_message_is(family, fields):
    turn = {"role": "assistant", "content": "Yes."}
    tok = TOKENIZERS[family]
    plain = shown(tok, "chat", [turn, NEXT])
    assert shown(tok, "chat", [{**turn, **fields}, NEXT]) == plain


@every_api
def test_the_head_of_a_call_that_stayed_text_is_read_back(api):
    """`--reasoning-field none`: the call names no tool on offer."""
    tok = TOKENIZERS["gpt-oss"]
    call = " to=functions.nope<|channel|>commentary json<|message|>{}"
    none = {"reasoning_field": "none"} if api == "chat" else {"route_thinking": False}
    turn = returned(api, answered(tok, api, WHY + ON + call, **none))
    seen = shown(tok, api, [*turn, NEXT])
    assert "to=functions.nope<|channel|>commentary json<|message|>{}" in seen


@pytest.mark.parametrize("family", ["gpt-oss", "muse 1.5", "gemma", "gemma, earlier"])
def test_a_boundary_stands_where_the_last_step_asked(family):
    """The prompt cache resumes there: the boundaries are measured on the turns as
    the template gets them."""
    tok, call = TOKENIZERS[family], ("call", "call00001", "get_weather")
    turn = turn_of("messages", ("why", "Hm."), ("text", "I look."), call)
    result = results_of("messages", call00001="sunny")
    step = [*turn, *result, *turn_of("messages", ("text", "Wet.")), NEXT]
    asked = built(tok, "messages", step)[1]
    module, parse, _, body = APIS["messages"]
    later = [QUESTION, *step, *turn_of("messages", ("text", "Dry.")), NEXT]
    req = parse({**body, **thinks(tok), "messages": later}, "m")
    generation = module.to_generation_request(tok, req)
    agree = chat._common_prefix(asked, list(generation.tokens))
    assert agree > len(asked) - 20 and agree in generation.boundaries


@pytest.mark.parametrize("why", [True, False], ids=["reasoning", "none"])
def test_a_text_behind_a_system_message_is_another_turn(why):
    """The call in front of it never got its result; reasoning goes with the
    text that it led to."""
    reasoning = [{"type": "reasoning", "content": [{"text": "Hm."}]}] if why else []
    said = responses.items_to_messages(
        [
            QUESTION,
            {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"},
            {"type": "message", "role": "system", "content": "Be brief."},
            *reasoning,
            {"type": "message", "role": "assistant", "content": "Sunny."},
        ],
        None,
        [],
    )
    assert [m["role"] for m in said] == ["user", "assistant", "system", "assistant"]
    assert [m.get("reasoning_content") for m in said[1::2]] == [
        None,
        "Hm." if why else None,
    ]


def test_two_messages_of_the_assistant_stay_two():
    """On /v1/responses, as another client wrote them: nothing says that they were
    one."""
    items = [
        {"type": "message", "role": "assistant", "content": text}
        for text in ("One.", "Two.")
    ]
    said = responses.items_to_messages([QUESTION, *items], None, [])
    assert [m["role"] for m in said] == ["user", "assistant", "assistant"]


@pytest.mark.parametrize("api", ["messages", "responses"])
def test_the_parts_of_a_turn_do_not_run_together(models, api):  # noqa: F811
    """A template with one place for the reasoning and one for the text."""
    parts = (
        ("why", "Plan."),
        ("text", "I look."),
        ("why", "I know."),
        ("text", "Sunny."),
    )
    tok = models["qwen4"]
    seen = shown(tok, api, [*turn_of(api, *parts), NEXT])
    assert "I look.\nSunny." in seen
    if "Plan." in seen:
        assert "Plan.\nI know." in seen


@pytest.mark.parametrize("api", ["messages", "responses"])
@pytest.mark.parametrize(
    "parts, text",
    [
        ([("text", ""), ("why", "Hm."), ("text", "Yes.")], "Yes."),
        ([("text", "Yes."), ("why", "Hm."), ("text", "")], "Yes."),
        ([("text", "A"), ("why", "Hm."), ("text", ""), ("text", "B")], "A\nB"),
    ],
)
def test_an_empty_text_gets_no_line_break(parts, text, api):
    req = built(TOKENIZERS["gemma"], api, [*turn_of(api, *parts), NEXT])[0].chat
    said = [m["content"] for m in req.messages if m["role"] == "assistant"]
    assert said == [text]


@pytest.mark.parametrize("api", ["messages", "responses"])
@pytest.mark.parametrize("family", ["gpt-oss", "gemma"])
def test_a_long_turn_is_read_in_step_with_its_length(family, api):
    def seconds(n):
        parts = turn_of(api, *[("why", "a"), ("text", "b")] * n)
        if api == "responses":
            calls = [("call", f"call{i:05}", "get_weather") for i in range(n)]
            parts = [*turn_of(api, *calls), *turn_of(api, *[("text", "c")] * n)]
        module, parse, _, body = APIS[api]
        key = "input" if api == "responses" else "messages"
        body, took = {**body, key: [QUESTION, *parts, NEXT]}, []
        for _ in range(3):
            began = time.process_time()
            req = parse(body, "m")
            chat._template_messages(TOKENIZERS[family], getattr(req, "chat", req))
            took.append(time.process_time() - began)
        return min(took)

    seconds(50)
    assert in_step(seconds, 2000)


@pytest.mark.parametrize("family", ["gpt-oss", "muse", "gemma"])
def test_a_checkpoint_without_a_chat_template_starts(family):
    specials, end = {
        "gpt-oss": (HARMONY_SPECIALS, "<|call|>"),
        "muse": (MUSE_SPECIALS, "<|eot|>"),
        "gemma": (GEMMA_SPECIALS, "<turn|>"),
    }[family]

    class Bare(CharHF):
        def get_chat_template(self, chat_template=None, tools=None):
            raise ValueError("the tokenizer has no chat template")

    hf = Bare(specials, None)
    tok = tokenizer_utils.TokenizerWrapper(hf, eos_token_ids=[hf._vocab[end]])
    tok.has_chat_template = False  # as for a tokenizer of transformers
    served = Served(NO_ENGINE, tok, "m")
    assert served.capabilities()["chat"] is False
    assert turns.describe(tok) is None


@pytest.mark.parametrize(
    "family, active",
    [
        ("gpt-oss", "gpt-oss"),
        ("gemma", "Gemma 4, 2026-07-09"),
        ("gemma, earlier", "Gemma 4, before 2026-07-09"),
        ("text behind the results", None),
        ("muse", False),
    ],
)
def test_health_and_the_log_say_which_edits_are_active(family, active, caplog):
    tok = TOKENIZERS[family]
    edits = turns.describe_edits(tok)
    with caplog.at_level("INFO"):
        log_template_edits(tok, logging.getLogger("test"))
    if active is False:  # a family without edits
        assert edits is None and not caplog.records
        return
    assert edits["active"] == active and len(edits["known"]) in (1, 2)
    [record] = caplog.records
    assert record.levelname == ("INFO" if active else "WARNING")
    assert (active or "none of the edits fits it") in record.getMessage()


@pytest.mark.parametrize(
    "family", ["gpt-oss-20b", "gemma-4-12b", "gemma-4-12b-earlier"]
)
def test_a_template_that_the_operator_gives_stays_as_it_is(
    family, monkeypatch, tmp_path, caplog
):
    """Also with every passage of the edits in it."""
    own = chat_template(family)
    specials = HARMONY_SPECIALS if family == "gpt-oss-20b" else GEMMA_SPECIALS

    def read(path, **settings):
        hf = CharHF(specials, settings.get("chat_template", own))
        hf.init_kwargs = {}
        return hf

    monkeypatch.setattr(tokenizer_utils.AutoTokenizer, "from_pretrained", read)
    assert tokenizer_utils.load(tmp_path).template_edits is not None
    given = "{#- the operator's -#}" + own
    tok = tokenizer_utils.load(tmp_path, {"chat_template": given})
    assert tok.chat_template == given
    assert turns.describe_edits(tok)["active"] is None
    with caplog.at_level("INFO"):
        log_template_edits(tok, logging.getLogger("test"), "flag")
    [said] = [r for r in caplog.records if r.name == "test"]
    assert said.levelname == "INFO" and "as it is given" in said.getMessage()


def test_edits_need_each_of_their_passages_once():
    """Twice, the template is not the authors' own."""
    markers = TOKENIZERS["gemma"].think_markers
    for name in ("gemma-4-12b", "gemma-4-12b-earlier"):
        text = chat_template(name)
        edited, edits = edit_template(markers, text)
        assert edits is not None and edited != text
        for passage, _ in edits.passages:
            assert edit_template(markers, text + passage) == (text + passage, None)
            without = text.replace(passage, "")
            assert edit_template(markers, without)[1] is not edits


@pytest.mark.parametrize("why", ["Hm.", ""])
@every_api
def test_a_renderer_that_refuses_reasoning_gets_none(models, api, why):  # noqa: F811
    """As a template that reads none leaves it out: a model can follow another
    in one conversation."""
    tok = models["mistral-common"]
    why = [("why", why)] if why else []
    turn = (("text", "I look."), ("call", "call00001", "get_weather"))
    result = results_of(api, call00001="wet")
    for behind, parts in ((result, turn), ([NEXT], [("text", "Yes.")])):
        plain = built(tok, api, [*turn_of(api, *parts), *behind])[1]
        assert built(tok, api, [*turn_of(api, *why, *parts), *behind])[1] == plain


@pytest.mark.parametrize(
    "family, kept", [("mistral-common", False), ("qwen4", True), ("gemma", True)]
)
def test_health_says_whether_earlier_reasoning_is_in_the_prompt(
    models, family, kept  # noqa: F811
):
    tok = TOKENIZERS.get(family) or models[family]
    said = turns.describe_reasoning(tok)
    assert said == (turns.KEPT if kept else turns.LEFT_OUT)
    places = turns.describe(tok)
    if not kept:
        assert places["with_reasoning"] == places["without_reasoning"]


@pytest.mark.parametrize("family", ["gpt-oss", "muse 1.5"])
def test_a_checkpoint_with_a_broken_chat_template_starts(family):
    """Each chat request says what is wrong; the raw endpoint needs none."""
    specials = HARMONY_SPECIALS if family == "gpt-oss" else MUSE_SPECIALS
    hf = CharHF(specials, "commentary {{ 'analysis }}")
    end = "<|call|>" if family == "gpt-oss" else "<|eot|>"
    tok = tokenizer_utils.TokenizerWrapper(hf, eos_token_ids=[hf._vocab[end]])
    assert Served(NO_ENGINE, tok, "m").capabilities()["chat"]
    body = {"messages": [QUESTION], "tools": TOOLS}
    with pytest.raises(ApiError) as refused:
        chat.build_prompt(tok, chat.parse_chat_request(body, "m"))
    assert refused.value.status == 400
    if family == "muse 1.5":  # its template is read for the names of the tools
        assert "the chat template rejected the messages" in refused.value.message


@every_api
@pytest.mark.parametrize("name", [*TOKENIZERS, "qwen4", "mistral-common"])
def test_the_apis_give_one_turn_one_prompt(models, name, api):  # noqa: F811
    """Reasoning, text and a call, as each API sends them back."""
    tok = TOKENIZERS.get(name) or models[name]
    why = "" if name == "mistral-common" else "why"  # the model has no reasoning
    said = {"content": "Let me look.", **({"reasoning": why} if why else {})}
    function = {"name": "get_weather", "arguments": '{"city": "Oslo"}'}
    call = {"id": "call00001", "type": "function", "function": function}
    chat_turn = {"role": "assistant", **said, "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "call00001", "content": "sunny"}
    want = built(tok, "chat", [chat_turn, result])[1]
    text = tok.decode(want)
    # The authors' format of this tokenizer has no text beside a call.
    note = "" if name == "mistral-common" else "look."
    order = [why, "Oslo", "sunny"]
    order.insert(3 if name == "text behind the results" else 1, note)
    places = [text.rindex(w) for w in order if w]
    assert places == sorted(places)
    if api == "messages":
        blocks = [
            {"type": "thinking", "thinking": why, "signature": ""},
            {"type": "text", "text": "Let me look."},
            {
                "type": "tool_use",
                "id": "call00001",
                "name": "get_weather",
                "input": {"city": "Oslo"},
            },
        ]
        done = {"type": "tool_result", "tool_use_id": "call00001", "content": "sunny"}
        turn = [
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": [done]},
        ]
    elif api == "responses":
        output = [{"type": "output_text", "text": "Let me look."}]
        turn = [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": why}]},
            {"type": "message", "role": "assistant", "content": output},
            {"type": "function_call", "call_id": "call00001", **function},
            {"type": "function_call_output", "call_id": "call00001", "output": "sunny"},
        ]
        # Clients send back one field of the item alone.
        for only in (
            {"summary": [{"type": "summary_text", "text": why}]},
            {"summary": [], "encrypted_content": sealed.seal(why)},
        ):
            again = [{"type": "reasoning", **only}, *turn[1:]]
            assert built(tok, api, again)[1] == want
    else:
        turn = [chat_turn, result]
    assert built(tok, api, turn)[1] == want


def test_reasoning_stays_in_its_turn_on_responses():
    """Two blocks in one turn, and one that the limit cut in front of the next
    question."""
    said = responses.items_to_messages(
        [
            {"type": "reasoning", "content": [{"text": "one "}]},
            {"type": "reasoning", "content": [{"text": "two"}]},
            {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": "x"},
            {"type": "reasoning", "content": [{"text": "cut"}]},
            QUESTION,
            {"type": "message", "role": "assistant", "content": "Sunny."},
        ],
        None,
        places := [],
    )
    turns_at = ["input[0]", "input[3]", "input[4]", "input[5]", "input[6]"]
    assert [place.turn for place in places] == turns_at
    assert places[0].arguments(0) == "input[2].arguments"
    assert [m["role"] for m in said] == [
        *("assistant", "tool", "assistant", "user", "assistant")
    ]
    assert [m.get("reasoning_content") for m in said] == [
        *("one \ntwo", None, "cut", None, None)
    ]


@pytest.mark.parametrize(
    "family, first, second, between",
    [
        ("gpt-oss", NOTE, "<|channel|>final<|message|>Sunny.<|return|>", ON),
        ("muse 1.5", MUSE_NOTE, " to=user<|message|>Sunny.<|eot|>", EOM),
    ],
)
def test_two_messages_to_the_user_are_two(family, first, second, between):
    """One line each in a chat message, a block or an item each elsewhere."""
    tok = TOKENIZERS[family]
    said = first.split("<|message|>")[1]
    written = first + between + second
    message = answered(tok, "chat", written)["choices"][0]["message"]
    assert message["content"] == f"{said}\nSunny."
    blocks = answered(tok, "messages", written)["content"]
    assert blocks == [{"type": "text", "text": t} for t in (said, "Sunny.")]
    output = answered(tok, "responses", written)["output"]
    assert [i["content"][0]["text"] for i in output] == [said, "Sunny."]
    # Reasoning in two messages is told apart in the same way.
    twice = WHY + ON + WHY + ON + CALL if family == "gpt-oss" else ""
    if twice:
        message = answered(tok, "chat", twice)["choices"][0]["message"]
        assert message["reasoning"] == "I need the tool.\nI need the tool."
        blocks = answered(tok, "messages", twice)["content"]
        assert [b["type"] for b in blocks] == ["thinking", "thinking", "tool_use"]


def test_the_line_between_two_messages_is_none_of_the_models():
    """It stops nothing and has no log probability."""
    tok = TOKENIZERS["gpt-oss"]
    written = NOTE + ON + "<|channel|>final<|message|>Sunny.<|return|>"
    fields = {"stop": ["\n", ".\nS"], "logprobs": True}
    out = answered(tok, "chat", written, fields=fields)["choices"][0]
    assert out["message"]["content"] == "Let me look.\nSunny."
    tokens = [entry["token"] for entry in out["logprobs"]["content"]]
    assert "".join(tokens) == "Let me look.Sunny."


@every_api
@pytest.mark.parametrize(
    "family, written",
    # The text says nothing of a call between its parts, nor of a note without a
    # name of its own.
    [(f, w) for f, w, is_order in WRITTEN if is_order and "to=user" not in w],
)
def test_blocks_sent_out_as_text_are_read_back(family, written, api):
    """`--reasoning-field none` leaves the blocks in the text."""
    tok = TOKENIZERS[family]
    raw = {"reasoning_field": "none"} if api == "chat" else {"route_thinking": False}
    out = answered(tok, api, written, **raw)
    seen = shown(tok, api, returned(api, out))
    end = next((e for e in ("<|eot|>", "<|tool_response>") if written.endswith(e)), "")
    assert seen.startswith(written.removesuffix(end))


@every_api
def test_a_recipient_in_the_reasoning_is_no_head_when_it_is_read_back(api):
    """The model thinks about a call; the next message has the marker."""
    tok = TOKENIZERS["gpt-oss"]
    why = WHY.replace("the tool.", "to call to=functions.get_weather now.")
    written = why + ON + NOTE + ON + CALL
    raw = {"reasoning_field": "none"} if api == "chat" else {"route_thinking": False}
    turn = returned(api, answered(tok, api, written, **raw))
    assert shown(tok, api, turn).startswith(written)


@pytest.mark.parametrize("api", ["messages", "responses"])
def test_a_note_that_is_read_back_keeps_the_line_break_at_its_end(api):
    tok = TOKENIZERS["gpt-oss"]
    written = NOTE + "\n" + ON + WHY + ON + CALL
    turn = returned(api, answered(tok, api, written, route_thinking=False))
    assert shown(tok, api, turn).startswith(written)


@every_api
def test_text_in_front_of_the_first_head_is_kept(api):
    """The text begins with a marker that heads nothing."""
    said = "<|channel|> is a marker.\n<|channel|>final<|message|>Yes."
    turn = turn_of(api, ("text", said))
    seen = shown(TOKENIZERS["gpt-oss"], api, [*turn, NEXT])
    assert "<|channel|> is a marker." in seen
    assert "<|channel|>final<|message|>Yes.<|end|>" in seen


@every_api
@pytest.mark.parametrize(
    "written",
    [
        WHY + ON + " to=browser.search<|channel|>analysis<|message|>{}<|call|>",
        WHY + ON + "<|channel|>commentary to=nope<|message|>{}<|call|>",
        "<|channel|>final<|message|><|return|>",
    ],
    ids=["another channel", "unknown tool", "nothing"],
)
def test_an_answer_without_a_call_that_went_out_is_taken_back(written, api):
    tok = TOKENIZERS["gpt-oss"]
    turn = returned(api, answered(tok, api, written))
    assert "And now?" in tok.decode(built(tok, api, [*turn, NEXT])[1])


@every_api
@pytest.mark.parametrize("family", ["gpt-oss", "muse", "muse 1.5", "gemma"])
def test_a_turn_the_limit_cut_is_taken_back(family, api):
    tok = TOKENIZERS[family]
    written = next(w for f, w, _ in WRITTEN if f == family)
    for cut in range(1, len(tok.encode(written)), 7):
        part = tok.decode(tok.encode(written)[:cut])
        turn = returned(api, answered(tok, api, part, finish="length"))
        assert "And now?" in tok.decode(built(tok, api, [*turn, NEXT])[1])


@every_api
def test_a_turn_without_a_word_is_taken_back(models, api, caplog):  # noqa: F811
    """This validator refuses an empty turn, and text beside a call."""
    tok = models["mistral-common"]
    empty = {"role": "assistant", "content": None}
    if api != "chat":
        empty["content"] = []
    text = tok.decode(built(tok, api, [empty, NEXT])[1])
    assert "Weather?" in text and "And now?" in text
    place = turns.describe(tok)["without_reasoning"]
    assert place == "left out, the template takes none"


def test_health_says_where_text_in_front_of_a_call_goes():
    places = {name: turns.describe(tok) for name, tok in TOKENIZERS.items()}
    parts, apart = "as the model writes it", "in a message in front of the call"
    behind, together = "behind the reasoning", "in the message of the call"
    late = f"{together}, which the template writes behind the result"
    assert places == {
        name: {"with_reasoning": first, "without_reasoning": second}
        for name, first, second in (
            ("gpt-oss", parts, parts),
            ("muse", parts, parts),
            ("muse 1.5", parts, parts),
            ("gemma", apart, apart),
            ("gemma, earlier", apart, apart),
            ("text behind the results", late, late),
            ("no text beside a call", behind, together),
        )
    }


def test_a_changed_template_of_gpt_oss_stays_as_it_is():
    """The edits are made to the authors' own passages, all or none."""
    text = chat_template("gpt-oss-20b")
    theirs = text.replace('{%- if "tool_calls" in message %}', "{%- if false %}")
    tok = tokenizer(HARMONY_SPECIALS, theirs, "<|call|>")
    assert tok._tokenizer.chat_template == theirs
    assert TOKENIZERS["gpt-oss"]._tokenizer.chat_template != text


def test_the_later_template_of_gemma_only_ends_its_loops():
    text = chat_template("gemma-4-12b")
    edited = TOKENIZERS["gemma"]._tokenizer.chat_template
    assert edited != text and edited.replace("{%- break -%}", "") == text


@pytest.mark.parametrize(
    "family", ["gpt-oss", "muse", "muse 1.5", "gemma", "gemma, earlier"]
)
def test_a_long_tool_loop_takes_time_in_step_with_its_length(family):
    tok = TOKENIZERS[family]

    def seconds(calls):
        turn = []
        for i in range(calls):
            call = ("call", f"call{i:05}", "get_weather")
            turn += turn_of("messages", ("text", "I look."), call)
            turn += results_of("messages", **{call[1]: "sunny"})
        body = {**APIS["messages"][3], "messages": [QUESTION, *turn]}
        req = messages.parse_messages_request(body, "m").chat
        took = []
        for _ in range(3):
            began = time.process_time()
            written = chat._template_messages(tok, req)
            tok._tokenizer.apply_chat_template(written, tokenize=False)
            took.append(time.process_time() - began)
        return min(took)

    seconds(10)
    assert in_step(seconds, 200)

"""Every system message reaches the model, also a second one at the start and one
inside the conversation. That one is marked as the system's, and nothing in front
of it changes, so the prompt cache holds."""

import http.client
import json
import re
import threading
import time
from types import SimpleNamespace

import pytest

from mlx_beam import renderer
from mlx_beam._vendor.mlx_lm import tokenizer_utils
from mlx_beam._vendor.mlx_lm.chat_templates import deepseek_v32
from mlx_beam._vendor.mlx_lm.tool_parsers import json_tools
from mlx_beam.api import chat, messages, responses, roles
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.reasoning import template_variables
from mlx_beam.engine import Engine
from mlx_beam.server import BeamServer, Served
from tests import test_families as families
from tests.test_quantized_kv import tiny_llama
from tests.test_qwen4_serving import write_format_files
from tests.test_renderer import tekken, tekken_folder  # noqa: F401 - fixtures

FRAMES = ("<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|end|>")
TURN = (
    "<|{{ m.role }}|>"
    "{% if m.reasoning_content and (keeps or loop.index0 > last.user) %}"
    "{{ m.reasoning_content }} {% endif %}{{ m.content }} "
    "{% for c in m.tool_calls or [] %}{{ c.function | tojson }} {% endfor %}<|end|>"
)
LAST_USER = (
    "{% set last = namespace(user=0) %}{% for m in messages %}"
    "{% if m.role == 'user' %}{% set last.user = loop.index0 %}{% endif %}{% endfor %}"
)
FIRST_ONLY = (
    "{% if m.role == 'system' and not loop.first %}"
    "{{ raise_exception('System message must be at the beginning.') }}{% endif %}"
)
PROMPT = "{% if add_generation_prompt %}<|assistant|>{% endif %}"


TOOLS = "{% if loop.index0 == last.user and tools %}{{ tools | tojson }} {% endif %}"
REPEATED = (
    "{% if tools and (loop.first or m.role == 'system') %}{{ tools | tojson }} "
    "{% endif %}"
)
OWN_PROMPT = (
    "{% if not messages | selectattr('role', 'equalto', 'system') | list %}"
    "<|system|> be kind <|end|> {% endif %}"
)


def template(first_only: bool, keeps_reasoning: bool, tools: str = "") -> str:
    keeps = f"{{% set keeps = {'true' if keeps_reasoning else 'false'} %}}"
    turn = (FIRST_ONLY if first_only else "") + tools + TURN
    listed = "" if tools else "{{ tools | tojson if tools }}"
    return f"{keeps}{listed}{LAST_USER}{{% for m in messages %}}{turn}{{% endfor %}}{PROMPT}"


class Words(families.FakeHF):
    """Splits at punctuation too, as real tokenizers do: a tag costs tokens."""

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in families._split_specials(text, self._specials):
            whole = piece in self._specials
            for word in [piece] if whole else re.findall(r" ?\w+|\W", piece):
                ids.append(self._vocab.setdefault(word, len(self._vocab) + 1))
        return ids

    def decode(self, ids, **kw):
        back = {i: t for t, i in self._vocab.items()}
        return "".join(back.get(i, "?") for i in ids)


# As the two above, by a switch of the template; it keeps the reasoning by default.
SWITCHED = template(True, True).replace(
    "{% set keeps = true %}", "{% set keeps = preserve_thinking is not false %}"
)
# A name that no list of switches has.
UNLISTED = SWITCHED.replace("preserve_thinking", "keep_cots")
# The same under the other name of the switch, which here drops it when it is on.
RENAMED = SWITCHED.replace(
    "preserve_thinking is not false", "not ( thinking is defined and thinking )"
)


def wrapper(text: str) -> tokenizer_utils.TokenizerWrapper:
    return tokenizer_utils.TokenizerWrapper(
        Words(FRAMES, text),
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        tool_parser=json_tools.parse_tool_call,
    )


def deepseek() -> tokenizer_utils.TokenizerWrapper:
    """The renderer in Python: `enable_thinking` decides here which reasoning of
    the earlier turns it writes."""
    marks = ("<｜User｜>", "<｜Assistant｜>", "<think>", "</think>")
    return tokenizer_utils.TokenizerWrapper(
        Words(marks, "{{ tools }}"),
        chat_template=deepseek_v32.apply_chat_template,
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        tool_parser=json_tools.parse_tool_call,
    )


@pytest.fixture(scope="module")
def models(tmp_path_factory, tekken):  # noqa: F811
    folder = write_format_files(tmp_path_factory.mktemp("qwen4_format"))
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    arguments = dict(renderer.choose(folder).tokenizer_kwargs)
    return {
        "any place": wrapper(template(False, False)),
        "first only": wrapper(template(True, True)),
        "first only, reasoning of the last turn": wrapper(template(True, False)),
        "first only, tools at the last question": wrapper(template(True, True, TOOLS)),
        "first only, a switch for the reasoning": wrapper(SWITCHED),
        "first only, the switch named thinking": wrapper(RENAMED),
        "first only, a switch of its own name": wrapper(UNLISTED),
        "a system prompt behind a switch": wrapper(
            "{% if helpful %}" + OWN_PROMPT + "{% endif %}" + template(False, True)
        ),
        "deepseek": deepseek(),
        "tools at every system message": wrapper(template(False, True, REPEATED)),
        "a system prompt of its own": wrapper(OWN_PROMPT + template(False, True)),
        "gpt-oss": families.wrapper(families.HARMONY_SPECIALS, "gpt-oss-20b", Words),
        "muse": families.wrapper(families.MUSE_SPECIALS, "muse-glimmer-30b", Words),
        "qwen4": tokenizer_utils.load(folder, arguments),
        "mistral-common": tekken,
    }


APART = ("in the user message", "as a user message", "in the next user message")
PLACES = {
    "any place": ("in place", "in place", "in place"),
    "first only": APART,
    "first only, reasoning of the last turn": (
        "in the user message",
        "in the tool result",
        "in the next user message",
    ),
    "first only, tools at the last question": (
        "in the user message",
        "in the tool result",
        "in the next user message",
    ),
    # What holds in one position of the switch alone is no place.
    "first only, a switch for the reasoning": (
        "in the user message",
        "in the tool result",
        "in the next user message",
    ),
    "first only, the switch named thinking": (
        "in the user message",
        "in the tool result",
        "in the next user message",
    ),
    "first only, a switch of its own name": (
        "in the user message",
        "in the tool result",
        "in the next user message",
    ),
    "a system prompt behind a switch": APART,
    "deepseek": (
        "in the user message",
        "in the tool result",
        "in the next user message",
    ),
    # Its template reads the first system message and drops every other.
    "gpt-oss": APART,
    "tools at every system message": APART,
    # It writes its own only where the conversation has no system message.
    "a system prompt of its own": APART,
    # It does both.
    "muse": APART,
    "qwen4": ("in place", "in place", "in place"),
    # This version of the format moves the system prompt to the last user message.
    "mistral-common": (
        "in the user message",
        "in the tool result",
        "in the next user message",
    ),
}
NOTE = "the tests ran"
SYSTEM = {"role": "system", "content": NOTE}
HEAD = {"role": "system", "content": "be brief"}
CALL = {
    "id": "call00001",
    "type": "function",
    "function": {"name": "look", "arguments": '{"a": "b"}'},
}
CALLS = {"role": "assistant", "content": "", "tool_calls": [CALL]}
RESULT = {"role": "tool", "tool_call_id": "call00001", "content": "one result"}


# Where the prompt has room for one system message at its start.
ONE_AT_THE_START = (
    "first only",
    "first only, reasoning of the last turn",
    "first only, tools at the last question",
    "first only, a switch for the reasoning",
    "first only, the switch named thinking",
    "first only, a switch of its own name",
    "deepseek",
    "tools at every system message",
    "muse",
    "gpt-oss",
)


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def answer(text: str) -> dict:
    return {"role": "assistant", "content": text}


USER = [user("hi")]


AFTER = {
    "user": [HEAD, user("first question")],
    "tool": [HEAD, user("first question"), CALLS, RESULT],
    "assistant": [HEAD, user("first question"), answer("first answer")],
}


def prompt(tok, turns: list[dict], start: bool = False, **fields):
    """The prompt's ids; with `start`, up to the turn the model is to write."""
    # Some of the models do not think, and are told to all the same.
    defaults = RequestDefaults(compatibility_mode="reasoning")
    req = chat.parse_chat_request({"messages": turns, **fields}, "m", defaults)
    tokens = chat.build_prompt(tok, req)
    return tokens[: req.assistant_start] if start else tokens


def shared(a: list[int], b: list[int]) -> int:
    pairs = enumerate(zip(a, b, strict=False))
    return next((i for i, (x, y) in pairs if x != y), min(len(a), len(b)))


@pytest.mark.parametrize("name", PLACES)
def test_where_a_template_takes_a_system_message_is_measured(models, name):
    places = roles.system_places(models[name]).inside
    assert (places["user"], places["tool"], places["assistant"]) == PLACES[name]


AT_THE_END = "{% if add_generation_prompt and messages[-1].role == 'system' %}"
ONE = "{% if messages | selectattr('role', 'equalto', 'system') | list | length < 2 %}"


@pytest.mark.parametrize(
    "front, behind",
    [
        (AT_THE_END + "{{ raise_exception('') }}{% endif %}", ""),
        (AT_THE_END + "be quick {% endif %}", ""),
        ("", ONE + "go{% endif %}"),
    ],
)
def test_a_place_is_none_where_the_rest_of_the_prompt_changes(front, behind):
    text = front + template(False, True).replace(PROMPT, behind + PROMPT)
    places = roles.system_places(wrapper(text)).inside
    assert (places["user"], places["tool"], places["assistant"]) == APART


@pytest.mark.parametrize("name", PLACES)
@pytest.mark.parametrize("before", ["user", "tool"])
def test_the_model_reads_it_where_it_stands_as_the_systems(models, name, before):
    tok = models[name]
    text = tok.decode(prompt(tok, [*AFTER[before], SYSTEM]))
    last = "question" if before == "user" else "one result"
    assert text.count(NOTE) == 1
    assert text.index("be brief") < text.index(last) < text.index(NOTE)
    behind_the_question = text[text.index(last) :]
    in_place = roles.system_places(tok).inside[before] == "in place"
    marked = "system-reminder" in behind_the_question
    assert marked is not in_place
    assert not in_place or "system" in behind_the_question


TOOL = {
    "type": "function",
    "function": {
        "name": "look",
        "description": "looks " + "around " * 40,
        "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
    },
}


@pytest.mark.parametrize("name", PLACES)
@pytest.mark.parametrize("before", AFTER)
@pytest.mark.parametrize("head", [True, False])
def test_it_adds_itself_to_the_prompt_and_nothing_else(models, name, before, head):
    tok = models[name]
    if name == "deepseek" and not head:
        pytest.skip("it writes the tools into the system message alone")
    turns = [*AFTER[before], *([user("go on")] if before == "assistant" else [])]
    turns = turns if head else turns[1:]
    at = len(AFTER[before]) - (not head)
    noted = [*turns[:at], SYSTEM, *turns[at:]]
    without, written = (prompt(tok, t, tools=[TOOL]) for t in (turns, noted))
    assert tok.decode(written).count("around " * 40) == 1
    assert len(written) - len(without) < 40


@pytest.mark.parametrize("name", PLACES)
@pytest.mark.parametrize("before", ["user", "tool"])
@pytest.mark.parametrize("head", [True, False])
def test_nothing_in_front_of_it_changes_when_it_comes_or_later(
    models, name, before, head
):
    tok = models[name]
    turns = AFTER[before][not head :]
    without = prompt(tok, turns, start=True)
    asked = prompt(tok, [*turns, SYSTEM], start=True)
    # Up to the last word, which may join the line break behind it.
    last = "first" if before == "user" else "one"
    assert last in tok.decode(without[: shared(without, asked)])
    on = [answer("second answer"), user("last question"), SYSTEM]
    if before == "tool":  # The loop goes on: no template drops its reasoning.
        on = [{**CALLS, "tool_calls": [{**CALL, "id": "call00002"}]}]
        on += [{**RESULT, "tool_call_id": "call00002"}, SYSTEM]
    later = prompt(tok, [*turns, SYSTEM, *on])
    if shared(without, prompt(tok, [*turns, *on[:-1]])) == len(without):
        assert shared(asked, later) == len(asked)
    else:
        assert name == "mistral-common" and before == "user"


@pytest.mark.parametrize("name", PLACES)
def test_several_in_a_row_keep_their_order(models, name):
    tok = models[name]
    rows = [{"role": "system", "content": f"note {word}"} for word in ("one", "two")]
    for before in ("user", "tool"):
        text = tok.decode(prompt(tok, [*AFTER[before], *rows]))
        assert text.index("note one") < text.index("note two")
        first = prompt(tok, [*AFTER[before], rows[0]], start=True)
        both = prompt(tok, [*AFTER[before], *rows], start=True)
        assert "note" in tok.decode(first[: shared(first, both)])


@pytest.mark.parametrize("name", PLACES)
def test_one_between_an_answer_and_a_question_stands_there(models, name):
    tok = models[name]
    text = tok.decode(prompt(tok, [*AFTER["assistant"], SYSTEM, user("last question")]))
    assert text.index("first answer") < text.index(NOTE) < text.index("last question")


def test_a_row_of_both_roles_keeps_its_order():
    """Where one of them has no place, the other one goes with it."""
    refuses = "{% if m.role == 'system' and not loop.first %}{{ raise_exception('') }}"
    tok = wrapper("{# developer #}" + template(False, True, refuses + "{% endif %}"))
    places = roles.system_places(tok)
    assert "assistant" in places.developer and places.inside["assistant"] != "in place"
    row = [{"role": role, "content": f"note {role}"} for role in roles.SYSTEM_ROLES]
    for notes in (row, row[::-1]):
        text = tok.decode(prompt(tok, [*AFTER["assistant"], *notes, user("go on")]))
        first, second = (text.index(note["content"]) for note in notes)
        assert first < second < text.index("go on")


def test_a_template_that_writes_it_twice_gives_it_no_place():
    twice = "{% if m.role == 'system' and not loop.first %}{{ m.content }} {% endif %}"
    places = roles.system_places(wrapper(template(False, True, twice))).inside
    assert (places["user"], places["tool"], places["assistant"]) == APART


NOTES = [SYSTEM] * 30_000


@pytest.mark.parametrize(
    "turns",
    [
        [*USER, *NOTES],
        [*USER, *NOTES, answer("a"), *USER],
        [*USER, SYSTEM, answer("a")] * 10_000 + USER,
    ],
    ids=["at the end", "in the middle", "behind each question"],
)
@pytest.mark.parametrize("name", ["any place", "first only"])
def test_a_long_conversation_of_short_messages_is_read_in_one_pass(models, name, turns):
    roles.system_places(models[name])
    began = time.perf_counter()
    body = {"messages": turns, "max_tokens": 1}
    req = messages.parse_messages_request(body, "m").chat
    placed = roles.for_template(models[name], req.messages)
    # A fraction of a second; with a look at the rest for each message, over 10.
    assert time.perf_counter() - began < 5
    notes = sum(m["role"] == "system" for m in turns)
    assert sum(str(m["content"]).count(NOTE) for m in placed) == notes


def test_many_calls_in_a_turn_are_answered_in_one_pass():
    calls = range(40_000)
    kinds = ("function_call", "function_call_output")
    items = [
        {"type": k, "call_id": f"c{i}", "output": ""} for k in kinds for i in calls
    ]
    began = time.perf_counter()
    said = responses.items_to_messages(items, None, [])
    assert time.perf_counter() - began < 5 and len(said) == len(calls) + 1


@pytest.mark.parametrize("name", ["first only", "gpt-oss"])
def test_one_between_an_answer_and_a_question_joins_the_question(models, name):
    turns = [*AFTER["assistant"], SYSTEM, user("last question")]
    joined = f"<system-reminder>\n{NOTE}\n</system-reminder>\n\nlast question"
    told = roles.for_template(models[name], turns)
    assert told == [*AFTER["assistant"], user(joined)]


@pytest.mark.parametrize("name", ["first only", "gpt-oss"])
def test_one_behind_an_answer_at_the_end_is_a_turn_of_its_own(models, name):
    tok = models[name]
    turns = roles.for_template(tok, [*AFTER["assistant"], SYSTEM])
    assert turns[-1]["role"] == "user" and NOTE in turns[-1]["content"]
    assert turns[-2] == AFTER["assistant"][-1]


@pytest.mark.parametrize("roles_sent", [("system", "system"), ("system", "developer")])
@pytest.mark.parametrize("name", PLACES)
def test_the_model_reads_every_system_message_at_the_start(models, name, roles_sent):
    tok = models[name]
    start = [
        {"role": role, "content": f"rule {word}"}
        for role, word in zip(roles_sent, ("one", "two"), strict=True)
    ]
    turns = [*start, user("first question")]
    ids = prompt(tok, turns)
    text = tok.decode(ids)
    assert text.count("rule one") == text.count("rule two") == 1
    assert text.index("rule one") < text.index("rule two") < text.index("question")
    if name in ONE_AT_THE_START:
        assert roles.system_places(tok).start == "joined into one"
        joined = {"role": "system", "content": "rule one\n\nrule two"}
        assert ids == prompt(tok, [joined, user("first question")])
    else:
        assert roles.system_places(tok).start == "one by one"
        assert roles.for_template(tok, turns)[1]["content"] == "rule two"
    # The same through the API that sends one of them in a field of its own.
    body = {"instructions": "rule one", "input": turns[1:]}
    req = responses.parse_responses_request(body, "m").chat
    assert chat.build_prompt(tok, req) == ids
    # With one inside the conversation too, the start stays as it is.
    later = prompt(tok, [*turns, SYSTEM])
    until = prompt(tok, turns, start=True)
    assert "first" in tok.decode(until[: shared(until, later)])


@pytest.mark.parametrize("before", ["user", "tool"])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "name, switch",
    [
        ("first only, a switch for the reasoning", "preserve_thinking"),
        ("first only, the switch named thinking", "enable_thinking"),
        ("first only, a switch of its own name", "keep_cots"),
        ("deepseek", "enable_thinking"),
        ("qwen4", "enable_thinking"),
        ("any place", "enable_thinking"),
    ],
)
def test_a_switch_that_a_conversation_changes_moves_nothing(
    models, name, switch, first, before
):
    tok = models[name]
    thought = {**CALLS, "reasoning_content": "because"}
    turns = [thought if m is CALLS else m for m in AFTER[before]]
    on = [answer("an answer"), user("last question")]
    one, other = ({switch: value} for value in (first, not first))

    def kept(*note: dict) -> str:
        """What the next request has of this one's prompt."""
        asked = prompt(tok, [*turns, *note], start=True, chat_template_kwargs=one)
        later = prompt(tok, [*turns, *note, *on], chat_template_kwargs=other)
        return tok.decode(asked[: shared(asked, later)])

    without = kept()
    last = "first question" if before == "user" else "one result"
    if last in without:
        assert NOTE in kept(SYSTEM)
    else:  # The switch itself changes what stands in front.
        assert kept(SYSTEM) == without


def positions(tok) -> list[dict]:
    return roles._positions(tok, {})[0]


@pytest.mark.parametrize("thinks", [True, False])
def test_a_switch_that_counts_in_one_position_of_thinking_is_found(thinks):
    """In the one that is not the default."""
    on = "" if thinks else "not "
    keeps = f"{on}enable_thinking or keep_cots is not false"
    default = f"enable_thinking | default({str(thinks).lower()})"
    shown = f"{{% set enable_thinking = {default} %}}"
    shown += "{% if enable_thinking %}on {% endif %}"
    tok = wrapper(shown + SWITCHED.replace("preserve_thinking is not false", keeps))
    assert {"enable_thinking": not thinks, "keep_cots": False} in positions(tok)
    assert roles.system_places(tok).inside["tool"] == "in the tool result"


@pytest.mark.parametrize("name", ["first only, a switch of its own name", "muse"])
def test_named_templates_are_read_as_one_text_is(models, name):
    text = models[name]._tokenizer.chat_template
    one, named = wrapper(text), wrapper(text)
    named._tokenizer = NamedTemplates(FRAMES, {"default": text, "tool_use": text})
    assert template_variables(named) == template_variables(one)
    assert roles.system_places(named) == roles.system_places(one)


class NamedTemplates(Words):
    def apply_chat_template(self, *args, tools=None, **kwargs):
        name = "tool_use" if tools else "default"
        return Words(self._specials, self.chat_template[name]).apply_chat_template(
            *args, tools=tools, **kwargs
        )


def test_what_a_template_assigns_itself_is_tried_last():
    text = (
        "{% macro f(argued) %}{{ argued }}{% endmacro %}{% for turned in [] %}"
        "{% set own = 1 %}{% endfor %}{% if own %}{% endif %}{{ turned }}{{ argued }}"
        "{% set kept = kept | default(true) %}"
        "{% if given is not defined %}{% set given = false %}{% endif %}{{ asked }}"
    )
    outside, assigned = ("asked", "given", "kept"), ("argued", "own", "turned")
    assert template_variables(wrapper(text)) == (*outside, *assigned)


@pytest.mark.parametrize(
    "front, behind, value",
    [
        (
            "{% if keep_cots is none %}{% set keep_cots = true %}{% endif %}",
            "",
            False,
        ),
        ("", "{% for m in messages %}{% set keep_cots = 1 %}{% endfor %}", False),
        ("{% set keep_cots = keep_cots or false %}", "", True),
    ],
    ids=["where it is none", "later in a loop", "to itself or false"],
)
def test_a_switch_that_the_template_also_assigns_is_found(front, behind, value):
    tok = wrapper(front + UNLISTED + behind)
    assert {"keep_cots": value} in positions(tok)
    assert roles.system_places(tok).inside["tool"] == "in the tool result"


# Refuses tools without a system prompt.
REFUSES = (
    "{%% if %s and tools and messages[0].role != 'system' %%}"
    "{{ raise_exception('no system prompt') }}{%% endif %%}"
)


def test_a_value_that_breaks_a_conversation_counts_as_left_out(caplog):
    tok = wrapper(REFUSES % "keep_cots is false" + UNLISTED)
    told = roles.describe(tok)["system_measured"]
    assert (told["combinations_tried"], told["combinations"]) == (1, 2)
    assert "1 of 2 combinations" in caplog.text


def test_a_value_with_which_nothing_renders_is_not_left_out():
    refuses = "{% if strict %}{{ raise_exception('not here') }}{% endif %}"
    tried, coverage = roles._positions(wrapper(refuses + template(False, True)), {})
    assert tried == [{}] and coverage.is_full


def test_a_value_that_refuses_the_message_alone_is_tried():
    refuses = (
        "{% if strict and messages[1:] | selectattr('role', 'equalto', 'system') "
        "| list %}{{ raise_exception('at the start') }}{% endif %}"
    )
    tok = wrapper(refuses + template(False, True))
    assert positions(tok) == [{}, {"strict": True}]
    assert "in place" not in roles.system_places(tok).inside.values()


def test_a_switch_is_looked_for_where_thinking_breaks_no_conversation():
    """On it breaks one; the switch counts only with it off."""
    off = "{% if enable_thinking is false %}off {% endif %}"
    keeps = "enable_thinking is not false or keep_cots is not false"
    switched = SWITCHED.replace("preserve_thinking is not false", keeps)
    tok = wrapper(REFUSES % "enable_thinking" + off + switched)
    # The default is neither on nor off here.
    tried, _ = roles._positions(tok, {"enable_thinking": None})
    assert {"enable_thinking": False, "keep_cots": False} in tried


def test_a_switch_that_breaks_a_conversation_only_with_thinking_is_tried():
    on = "{% if enable_thinking %}on {% endif %}"
    refuses = REFUSES % "keep_cots is false and enable_thinking"
    tok = wrapper(refuses + on + UNLISTED)
    assert {"keep_cots": False} in positions(tok)
    assert roles.system_places(tok).inside["tool"] == "in the tool result"


def test_the_arguments_of_the_server_are_measured_too():
    """Also one that is no switch: only this value drops the reasoning."""
    drops = SWITCHED.replace("preserve_thinking is not false", "kept != 'none'")
    limits = {"max_context": None, "max_prompt_tokens": None}
    engine = SimpleNamespace(health=dict, model=None, **limits)
    for args, place in (({}, "as a user"), ({"kept": "none"}, "in the tool result")):
        defaults = RequestDefaults(chat_template_args=args)
        tok = wrapper(drops)
        Served(engine, tok, "tiny", defaults=defaults)
        assert roles.system_places(tok).inside["tool"].startswith(place)
    # An effort word is no text for the template: it gets it translated.
    refuses = "{% if reasoning_effort %}{{ raise_exception('') }}{% endif %}"
    defaults = RequestDefaults(chat_template_args={"reasoning_effort": "low"})
    tok = wrapper(refuses + drops)
    Served(engine, tok, "tiny", defaults=defaults)
    assert not roles.system_places(tok).unmeasured


def counted(text: str):
    """A tokenizer that counts its renders."""
    tok = wrapper(text)
    render, calls = tok._tokenizer.apply_chat_template, []

    def apply_chat_template(*args, **kwargs):
        calls.append(kwargs)
        return render(*args, **kwargs)

    tok._tokenizer.apply_chat_template = apply_chat_template
    return tok, calls


def test_a_measurement_that_tried_all_is_silent(models, caplog):
    for name in (
        "first only, a switch for the reasoning",
        "gpt-oss",
        "muse",
        "deepseek",
    ):
        roles.measure_system_places(models[name], {})
        told = roles.describe(models[name])["system_measured"]
        assert told["names"] == told["names_tried"] > 0
        assert told["combinations"] == told["combinations_tried"] > 0
    assert not caplog.records


def test_a_template_with_many_variables_is_measured_in_bounds(caplog):
    writes = "{{% if a{i:02} %}}a{i:02} {{% endif %}}"
    reads = "{{% if n{i:02} %}}{{% endif %}}"
    switches = "".join(writes.format(i=i) for i in range(40))
    others = "".join(reads.format(i=i) for i in range(200))
    # A role and a switch more to measure.
    more = "{# developer #}{% if enable_thinking %}on {% endif %}"
    for text in (switches, others, more + switches + others):
        tok, calls = counted(text + template(False, True))
        assert roles.system_places(tok).inside["user"] == "in place"
        assert len(calls) < 2500
        assert len(positions(tok)) == (1 if text is others else 8)
        # Health and the log say what was left out.
        told = roles.describe(tok)["system_measured"]
        assert told["names_tried"] == 32 < told["names"]
        assert told["combinations_tried"] == (1 if text is others else 8)
        assert (told["combinations"] > 8) is (text is not others)
        [line] = [r.getMessage() for r in caplog.records]
        assert f"32 of {told['names']} names" in line
        caplog.clear()


def test_a_switch_that_counts_without_tools_alone_is_found():
    keeps = "{% set keeps = tools or keep_cots is not false %}"
    tok = wrapper(SWITCHED.replace(SWITCHED[: SWITCHED.index("%}") + 2], keeps))
    assert {"keep_cots": False} in positions(tok)
    assert roles.system_places(tok).inside["tool"] == "in the tool result"


@pytest.mark.parametrize(
    "text",
    [
        "today {{ today }} ",
        "{{ 'today ' + (today or '') }} ",
        "{{ 'today ' + (today or '') if tools }} ",
        "{% for name in (kinds or {}).items() if tools %}{% endfor %}",
        "{% if tools and kinds %}{% for name in kinds.items() %}{% endfor %}{% endif %}",
    ],
)
def test_what_takes_no_boolean_is_no_switch(text):
    tried, coverage = roles._positions(wrapper(text + template(False, True)), {})
    assert tried == [{}] and coverage.is_full


@pytest.mark.parametrize("value", [True, False, 1, 0])
def test_the_reasoning_of_a_tool_loop_stands_as_without_the_message(models, value):
    tok = models["first only, a switch for the reasoning"]
    thought = {**CALLS, "reasoning_content": "because"}
    turns = [HEAD, user("first question"), thought, RESULT]
    args = {"chat_template_kwargs": {"preserve_thinking": value}}
    text = tok.decode(prompt(tok, [*turns, SYSTEM], **args))
    assert text.index("because") < text.index("one result") < text.index(NOTE)


def test_a_system_message_written_as_the_users_word_has_no_place_there():
    unmarked = template(False, True).replace(
        "<|{{ m.role }}|>",
        "<|{{ 'user' if m.role in ('system', 'developer') else m.role }}|>",
    )
    tok = wrapper(unmarked + "{# developer #}")
    places = roles.system_places(tok)
    assert tuple(places.inside.values()) == APART and places.developer <= {"start"}
    text = tok.decode(prompt(tok, [*AFTER["user"], SYSTEM]))
    assert f"<system-reminder>\n{NOTE}\n</system-reminder>" in text


@pytest.mark.parametrize("before", ["user", "tool", "assistant"])
def test_a_developer_message_stays_one_where_the_template_writes_it(before):
    note = {"role": "developer", "content": NOTE}
    # The template names the role, so it knows it.
    known = wrapper("{# developer #}" + template(False, True))
    turns = [*AFTER[before], note]
    assert roles.for_template(known, turns) == turns
    assert f"<|developer|>{NOTE}" in known.decode(prompt(known, turns))
    start = [HEAD, note, user("hi")]
    assert roles.for_template(known, start) == start
    # It knows the role, but not inside the conversation, or not at all.
    first = "{% if m.role == 'developer' and not loop.first %}{{ raise_exception('') }}"
    partly = wrapper(template(False, True, first + "{% endif %}"))
    unknown = wrapper(template(False, True))
    for tok in (partly, unknown):
        system = {**note, "role": "system"}
        assert roles.for_template(tok, turns) == [*AFTER[before], system]
        assert roles.for_template(tok, start) == [HEAD, system, user("hi")]


@pytest.mark.parametrize("name", PLACES)
@pytest.mark.parametrize("before", ["user", "tool"])
@pytest.mark.parametrize("empty", ["", " ", [{"type": "text", "text": ""}]])
def test_one_without_a_text_leaves_no_empty_mark(models, name, before, empty):
    tok = models[name]
    turns = [*AFTER[before], {**SYSTEM, "content": empty}]
    assert "system-reminder" not in tok.decode(prompt(tok, turns))
    if roles.system_places(tok).inside[before] != "in place":
        assert roles.for_template(tok, turns) == AFTER[before]
        assert prompt(tok, turns) == prompt(tok, AFTER[before])
        req = messages.parse_messages_request(as_messages(turns), "m")
        assert chat.build_prompt(tok, req.chat) == prompt(tok, AFTER[before])


def test_one_system_message_at_the_start_is_handed_on_as_it_is(models):
    for tok in models.values():
        turns = [HEAD, user("first question")]
        assert roles.for_template(tok, turns) == turns


def test_a_conversation_without_one_is_not_changed(models):
    for tok in models.values():
        turns = [HEAD, *AFTER["tool"][1:]]
        assert roles.for_template(tok, turns) == turns


def test_the_images_of_a_message_keep_their_order(models):
    image = {"type": "image"}
    text = {"type": "text", "text": "look"}
    turns = [{"role": "user", "content": [image, text, image]}, SYSTEM]
    [turn] = roles.for_template(models["first only"], turns)
    kinds = [part["type"] for part in turn["content"]]
    assert kinds[:3] == ["image", "text", "image"] and set(kinds[3:]) == {"text"}
    assert NOTE in "".join(p.get("text", "") for p in turn["content"])


def generation(tok, turns: list[dict]):
    req = chat.parse_chat_request({"messages": turns}, "m")
    return req, chat.to_generation_request(tok, req, max_context=512)


@pytest.mark.parametrize("name", ["any place", "first only"])
def test_the_prompt_cache_keeps_the_prompt_up_to_the_answer(models, name):
    """The next request has the message too, so it belongs in front of the point
    where the cache cuts the prompt."""
    tok = models[name]
    req, asked = generation(tok, [*AFTER["user"], SYSTEM])
    kept = tok.decode(asked.tokens[: asked.boundaries[-1]])
    assert asked.boundaries[-1] == req.assistant_start and NOTE in kept
    assert asked.resume_at == req.assistant_start
    # The same where nothing tells where the answer starts.
    req.assistant_start = 0
    bounds, _ = chat.boundaries_and_system_end(tok, req, asked.tokens)
    assert NOTE in tok.decode(asked.tokens[: bounds[-1]])


def test_a_tool_loop_does_not_resume_at_the_start_of_the_answer(models):
    _, asked = generation(models["any place"], [*AFTER["tool"], SYSTEM])
    assert asked.resume_at is None


def test_health_names_no_place_that_was_not_measured():
    refuses = wrapper("{{ raise_exception('never') }}")
    bare = SimpleNamespace(chat_template=None)
    for tok in (refuses, bare):
        told = roles.describe(tok)
        assert told["system_at_start"] is None
        assert told["system_inside"] == dict.fromkeys(
            ("after_user", "after_tool", "after_assistant")
        )
    # A format without tools: the other places were measured.
    no_tools = "{% if messages | selectattr('role', 'equalto', 'tool') | list %}"
    no_tools += "{{ raise_exception('no tools') }}{% endif %}" + template(False, True)
    told = roles.describe(wrapper(no_tools))
    assert told["system_inside"]["after_tool"] is None
    assert (
        told["system_inside"]["after_user"] == told["system_inside"]["after_assistant"]
    )
    assert (told["system_at_start"], told["system_inside"]["after_user"]) == (
        "one by one",
        "in place",
    )
    # Its switches are found without a tool call too.
    tok = wrapper(no_tools.replace("set keeps = true", "set keeps = keep_cots"))
    assert len(positions(tok)) == 2


# -- the three APIs -------------------------------------------------------------


def as_messages(turns: list[dict]) -> dict:
    """The same conversation as Anthropic writes it."""
    out = []
    for m in turns[1:]:
        if m.get("tool_calls"):
            use = {"type": "tool_use", "id": CALL["id"], "name": "look"}
            m = {"role": "assistant", "content": [{**use, "input": {"a": "b"}}]}
        elif m["role"] == "tool":
            done = {"type": "tool_result", "tool_use_id": CALL["id"]}
            m = {"role": "user", "content": [{**done, "content": m["content"]}]}
        out.append(m)
    return {"system": turns[0]["content"], "messages": out}


def as_responses(turns: list[dict], role: str) -> dict:
    out = []
    for m in turns[1:]:
        if m.get("tool_calls"):
            call = {"type": "function_call", "call_id": CALL["id"]}
            m = {**call, "name": "look", "arguments": '{"a": "b"}'}
        elif m["role"] == "tool":
            m = {"type": "function_call_output", "call_id": CALL["id"]} | {
                "output": m["content"]
            }
        elif m["role"] == "system":
            m = {**m, "role": role}
        out.append(m)
    return {"instructions": turns[0]["content"], "input": out}


@pytest.mark.parametrize("name", PLACES)
@pytest.mark.parametrize("before", ["user", "tool"])
def test_every_api_gives_the_same_prompt(models, name, before):
    tok = models[name]
    turns = [*AFTER[before], SYSTEM, answer("an answer"), user("last question")]
    want = prompt(tok, turns)
    developer = {"role": "developer", "content": NOTE}
    assert prompt(tok, [developer if m is SYSTEM else m for m in turns]) == want
    req = messages.parse_messages_request(as_messages(turns), "m")
    assert chat.build_prompt(tok, req.chat) == want
    assert messages.count_tokens(tok, req) == {"input_tokens": len(want)}
    for role in ("system", "developer"):
        req = responses.parse_responses_request(as_responses(turns, role), "m")
        assert chat.build_prompt(tok, req.chat) == want


TOOL_USE = as_messages(AFTER["tool"])["messages"][1]
TOOL_RESULT = as_messages(AFTER["tool"])["messages"][2]


@pytest.mark.parametrize(
    "turns, said",
    [
        ([SYSTEM, user("hi")], "messages[0]: a system message cannot be the first"),
        ([user("hi"), SYSTEM, user("hi")], "messages[1]: a system message must be fol"),
        ([user("hi"), answer("a"), SYSTEM], "messages[2]: a system message must dire"),
        (
            [user("hi"), TOOL_USE, SYSTEM, TOOL_RESULT],
            "messages[2]: a system message must directly follow a user message",
        ),
        # Judged together: the second one has no place either.
        ([user("hi"), SYSTEM, SYSTEM, user("hi")], "messages[1]: a system message"),
        (
            [user("hi"), {**SYSTEM, "content": [{"type": "tool_addition"}]}],
            "messages[1].content[0] has an unsupported block type 'tool_addition'",
        ),
        (
            [user("hi"), {**SYSTEM, "clear_at": "next_user_message"}],
            'messages[1].clear_at: "next_user_message" is not supported',
        ),
        (
            [user("hi"), {**SYSTEM, "output_config": {"effort": "low"}}],
            "messages[1].output_config is not supported",
        ),
        ([user("hi"), {"role": "developer", "content": "a"}], "messages[1].role must"),
    ],
)
def test_messages_refuses_what_anthropic_refuses(turns, said):
    with pytest.raises(ApiError) as refused:
        messages.parse_messages_request({"messages": turns, "max_tokens": 1}, "m")
    assert refused.value.status == 400 and said in refused.value.message


def test_messages_takes_what_anthropic_takes():
    for turns in (
        [user("hi"), SYSTEM],
        [user("hi"), SYSTEM, SYSTEM, answer("a"), user("hi")],
        [user("hi"), TOOL_USE, TOOL_RESULT, SYSTEM],
        [user("hi"), {**SYSTEM, "clear_at": "never"}],
        # Without content it has no place to keep, and nothing to say.
        [{"role": "system", "content": ""}, user("hi")],
    ):
        body = {"messages": turns, "max_tokens": 1}
        parsed = messages.parse_messages_request(body, "m").chat.messages
        notes = [m for m in turns if m["role"] == "system" and m["content"]]
        assert [m["content"] for m in parsed if m["role"] == "system"] == [
            m["content"] for m in notes
        ]


@pytest.mark.parametrize("content", [False, 0, {}, True, 1])
def test_messages_refuses_a_content_that_is_none(content):
    turns = [user("hi"), {**SYSTEM, "content": content}]
    said = r"messages\[1\].content must be a string or a list of blocks"
    with pytest.raises(ApiError, match=said):
        messages.parse_messages_request({"messages": turns, "max_tokens": 1}, "m")


@pytest.mark.parametrize("content", ["", None, [], [{"type": "text", "text": ""}]])
def test_messages_leaves_out_one_that_says_nothing(models, content):
    turns = [HEAD, user("hi"), {**SYSTEM, "content": content}]
    for tok in models.values():
        req = messages.parse_messages_request(as_messages(turns), "m")
        assert chat.build_prompt(tok, req.chat) == prompt(tok, turns[:2])


def test_chat_refuses_one_between_a_call_and_its_result():
    turns = [user("hi"), CALLS, SYSTEM, RESULT]
    with pytest.raises(ApiError, match=r"messages\[2\]: a system message stands betw"):
        chat.parse_chat_request({"messages": turns}, "m")


def test_responses_puts_one_between_a_call_and_its_output_behind_it(models):
    turns = as_responses([HEAD, user("hi"), CALLS, SYSTEM, RESULT], "developer")
    behind = as_responses([HEAD, user("hi"), CALLS, RESULT, SYSTEM], "developer")
    got, want = (
        responses.parse_responses_request(b, "m").chat for b in (turns, behind)
    )
    assert got.messages == want.messages
    # Two calls at once: behind both outputs.
    call = {"type": "function_call", "name": "look", "arguments": "{}"}
    done = {"type": "function_call_output", "output": "hi"}
    said = responses.items_to_messages(
        [
            {**call, "call_id": "a"},
            SYSTEM,
            {**call, "call_id": "b"},
            {**done, "call_id": "a"},
            {**done, "call_id": "b"},
        ],
        None,
        [],
    )
    assert [m["role"] for m in said] == ["assistant", "tool", "tool", "system"]
    # A call without an output: in front of the next message.
    turns = [{**call, "call_id": "a"}, SYSTEM, *USER]
    said = responses.items_to_messages(turns, None, [])
    assert [m["role"] for m in said] == ["assistant", "system", "user"]


def test_responses_holds_one_back_no_longer_than_to_the_next_turn():
    """Where it stands must not change once the conversation goes on."""

    def call(name: str) -> dict:
        kind = {"type": "function_call", "name": "look", "arguments": "{}"}
        return {**kind, "call_id": name}

    def done(name: str) -> dict:
        return {"type": "function_call_output", "output": "hi", "call_id": name}

    first = [call("a"), SYSTEM, call("b"), done("b")]
    before = responses.items_to_messages(first, None, [])
    assert [m["role"] for m in before] == ["assistant", "tool", "system"]
    for more in ([call("c"), done("c")], [call("c"), SYSTEM, done("c")], USER):
        later = responses.items_to_messages([*first, *more], None, [])
        assert later[:3] == before


def test_a_message_between_two_calls_loses_neither(models):
    """The template of gpt-oss writes one call per turn."""

    def item(n: str, kind: str) -> dict:
        if kind == "thought":
            text = {"type": "reasoning_text", "text": f"thought {n}"}
            return {"type": "reasoning", "summary": [], "content": [text]}
        if kind == "call":
            call = {"type": "function_call", "name": f"look_{n}", "arguments": "{}"}
            return {**call, "call_id": n}
        return {"type": "function_call_output", "call_id": n, "output": f"found {n}"}

    note = {"role": "developer", "content": NOTE}
    first, second = ([item(n, "thought"), item(n, "call")] for n in ("one", "two"))
    results = [item(n, "result") for n in ("one", "two")]
    for more in (results, [*results, *USER]):
        body = {"input": [*USER, *first, note, *second, *more]}
        req = responses.parse_responses_request(body, "m").chat
        text = models["gpt-oss"].decode(chat.build_prompt(models["gpt-oss"], req))
        words = ("thought one", "look_one", "thought two", "look_two", "found one")
        places = [text.index(word) for word in (*words, "found two")]
        assert places == sorted(places) and text.count(NOTE) == 1


def test_a_result_without_a_call_is_no_reason_to_refuse_a_system_message():
    note = {"role": "developer", "content": NOTE}
    turns = [note, {"type": "function_call_output", "output": "hi", "call_id": "a"}]
    body = {"instructions": "be brief", "input": [*turns, *USER]}
    req = responses.parse_responses_request(body, "m").chat
    assert [m["role"] for m in req.messages] == ["system", "developer", "tool", "user"]
    # Behind a result of the call too, one between two results is refused.
    calls = {**CALLS, "tool_calls": [CALL, {**CALL, "id": "call00002"}]}
    turns = [*USER, calls, RESULT, SYSTEM, {**RESULT, "tool_call_id": "call00002"}]
    with pytest.raises(ApiError, match=r"messages\[3\]: a system message stands betw"):
        chat.parse_chat_request({"messages": turns}, "m")


def test_an_error_names_the_turn_the_client_sent():
    turns = [HEAD, *AFTER["tool"][1:3], SYSTEM, RESULT, SYSTEM, *USER]
    req = responses.parse_responses_request(as_responses(turns, "developer"), "m")
    # The one between the call and its output stands behind it.
    order = ["instructions", *(f"input[{i}]" for i in (0, 1, 3, 2, 4, 5))]
    assert [place.turn for place in req.chat.places] == order
    turns = [HEAD, *AFTER["tool"][1:], SYSTEM]
    req = messages.parse_messages_request(as_messages(turns), "m")
    order = ["messages[0]", "messages[1]", "messages[2].content[0]", "messages[3]"]
    assert [place.turn for place in req.chat.places] == ["system", *order]


# -- the server -----------------------------------------------------------------


@pytest.mark.parametrize("first_only", [False, True])
def test_the_prompt_cache_reads_what_stands_in_front_of_it(first_only):
    tok = wrapper(template(first_only, True))
    engine = Engine(tiny_llama(), max_context=512).start()
    served = Served(engine, tok, "tiny")
    # Measured at the start: no request waits for it.
    assert tok._system_places
    places = served.health()["template"]["roles"]["system_inside"]
    assert places["after_user"] == ("in the user message" if first_only else "in place")
    httpd = BeamServer(served, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()

    def ask(turns: list[dict]) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=60)
        body = {"messages": turns, "max_tokens": 2, "temperature": 0}
        conn.request("POST", "/v1/messages", body=json.dumps(body).encode())
        answered = conn.getresponse()
        out = json.loads(answered.read())
        assert answered.status == 200, out
        return out["usage"]

    long = " ".join(f"word{i}" for i in range(12))
    try:
        ask([user(long)])
        noted = ask([user(long), SYSTEM])
        went_on = ask([user(long), SYSTEM, answer("w"), user("last"), SYSTEM])
    finally:
        httpd.shutdown()
        engine.stop()
    # The question, then the question and the note, come from the cache.
    assert noted["cache_read_input_tokens"] >= 12
    assert went_on["cache_read_input_tokens"] > noted["cache_read_input_tokens"]

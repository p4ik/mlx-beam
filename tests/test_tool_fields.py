"""A tool needs a name alone: `description` and `parameters` are optional at OpenAI,
and no parameters means that the function takes none."""

import pytest

from mlx_beam.api.errors import ApiError
from tests.test_own_turns import APIS, QUESTION, TOKENIZERS, every_api
from tests.test_renderer import tekken, tekken_folder  # noqa: F401 - fixtures
from tests.test_system_inside import models  # noqa: F401 - a fixture

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}}
EMPTY = {"type": "object", "properties": {}}
FUNCTIONS = {
    "a name alone": {"name": "look_up"},
    "no description": {"name": "look_up", "parameters": SCHEMA},
    "no parameters": {"name": "look_up", "description": "Looks up."},
    "null": {"name": "look_up", "description": None, "parameters": None},
}
every_function = pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS)
# The authors' templates that fail without a field.
STRICT = ("gpt-oss", "muse")


def tool_of(api, function):
    if api == "chat":
        return {"type": "function", "function": function}
    if api == "responses":
        return {"type": "function", **function}
    renamed = {"parameters": "input_schema"}
    return {renamed.get(field, field): value for field, value in function.items()}


def taken(tok, api, function, turns=()):
    """The request with this tool, and what goes to the engine."""
    module, parse, _, body = APIS[api]
    key = "input" if api == "responses" else "messages"
    body = {**body, key: [*turns, QUESTION], "tools": [tool_of(api, function)]}
    req = parse(body, "m")
    try:
        return getattr(req, "chat", req), module.to_generation_request(tok, req)
    except ApiError as e:
        pytest.fail(f"refused: {e.message}")


@every_function
@every_api
@pytest.mark.parametrize("name", [*TOKENIZERS, "qwen4", "mistral-common"])
def test_a_tool_needs_a_name_alone(models, name, api, function):  # noqa: F811
    tok = TOKENIZERS.get(name) or models[name]
    assert "look_up" in tok.decode(taken(tok, api, function)[1].tokens)


@every_function
@pytest.mark.parametrize("name", [n for n in TOKENIZERS if n not in STRICT])
def test_a_template_that_takes_the_tool_gets_it_as_it_came(name, function):
    tok, tools = TOKENIZERS[name], [tool_of("chat", function)]
    want = tok.apply_chat_template(
        [QUESTION], tools=tools, add_generation_prompt=True, tokenize=True
    )
    assert taken(tok, "chat", function)[1].tokens == want


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("name", STRICT)
def test_a_field_left_out_says_that_there_is_nothing(name, api):
    """The same prompt as with the empty value, up to the boundaries in it, and the
    calls are held to no schema that the client did not send."""
    tok = TOKENIZERS[name]
    before = [
        {"role": "system", "content": "Be brief."},
        {**QUESTION, "content": "Hi."},
        {"role": "assistant", "content": "Hello."},
    ]
    empty = {"name": "look_up", "description": "", "parameters": EMPTY}
    want = taken(tok, api, empty, before)[1]
    req, got = taken(tok, api, FUNCTIONS["a name alone"], before)
    assert got.tokens == want.tokens
    assert got.boundaries == want.boundaries and len(got.boundaries) > 1
    assert req.tools[0]["function"] == {"name": "look_up"}


def test_only_a_tool_that_leaves_a_field_out_has_the_template_measured(monkeypatch):
    tok = TOKENIZERS["muse"]
    monkeypatch.setattr(tok, "_needed_tool_fields", None, raising=False)
    whole = {"name": "look_up", "description": "Looks up.", "parameters": SCHEMA}
    taken(tok, "chat", whole)
    assert tok._needed_tool_fields is None
    taken(tok, "chat", FUNCTIONS["a name alone"])
    assert tok._needed_tool_fields == ("description", "parameters")

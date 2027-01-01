"""The tool-call repair ladder: strict, repaired, coerced - each rung
validated against the declared schema, nothing invented, every action
reported; what no rung makes valid comes back as text."""

import json

import pytest

from mlx_beam._vendor.mlx_lm.tool_parsers import json_tools
from mlx_beam.api import repair
from mlx_beam.api.text import ToolCallParser

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "units": {"type": "string"},
        "opts": {"type": "object"},
        "flag": {"type": "boolean"},
    },
    "required": ["city"],
    "additionalProperties": False,
}
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": SCHEMA}}]
STRICT = [{"type": "function", "function": {**TOOLS[0]["function"], "strict": True}}]


def parse(text, tools=TOOLS, closed=True, dialect="json_tools"):
    p = ToolCallParser(
        json_tools.parse_tool_call,
        tools,
        streaming=False,
        start="<tool_call>",
        end="</tool_call>",
        dialect=dialect,
    )
    calls, unparsed = p([(text, closed)])
    return calls, unparsed


def test_strict_call_passes_untouched():
    calls, unparsed = parse(
        '{"name": "weather", "arguments": {"city": "Oslo", "days": 2}}'
    )
    assert not unparsed and "repair_actions" not in calls[0]
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Oslo", "days": 2}


def test_every_call_of_a_block_is_counted_at_its_own_rung():
    """One block with a list of three calls, one of them coerced; and a block
    whose first call stands while the text behind it comes back."""
    call = {"name": "weather", "arguments": {"city": "Oslo", "days": 2}}
    text_for_a_number = {**call, "arguments": {"city": "Oslo", "days": "2"}}
    before = dict(repair.STATS)
    calls, unparsed = parse(json.dumps([call, text_for_a_number, call]))
    assert len(calls) == 3 and not unparsed
    counted = {rung: n - before[rung] for rung, n in repair.STATS.items()}
    assert counted == {
        **dict.fromkeys(before, 0),
        "strict": 2,
        "coerced": 1,
    }
    before = dict(repair.STATS)
    parser = ToolCallParser(
        json_tools.parse_tool_call, TOOLS, streaming=False, start="[CALL]"
    )
    calls, unparsed = parser([(f"{json.dumps(call)}[CALL]not a call", True)])
    assert len(calls) == 1 and unparsed == ["[CALL]not a call"]
    counted = {rung: n - before[rung] for rung, n in repair.STATS.items()}
    assert counted == {**dict.fromkeys(before, 0), "strict": 1, "failed": 1}


def test_mended_json_is_read_and_reported():
    before = dict(repair.STATS)
    text = (
        "```json\n{'name': 'weather', 'arguments': {'city': 'Oslo', 'flag': True,}\n```"
    )
    calls, unparsed = parse(text)
    assert not unparsed and calls[0]["repair_actions"] == ["json repaired"]
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "city": "Oslo",
        "flag": True,
    }
    assert repair.STATS["repaired"] == before["repaired"] + 1
    # Braces left open at the end are closed.
    calls, unparsed = parse('{"name": "weather", "arguments": {"city": "Oslo"')
    assert not unparsed and json.loads(calls[0]["function"]["arguments"]) == {
        "city": "Oslo"
    }


def test_a_code_fence_goes_with_its_white_space_and_an_open_string_keeps_its_own():
    fenced = ' ```json\n{"a": 1,}\n ``` \n'
    assert repair.repair_json_text(fenced) == '{"a": 1}'
    assert repair.repair_json_text('{"a": "x \n') == '{"a": "x \n"}'


def test_values_are_coerced_to_the_declared_type_and_reported():
    text = '{"name": "weather", "arguments": {"city": 7, "days": "3", "flag": "false", "opts": "{\\"a\\": 1}"}}'
    calls, unparsed = parse(text)
    assert not unparsed
    args = json.loads(calls[0]["function"]["arguments"])
    assert args == {"city": "7", "days": 3, "flag": False, "opts": {"a": 1}}
    assert calls[0]["repair_actions"] == [
        "city: int -> string",
        "days: str -> integer",
        "flag: str -> boolean",
        "opts: str -> object",
    ]


def test_arguments_as_a_json_string_are_decoded_and_reported():
    """The wire format's own shape (Granite writes it inside its block): the
    object is read out of the string; a string that is no object stays
    what it is and fails the schema like any other."""
    text = '{"name": "weather", "arguments": "{\\n  \\"city\\": \\"Hamburg\\"\\n}"}'
    before = dict(repair.STATS)
    calls, unparsed = parse(text)
    assert not unparsed
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Hamburg"}
    assert calls[0]["repair_actions"] == ["arguments decoded"]
    # No value changed its type.
    assert repair.STATS == {**before, "strict": before["strict"] + 1}
    # Decoded and then coerced: both actions reported, in that order.
    calls, _ = parse(
        '{"name": "weather", "arguments": "{\\"city\\": \\"X\\", \\"days\\": \\"2\\"}"}'
    )
    assert calls[0]["repair_actions"] == ["arguments decoded", "days: str -> integer"]
    assert repair.STATS["coerced"] == before["coerced"] + 1
    calls, unparsed = parse('{"name": "weather", "arguments": "Hamburg"}')
    assert not calls and unparsed


MISFITS = {
    # Nothing is invented for a required key that is missing.
    "missing": ({"days": 2}, "missing required 'city'"),
    "no number": ({"city": "secret", "days": "soon"}, "'days' is not integer"),
    "forbidden": ({"city": "secret", "timeout": 10000}, "unknown key 'timeout'"),
    # One value that could be made to fit beside one that cannot: both stay.
    "two": ({"city": 7, "days": "soon"}, "'city' is not string"),
}


@pytest.mark.parametrize("args, why", MISFITS.values(), ids=MISFITS)
def test_a_call_that_does_not_fit_its_schema_goes_out_as_it_was_written(
    args, why, caplog
):
    """The client answers with the error, and the model corrects itself. Of a strict
    tool it comes back as text. The log names the fields, but no value."""
    text = json.dumps({"name": "weather", "arguments": args})
    before = dict(repair.STATS)
    (call,), unparsed = parse(text)
    assert json.loads(call["function"]["arguments"]) == args and not unparsed
    assert "repair_actions" not in call
    assert repair.STATS["misfit"] == before["misfit"] + 1
    calls, (back,) = parse(text, STRICT)
    assert not calls and back == f"<tool_call>{text}</tool_call>"
    assert repair.STATS["failed"] == before["failed"] + 1
    lines = [r.getMessage() for r in caplog.records]
    assert [why in line and "weather" in line for line in lines] == [True, True]
    assert lines[0].endswith("goes out as it is") and lines[1].endswith("stays text")
    assert not any("secret" in line or "10000" in line for line in lines)


@pytest.mark.parametrize("name", ["weather", "other"])
@pytest.mark.parametrize(
    "arguments, closed",
    [
        ("[1]", True),
        ('"x"', True),
        ('{"k": 1e999, "s": "secret"}', True),
        ("{}", False),
    ],
    ids=["a list", "a text", "no JSON", "cut"],
)
def test_what_no_client_could_send_back_is_no_call(name, arguments, closed, caplog):
    """The APIs take an object alone in the next request."""
    calls, unparsed = parse(
        f'{{"name": "{name}", "arguments": {arguments}}}', closed=closed
    )
    assert not calls and unparsed and "secret" not in caplog.text


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "other", "arguments": {"cmd": "rm -rf /tmp/a',
        '{"name": "weather", "arguments": {"days": 2',
        '{"name": "weather", "arguments": {',
    ],
)
def test_what_had_to_be_mended_and_does_not_fit_is_no_call(text):
    """A marker in a value ends the block there: the rest of the call is missing."""
    calls, (back,) = parse(text)
    assert not calls and back == f"<tool_call>{text}</tool_call>"


def test_a_block_that_is_read_more_than_once_is_logged_once(caplog):
    """One that is no call in the end sends out the calls in front of it."""
    parser = ToolCallParser(
        json_tools.parse_tool_call, TOOLS, streaming=False, start="[CALL]"
    )
    misfit = '{"name": "other", "arguments": {}}'
    calls, unparsed = parser([(f"{misfit}[CALL]not a call[CALL]nor this", True)])
    assert len(calls) == 1 and unparsed
    assert len([m for m in caplog.messages if "goes out" in m]) == 1


def test_validate_and_coerce_directly():
    assert repair.validate({"city": "x"}, SCHEMA) == []
    assert repair.validate({"city": 1}, SCHEMA) == ["'city' is not string"]
    assert repair.validate([], SCHEMA) == ["arguments are not an object"]
    args, actions = repair.coerce({"days": 2.0, "flag": "True"}, SCHEMA)
    assert args == {"days": 2, "flag": True} and len(actions) == 2
    assert repair.repair_json_text('{"a": [1, 2,') == '{"a": [1, 2]}'
    assert repair.repair_json_text('{"a": "unterminated') == '{"a": "unterminated"}'


@pytest.mark.parametrize(
    "value", ["say True now", "a,}b", "None of it", 'quoted \\" inside, }', "x' y"]
)
def test_a_repair_leaves_string_contents_alone(value):
    """The mending is syntax only: a Python literal or a comma before a
    closing bracket inside a string is content, and a tool that writes
    files gets it as the model wrote it."""
    raw = json.dumps({"name": "weather", "arguments": {"city": value}})
    calls, unparsed = parse(raw[:-1] + ",}")  # a trailing comma to repair
    assert calls and not unparsed
    assert calls[0]["repair_actions"] == ["json repaired"]
    assert json.loads(calls[0]["function"]["arguments"])["city"] == value
    assert repair.repair_json_text('{"a": "unterminated') == '{"a": "unterminated"}'
    assert repair.repair_json_text('{"a": "') == '{"a": ""}'


def test_a_call_the_stream_cut_off_is_not_mended_into_a_valid_one():
    """max_tokens ended the block inside a string: closing it would hand
    the tool a truncated value as if it were what the model meant. The
    block comes back as text, with no end marker."""
    cut = '{"name": "weather", "arguments": {"city": "Os'
    calls, unparsed = parse(cut, closed=False)
    assert not calls and unparsed == ["<tool_call>" + cut]
    # The same text closed by the model is mended as before.
    calls, unparsed = parse(cut + '"}', closed=True)
    assert calls and json.loads(calls[0]["function"]["arguments"]) == {"city": "Os"}


def test_the_text_repair_runs_for_json_dialects_only():
    # An XML-like dialect keeps its values outside JSON quotes; the
    # literal and comma rewrites would change them.
    calls, unparsed = parse(
        '{"name": "weather", "arguments": {"city": "Oslo"},}', dialect="qwen3_coder"
    )
    assert not calls and unparsed


def test_boolean_subschemas_and_null_for_an_array():
    """JSON Schema lets a property's schema be `true`; that is not a 500.
    And null is not turned into `[null]` for an array."""
    schema = {"type": "object", "properties": {"x": True, "y": {"type": "array"}}}
    assert repair.validate({"x": 1, "y": []}, schema) == []
    assert repair.validate({"y": None}, schema) == ["'y' is not array"]
    args, actions = repair.coerce({"y": None, "x": 2}, schema)
    assert args["y"] is None and not actions
    args, actions = repair.coerce({"y": 5}, schema)
    assert args["y"] == [5] and actions


def test_a_number_is_a_text_before_it_is_a_list_of_one():
    schema = {"properties": {"x": {"anyOf": [{"type": "array"}, {"type": "string"}]}}}
    assert repair.coerce({"x": 5}, schema) == ({"x": "5"}, ["x: int -> string"])
    schema = {"properties": {"x": {"type": ["array", "null"]}}}
    assert repair.coerce({"x": 5}, schema) == ({"x": [5]}, ["x: int -> array"])


def test_the_name_of_a_refused_call_forges_no_line_of_the_log(caplog):
    name = "weather\nWARNING forged " + "x" * 500
    tools = [{"type": "function", "function": {"name": name, "parameters": SCHEMA}}]
    key = "a\nWARNING forged " + "x" * 5000
    calls, _ = parse(json.dumps({"name": name, "arguments": {key: 1}}), tools)
    assert calls
    [line] = [r.getMessage() for r in caplog.records if "fit" in r.getMessage()]
    assert line.startswith(r"tool call 'weather\nWARNING forged x") and "\n" not in line
    assert len(line.split(" does not fit")[0]) == len("tool call ") + 80
    assert len(line) < 1500


def test_a_call_to_an_undeclared_tool_goes_out_as_it_was_written(caplog):
    """An agent names tools in its prompt that it does not offer, and a model calls
    them: the client's error is what ends that."""
    text = '{"name": "rm_rf", "arguments": {"path": "/secret", "n": "1"}}'
    (call,), unparsed = parse(text)
    assert call["function"]["name"] == "rm_rf" and not unparsed
    assert json.loads(call["function"]["arguments"]) == {"path": "/secret", "n": "1"}
    [line] = [r.getMessage() for r in caplog.records]
    assert "'rm_rf'" in line and "no such tool" in line and "secret" not in line


@pytest.mark.parametrize("name", ["a b", "f</arg_value>", "", "x" * 129, 7])
def test_what_is_no_name_of_a_tool_is_no_call_to_one(name):
    """Of a broken call the rest can stand in the place of the name."""
    calls, unparsed = parse(json.dumps({"name": name, "arguments": {}}))
    assert not calls and unparsed


def test_single_quoted_strings_keep_their_apostrophes():
    """Python-style quoting is read with its escapes: `it\\'s` is an
    apostrophe, not a quote that ends the string; a backslash stays one; a
    string left open is not mended at all (the text comes back as text)."""
    calls, unparsed = parse(r"{'name': 'weather', 'arguments': {'city': 'it\'s'}}")
    assert not unparsed and json.loads(calls[0]["function"]["arguments"]) == {
        "city": "it's"
    }
    calls, _ = parse(r"{'name': 'weather', 'arguments': {'city': 'a\\b \"c\"'}}")
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": 'a\\b "c"'}
    calls, unparsed = parse("{'name': 'weather', 'arguments': {'city': 'open}}")
    assert not calls and unparsed

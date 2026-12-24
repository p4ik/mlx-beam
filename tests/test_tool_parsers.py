"""The vendored tool-call parsers on the shapes the models actually emit."""

import copy
import json
import sys

import pytest

from mlx_beam._vendor.mlx_lm.tool_parsers import (
    json_tools,
    minimax_m2,
    mistral,
    pythonic,
    qwen3_coder,
)
from mlx_beam.api.text import ToolCallParser

WRITE = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "lines": {"type": "integer"},
                },
            },
        },
    }
]


def test_qwen_parameter_without_closing_bracket():
    # The model sometimes drops the ">" after the parameter name.
    text = "<function=write><parameter=path\n/tmp/a</parameter></function>"
    assert qwen3_coder.parse_tool_call(text, WRITE) == {
        "name": "write",
        "arguments": {"path": "/tmp/a"},
    }
    text = "<function=write><parameter=lines>\n42\n</parameter></function>"
    assert qwen3_coder.parse_tool_call(text, WRITE)["arguments"] == {"lines": 42}


def test_mistral_json_list_and_cut_call():
    calls = mistral.parse_tool_call(
        '[{"name": "write", "arguments": {"path": "a"}, "id": "abc"},'
        ' {"name": "read", "arguments": "{\\"path\\": \\"b\\"}"}]'
    )
    assert calls == [
        {"name": "write", "arguments": {"path": "a"}, "id": "abc"},
        {"name": "read", "arguments": {"path": "b"}},
    ]
    assert mistral.parse_tool_call('write[ARGS]{"path": "a"}') == {
        "name": "write",
        "arguments": {"path": "a"},
    }
    # A call cut short is an error now, not a silently shorter list.
    with pytest.raises(ValueError):
        mistral.parse_tool_call('write[ARGS]{"path": "a"}[TOOL_CALLS]read[ARGS]{"pa')


def test_qwen_literal_end_tag_in_a_value():
    text = (
        "<function=write><parameter=path>a.xml</parameter>"
        "<parameter=content>before </parameter> after</parameter>"
        "<parameter=lines>2</parameter></function>"
    )
    assert qwen3_coder.parse_tool_call(text, WRITE)["arguments"] == {
        "path": "a.xml",
        "content": "before </parameter> after",
        "lines": 2,
    }
    # The tag at the very end of a value, and as the whole value.
    text = "<function=write><parameter=content>x</parameter></parameter></function>"
    assert qwen3_coder.parse_tool_call(text, WRITE)["arguments"] == {
        "content": "x</parameter>"
    }
    # A parameter cut short is an error, not a missing argument.
    with pytest.raises(ValueError):
        qwen3_coder.parse_tool_call(
            "<function=write><parameter=path>a</parameter><parameter=content>bef</function>",
            WRITE,
        )


def test_qwen_parameter_tag_inside_a_value_is_refused_not_silently_split():
    """A literal <parameter=…> in a value cannot be told from a second
    parameter; a name seen twice makes the call an error the caller shows,
    never a call with one argument overwritten by the other."""
    text = (
        "<function=write><parameter=path>intended.txt</parameter>"
        "<parameter=content>Use </parameter> before <parameter=path>other.txt"
        "</parameter> after</parameter></function>"
    )
    with pytest.raises(ValueError, match="twice|outside"):
        qwen3_coder.parse_tool_call(text, WRITE)
    # A name outside a closed schema is refused the same way; an open
    # schema (no additionalProperties: false) still lets it through.
    text = (
        "<function=write><parameter=path>a</parameter>"
        "<parameter=extra>b</parameter></function>"
    )
    assert qwen3_coder.parse_tool_call(text, WRITE)["arguments"] == {
        "path": "a",
        "extra": "b",
    }
    closed = copy.deepcopy(WRITE)
    closed[0]["function"]["parameters"]["additionalProperties"] = False
    with pytest.raises(ValueError, match="schema"):
        qwen3_coder.parse_tool_call(text, closed)
    with pytest.raises(ValueError, match="No function"):
        qwen3_coder.parse_tool_call("plain text", WRITE)


def test_mistral_headers_are_anchored_never_read_out_of_a_json_string():
    """A cut-off JSON list is not a call; a search for "name[ARGS]" would
    find one inside a string argument. Headers stand at the start or right
    after the previous call, with the marker the model repeats in between."""
    cut = (
        '[{"name":"write","arguments":{"content":"Example: example_action[ARGS]{}"}},'
        ' {"name":"bad","arguments":'
    )
    with pytest.raises(ValueError):
        mistral.parse_tool_call(cut, None)
    calls = mistral.parse_tool_call(
        'write[ARGS]{"a": 1}[TOOL_CALLS]other[ARGS]{"b": 2}', None
    )
    assert [c["name"] for c in calls] == ["write", "other"]
    with pytest.raises(ValueError):
        mistral.parse_tool_call('write[ARGS]{"a": 1} stray text', None)


def test_qwen_text_between_parameters_is_an_error_not_dropped():
    """A literal <parameter=…> in a value that names an unused, allowed
    parameter would split the value and drop the words after the literal
    end tag; that text belongs to nobody, so the call is refused."""
    text = (
        "<function=write><parameter=content>Use </parameter> before "
        "<parameter=path>other.txt</parameter> after</parameter></function>"
    )
    closed = copy.deepcopy(WRITE)
    closed[0]["function"]["parameters"]["additionalProperties"] = False
    with pytest.raises(ValueError, match="outside"):
        qwen3_coder.parse_tool_call(text, closed)
    # Whitespace and newlines between parameters are the format itself.
    ok = "<function=write>\n<parameter=path>\na\n</parameter>\n<parameter=content>\nx\n</parameter>\n</function>"
    assert qwen3_coder.parse_tool_call(ok, closed)["arguments"] == {
        "path": "a",
        "content": "x",
    }


def one_parameter(schema):
    return [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {"type": "object", "properties": {"content": schema}},
            },
        }
    ]


@pytest.mark.parametrize(
    "schema",
    [
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"type": "null"}, {"type": "string"}]},
        {"anyOf": [{"enum": ["a", "b"]}, {"type": "null"}]},
        {"enum": ["[1]", "b"]},
    ],
)
@pytest.mark.parametrize("content", ['{"a": 1}', "[1, 2]"])
def test_qwen_text_stays_a_string_where_the_schema_admits_one(schema, content):
    """An `Optional[str]` argument that holds a JSON document is a string:
    the schema names its types inside `anyOf`, not in a `type` of its own."""
    import json

    ladder = ToolCallParser(
        qwen3_coder.parse_tool_call,
        one_parameter(schema),
        streaming=False,
        start="<tool_call>",
        end="</tool_call>",
        dialect="qwen3_coder",
    )
    text = (
        f"<function=write>\n<parameter=content>\n{content}\n</parameter>\n</function>"
    )
    calls, rest = ladder([(text, True)])
    assert rest == []
    assert json.loads(calls[0]["function"]["arguments"]) == {"content": content}


def test_qwen_parameter_without_any_type_is_read_as_json():
    # mlx-lm #1910: a schema that names no type at all gets a list or an object.
    tools = one_parameter({"description": "anything"})
    text = "<function=write><parameter=content>[1, 2]</parameter></function>"
    assert qwen3_coder.parse_tool_call(text, tools)["arguments"] == {"content": [1, 2]}
    text = "<function=write><parameter=content>12</parameter></function>"
    assert qwen3_coder.parse_tool_call(text, tools)["arguments"] == {"content": "12"}
    tools = one_parameter({"anyOf": [{"type": "array"}, {"type": "null"}]})
    text = "<function=write><parameter=content>[1, 2]</parameter></function>"
    assert qwen3_coder.parse_tool_call(text, tools)["arguments"] == {"content": [1, 2]}


STRING_OR_OBJECT = {"anyOf": [{"type": "object"}, {"type": "string"}]}
INTEGER_OR_NULL = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
OF_NO_TYPE = {"description": "anything"}
BIG = 9007199254740993  # 2**53 + 1, which no float holds
AS_TEXT = object()
# Python's JSON reader stops at 9998 levels on 3.12.14 and at 116215 on 3.14.7
# (2026-12-07, Mac mini M4 Pro); json.dumps at 9998 and 104594.
DEPTH = 300_000


@pytest.mark.parametrize(
    "written, schema, want",
    [
        (str(BIG), {"type": "integer"}, BIG),
        (str(BIG), {"type": "number"}, BIG),
        (str(BIG), {"type": "int"}, BIG),
        ("null", {"type": "string"}, "null"),
        ("null", {"type": "text"}, "null"),
        ("null", STRING_OR_OBJECT, "null"),
        ("1", {"type": "boolean"}, AS_TEXT),
        ("yes", {"type": "boolean"}, AS_TEXT),
        ("True", {"type": ["string", "null"]}, "True"),
        ("12", INTEGER_OR_NULL, 12),
        ("7", {"enum": [7, 8]}, 7),
        (f"{BIG}.0", {"type": "integer"}, BIG),
        (f"{BIG}.", {"type": "integer"}, BIG),
        (f"{BIG}.0", {"type": "number"}, BIG),
        (f"{BIG}.0", INTEGER_OR_NULL, BIG),
        ("1e23", INTEGER_OR_NULL, 10**23),
        ("null", {"type": "int"}, AS_TEXT),
        ("soon", {"type": "int"}, AS_TEXT),
        ("None", INTEGER_OR_NULL, None),
        ("12", {"type": "list"}, [12]),
        ("12", {"anyOf": [{"type": "array"}, {"type": "null"}]}, [12]),
        ("(1, 2)", {"type": "array"}, [1, 2]),
        ("TRUE", {"anyOf": [{"type": "boolean"}, {"type": "null"}]}, True),
        (" null", INTEGER_OR_NULL, None),
        ("null", {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/S"}]}, "null"),
        ("-" * 100_000 + "1", {"type": "double"}, "-" * 100_000 + "1"),
        (str(BIG), {"anyOf": [{"type": "integer"}, {"const": None}]}, BIG),
        ("null", {"anyOf": [{"type": "string"}, {"const": None}]}, None),
        ("null", {"anyOf": [{"const": "auto"}, {"type": "integer"}]}, "null"),
        (str(BIG), {"type": None, **INTEGER_OR_NULL}, BIG),
        ("12", {"anyOf": "integer"}, "12"),
        ("abc", {"enum": "abc"}, "abc"),
        # Read the same before.
        ("007", {"type": "array"}, AS_TEXT),
        ('"007"', {"type": "array"}, AS_TEXT),
        ('"true"', {"type": "array"}, AS_TEXT),
        ('"12"', {"type": "integer"}, AS_TEXT),
        ("12 # x", {"type": "integer"}, AS_TEXT),
        ("0o17", {"type": "integer"}, AS_TEXT),
        ("0e" + "9" * 19, {"type": "number"}, 0.0),
        (" null", {"type": ["string", "null"]}, " null"),
        ("12", OF_NO_TYPE, "12"),
        ("null", {"properties": {"a": {"type": "boolean"}}}, None),
        ('{"a": 1}', {"items": {"type": "integer"}}, {"a": 1}),
        ("[1, 2]", OF_NO_TYPE, [1, 2]),
        ('{"a": 1}', {"type": "text"}, '{"a": 1}'),
        ('{"a": 1}', STRING_OR_OBJECT, '{"a": 1}'),
        ("True", {"type": "boolean"}, True),
        ("{'a': True}", {"type": "object"}, {"a": True}),
        ('{"a": "x\ny"}', {"type": "object"}, {"a": "x\ny"}),
        ("12", {"type": "array"}, [12]),
        ("null", INTEGER_OR_NULL, None),
        ("NULL", {"type": ["string", "null"]}, None),
        ("None", {"type": ["string", "null"]}, None),
        ("None", {"anyOf": [{"type": "string"}, {"type": "null"}]}, "None"),
        ("none", {"type": ["string", "null"]}, "none"),
        ("None", {"type": ["int", "null"]}, None),
        ("null", OF_NO_TYPE, None),
        ("null", {"type": "integer"}, AS_TEXT),
        ("12.0", {"type": "number"}, 12),
        ("0.1", {"type": "number"}, 0.1),
        ("1e999", {"type": "number"}, AS_TEXT),
        ("[" * DEPTH, {"type": "array"}, AS_TEXT),
        ("1e3", {"type": "integer"}, 1000),
        ("007", {"type": "integer"}, 7),
        ("1_000", {"type": "integer"}, 1000),
        ("5.", {"type": "integer"}, 5),
        ("1.5", {"type": "integer"}, AS_TEXT),
        ('{"a": true,}', {"type": "object"}, {"a": True}),
        ("[1, null,]", {"type": ["array", "null"]}, [1, None]),
        ('"{\\"a\\": 1}"', {"type": "object"}, {"a": 1}),
        ('"[1, 2]"', {"type": "array"}, [1, 2]),
        ('"[1, null,]"', {"type": "array"}, [1, None]),
        ('"12"', {"type": ["integer", "null"]}, 12),
        (f'"{BIG}"', {"type": ["number", "null"]}, BIG),
        ('"true"', {"type": ["boolean", "null"]}, True),
        ('"null"', {"type": ["integer", "null"]}, None),
        ('"None"', {"type": ["integer", "null"]}, None),
        ('{"a": 1}', {"anyOf": [{"type": "integer"}, {"type": "object"}]}, {"a": 1}),
        ("1.5", {"type": "double"}, 1.5),
        ("null", {"type": "double"}, None),
        ("2026-01-02", {"type": "date"}, "2026-01-02"),
        ("true", {"type": "date"}, "true"),
        ("0x10", {"type": ["integer", "null"]}, 16),
        ("12", {"anyOf": [{"type": "array"}, OF_NO_TYPE]}, "12"),
        ("007", {"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/S"}]}, "007"),
        ("soon", {"anyOf": [{"type": "integer"}, OF_NO_TYPE]}, "soon"),
        ("{0}", {"anyOf": [{"$ref": "#/$defs/S"}, {"type": "null"}]}, "{0}"),
    ],
)
def test_qwen_types_a_value_by_its_schema_and_loses_nothing(written, schema, want):
    """`AS_TEXT`: the value fits no type the schema names, and the call goes
    back as the model wrote it."""
    tools = [function("f", x=schema)]
    text = xml_call(written)
    if want is AS_TEXT:
        ladder = ToolCallParser(
            qwen3_coder.parse_tool_call,
            tools,
            streaming=False,
            start="<tool_call>",
            end="</tool_call>",
            dialect="qwen3_coder",
        )
        assert ladder([(text, True)]) == ([], [f"<tool_call>{text}</tool_call>"])
    else:
        got = through_the_ladder(qwen3_coder, tools, text, "qwen3_coder")
        assert got == [("f", {"x": want})]
        assert type(got[0][1]["x"]) is type(want)


def test_qwen_a_value_no_branch_of_a_union_takes_is_no_call():
    """The ladder checks a parameter with a `type` alone."""
    with pytest.raises(ValueError, match="none of"):
        qwen3_coder.parse_tool_call(
            xml_call("soon"), [function("f", x=INTEGER_OR_NULL)]
        )


def test_qwen_a_parameter_the_schema_does_not_name_keeps_its_text():
    tools = [function("f", y={"type": "string"})]
    got = through_the_ladder(qwen3_coder, tools, xml_call("12"), "qwen3_coder")
    assert got == [("f", {"x": "12"})]


def function(name, **properties):
    parameters = {"type": "object", "properties": properties}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


def through_the_ladder(module, tools, text, dialect):
    ladder = ToolCallParser(
        module.parse_tool_call,
        tools,
        streaming=False,
        start=module.tool_call_start,
        end=module.tool_call_end,
        dialect=dialect,
    )
    calls, rest = ladder([(text, True)])
    assert rest == []
    return [
        (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls
    ]


def test_minimax_reads_the_value_of_a_parameter_that_may_be_null():
    tools = [
        function(
            "note",
            text={"type": ["string", "null"]},
            n={"type": ["integer", "null"]},
            who={"type": "string"},
        )
    ]

    def read(name, value):
        body = f'<invoke name="note">\n<parameter name="{name}">{value}</parameter>\n</invoke>'
        return through_the_ladder(minimax_m2, tools, body, "minimax_m2")

    assert read("text", "hello") == [("note", {"text": "hello"})]
    assert read("n", "7") == [("note", {"n": 7})]
    assert read("text", "none") == [("note", {"text": None})]
    # Where the schema has no null, the word is the value.
    assert read("who", "none") == [("note", {"who": "none"})]


def test_pythonic_reads_every_call_of_a_list():
    tools = [
        function("weather", city={"type": "string"}),
        function("clock", zone={"type": "string"}),
    ]
    text = '[weather(city="Paris, France"), clock(zone="CET")]'
    assert through_the_ladder(pythonic, tools, text, "pythonic") == [
        ("weather", {"city": "Paris, France"}),
        ("clock", {"zone": "CET"}),
    ]


def xml_call(value: str) -> str:
    return f"<function=f><parameter=x>{value}</parameter></function>"


@pytest.mark.parametrize(
    "module, text, kind",
    [
        (json_tools, '{"name": "f", "arguments": {"x": NaN}}', "number"),
        (json_tools, '{"name": "f", "arguments": {"x": [1, -Infinity]}}', "array"),
        (qwen3_coder, xml_call("1e999"), "number"),
        (qwen3_coder, xml_call("1e999"), "integer"),
        (qwen3_coder, xml_call('{"a": [1e999]}'), "object"),
        (
            minimax_m2,
            '<invoke name="f"><parameter name="x">1e999</parameter></invoke>',
            "number",
        ),
    ],
    ids=[
        "json-nan",
        "json-infinity-nested",
        "xml-number",
        "xml-integer",
        "xml-nested",
        "minimax-number",
    ],
)
def test_a_call_with_a_value_json_cannot_carry_goes_back_as_text(module, text, kind):
    ladder = ToolCallParser(
        module.parse_tool_call,
        [function("f", x={"type": kind})],
        streaming=False,
        start=module.tool_call_start,
        end=module.tool_call_end,
        dialect=module.__name__.rsplit(".", 1)[-1],
    )
    # JSON has no NaN or infinity: arguments that hold one are no JSON.
    raw = module.tool_call_start + text + module.tool_call_end
    assert ladder([(text, True)]) == ([], [raw])


# One digit more than Python converts between text and an integer.
DIGITS = "1" * (sys.get_int_max_str_digits() + 1)


@pytest.mark.parametrize(
    "module, text, schema",
    [
        (qwen3_coder, xml_call(DIGITS), {"type": ["integer", "null"]}),
        (
            json_tools,
            json.dumps({"name": "f", "arguments": {"x": DIGITS}}),
            {"type": "integer"},
        ),
        (
            json_tools,
            json.dumps({"name": "f", "arguments": {"x": "[" + DIGITS + "]"}}),
            {"type": "array"},
        ),
        (
            json_tools,
            json.dumps({"name": "f", "arguments": {"x": '{"k": ' + DIGITS + "}"}}),
            {"type": "object"},
        ),
    ],
    ids=[
        "xml-integer-or-null",
        "json-integer-as-text",
        "json-array-as-text",
        "json-object-as-text",
    ],
)
def test_an_integer_of_more_digits_than_python_converts_goes_back_as_text(
    module, text, schema
):
    ladder = ToolCallParser(
        module.parse_tool_call,
        [function("f", x=schema)],
        streaming=False,
        start=module.tool_call_start,
        end=module.tool_call_end,
        dialect=module.__name__.rsplit(".", 1)[-1],
    )
    assert ladder([(text, True)]) == ([], ["<tool_call>" + text + "</tool_call>"])


DEEP = "[" * DEPTH + "]" * DEPTH


def written_deep(text, tools=None):
    """A parser that reads a list nested deeper than json.dumps writes."""
    value = []
    for _ in range(DEPTH):
        value = [value]
    return {"name": "f", "arguments": {"x": value}}


@pytest.mark.parametrize(
    "parse, text",
    [
        (json_tools.parse_tool_call, '{"name": "f", "arguments": {"x": ' + DEEP + "}}"),
        (json_tools.parse_tool_call, "{'name': 'f', 'arguments': {'x': " + DEEP + "}}"),
        (json_tools.parse_tool_call, json.dumps({"name": "f", "arguments": DEEP})),
        (
            json_tools.parse_tool_call,
            json.dumps({"name": "f", "arguments": {"x": DEEP}}),
        ),
        (written_deep, '{"name": "f", "arguments": {"x": []}}'),
    ],
    ids=["read", "read-mended", "arguments-as-text", "coerced", "written"],
)
def test_a_value_nested_deeper_than_python_reads_goes_back_as_text(parse, text):
    ladder = ToolCallParser(
        parse,
        [function("f", x={"type": "array"})],
        streaming=False,
        start=json_tools.tool_call_start,
        end=json_tools.tool_call_end,
        dialect="json_tools",
    )
    calls, rest = ladder([(text, True)])
    assert (calls, rest == ["<tool_call>" + text + "</tool_call>"]) == ([], True)

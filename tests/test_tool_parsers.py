"""The vendored tool-call parsers on the shapes the models actually emit."""

import copy
import json
import sys
import time
from types import SimpleNamespace
from urllib.parse import quote as percent_encoded

import pytest

from mlx_beam._vendor.mlx_lm import tokenizer_utils
from mlx_beam._vendor.mlx_lm.tool_parsers import (
    atem,
    function_gemma,
    gemma4,
    glm47,
    harmony,
    json_tools,
    kimi_k2,
    kimi_k3,
    laguna,
    longcat,
    minicpm5,
    minimax_m2,
    mistral,
    muse_spark,
    pythonic,
    qwen3_coder,
)
from mlx_beam.api.text import ToolCallParser
from mlx_beam.tool_parsers import qwen4

WRITE = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "strict": True,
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


def test_qwen_a_value_behind_a_dropped_bracket_can_begin_with_one():
    text = "<function=write><parameter=content\n> quoted</parameter></function>"
    assert qwen3_coder.parse_tool_call(text, WRITE)["arguments"] == {
        "content": "> quoted"
    }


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
    return [strict("write", {"type": "object", "properties": {"content": schema}})]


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
        ('{"a": 1}', STRING_OR_OBJECT, {"a": 1}),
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
    tools = [function("f", x=INTEGER_OR_NULL)]
    back = "<tool_call>" + xml_call("soon") + "</tool_call>"
    assert arguments_read(qwen3_coder, tools, xml_call("soon")) == back


def test_qwen_a_parameter_the_schema_does_not_name_keeps_its_text():
    tools = [function("f", y={"type": "string"})]
    got = through_the_ladder(qwen3_coder, tools, xml_call("12"), "qwen3_coder")
    assert got == [("f", {"x": "12"})]


def strict(name, parameters) -> dict:
    """What fits such a tool is a call, and what does not comes back as text."""
    return {
        "type": "function",
        "function": {"name": name, "parameters": parameters, "strict": True},
    }


def function(name, **properties):
    return strict(name, {"type": "object", "properties": properties})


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
    assert read("text", "null") == [("note", {"text": None})]
    # `none` is a text, also where the schema has null.
    assert read("text", "none") == [("note", {"text": "none"})]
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


def attribute_tags(call, parameter):
    """A call whose tags have the names in attributes."""
    return lambda **values: (
        f'<{call} name="f">\n'
        + "".join(
            f'<{parameter} name="{k}">{v}</{parameter}>\n' for k, v in values.items()
        )
        + f"</{call}>"
    )


def pair_tags(mark, line_end):
    """A call whose names and values stand in a pair of tags each."""
    return lambda **values: (
        f"f{line_end}"
        + "".join(
            f"<{mark}key>{k}</{mark}key>{line_end}<{mark}value>{v}</{mark}value>{line_end}"
            for k, v in values.items()
        )
    )


# The formats that write a string without quotes: the parser, a call of `f` as
# the format's template writes it, and what ends a value.
AS_WRITTEN = {
    "atem": (
        atem,
        attribute_tags("atem:invoke", "atem:parameter"),
        "</atem:parameter>",
    ),
    "glm47": (glm47, pair_tags("arg_", ""), "</arg_value>"),
    "glm47-lines": (glm47, pair_tags("arg_", "\n"), "</arg_value>"),
    "laguna": (laguna, pair_tags("arg_", ""), "</arg_value>"),
    "longcat": (longcat, pair_tags("longcat_arg_", "\n"), "</longcat_arg_value>"),
    "minicpm5": (
        minicpm5,
        lambda **values: (
            '"f">'
            + "".join(f'<param name="{k}">{v}</param>' for k, v in values.items())
        ),
        "</param>",
    ),
    "minimax_m2": (minimax_m2, attribute_tags("invoke", "parameter"), "</parameter>"),
    "muse_spark": (
        muse_spark,
        attribute_tags("atem:invoke", "atem:parameter"),
        "</atem:parameter>",
    ),
    "qwen3_coder": (
        qwen3_coder,
        lambda **values: (
            "\n<function=f>\n"
            + "".join(
                f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in values.items()
            )
            + "</function>"
        ),
        "</parameter>",
    ),
}
as_written = pytest.mark.parametrize("written", AS_WRITTEN)

MAY_BE_A_STRING = {
    "string": {"type": "string"},
    "list": {"type": ["string", "null"]},
    "anyOf": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    "oneOf": {"oneOf": [{"type": "null"}, {"type": "string"}]},
    "enum": {"enum": ["a", "b", None]},
    "number-or-string": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
}


def ladder_of(module, tools):
    return ToolCallParser(
        getattr(module, "tool_parser", None) or module.parse_tool_call,
        tools,
        streaming=False,
        start=module.tool_call_start,
        end=module.tool_call_end,
        dialect=dialect_of(module),
    )


def test_each_call_of_an_answer_has_an_id_of_its_own():
    """Kimi K2 counts its calls and can begin again; the result of a call names the
    call by its id alone."""

    def written(*ids):
        begin, rest = "<|tool_call_begin|>", '<|tool_call_argument_begin|>{"x": 1}'
        return "".join(f"{begin}functions.{i}{rest}<|tool_call_end|>" for i in ids)

    # One that stands once keeps its id, also behind one that needs another.
    blocks = [(written("f:0", "f:0", "f:1"), True), (written("g:3", "f:0"), True)]
    calls, rest = ladder_of(kimi_k2, None)(blocks)
    assert rest == []
    assert [c["id"] for c in calls] == [
        *("functions.f:0", "functions.f:2", "functions.f:1"),
        *("functions.g:3", "functions.f:4"),
    ]


@pytest.mark.parametrize("written", ['"a"', "5", '{"b": 1}', "null"])
def test_an_id_without_a_number_is_replaced_where_it_is_taken(written):
    """As is one that is no string, which the APIs do not have."""
    text = f'{{"name": "f", "arguments": {{}}, "id": {written}}}'
    calls, rest = ladder_of(json_tools, None)([(text, True), (text, True)])
    ids = [c["id"] for c in calls]
    assert rest == [] and len({*ids}) == 2
    own = [i for i in ids if i.startswith("call_")]
    assert len(own) == (1 if written == '"a"' else 2)


def dialect_of(module):
    """The name of a parser module, or of the parser a tokenizer has."""
    named = getattr(module, "tool_parser_type", None)
    return named or module.__name__.rsplit(".", 1)[-1]


def arguments_read(module, tools, text):
    """The arguments of the one call the client gets, or the text it gets."""
    calls, rest = ladder_of(module, tools)([(text, True)])
    if not calls:
        return rest[0]
    assert len(calls) == 1 and rest == []
    assert "repair_actions" not in calls[0]
    return json.loads(calls[0]["function"]["arguments"])


@as_written
@pytest.mark.parametrize("schema", MAY_BE_A_STRING.values(), ids=MAY_BE_A_STRING)
def test_a_text_reaches_the_client_as_the_model_wrote_it(written, schema):
    """A file keeps its last line break, a line its indentation, and a text that
    looks like another type stays a text."""
    module, call, _ = AS_WRITTEN[written]
    tools = [function("f", x=schema, y={"type": "string"})]
    texts = [
        "x = 1\n",
        "\n\n    b()\n\n",
        "        b()",
        "\n",
        "  ",
        "",
        "12345",
        "1.10",
        "9007199254740993",
        "true",
        "none",
        "Null and void",
        '{"a": 1}',
        "[draft] x",
        "'quoted'",
    ]
    read = [arguments_read(module, tools, call(x=text, y="z")) for text in texts]
    assert read == [{"x": text, "y": "z"} for text in texts]


@pytest.mark.parametrize("written", [w for w in AS_WRITTEN if w != "qwen3_coder"])
@pytest.mark.parametrize("schema", MAY_BE_A_STRING.values(), ids=MAY_BE_A_STRING)
def test_only_the_word_the_format_writes_for_null_is_null(written, schema):
    module, call, _ = AS_WRITTEN[written]
    tools = [function("f", x=schema)]
    # MiniCPM5's template writes a null through Python, as Qwen3-Coder's does.
    is_null = written == "minicpm5" and schema.get("type") == ["string", "null"]
    want = {"NULL": "NULL", " null": " null", "None": None if is_null else "None"}
    if "enum" in schema:
        # None of these is one of its texts, so another spelling is a null too.
        want = dict.fromkeys(want)
    read = {text: arguments_read(module, tools, call(x=text)) for text in want}
    assert read == {text: {"x": value} for text, value in want.items()}
    want = None if "null" in repr(schema) or "None" in repr(schema) else "null"
    assert arguments_read(module, tools, call(x="null")) == {"x": want}


@as_written
def test_a_text_in_quotes_keeps_them_where_the_schema_leaves_the_type_open(written):
    module, call, _ = AS_WRITTEN[written]
    assert arguments_read(module, [function("f")], call(x='"q"')) == {"x": '"q"'}


AUTO = {"const": "auto", "type": "string"}
MODES = {"type": "string", "enum": ["min", "max"]}
BESIDE_FIXED_TEXTS = [
    ({"anyOf": [{"type": "integer"}, AUTO]}, "5", 5),
    ({"anyOf": [AUTO, {"type": "integer"}, {"type": "null"}]}, "5", 5),
    ({"oneOf": [{"type": "boolean"}, AUTO]}, "true", True),
    ({"anyOf": [{"type": "number"}, MODES]}, "0.5", 0.5),
    ({"enum": ["all", 1, 2]}, "1", 1),
    ({"type": ["integer", "string"], "enum": ["auto", 1]}, "1", 1),
    ({"anyOf": [MODES, {"$ref": "#/$defs/S"}]}, "12", 12),
    # One of the texts, also where it looks like a number, or a word of none.
    ({"anyOf": [{"type": "integer"}, AUTO]}, "auto", "auto"),
    ({"anyOf": [{"type": "integer"}, {"enum": ["1", "2"]}]}, "1", "1"),
    ({"anyOf": [{"type": "integer"}, AUTO]}, "soon", "soon"),
    # Any text fits as well.
    ({"anyOf": [{"type": "integer"}, AUTO, {"type": "string"}]}, "5", "5"),
]


@as_written
@pytest.mark.parametrize("schema, text, want", BESIDE_FIXED_TEXTS)
def test_a_value_beside_fixed_texts_has_the_type_it_fits(written, schema, text, want):
    """`int | Literal["auto"]`: `5` is none of the texts, so it is the number."""
    module, call, _ = AS_WRITTEN[written]
    tool = function("f", x=schema)
    tool["function"]["parameters"]["$defs"] = {"S": {"type": "integer"}}
    got = arguments_read(module, [tool], call(x=text))
    assert got == {"x": want} and type(got["x"]) is type(want)


@as_written
@pytest.mark.parametrize("text", ["auto\n", " auto", '"auto"', "'auto'"])
def test_a_fixed_text_has_no_white_space_or_quotes_around_it(written, text):
    module, call, _ = AS_WRITTEN[written]
    for schema in (AUTO, {"anyOf": [{"type": "integer"}, AUTO]}):
        tools = [function("f", x=schema)]
        assert arguments_read(module, tools, call(x=text)) == {"x": "auto"}
    # The schema names it with them.
    tools = [function("f", x={"enum": ["auto", text]})]
    assert arguments_read(module, tools, call(x=text)) == {"x": text}


@as_written
def test_a_branch_that_no_value_fits_leaves_the_type_to_the_others(written):
    module, call, _ = AS_WRITTEN[written]
    for schema, text, want in (
        ({"type": "number"}, "5", 5),
        ({"type": "boolean"}, "true", True),
        ({"type": "string"}, '{"a": 1}', '{"a": 1}'),
    ):
        tools = [function("f", x={"anyOf": [{"not": {}}, schema]})]
        assert arguments_read(module, tools, call(x=text)) == {"x": want}


@as_written
def test_a_text_that_is_never_a_list_is_not_read_as_one(written, recwarn):
    """Python warns of each escape it does not know."""
    module, call, _ = AS_WRITTEN[written]
    tools = [function("f", x={"type": "string"})]
    text = r"['\d', '\w']"
    assert arguments_read(module, tools, call(x=text)) == {"x": text}
    assert [str(warning.message) for warning in recwarn] == []


LIST_OR_TEXT = {"anyOf": [{"type": "array"}, {"type": "string"}]}
OBJECT_OR_TEXT = {"type": ["object", "string", "null"]}


@as_written
@pytest.mark.parametrize(
    "schema, text, want",
    [
        (LIST_OR_TEXT, '["a.py", "b.py"]', ["a.py", "b.py"]),
        (STRING_OR_OBJECT, '{"a": [1]}', {"a": [1]}),
        (OBJECT_OR_TEXT, '\n{"a": null}\n', {"a": None}),
        ({"anyOf": [{"type": "array"}, {"const": "all"}]}, '["a"]', ["a"]),
        # The spelling of Python, or a line break JSON wants as an escape.
        (LIST_OR_TEXT, "['a.py', None]", "['a.py', None]"),
        (STRING_OR_OBJECT, "{'a': True}", "{'a': True}"),
        (LIST_OR_TEXT, '["a\nb"]', '["a\nb"]'),
        # Of the other kind, cut, with more behind it, or a value JSON has not.
        (LIST_OR_TEXT, '{"a": 1}', '{"a": 1}'),
        (STRING_OR_OBJECT, "[1]", "[1]"),
        (LIST_OR_TEXT, "[1, 2", "[1, 2"),
        (LIST_OR_TEXT, "[1] and [2]", "[1] and [2]"),
        (LIST_OR_TEXT, "[draft] x", "[draft] x"),
        (LIST_OR_TEXT, "[NaN]", "[NaN]"),
        (LIST_OR_TEXT, "(1, 2)", "(1, 2)"),
        (LIST_OR_TEXT, "12", "12"),
        (LIST_OR_TEXT, "true", "true"),
        # One of the texts the schema names.
        ({"anyOf": [{"type": "array"}, {"enum": ["[]"]}]}, "[]", "[]"),
    ],
)
def test_a_list_or_an_object_beside_a_text_is_read(written, schema, text, want):
    """The tool says what it takes: JSON of a type it names is of that type."""
    module, call, _ = AS_WRITTEN[written]
    assert arguments_read(module, [function("f", x=schema)], call(x=text)) == {
        "x": want
    }


# Qwen3-Coder reads JSON alone for one plain type.
@pytest.mark.parametrize("written", [w for w in AS_WRITTEN if w != "qwen3_coder"])
@pytest.mark.parametrize("schema", [{"type": "integer"}, {"type": "number"}])
def test_a_number_in_quotes_or_in_hexadecimal_is_one(written, schema):
    module, call, _ = AS_WRITTEN[written]
    tools = [function("f", x=schema)]
    read = [arguments_read(module, tools, call(x=text)) for text in ('"5"', "0x10")]
    assert read == [{"x": 5}, {"x": 16}]


@pytest.mark.parametrize("written", ["minimax_m2", "minicpm5"])
@pytest.mark.parametrize(
    "schema",
    [
        {"type": "boolean"},
        {"type": ["boolean", "null"]},
        {"anyOf": [{"type": "boolean"}, AUTO]},
    ],
)
def test_a_boolean_in_other_words_is_one_where_nothing_else_fits(written, schema):
    module, call, _ = AS_WRITTEN[written]
    words = {"1": True, "Yes": True, "on": True, "0": False, "no": False, "OFF": False}
    tools = [function("f", x=schema)]
    read = {w: arguments_read(module, tools, call(x=w)) for w in words}
    assert read == {word: {"x": value} for word, value in words.items()}
    tools = [function("f", x={"anyOf": [schema, {"type": "string"}]})]
    assert arguments_read(module, tools, call(x="yes")) == {"x": "yes"}
    tools = [function("f", x={"anyOf": [schema, {"enum": ["on", "off"]}]})]
    assert arguments_read(module, tools, call(x="on")) == {"x": "on"}
    tools = [function("f", x={"anyOf": [schema, {"type": "integer"}]})]
    read = [arguments_read(module, tools, call(x=text)) for text in ("yes", "1")]
    assert json.dumps(read) == '[{"x": true}, {"x": 1}]'


@as_written
def test_a_string_that_may_not_be_null_keeps_the_word(written):
    module, call, _ = AS_WRITTEN[written]
    tools = [function("f", x={"type": "string"})]
    assert arguments_read(module, tools, call(x="null")) == {"x": "null"}


@as_written
@pytest.mark.parametrize(
    "text, schema, want",
    [
        ("12", INTEGER_OR_NULL, 12),
        ("null", INTEGER_OR_NULL, None),
        (str(BIG), {"type": "number"}, BIG),
        (str(BIG), {"type": ["number", "null"]}, BIG),
        ("true", {"anyOf": [{"type": "boolean"}, {"type": "null"}]}, True),
        ("[1, 2]", {"anyOf": [{"type": "array"}, {"type": "null"}]}, [1, 2]),
        ('{"a": 1}', {"type": "object"}, {"a": 1}),
        ("maybe", {"type": "boolean"}, AS_TEXT),
        ("soon", INTEGER_OR_NULL, AS_TEXT),
    ],
)
def test_the_type_of_a_value_comes_from_the_schema(written, text, schema, want):
    module, call, _ = AS_WRITTEN[written]
    block = call(x=text)
    got = arguments_read(module, [function("f", x=schema)], block)
    if want is AS_TEXT:
        assert got == module.tool_call_start + block + module.tool_call_end
    else:
        assert got == {"x": want} and type(got["x"]) is type(want)


@as_written
@pytest.mark.parametrize(
    "parameters",
    [
        {"type": "object", "properties": {"x": True}},
        {"type": "object", "properties": {"x": None}},
        {"type": "object", "properties": {"x": {"type": None}}},
        {"type": "object", "properties": {"x": {"anyOf": [True, {"type": "string"}]}}},
        {"type": "object", "properties": None},
        {"type": "object"},
        True,
        None,
    ],
)
def test_a_schema_that_says_nothing_about_a_parameter_is_no_error(written, parameters):
    module, call, _ = AS_WRITTEN[written]
    tools = [strict("f", parameters)]
    try:
        got = arguments_read(module, tools, call(x="a b"))
    except (AttributeError, TypeError) as error:
        got = f"a 500: {error!r}"
    assert got == {"x": "a b"}


def refers(schema, name="S", key="$defs"):
    """A tool with a parameter whose schema is somewhere else in the tool's."""
    pointer = percent_encoded(name.replace("~", "~0").replace("/", "~1"))
    reference = {"$ref": f"#/{key}/{pointer}"}
    tool = function("f", x=reference, o={"anyOf": [reference, {"type": "null"}]})
    tool["function"]["parameters"][key] = {name: schema}
    return [tool]


@as_written
@pytest.mark.parametrize("key", ["$defs", "definitions"])
def test_a_local_reference_is_read_as_the_schema_it_names(written, key):
    module, call, _ = AS_WRITTEN[written]
    for schema, text, want in (
        ({"type": "string"}, "1.10", "1.10"),
        ({"enum": ["1", "2"]}, "1", "1"),
        ({"type": "integer"}, "12", 12),
        ({"properties": {}, "type": "object"}, '{"a": 1}', {"a": 1}),
        ({"allOf": [{"type": "integer"}, {"description": "d"}]}, "12", 12),
    ):
        tools = refers(schema, "a/b~c d", key)
        got = arguments_read(module, tools, call(x=text, o=text))
        assert got == {"x": want, "o": want}


@as_written
def test_a_type_is_an_integer_by_its_whole_name(written):
    module, call, _ = AS_WRITTEN[written]
    for name in ("long_text", "interval", "shorthand", "internal"):
        tools = [function("f", x={"type": name})]
        assert arguments_read(module, tools, call(x="a b\n")) == {"x": "a b\n"}
    for name in ("Int", "int64", "uint8_t", "unsigned int", "long long", "short"):
        tools = [function("f", x={"type": name})]
        assert arguments_read(module, tools, call(x="12.0")) == {"x": 12}
        block = call(x="soon")
        back = module.tool_call_start + block + module.tool_call_end
        assert arguments_read(module, tools, block) == back


@as_written
def test_a_reference_can_lead_through_a_list(written):
    """A generated schema refers to the place where a type stands first."""
    module, call, _ = AS_WRITTEN[written]
    text = {"type": "string", "minLength": 1}
    parent = {"anyOf": [text, {"type": "integer"}]}
    cases = [("0", "12345", "12345"), ("1", "12345", 12345)]
    # There is no such branch: any value fits.
    cases += [(b, "a b", "a b") for b in ("2", "-1", "01", "x", "9" * 5000)]
    for branch, value, want in cases:
        reference = {"$ref": f"#/properties/parent/anyOf/{branch}"}
        tools = [function("f", x=reference, parent=parent)]
        assert arguments_read(module, tools, call(x=value)) == {"x": want}


@as_written
def test_an_object_beside_a_text_can_be_a_reference(written):
    module, call, _ = AS_WRITTEN[written]
    tools = refers({"type": "object"})
    properties = tools[0]["function"]["parameters"]["properties"]
    properties["x"] = {"anyOf": [{"$ref": "#/$defs/S"}, {"type": "string"}]}
    for text, want in (('{"a": 1}', {"a": 1}), ("a b", "a b"), ("[1]", "[1]")):
        assert arguments_read(module, tools, call(x=text)) == {"x": want}
    # What a schema that says nothing names can be an object too.
    properties["x"]["anyOf"][0] = {"$ref": "https://a.b/c.json"}
    for text, want in (('{"a": 1}', {"a": 1}), ("a b", "a b"), ("1.10", "1.10")):
        assert arguments_read(module, tools, call(x=text)) == {"x": want}


def test_two_branches_that_refer_to_one_schema_keep_the_types_they_add():
    reference = {"$ref": "#/$defs/S"}
    kinds = [{**reference, "type": kind} for kind in ("integer", "string")]
    tools = refers({"description": "d"})
    tools[0]["function"]["parameters"]["properties"]["x"] = {"anyOf": kinds}
    text = AS_WRITTEN["glm47"][1](x="a b")
    assert arguments_read(glm47, tools, text) == {"x": "a b"}


@pytest.mark.parametrize("reference", [[], {}, None, 5])
def test_a_reference_that_is_no_text_says_nothing(reference):
    tools = [function("f", x={"anyOf": [{"$ref": reference}, {"type": "integer"}]})]
    for module, text in (
        (json_tools, '{"name": "f", "arguments": {"x": 5}}'),
        (glm47, AS_WRITTEN["glm47"][1](x="5")),
    ):
        try:
            got = arguments_read(module, tools, text)
        except TypeError as error:
            got = f"a 500: {error!r}"
        assert got == {"x": 5}


@as_written
@pytest.mark.parametrize("schema", [{}, True, {"description": "d"}])
def test_a_reference_to_a_schema_that_says_nothing_leaves_the_type_open(
    written, schema
):
    """As a tool with any JSON value for a parameter has it."""
    module, call, _ = AS_WRITTEN[written]
    for text, want in (('{"a": 1}', {"a": 1}), ("[1]", [1]), ("a b", "a b")):
        assert arguments_read(module, refers(schema), call(x=text)) == {"x": want}


@as_written
def test_every_type_of_a_union_behind_a_reference_counts(written):
    module, call, _ = AS_WRITTEN[written]
    kinds = ("object", "array", "string", "null")
    tools = refers({"anyOf": [{"type": kind} for kind in kinds]})
    for text, want in (('{"a": 1}', {"a": 1}), ("[1]", [1]), ("a b", "a b")):
        got = arguments_read(module, tools, call(x=text, o=text))
        assert got == {"x": want, "o": want}


def test_a_json_value_is_held_to_a_schema_it_refers_to():
    for schema in ({"type": "integer"}, {"allOf": [{"type": "integer"}, {}]}):
        text = '{"name": "f", "arguments": {"o": "42"}}'
        calls, _ = ladder_of(json_tools, refers(schema))([(text, True)])
        assert json.loads(calls[0]["function"]["arguments"]) == {"o": 42}
        text = text.replace("42", "soon")
        assert ladder_of(json_tools, refers(schema))([(text, True)])[0] == []


def test_a_reference_that_leads_nowhere_says_nothing():
    circle = {"anyOf": [{"$ref": "#/$defs/S"}, {"type": "integer"}]}
    deep = {
        f"S{i}": {"anyOf": [{"$ref": f"#/$defs/S{i + 1}"}] * 2} for i in range(5000)
    }
    for schema, text, want in (
        ({"$ref": "#/$defs/S"}, "a b", "a b"),
        (circle, "12", 12),
        ({"$ref": "#/$defs/T"}, "a b", "a b"),
        ({"$ref": "https://a.b/c.json"}, "a b", "a b"),
        ({"$ref": 5}, "a b", "a b"),
        ({"$ref": "#/$defs/S0"}, "a b", "a b"),
    ):
        tools = refers(schema)
        tools[0]["function"]["parameters"]["$defs"] |= deep
        got = arguments_read(glm47, tools, AS_WRITTEN["glm47"][1](x=text))
        assert got == {"x": want}
    # The branch that closes the circle adds no type to the integer.
    block = AS_WRITTEN["glm47"][1](x="soon")
    back = glm47.tool_call_start + block + glm47.tool_call_end
    assert arguments_read(glm47, refers(circle), block) == back


@as_written
def test_all_of_names_the_type_its_branches_name(written):
    module, call, _ = AS_WRITTEN[written]
    for schema, text, want in (
        ({"allOf": [{"type": "integer"}]}, "12", 12),
        ({"allOf": [{"type": "boolean"}, {"description": "d"}]}, "true", True),
        ({"allOf": [{"type": "integer"}, {"anyOf": [{"minimum": 1}]}]}, "12", 12),
        ({"allOf": [{"type": "string"}]}, "12345", "12345"),
        ({"allOf": [{"type": "string"}]}, '{"a": 1}', '{"a": 1}'),
    ):
        got = arguments_read(module, [function("f", x=schema)], call(x=text))
        assert got == {"x": want}


def test_a_schema_nested_deeper_than_python_follows_is_no_error():
    schema = {"type": "integer"}
    for _ in range(5000):
        schema = {"anyOf": [schema]}
    tools = [function("f", x=schema)]
    for module, text in (
        (json_tools, '{"name": "f", "arguments": {"x": "a b"}}'),
        (glm47, AS_WRITTEN["glm47"][1](x="a b")),
    ):
        try:
            got = arguments_read(module, tools, text)
        except RecursionError as error:
            got = f"a 500: {error!r}"
        assert got == {"x": "a b"}


@as_written
def test_a_value_that_holds_the_end_marker_is_whole(written):
    module, call, end = AS_WRITTEN[written]
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    text = f"before {end} after"
    assert arguments_read(module, tools, call(x=text, y="z")) == {"x": text, "y": "z"}
    assert arguments_read(module, tools, call(y="z", x=text)) == {"x": text, "y": "z"}


# The tag that opens a parameter of another format's documentation or of a file.
OPENING = {
    "atem": '<atem:parameter name="q">',
    "glm47": "<arg_key>q</arg_key><arg_value>",
    "longcat": "<longcat_arg_key>q</longcat_arg_key><longcat_arg_value>",
    "minicpm5": '<param name="q">',
    "minimax_m2": '<parameter name="q">',
}


@pytest.mark.parametrize("written", OPENING)
def test_a_tag_of_no_parameter_in_a_value_is_text(written):
    """No value ends before the tag, and the tool has no such parameter. Has it
    one, the end could be missing: the call is text again."""
    module, call, _ = AS_WRITTEN[written]
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    text = f"use {OPENING[written]} here"
    assert arguments_read(module, tools, call(x=text, y="z")) == {"x": text, "y": "z"}
    assert arguments_read(module, tools, call(y="z", x=text)) == {"x": text, "y": "z"}
    block = call(x=text)
    back = module.tool_call_start + block + module.tool_call_end
    assert arguments_read(module, [*tools, function("g")], block) == {"x": text}
    tools = [function("f", x={"type": "string"}, q={"type": "string"})]
    assert arguments_read(module, tools, block) == back


@as_written
def test_a_call_that_does_not_fit_is_read_in_each_format(written):
    """A field or a tool that the request does not have: the client says so."""
    module, call, _ = AS_WRITTEN[written]
    parameters = {"type": "object", "properties": {"x": {"type": "string"}}}
    parameters["additionalProperties"] = False
    for name in ("f", "other"):
        function = {"name": name, "parameters": parameters}
        tools = [{"type": "function", "function": function}]
        got = arguments_read(module, tools, call(x="a b", timeout="soon"))
        assert got == {"x": "a b", "timeout": "soon"}


@pytest.mark.parametrize("name", ["run", "nope"])
def test_kimi_k3_drops_no_argument_without_its_end(name):
    def argument(key, value, end="<|close|>argument<|sep|>"):
        head = f'<|open|>argument key="{key}" type="string"<|sep|>'
        return head + value + end

    def call(body):
        head = f'<|open|>call tool="{name}" index="1"<|sep|>'
        return f"{head}\n{body}\n<|close|>call<|sep|>"

    tools = [
        {"type": "function", "function": {"name": "run", "parameters": {}}},
    ]
    whole = argument("a", "1") + "\n" + argument("cmd", "rm -rf /x")
    want = {"a": "1", "cmd": "rm -rf /x"}
    assert arguments_read(kimi_k3, tools, call(whole)) == want
    json_body = '<|open|>json type="object"<|sep|>{"a": 1}<|close|>json<|sep|>'
    assert arguments_read(kimi_k3, tools, call(json_body)) == {"a": 1}
    for body in (
        argument("a", "1") + argument("cmd", "rm -rf /x", end=""),
        "junk",
        json_body + "junk",
    ):
        text = call(body)
        back = kimi_k3.tool_call_start + text + kimi_k3.tool_call_end
        assert arguments_read(kimi_k3, tools, text) == back


@pytest.mark.parametrize("module", [glm47, longcat])
@pytest.mark.parametrize("word", ["...", "and", "x y"])
def test_a_word_between_the_markers_calls_no_unknown_tool(module, word):
    """As in "wrap it in <tool_call>...</tool_call>"."""
    back = module.tool_call_start + word + module.tool_call_end
    assert arguments_read(module, [function("f")], word) == back
    assert arguments_read(module, [function("f"), function(word)], word) == {}


@as_written
def test_no_argument_is_lost_without_a_word(written):
    """A parameter without an end, one given twice and text between two of them
    make the call text again."""
    module, call, end = AS_WRITTEN[written]
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    whole = call(x="1", y="2")
    head, _, tail = whole.rpartition(end)
    blocks = (
        head + tail,
        whole.replace("y", "x"),
        whole.replace(end, end + "lost", 1),
    )
    for block in blocks:
        back = module.tool_call_start + block + module.tool_call_end
        assert arguments_read(module, tools, block) == back


OPTIONAL_CALLS = {
    "function_gemma": (function_gemma, "call:f{x:<escape>42<escape>}"),
    "gemma4": (gemma4, 'call:f{x:<|"|>42<|"|>}'),
    "harmony": (harmony, 'commentary to=functions.f json<|message|>{"x": "42"}'),
    "json_tools": (json_tools, '{"name": "f", "arguments": {"x": "42"}}'),
    "kimi_k2": (kimi_k2, 'functions.f:0<|tool_call_argument_begin|>{"x": "42"}'),
    "kimi_k3": (
        kimi_k3,
        '<|open|>call tool="f" index="1"<|sep|><|open|>argument key="x" type="string"'
        "<|sep|>42<|close|>argument<|sep|><|close|>call<|sep|>",
    ),
    "mistral": (mistral, 'f[ARGS]{"x": "42"}'),
    "pythonic": (pythonic, '[f(x="42")]'),
}


@pytest.mark.parametrize("dialect", OPTIONAL_CALLS)
def test_a_call_that_does_not_fit_is_read_in_the_other_formats(dialect):
    """`x` is none of the parameters, then `f` none of the tools."""
    module, text = OPTIONAL_CALLS[dialect]
    parameters = {"type": "object", "properties": {"y": {}}, "required": ["y"]}
    parameters["additionalProperties"] = False
    for name in ("f", "other"):
        function = {"name": name, "parameters": parameters}
        tools = [{"type": "function", "function": function}]
        assert through_the_ladder(module, tools, text, dialect) == [("f", {"x": "42"})]
        if name == "f":
            function["strict"] = True
            assert isinstance(arguments_read(module, tools, text), str)


@pytest.mark.parametrize("dialect", OPTIONAL_CALLS)
def test_an_optional_parameter_is_held_to_its_types_as_a_plain_one(dialect):
    """The formats that write the type of a value beside it: what the schema
    names in `anyOf` counts as what it names in `type`."""
    module, text = OPTIONAL_CALLS[dialect]
    for schema in ({"type": "integer"}, INTEGER_OR_NULL):
        calls, _ = ladder_of(module, [function("f", x=schema)])([(text, True)])
        assert json.loads(calls[0]["function"]["arguments"]) == {"x": 42}
        assert calls[0]["repair_actions"] == ["x: str -> integer"]
    refused = text.replace("42", "soon")
    calls, rest = ladder_of(module, [function("f", x=INTEGER_OR_NULL)])(
        [(refused, True)]
    )
    assert calls == [] and rest == [
        module.tool_call_start + refused + module.tool_call_end
    ]


def test_a_number_the_model_put_in_quotes_keeps_its_digits():
    text = json.dumps({"name": "f", "arguments": {"x": str(BIG)}})
    calls, _ = ladder_of(json_tools, [function("f", x={"type": "number"})])(
        [(text, True)]
    )
    assert json.loads(calls[0]["function"]["arguments"]) == {"x": BIG}


@pytest.mark.parametrize("number", ["1e-9999999999999999999", "0e9999999999999999999"])
def test_an_exponent_that_decimal_does_not_take_is_no_number(number):
    tools = [function("f", x={"type": "number"})]
    for module, text in (
        (json_tools, json.dumps({"name": "f", "arguments": {"x": number}})),
        (glm47, AS_WRITTEN["glm47"][1](x=f'"{number}"')),
    ):
        try:
            got = arguments_read(module, tools, text)
        except ArithmeticError as error:
            got = f"a 500: {error!r}"
        assert got == module.tool_call_start + text + module.tool_call_end


@pytest.mark.parametrize(
    "module, quote", [(gemma4, '<|"|>'), (function_gemma, "<escape>")]
)
@pytest.mark.parametrize(
    "value", ['say "None" now', 'a "b,}" c', "it's Bob's", 'one " and True']
)
def test_a_repair_leaves_a_string_in_the_format_s_own_quotes_alone(
    module, quote, value
):
    text = f"call:f{{a:{quote}{value}{quote},b:None"
    tools = [function("f", a={"type": "string"}, b=INTEGER_OR_NULL)]
    calls, rest = ladder_of(module, tools)([(text, True)])
    assert rest == [] and calls[0]["repair_actions"] == ["json repaired"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"a": value, "b": None}
    # A string left open is not closed around what follows it.
    text = f"call:f{{a:{quote}{value}}}"
    back = module.tool_call_start + text + module.tool_call_end
    assert arguments_read(module, tools, text) == back


@pytest.mark.parametrize(
    "written, want",
    [
        ("x:'New York',n:3", {"x": "New York", "n": 3}),
        ("x:'a, b: {c}',y:<|\"|>z<|\"|>", {"x": "a, b: {c}", "y": "z"}),
        ("x:'it\\'s \"b\"'", {"x": 'it\'s "b"'}),
        ("a:['a','b',None]", {"a": ["a", "b", None]}),
        ("o:{'k':'v',b:True}", {"o": {"k": "v", "b": True}}),
        # A quote of Python inside a string of JSON is the text's own.
        ("x:\"look {'a': 1}\",n:None", {"x": "look {'a': 1}", "n": None}),
    ],
)
def test_gemma_4_strings_and_literals_of_python_are_mended(written, want):
    string = {"type": "string"}
    properties = {"x": string, "y": string, "n": INTEGER_OR_NULL, "a": {}, "o": {}}
    ladder = ladder_of(gemma4, [function("f", **properties)])
    calls, rest = ladder([(f"call:f{{{written}}}", True)])
    assert rest == [] and calls[0]["repair_actions"] == ["json repaired"]
    assert json.loads(calls[0]["function"]["arguments"]) == want


@pytest.mark.parametrize(
    "module, quote", [(gemma4, '<|"|>'), (function_gemma, "<escape>")]
)
def test_gemma_takes_no_call_out_of_a_string(module, quote):
    tools = [function("f", x={"type": "string"}), function("g")]
    text = f"call:f{{x:{quote}a}} call:g{{}}"
    back = module.tool_call_start + text + module.tool_call_end
    assert arguments_read(module, tools, text) == back
    text = f"Now call:f{{x:{quote}call:g{{}}{quote}}}, call:g{{}}"
    calls, rest = ladder_of(module, tools)([(text, True)])
    assert rest == [] and [c["function"]["name"] for c in calls] == ["f", "g"]
    for text in ("call:call:g{}", "I recall: call:g{}"):
        assert arguments_read(module, tools, text) == {}


TEXTS_WITHOUT_QUOTES = [
    " New York\n",
    "http://a.b/c",
    "12:30",
    'a "b" c',
    '5" pipe',
    "it's",
    "'quoted'",
    "a [b]",
    "[draft] x",
    "echo ${A}",
    "if (a) {",
    "None",
    "007",
]


@pytest.mark.parametrize("text", TEXTS_WITHOUT_QUOTES)
def test_function_gemma_reads_a_text_without_quotes(text):
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    for block in (
        f"call:f{{x:{text},y:<escape>z<escape>}}",
        f"call:f{{y:<escape>z<escape>,x:{text}}}",
    ):
        assert arguments_read(function_gemma, tools, block) == {"x": text, "y": "z"}


def test_function_gemma_takes_no_argument_for_a_part_of_a_string():
    """The comma between the two is missing."""
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    text = "call:f{x:<escape>a<escape> y:<escape>b<escape>}"
    assert arguments_read(function_gemma, tools, text) == {"x": "a", "y": "b"}


def test_function_gemma_mends_a_value_in_an_object():
    tools = [function("f", x={}, y={"type": "string"})]
    calls, _ = ladder_of(function_gemma, tools)([("call:f{x:{a:None},y:a b}", True)])
    assert calls == []
    calls, _ = ladder_of(function_gemma, tools)([("call:f{x:{a:None}}", True)])
    assert json.loads(calls[0]["function"]["arguments"]) == {"x": {"a": None}}


@pytest.mark.parametrize("module", [gemma4, function_gemma])
def test_gemma_makes_no_parameter_out_of_a_text_without_quotes(module):
    """A comma can be the text's own. Gemma 4 has no text without quotes."""
    tools = [function("f", x={"type": "string"}, n={"type": "integer"})]
    texts = ["call:f{x:Dear Bob,see:this}", "call:f{x:Paris, France}"]
    if module is gemma4:
        texts += [f"call:f{{x:{text}}}" for text in ("New York", "12:30")]
    for text in texts:
        back = module.tool_call_start + text + module.tool_call_end
        assert arguments_read(module, tools, text) == back


def test_function_gemma_reads_braces_and_nested_values():
    tools = [function("f", x={}, y={"type": "string"})]
    text = "call:f{x:{a:[1,<escape>b}<escape>],c:{d:true}},y:<escape>if (x) { y }\n<escape>}"
    assert arguments_read(function_gemma, tools, text) == {
        "x": {"a": [1, "b}"], "c": {"d": True}},
        "y": "if (x) { y }\n",
    }


@pytest.mark.parametrize(
    "written, want",
    [
        # A raw line break in a string is no Python.
        ('x="12345\n"', "12345\n"),
        ('x="1.10", y="a\nb"', "1.10"),
        ("x='true', y='a\nb'", "true"),
        ('x="say \\"hi\\"\n"', 'say "hi"\n'),
    ],
)
def test_pythonic_text_that_is_no_python_keeps_its_strings(written, want):
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    assert arguments_read(pythonic, tools, f"[f({written})]")["x"] == want


CODE = """def f(a, b="x, y=1"):
    # it's one [of] many (a, b=c)
    return g(a, sep=", ", n=2)
"""


@pytest.mark.parametrize("quotes", ['"""', "'''"])
@pytest.mark.parametrize("beside", ["", ", y=a b"], ids=["python", "no python"])
def test_pythonic_reads_a_text_in_triple_quotes(quotes, beside):
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    text = f"[f(x={quotes}{CODE}{quotes}{beside})]"
    want = {"x": CODE, "y": "a b"} if beside else {"x": CODE}
    assert arguments_read(pythonic, tools, text) == want


def test_pythonic_joins_a_line_that_ends_in_a_backslash():
    """As Python does; the shell reads the command either way."""
    tools = [function("f", x={"type": "string"})]
    text = '[f(x="docker run \\\n  -it img")]'
    assert arguments_read(pythonic, tools, text) == {"x": "docker run   -it img"}


@pytest.mark.parametrize(
    "written",
    [
        "s = re.sub(r'\\n+', '\\n', s)\n",
        "path = 'C:\\new'\nprint(path)\n",
        "docker run \\\n  -it img\n  --rm",
        "C:\\new\n\\",
        "\\u00e4 \\d+ \\\\\n",
        # No line break, and no Python either.
        "C:\\Users\\x",
        "C:\\",
    ],
)
def test_pythonic_text_that_is_no_python_keeps_its_backslashes(written):
    """A template that writes a line break as it is writes a backslash so too."""
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    text = f'[f(x="{written}", y="b")]'
    assert arguments_read(pythonic, tools, text) == {"x": written, "y": "b"}
    text = f'[f(y="b", x="{written}")]'
    assert arguments_read(pythonic, tools, text) == {"x": written, "y": "b"}


def test_pythonic_reads_what_stands_beside_a_line_break():
    tools = [function("f", x={"type": "string"}, y={"type": "array"})]
    text = '[f(x="a\r\nb", y=["c, d", {"e": true}])]'
    want = {"x": "a\r\nb", "y": ["c, d", {"e": True}]}
    assert arguments_read(pythonic, tools, text) == want


@pytest.mark.parametrize(
    "written, want",
    [
        ("x=New York", {"x": "New York"}),
        ("x=007, y='1.10'", {"x": "007", "y": "1.10"}),
        ("x=2026-01-02, n=3", {"x": "2026-01-02", "n": 3}),
        ("x=a (b), y=http://a/b?c=d", {"x": "a (b)", "y": "http://a/b?c=d"}),
        ("x=a b==c", {"x": "a b==c"}),
        ("x=a (b=c), y=f(b=1)", {"x": "a (b=c)", "y": "f(b=1)"}),
        ('x=a "b" [c] {d}, y=it\'s', {"x": 'a "b" [c] {d}', "y": "it's"}),
    ],
)
def test_pythonic_reads_a_text_without_quotes(written, want):
    string = {"type": "string"}
    tools = [function("f", x=string, y=string, n=INTEGER_OR_NULL)]
    assert arguments_read(pythonic, tools, f"[f({written})]") == want


def test_pythonic_reads_a_name_that_is_a_word_of_python():
    tools = [function("f", **{"from": {"type": "string"}, "class": {}})]
    text = "[f(from='a', class=[1, true])]"
    assert arguments_read(pythonic, tools, text) == {"from": "a", "class": [1, True]}
    text = '[f(from="a\x00b")]'
    assert arguments_read(pythonic, tools, text) == {"from": "a\x00b"}
    # No Python either: a backslash in front of a line break is the text's own.
    text = '[f(from="ls \\\n -l")]'
    assert arguments_read(pythonic, tools, text) == {"from": "ls \\\n -l"}


def test_pythonic_reads_a_text_that_python_nests_too_deep():
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    line = "-" * 20_000
    for text, want in (
        (f"[f(x=a {line})]", {"x": f"a {line}"}),
        (f'[f(x={line}, y="b")]', {"x": line, "y": "b"}),
    ):
        try:
            got = arguments_read(pythonic, tools, text)
        except MemoryError as error:
            got = f"a 500: {error!r}"
        assert got == want


def test_pythonic_loses_no_argument_and_no_call():
    tools = [function("f", x={"type": "string"}, y={"type": "string"}), function("g")]
    for text in (
        '[f(x="say "hi"\n", y="z")]',
        '[f(x="a", x="b")]',
        "[f(x=a b, x=c)]",
        "[f(x=a, b)]",
        '[f(x="return b""\n")]',
        "[f(x=a b), g()]",
        "[f(x=Dear Bob, see=this)]",
    ):
        back = pythonic.tool_call_start + text + pythonic.tool_call_end
        assert arguments_read(pythonic, tools, text) == back
    calls, rest = ladder_of(pythonic, tools)([('[f(x="a\n"), g()]', True)])
    assert rest == [] and [c["function"]["name"] for c in calls] == ["f", "g"]


def test_glm_reads_every_call_of_a_json_list():
    tools = [function("f", x={"type": "string"})]
    text = json.dumps([{"name": "f", "arguments": {"x": x}} for x in ("1", " 2\n")])
    assert through_the_ladder(glm47, tools, text, "glm47") == [
        ("f", {"x": "1"}),
        ("f", {"x": " 2\n"}),
    ]


def test_glm_reads_arguments_in_a_string_and_escaped_line_breaks():
    tools = [function("f", x={"type": "string"}, n=INTEGER_OR_NULL)]
    want = {"x": "1", "n": 2}
    for payload in ('{"x": "1", "n": 2}', "{'x': '1', 'n': 2}"):
        text = json.dumps({"name": "f", "arguments": payload})
        assert arguments_read(glm47, tools, text) == want
    text = AS_WRITTEN["glm47"][1](x="1", n="2").replace("><", ">\\n<")
    assert arguments_read(glm47, tools, text) == want


def test_glm_invents_no_argument():
    for text in ("f Berlin now", 'f {"x": '):
        back = "<tool_call>" + text + "</tool_call>"
        assert arguments_read(glm47, [function("f")], text) == back
    # What it reads beside the tags.
    tools = [function("f", x={"type": "string"}, n=INTEGER_OR_NULL)]
    for text in ('f x="12" n=3', 'f {"x": "12", "n": 3}', "f\n{'x': '12', 'n': 3}"):
        assert arguments_read(glm47, tools, text) == {"x": "12", "n": 3}
    assert arguments_read(glm47, [function("f")], "f") == {}


def test_longcat_reads_a_call_without_arguments():
    try:
        got = arguments_read(longcat, [function("f")], "f\n")
    except AttributeError as error:
        got = f"a 500: {error!r}"
    assert got == {}


def test_minicpm_takes_the_tags_in_cdata_for_text():
    """CDATA is how the format writes a text with markup in it."""
    tools = [function("f", x={"type": "string"}, q={"type": "string"})]
    for text in ('use <param name="q"> here', '<param name="q">1</param>', "a]]>b"):
        block = (
            f'"f"><param name="x"><![CDATA[{text}]]></param><param name="q">2</param>'
        )
        assert arguments_read(minicpm5, tools, block) == {"x": text, "q": "2"}
    # A block that does not end before the next one begins is none.
    block = '"f"><param name="x">{}</param><param name="q"><![CDATA[c]]></param>'
    for text in ("a <![CDATA[ b", "<![CDATA[ b"):
        want = {"x": text, "q": "c"}
        assert arguments_read(minicpm5, tools, block.format(text)) == want
    # Behind other text it is a text itself.
    block = '"f"><param name="x">a <![CDATA[<b>]]></param>'
    assert arguments_read(minicpm5, tools, block) == {"x": "a <![CDATA[<b>]]>"}


def test_minicpm_reads_a_text_in_cdata():
    tools = [function("f", x={"type": "string"})]
    for text in ("a < b\n", "\n  </param>\n", ""):
        block = f'"f"><param name="x"><![CDATA[{text}]]></param>'
        assert arguments_read(minicpm5, tools, block) == {"x": text}


# Each took seconds with a pattern that looks again from every blank or tag, 3.5 s at
# least, and takes milliseconds now (2026-12-24, Mac Studio M5 Ultra).
SLOW_LIMIT_S = 2.0
ATEM_END = "</atem:invoke>"


def chain_of_references(length, keyword="title"):
    """`S0` refers to `S1` and so on to a type."""
    schemas = {
        f"S{i}": {"$ref": f"#/$defs/S{i + 1}", keyword.format(i): i}
        for i in range(length)
    }
    return {**schemas, f"S{length}": {"type": "integer"}}


def nested_branches(depth):
    """A reference beside a branch with the same one, and so on to a type."""
    schema = {"type": "integer"}
    for _ in range(depth):
        schema = {"$ref": "#/$defs/S0", "anyOf": [schema]}
    return {"anyOf": [{"$ref": "#/$defs/S0"}, schema]}


@pytest.mark.parametrize(
    "properties, schemas",
    [
        (dict.fromkeys(range(4000), {"$ref": "#/$defs/S0"}), chain_of_references(4000)),
        ({0: {"$ref": "#/$defs/S0"}}, chain_of_references(20_000, "x-{}")),
        (dict.fromkeys(range(100), nested_branches(800)), {"S0": {"title": "s"}}),
    ],
    ids=["many parameters", "one long chain", "nested branches"],
)
@pytest.mark.parametrize("module", [glm47, json_tools], ids=["glm47", "json_tools"])
def test_references_are_followed_once_for_a_request(module, properties, schemas):
    tool = function("f", **{f"p{i}": schema for i, schema in properties.items()})
    tool["function"]["parameters"]["$defs"] = schemas
    text = {
        glm47: "f<arg_key>p0</arg_key><arg_value>12</arg_value>",
        json_tools: '{"name": "f", "arguments": {"p0": 12}}',
    }[module]
    ladder = ladder_of(module, [tool])
    start = time.perf_counter()
    calls = ladder([(text, True)] * 10)[0]
    assert time.perf_counter() - start < SLOW_LIMIT_S
    read = [json.loads(call["function"]["arguments"]) for call in calls]
    assert read == [{"p0": 12}] * 10


def test_references_through_a_long_list_are_followed_in_no_time():
    """Each branch refers to the next one; the last is a type."""
    places = [f"#/properties/x/anyOf/{i}" for i in range(1, 6000)]
    branches = [{"$ref": place} for place in places] + [{"type": "integer"}]
    tools = [function("f", x={"anyOf": branches})]
    start = time.perf_counter()
    got = arguments_read(glm47, tools, AS_WRITTEN["glm47"][1](x="12"))
    assert time.perf_counter() - start < SLOW_LIMIT_S
    assert got == {"x": 12}


@pytest.mark.parametrize(
    "module, text",
    [
        (
            atem,
            '<atem:invoke name="f">' + '<atem:parameter name="x" ' * 1600 + ATEM_END,
        ),
        (atem, '<atem:invoke name="f" ' * 16000 + ATEM_END),
        (atem, '<atem:invoke name="f">' * 60_000),
        (
            minimax_m2,
            '<invoke name="f">' + '<parameter name="x" ' * 16000 + "</invoke>",
        ),
        (minimax_m2, "<invoke name=f>" * 60_000),
        (gemma4, "call:f{" * 4000),
        (function_gemma, "call:f{" * 4000),
        # A string of blanks in a call to mend.
        (json_tools, '{"name": "f", "arguments": {"x": "' + " " * 150_000 + '"}'),
        (gemma4, "call:" * 16000),
        (function_gemma, "call:f{x:1," + " " * 2000 + ",y:2}"),
        (gemma4, "call:f{x:1," + " " * 2000 + ",y:2}"),
        (pythonic, "[f(x=1," + "\n" * 2000),
        (qwen3_coder, "<function=" + " " * 2000 + "</function>"),
        (qwen3_coder, f"<function=f><parameter={' ' * 2000}</parameter></function>"),
    ],
    ids=[
        "atem",
        "atem-calls",
        "atem-open-calls",
        "minimax_m2",
        "minimax_m2-open-calls",
        "gemma4",
        "function_gemma",
        "json_tools",
        "gemma4 names",
        "function_gemma blanks",
        "gemma4 blanks",
        "pythonic line breaks",
        "qwen3_coder tool",
        "qwen3_coder parameter",
    ],
)
def test_a_text_that_is_no_call_is_read_in_no_time(module, text):
    tools = [function("f", x={"type": "string"}, y={"type": "string"})]
    start = time.perf_counter()
    ladder_of(module, tools)([(text, True)])
    assert time.perf_counter() - start < SLOW_LIMIT_S


# A call of `name` with the text "v w" for `key`, as each format's template writes it.
NAMED = {
    "atem": (
        atem,
        '<atem:invoke name="{name}">\n<atem:parameter name="{key}">v w'
        "</atem:parameter>\n</atem:invoke>",
    ),
    "function_gemma": (function_gemma, "call:{name}{{{key}:<escape>v w<escape>}}"),
    "gemma4": (gemma4, 'call:{name}{{{key}:<|"|>v w<|"|>}}'),
    "glm47": (glm47, "{name}<arg_key>{key}</arg_key><arg_value>v w</arg_value>"),
    "harmony": (
        harmony,
        'commentary to=functions.{name} <|constrain|>json<|message|>{{"{key}": "v w"}}',
    ),
    "harmony-recipient-first": (
        harmony,
        ' to=functions.{name}<|channel|>commentary json<|message|>{{"{key}": "v w"}}',
    ),
    "json_tools": (
        json_tools,
        '{{"name": "{name}", "arguments": {{"{key}": "v w"}}}}',
    ),
    "kimi_k2": (
        kimi_k2,
        'functions.{name}:0<|tool_call_argument_begin|>{{"{key}": "v w"}}',
    ),
    "kimi_k3": (
        kimi_k3,
        '<|open|>call tool="{name}" index="1"<|sep|><|open|>argument key="{key}" '
        'type="string"<|sep|>v w<|close|>argument<|sep|><|close|>call<|sep|>',
    ),
    "longcat": (
        longcat,
        "{name}\n<longcat_arg_key>{key}</longcat_arg_key>\n"
        "<longcat_arg_value>v w</longcat_arg_value>\n",
    ),
    "minicpm5": (minicpm5, '"{name}"><param name="{key}">v w</param>'),
    "minimax_m2": (
        minimax_m2,
        '<invoke name="{name}">\n<parameter name="{key}">v w</parameter>\n</invoke>',
    ),
    "mistral": (mistral, '{name}[ARGS]{{"{key}": "v w"}}'),
    "mistral-id": (mistral, '{name}[CALL_ID]abcdefghi[ARGS]{{"{key}": "v w"}}'),
    "pythonic": (pythonic, '[{name}({key}="v w")]'),
    "qwen3_coder": (
        qwen3_coder,
        "\n<function={name}>\n<parameter={key}>\nv w\n</parameter>\n</function>",
    ),
    "qwen4": (
        qwen4,
        "\n<function={name}>\n<parameter={key}>\nv w\n</parameter>\n</function>\n",
    ),
}
named = pytest.mark.parametrize("written", NAMED)


def named_call(written, tools, name, key):
    module, form = NAMED[written]
    module = SimpleNamespace(
        parse_tool_call=module.parse_tool_call,
        tool_call_start=getattr(module, "tool_call_start", "<tool_call>"),
        tool_call_end=getattr(module, "tool_call_end", "</tool_call>"),
        __name__=module.__name__,
    )
    text = form.format(name=name, key=key)
    calls, rest = ladder_of(module, tools)([(text, True)])
    return [
        (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls
    ] or rest


@named
@pytest.mark.parametrize(
    "key", ["-n", "my param", "x.y", "a:b", "größe", "$id", "@t/u", "ids[]", "class"]
)
def test_a_parameter_has_the_name_the_model_wrote(written, key):
    tools = [function("f", **{key: {"type": "string"}, "other": {"type": "string"}})]
    assert named_call(written, tools, "f", key) == [("f", {key: "v w"})]


@named
@pytest.mark.parametrize(
    "name", ["read-file", "srv.read", "mcp:fs/read", "read file", "größe"]
)
def test_a_tool_has_the_name_the_model_wrote(written, name):
    tools = [function(name, x={"type": "string"}), function("read")]
    assert named_call(written, tools, name, "x") == [(name, {"x": "v w"})]


@pytest.mark.parametrize("module", [gemma4, function_gemma])
def test_gemma_calls_no_tool_by_a_part_of_its_name(module):
    for name in ("recall:g", "my-call:g"):
        text = f"call:{name}{{}}"
        back = module.tool_call_start + text + module.tool_call_end
        assert arguments_read(module, [function("g")], text) == back
        assert arguments_read(module, [function("g"), function(name)], text) == {}
    # The mark of a call with a blank before it is part of a name the tool has.
    tools = [function("do call:g")]
    assert arguments_read(module, tools, "call:do call:g{}") == {}


@pytest.mark.parametrize("module", [qwen3_coder, qwen4], ids=["qwen3_coder", "qwen4"])
def test_qwen_a_value_behind_a_dropped_bracket_is_no_part_of_the_name(module):
    module = SimpleNamespace(
        parse_tool_call=module.parse_tool_call,
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        __name__=module.__name__,
    )
    text = "\n<function=run>\n<parameter={}\n</parameter>\n</function>"
    string = {"type": "string"}
    tools = [function("run", command=string)]
    dropped = text.format("command ls -l > out.txt")
    want = {"command": " ls -l > out.txt"}
    assert arguments_read(module, tools, dropped) == want
    # The tool declares the whole name.
    tools = [function("run", command=string, **{"command ls": string})]
    whole = text.format("command ls>\nv")
    assert arguments_read(module, tools, whole) == {"command ls": "v"}
    # It declares no such name: Qwen4's reference takes it in front of a line break.
    other = text.format("my param>\nv")
    got = arguments_read(module, [function("run", command=string)], other)
    back = "<tool_call>" + other + "</tool_call>"
    assert got == ({"my param": "v"} if module.__name__.endswith("qwen4") else back)
    other = text.format("my param>v")
    back = "<tool_call>" + other + "</tool_call>"
    assert arguments_read(module, [function("run", command=string)], other) == back


@pytest.mark.parametrize("module", [glm47, longcat], ids=["glm47", "longcat"])
def test_a_tool_with_a_blank_in_its_name_is_called_without_arguments(module):
    tools = [function("list files"), function("list")]
    assert through_the_ladder(module, tools, "list files", "") == [("list files", {})]


@pytest.mark.parametrize(
    "module, quote", [(gemma4, '<|"|>'), (function_gemma, "<escape>")]
)
def test_gemma_reads_names_beside_white_space_and_in_nested_values(module, quote):
    tools = [function("f", **{"-n": {"type": "integer"}, "x": {}})]
    text = f"call:f{{ -n: 3,\n x: {{k y:[1, {quote}a, b:c{quote}], b-c:{{d:null}}}}}}"
    assert arguments_read(module, tools, text) == {
        "-n": 3,
        "x": {"k y": [1, "a, b:c"], "b-c": {"d": None}},
    }


@pytest.mark.parametrize("module", [gemma4, function_gemma])
def test_gemma_does_not_take_a_part_of_a_text_for_a_name(module):
    """Of a text without quotes only the names the tool declares tell the end."""
    tools = [function("f", x={"type": "string"}, n={"type": "integer"})]
    if module is function_gemma:
        want = {"x": "Meet at 10", "n": 3}
        assert arguments_read(module, tools, "call:f{x:Meet at 10, n: 3}") == want
    for text in (
        "call:f{x:Meet at 10, bring: pens}",
        "call:f{x:10, bring: pens}",
        "call:f{x:10,bring all:3}",
        "call:f{x:{note:Meet at 10, bring: pens}}",
        "call:f{y z:5}",
    ):
        back = module.tool_call_start + text + module.tool_call_end
        assert arguments_read(module, tools, text) == back
    tools = [function("f", **{"time:12": {"type": "integer"}})]
    assert arguments_read(module, tools, "call:f{time:12:30}") == {"time:12": 30}


def test_pythonic_reads_names_beside_lists_and_other_calls():
    tools = [
        function("read-file", **{"-n": {"type": "boolean"}, "tags": {"type": "array"}}),
        function("list files"),
    ]
    text = '[read-file(-n=true, tags=["a=b", {"c, d": 1}]), list files()]'
    assert through_the_ladder(pythonic, tools, text, "pythonic") == [
        ("read-file", {"-n": True, "tags": ["a=b", {"c, d": 1}]}),
        ("list files", {}),
    ]


def test_pythonic_does_not_take_a_part_of_a_text_for_a_name():
    string = {"type": "string"}
    text = "[f(x=Dear Bob, we all=3)]"
    back = pythonic.tool_call_start + text + pythonic.tool_call_end
    assert arguments_read(pythonic, [function("f", x=string)], text) == back
    tools = [function("f", **{"x": string, "we all": {"type": "integer"}})]
    assert arguments_read(pythonic, tools, text) == {"x": "Dear Bob", "we all": 3}
    text = '[f(we all="a")]'
    back = pythonic.tool_call_start + text + pythonic.tool_call_end
    assert arguments_read(pythonic, [function("f", x=string)], text) == back


def test_muse_reads_a_name_out_of_its_attribute():
    """The template escapes the characters of markup in a name."""
    text = (
        '<atem:invoke name="a &amp;amp; b"><atem:parameter name="&lt;it&#39;s&gt;">1'
        '</atem:parameter><atem:parameter name="&quot;q&quot;">2</atem:parameter>'
        "</atem:invoke>"
    )
    assert atem.parse_tool_call(text) == {
        "name": "a &amp; b",
        "arguments": {"<it's>": 1, '"q"': 2},
    }


def test_harmony_calls_the_longest_name_the_request_declares():
    tools = [function("read"), function("read file")]
    forms = (
        "commentary to=functions.{} json<|message|>{{}}",
        " to=functions.{}<|channel|>commentary json<|message|>{{}}",
    )
    for form in forms:
        for name in ("read", "read file"):
            got = ladder_of(harmony, tools)([(form.format(name), True)])[0]
            assert [call["function"]["name"] for call in got] == [name]
        # The name is whole.
        assert ladder_of(harmony, tools)([(form.format("read!"), True)])[0] == []
        # The format behind it is no part of it.
        alike = [function("read"), function("read json")]
        for name in ("read", "read json"):
            got = ladder_of(harmony, alike)([(form.format(name), True)])[0]
            assert [call["function"]["name"] for call in got] == [name]


# How a template writes a past call: with a value on lines of its own as the
# Qwen models do it, the same out of more pieces, and right between the tags.
CALLS = """{%- for message in messages %}{{- message.role + message.content }}
{%- for call in message.tool_calls %}{%- set call = call.function -%}CALL
{%- endfor %}{%- endfor %}"""
ON_LINES = CALLS.replace(
    "CALL",
    """{{- '<tool_call>\\n<function=' + call.name + '>\\n' }}
{%- for k, v in call.arguments|items %}
{{- '<parameter=' + k + '>\\n' }}{{- v }}{{- '\\n</parameter>\\n' }}
{%- endfor %}{{- '</function>\\n</tool_call>' }}""",
)
IN_PIECES = ON_LINES.replace("<tool_call>\\n<", "<tool_call>' + '\\n' + '<").replace(
    "'>\\n' }}{{- v }}", "'>' }}{{- '\\n' + v }}"
)
BETWEEN_THE_TAGS = CALLS.replace(
    "CALL",
    """{{- '<tool_call><function=' ~ call.name ~ '>' -}}
{%- for k, v in call.arguments | items -%}
{{- '<parameter=' ~ k ~ '>' ~ v ~ '</parameter>' -}}
{%- endfor -%}{{- '</function></tool_call>' -}}""",
)
ONLY_WITH_TOOLS = "{%- if tools %}" + BETWEEN_THE_TAGS + "{%- endif %}"
NO_PAST_CALL = ON_LINES.replace("{%- for k", "{{- raise_exception('') }}{%- for k")


def checkpoint(root, template, **config):
    """A tokenizer directory with a chat template."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"<unk>": 0, "</s>": 1}, "<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    hf = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="</s>"
    )
    hf.chat_template = template
    hf.save_pretrained(root)
    path = root / "tokenizer_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **config}))
    return tokenizer_utils.load(root)


@pytest.mark.parametrize(
    "template, line",
    [
        (ON_LINES, "\n"),
        (IN_PIECES, "\n"),
        (NO_PAST_CALL, "\n"),
        (BETWEEN_THE_TAGS, ""),
        (ONLY_WITH_TOOLS, ""),
    ],
    ids=["on lines", "in pieces", "no past call", "between the tags", "with tools"],
)
@pytest.mark.parametrize("config", [{}, {"tool_parser_type": "qwen3_coder"}])
def test_the_tags_choose_the_parser_and_the_template_says_what_is_the_value_s(
    tmp_path, template, line, config
):
    """A line break beside a value is the format's where the template writes one
    there, and else a part of the text."""
    tok = checkpoint(tmp_path, template, **config)
    assert tok.tool_parser_type == "qwen3_coder"
    assert getattr(tok, "tool_values_on_lines", None) is bool(line)
    tools = [function("f", x={"type": "string"}, n=INTEGER_OR_NULL)]
    for text in ("a.txt", "x = 1\n", "\n    b()\n\n", "\n", ""):
        block = (
            f"{line}<function=f>{line}<parameter=x>{line}{text}{line}</parameter>{line}"
            f"<parameter=n>{line}3{line}</parameter>{line}</function>"
        )
        assert arguments_read(tok, tools, block) == {"x": text, "n": 3}


@pytest.mark.parametrize("name", ["default", "tool_use"])
def test_a_named_template_chooses_the_parser_of_a_request_with_tools(tmp_path, name):
    plain = "{% for message in messages %}{{ message.content }}{% endfor %}"
    tok = checkpoint(tmp_path, {"default": plain, name: BETWEEN_THE_TAGS})
    assert tok.tool_parser_type == "qwen3_coder"
    assert tok.tool_values_on_lines is False

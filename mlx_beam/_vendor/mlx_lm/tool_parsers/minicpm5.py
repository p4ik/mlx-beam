# Copyright © 2026 Apple Inc.

"""
Tool call parser for OpenBMB MiniCPM5.

The chat template asks the model for
``<function name="fn"><param name="p">value</param></function>`` with no
outer wrapper. Values containing ``<``, ``&`` or newlines are wrapped in a
CDATA block, and parallel calls are consecutive ``<function>`` blocks.
"""

from typing import Any, Optional

import regex as re

from mlx_beam.tool_schema import (
    HeldTexts,
    declared_parameters,
    is_python_null,
    tagged_values,
    typed_arguments,
)

from .minimax_m2 import _extract_name, read_value

tool_call_start = "<function name="
tool_call_end = "</function>"

# The state machine strips both markers, so the server hands the parser
# ``"fn"><param ...>...``; the leading ``<function name=`` is optional here
# so the same parser also accepts the full text.
_function_regex = re.compile(
    r"(?:<function\s+)?(?:name\s*=\s*)?"
    r"(?P<name>\"[^\"]*\"|'[^']*'|[^\s\"'<>]+)\s*>"
    r"(?P<body>.*?)(?:</function>|$)",
    re.DOTALL,
)
_PARAM_START = r"<param\s+name\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s\"'<>]+)\s*>"
_param_start_regex = re.compile(_PARAM_START)
_param_end = "</param>"
_cdata_regex = re.compile(r"^\s*<!\[CDATA\[(.*?)\]\]>\s*$", re.DOTALL)
# A value that is a block. One that has not ended where the next value begins with a
# block is none.
_cdata_value_regex = re.compile(
    rf"({_PARAM_START}\s*+)(<!\[CDATA\[(?:(?!</param>\s*{_PARAM_START}\s*<!\[CDATA\[).)*?\]\]>)"
    r"|\x00",
    re.DOTALL,
)


def _param_value(raw: str) -> str:
    if (match := _cdata_regex.match(raw)) is not None:
        return match.group(1)
    return raw


def _read(text: str, schema: Any) -> Any:
    """`read_value`, and a null as the template writes it through Python."""
    return None if is_python_null(text, schema) else read_value(text, schema)


def parse_tool_call(model_output: str, tools: Optional[Any] = None):
    # Tags in a CDATA block are text. Behind the last end none is a block.
    end = model_output.rfind("]]>") + len("]]>")
    held = HeldTexts()

    def hold_block(match: re.Match) -> str:
        if (block := match.group(3)) is None:
            return held.hold(match.group())
        return match.group(1) + held.hold(block)

    model_output = _cdata_value_regex.sub(
        hold_block, model_output[:end]
    ) + model_output[end:].replace("\x00", held.hold("\x00"))
    function_matches = list(_function_regex.finditer(model_output))
    if not function_matches:
        raise ValueError("No function provided.")

    calls = []
    for function_match in function_matches:
        function_name = _extract_name(function_match.group("name"))
        values = tagged_values(
            function_match.group("body"),
            _param_start_regex,
            _param_end,
            declared_parameters(tools, function_name),
            _extract_name,
        )
        values = [(name, _param_value(held.restore(value))) for name, value in values]
        arguments = typed_arguments(function_name, values, tools, _read)
        calls.append({"name": function_name, "arguments": arguments})

    if len(calls) == 1:
        return calls[0]
    return calls

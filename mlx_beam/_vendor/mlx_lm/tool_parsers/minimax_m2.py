# Copyright © 2026 Apple Inc.

from typing import Any

import regex as re

from mlx_beam.tool_schema import (
    allowed_types,
    closed_blocks,
    declared_parameters,
    fixed_texts,
    read_text_first,
    tagged_values,
    typed_arguments,
)

tool_call_start: str = "<minimax:tool_call>"
tool_call_end: str = "</minimax:tool_call>"

_invoke_start_regex = re.compile(r"<invoke name=")
_invoke_end = "</invoke>"

_parameter_start_regex = re.compile(r"<parameter name=([^<>]+)>")
_parameter_end = "</parameter>"

# What a boolean is beside `true` and `false`. The authors read `1` alone, and any
# other word as false.
_BOOLEAN_WORDS = {
    "1": True,
    "yes": True,
    "on": True,
    "0": False,
    "no": False,
    "off": False,
}


def _extract_name(name_str: str) -> str:
    """Extract name from quoted string."""
    name_str = name_str.strip()
    if (
        name_str.startswith('"')
        and name_str.endswith('"')
        or name_str.startswith("'")
        and name_str.endswith("'")
    ):
        return name_str[1:-1]
    return name_str


def read_value(text: str, schema: Any) -> Any:
    """`read_text_first`, and the other words of a boolean where nothing else fits."""
    word, texts = text.strip(), fixed_texts(schema)
    if texts is not None and word not in texts and word.lower() in _BOOLEAN_WORDS:
        kinds = set(allowed_types(schema))
        is_number = word.isdigit() and bool(kinds & {"integer", "number"})
        if "boolean" in kinds and not is_number:
            return _BOOLEAN_WORDS[word.lower()]
    return read_text_first(text, schema)


def parse_tool_call(text: str, tools: list | None = None):
    blocks = closed_blocks(text, _invoke_start_regex, _invoke_end)
    invoke_matches = [block for _, block in blocks]
    if not invoke_matches:
        raise ValueError("No tool call found")

    calls = []
    for invoke_text in invoke_matches:
        name_match = re.search(r"^([^>]+)", invoke_text)
        if not name_match:
            continue
        function_name = _extract_name(name_match.group(1))
        values = tagged_values(
            invoke_text[name_match.end() + 1 :],
            _parameter_start_regex,
            _parameter_end,
            declared_parameters(tools, function_name),
            _extract_name,
        )
        arguments = typed_arguments(function_name, values, tools, read_value)
        calls.append(dict(name=function_name, arguments=arguments))

    if len(calls) == 1:
        return calls[0]
    return calls

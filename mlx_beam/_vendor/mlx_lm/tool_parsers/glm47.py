# Copyright © 2025 Apple Inc.

"""
Modified from:
https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/glm4_moe_tool_parser.py
"""

import json
import shlex
from typing import Any

import regex as re

from mlx_beam.tool_schema import (
    declared_names,
    declared_parameters,
    read_json_first,
    tagged_values,
    typed_arguments,
)

_func_name_regex = re.compile(r"^(.*?)<arg_key>", re.DOTALL)
_value_start_regex = re.compile(
    r"<arg_key>((?:(?!</?arg_key>).)*)</arg_key>(?:\\n|\s)*<arg_value>", re.DOTALL
)
_value_end = "</arg_value>"

tool_call_start = "<tool_call>"
tool_call_end = "</tool_call>"


def _object(text: str) -> dict[str, Any] | None:
    """The object the text is, as JSON or as Python writes it."""
    value = read_json_first(text, {"type": "object"})
    return value if isinstance(value, dict) else None


# Parse JSON tool call payloads used by some GLM outputs.
def _parse_json_tool_call(text: str):
    try:
        parsed = json.loads(text.strip())
    except (ValueError, RecursionError):
        return None

    if isinstance(parsed, list) and parsed:
        calls = [_call_of_payload(payload) for payload in parsed]
        return None if None in calls else calls
    return _call_of_payload(parsed)


def _call_of_payload(parsed: Any) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None

    # Pull out name/arguments from known JSON shapes.
    name = None
    arguments = None
    if "name" in parsed and "arguments" in parsed:
        name = parsed.get("name")
        arguments = parsed.get("arguments")
    elif "function" in parsed and "arguments" in parsed:
        name = parsed.get("function")
        arguments = parsed.get("arguments")
    elif "tool" in parsed and isinstance(parsed.get("tool"), dict):
        tool = parsed["tool"]
        name = tool.get("name")
        arguments = tool.get("arguments")

    if isinstance(name, dict):
        arguments = arguments or name.get("arguments")
        name = name.get("name")

    if isinstance(name, str) and arguments is None:
        return dict(name=name, arguments={})
    if isinstance(arguments, str):
        read = _object(arguments)
        arguments = arguments if read is None else read
    # The API decodes arguments that are another JSON string.
    if isinstance(name, str) and isinstance(arguments, (dict, str)):
        return dict(name=name, arguments=arguments)

    return None


# Parse key=value tokens into the names and texts of the arguments.
def _parse_key_value_pairs(text: str) -> list[tuple[str, str]] | None:
    try:
        tokens = shlex.split(text)
    except ValueError:
        return None

    pairs = []
    for token in tokens:
        # Require key=value tokens to avoid mis-parsing freeform text.
        key, sep, value = token.partition("=")
        key = key.strip()
        if not sep or not key:
            return None
        pairs.append((key, value))
    return pairs


# Parse plain text tool calls like "name a=1 b=2" or "name {json}".
def _parse_plain_text_tool_call(text: str, tools: list[Any] | None):
    stripped = text.strip()

    # A call without arguments, whose name can have a blank.
    if stripped in declared_names(tools):
        return dict(name=stripped, arguments={})

    # Handle "name\\n{...}" style payloads.
    first_line, _, rest = stripped.partition("\n")
    if (arguments := _object(rest)) is not None:
        return dict(name=first_line.strip(), arguments=arguments)

    # Split on whitespace to get name + arguments segment.
    name, _, rest = stripped.partition(" ")
    if not name:
        return None
    # (Local) A word between the markers is no call to a tool that nobody declared.
    if not rest and declared_names(tools):
        return None
    if (arguments := _object(rest)) is not None:
        return dict(name=name, arguments=arguments)

    pairs = _parse_key_value_pairs(rest)
    if pairs is None:
        return None
    return dict(name=name, arguments=typed_arguments(name, pairs, tools, read_json_first))


def parse_tool_call(text: str, tools: list[Any] | None = None):
    """Parse a GLM 4.7 tool call string into a name and arguments dict."""
    match = _func_name_regex.search(text)
    if not match:
        # Fallbacks for alternate formats seen in GLM tool calls.
        fallback = _parse_json_tool_call(text)
        if fallback is None:
            fallback = _parse_plain_text_tool_call(text, tools)
        if fallback is None:
            raise ValueError("No function provided.")
        return fallback

    func_name = match.group(1).strip()
    values = tagged_values(
        text[match.end(1) :],
        _value_start_regex,
        _value_end,
        declared_parameters(tools, func_name),
    )
    return dict(
        name=func_name,
        arguments=typed_arguments(func_name, values, tools, read_json_first),
    )

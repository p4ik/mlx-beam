# Copyright © 2025 Apple Inc.

"""
Modified from:
https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/qwen3coder_tool_parser.py
"""

from typing import Any, Optional

import regex as re

from mlx_beam.tool_schema import (
    admits_null,
    is_python_null,
    read_text_strictly,
    split_values,
    typed_arguments,
)

_function_regex = re.compile(r"<function=(.*?)</function>(?:\r?\n)?\Z", re.DOTALL)
_parameter_start = re.compile(r"<parameter=")
_parameter_end = "</parameter>"
_name_regex = re.compile(r"\s*([^\s<>]+)>?")
# The line breaks the format puts around a value.
_value_edges = re.compile(r"\A\r?\n|\r?\n\Z")


def parameters_of(call: str) -> tuple[str, list[tuple[str, str]]]:
    """The name of the function a call's body names, and the name and text of each
    parameter without the line break the format puts around a value."""
    head = _name_regex.match(call)
    if head is None:
        raise ValueError("No function name provided.")
    values = []
    for _, chunk in split_values(call[head.end() :], _parameter_start, _parameter_end):
        name = _name_regex.match(chunk)
        if name is None:
            raise ValueError("Parameter without a name.")
        value = _value_edges.sub("", chunk[name.end() :])
        values.append((name.group(1), value))
    return head.group(1), values


def _read(text: str, schema: Any) -> Any:
    """`read_text_strictly`, and a null for a string that may be null in the ways
    the format writes it: in any case, or as `None`."""
    if text.lower() == "null" and admits_null(schema):
        return None
    return None if is_python_null(text, schema) else read_text_strictly(text, schema)


tool_call_start = "<tool_call>"

tool_call_end = "</tool_call>"


def parse_tool_call(
    model_output: str,
    tools: Optional[Any] = None,
):
    match = _function_regex.findall(model_output)
    if not match:
        raise ValueError("No function provided.")
    name, values = parameters_of(match[0])
    return dict(
        name=name, arguments=typed_arguments(name, values, tools, _read)
    )

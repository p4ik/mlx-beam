# Copyright © 2026 Apple Inc.

import json
from typing import Any

import regex as re

from mlx_beam.tool_schema import (
    declared_names,
    declared_parameters,
    read_json_first,
    tagged_values,
    typed_arguments,
)

_func_name_regex = re.compile(r"^(.*?)(?:<longcat_arg_key>|$)", re.DOTALL)
_value_start_regex = re.compile(
    r"<longcat_arg_key>((?:(?!</?longcat_arg_key>).)*)</longcat_arg_key>"
    r"(?:\\n|\s)*<longcat_arg_value>",
    re.DOTALL,
)
_value_end = "</longcat_arg_value>"

tool_call_start = "<longcat_tool_call>"
tool_call_end = "</longcat_tool_call>"


def parse_tool_call(text: str, tools: list[Any] | None = None):
    text = text.strip()

    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    head = _func_name_regex.search(text)
    func_name = head.group(1).strip()
    values = tagged_values(
        text[head.end(1) :],
        _value_start_regex,
        _value_end,
        declared_parameters(tools, func_name),
    )
    # (Local) A word between the markers is no call to a tool that nobody declared.
    names = declared_names(tools)
    if not values and names and func_name not in names:
        raise ValueError("No function provided.")
    return dict(
        name=func_name,
        arguments=typed_arguments(func_name, values, tools, read_json_first),
    )

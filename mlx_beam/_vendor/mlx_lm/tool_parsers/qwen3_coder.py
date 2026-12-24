# Copyright © 2025 Apple Inc.

"""
Modified from:
https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/qwen3coder_tool_parser.py
"""

import ast
import json
import math
from decimal import Decimal
from typing import Any, Optional

import regex as re

_function_regex = re.compile(r"<function=(.*?)</function>$", re.DOTALL)
_parameter_start = re.compile(r"<parameter=")
_parameter_end = "</parameter>"
_name_regex = re.compile(r"\s*([^\s<>]+)>?")

_string_types = {"string", "str", "text", "varchar", "char", "enum"}
_bool_types = {"boolean", "bool", "binary"}
_array_types = {"array", "arr"}
# The names `mlx_beam.api.repair` checks a value against.
_checked_types = {"integer", "number", "boolean", "object", "array", "null"}
_value_types = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "number",
    dict: "object",
    list: "array",
    type(None): "null",
}
# What a reader raises on a text that is not its own, or is nested too deep.
_UNREADABLE = (ValueError, ArithmeticError, SyntaxError, RecursionError, MemoryError)


def _get_arguments_config(func_name: str, tools: Optional[Any]) -> dict:
    """Extract argument configuration for a function."""
    if tools is None:
        return {}
    for tool in tools:
        if not (function := tool.get("function", False)):
            continue
        if function["name"] == func_name:
            if not (params := function.get("parameters", False)):
                return {}
            return params.get("properties", {})
    return {}


def _closed_parameters(func_name: str, tools: Optional[Any]) -> Optional[set]:
    """The parameter names a schema with ``additionalProperties: false``
    allows, or None when the schema leaves the names open."""
    for tool in tools or ():
        function = tool.get("function") if isinstance(tool, dict) else None
        if not function or function.get("name") != func_name:
            continue
        params = function.get("parameters")
        if isinstance(params, dict) and params.get("additionalProperties") is False:
            return set(params.get("properties") or {})
        return None
    return None


def _json_type(name: Any) -> Optional[str]:
    """The JSON type a schema's type name stands for, None for a name that is
    no type of JSON."""
    name = str(name).strip().lower()
    if name in _string_types:
        return "string"
    if name in _bool_types:
        return "boolean"
    if name.startswith(("int", "uint", "long", "short", "unsigned")):
        return "integer"
    if name.startswith(("num", "float")):
        return "number"
    if name == "object" or name.startswith("dict"):
        return "object"
    if name in _array_types or name.startswith("list"):
        return "array"
    return "null" if name == "null" else None


def _named_types(param: Any) -> list:
    """The JSON types a parameter's schema names: in ``type``, in the branches
    of ``anyOf`` and ``oneOf``, or by the values of its ``enum`` or ``const``.
    None stands for a name or a branch that says nothing."""
    if not isinstance(param, dict):
        return []
    if param.get("type") is not None:
        names = param["type"]
        return [_json_type(n) for n in (names if isinstance(names, list) else [names])]
    lists = {k: v for k, v in param.items() if isinstance(v, list)}
    types = []
    for branch in lists.get("anyOf", []) + lists.get("oneOf", []):
        types += _named_types(branch) or [None]
    values = lists.get("enum", []) + ([param["const"]] if "const" in param else [])
    return types + [_value_types.get(type(v)) for v in values]


def _convert_param_value(param_value: str, param_name: str, param_config: dict) -> Any:
    """A parameter's text as a value of a type its schema names (VENDORED.md,
    typed parameter); `ValueError` when it is of none of them."""
    param = param_config.get(param_name)
    types = _named_types(param)
    if "string" in types:
        # `None` is how a template writes a null through Python; beside a string
        # in `anyOf` it is that string's text.
        is_null = param_value.lower() == "null" or (
            param_value == "None" and "type" in param
        )
        return None if is_null and "null" in types else param_value
    if None in types or not types:
        return _read_untyped(param_value, param)
    bare = param_value.strip()
    if "null" in types and (bare.lower() == "null" or bare == "None"):
        return None
    names = param.get("type")
    # Python's spelling and quotes around the value: not for one plain type.
    is_loose = isinstance(names, list) or bool({"array", "object"} & set(types))
    readers = (_json, ast.literal_eval) if is_loose else (_json,)
    typed = readers
    if {"integer", "number"} & set(types):
        typed = (_number, *typed)
    if "boolean" in types:
        typed = (_boolean, *typed)
    value = _read_typed(param_value, types, typed)
    if isinstance(value, str) and is_loose:
        # A number in quotes keeps its digits.
        number = _read_typed(value, types, (_number,))
        value = value if number is None else number
    names = names if isinstance(names, list) else [names]
    is_checked = all(name in _checked_types for name in names)
    if value is None and "array" in types:
        # One value for a list. The API makes a list of it where it checks the
        # type, and says so.
        one = _read_typed(param_value, ["number", "boolean"], readers)
        if isinstance(one, int | float):
            value = one if is_checked else [one]
    if value is not None and not isinstance(value, str):
        return value
    if is_checked:
        # The API checks it against the type, or mends it, also what a JSON
        # string held.
        return value if is_loose and value is not None else param_value
    raise ValueError(f"Parameter {param_name!r} is none of {types}.")


def _read_untyped(text: str, param: Any) -> Any:
    """A value whose schema leaves a type open: as upstream reads it."""
    if text.lower() == "null":
        return None
    if not param:
        return text
    try:
        if "type" in param:
            return ast.literal_eval(text)
        value = json.loads(text)
    except _UNREADABLE:
        return text
    return value if isinstance(value, (dict, list)) else text


def _read_typed(text: str, types: list, readers: tuple) -> Any:
    """The value of one of the types that a reader finds in the text, or a
    string that the text holds in quotes, or None."""
    held = None
    for read in readers:
        try:
            value = read(text)
        except _UNREADABLE:
            continue
        if isinstance(value, tuple):
            value = list(value)
        kind = _value_types.get(type(value))
        if kind == "string":
            held = value if held is None else held
        elif kind not in (None, "null") and (
            kind in types or (kind == "integer" and "number" in types)
        ):
            return value
    return held


def _json(text: str) -> Any:
    """JSON, also with a raw line break in a string."""
    return json.loads(text, strict=False)


def _boolean(text: str) -> bool:
    """A boolean in any case."""
    word = text.strip().lower()
    if word not in ("true", "false"):
        raise ValueError("no boolean")
    return word == "true"


def _number(text: str) -> Any:
    """The number the text is: a whole one as an integer with every digit."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("no number of JSON")
    exact = Decimal(text)
    return int(exact) if exact == exact.to_integral_value() else value


def _parameter_bodies(parameters: str) -> list:
    """Each parameter's ``name>value``. A parameter ends at the last
    ``</parameter>`` before the next ``<parameter=`` (or the end), so a value
    that contains the end tag literally - HTML, XML, a file with this very
    markup - is kept whole instead of cut at its first occurrence. A
    parameter without an end tag means the call was cut short."""
    starts = [m.end() for m in _parameter_start.finditer(parameters)]
    bodies = []
    for i, start in enumerate(starts):
        stop = starts[i + 1] - len("<parameter=") if i + 1 < len(starts) else None
        chunk = parameters[start:stop]
        close = chunk.rfind(_parameter_end)
        if close < 0:
            raise ValueError("Parameter without a closing tag.")
        # Text between a parameter's end tag and the next tag is nobody's:
        # a literal tag inside a value put it there, and dropping it would
        # lose part of that value in silence.
        if chunk[close + len(_parameter_end) :].strip():
            raise ValueError("Text outside a parameter.")
        bodies.append(chunk[:close])
    return bodies


def _parse_xml_function_call(function_call_str: str, tools: Optional[Any]):
    name_match = _name_regex.match(function_call_str)
    if name_match is None:
        raise ValueError("No function name provided.")
    function_name = name_match.group(1)
    param_config = _get_arguments_config(function_name, tools)
    closed = _closed_parameters(function_name, tools)
    parameters = function_call_str[name_match.end() :]
    param_dict = {}
    for match_text in _parameter_bodies(parameters):
        param_match = _name_regex.match(match_text)
        if param_match is None:
            continue
        param_name = param_match.group(1)
        # A parameter tag inside a value looks like a second parameter; a
        # name seen twice, or one the schema rules out, is that case or a
        # broken call - either way not a call to make in silence.
        if param_name in param_dict:
            raise ValueError(f"Parameter {param_name!r} given twice.")
        if closed is not None and param_name not in closed:
            raise ValueError(f"Parameter {param_name!r} is not in the schema.")
        param_value = str(match_text[param_match.end() :])
        if param_value.startswith("\n"):
            param_value = param_value[1:]
        if param_value.endswith("\n"):
            param_value = param_value[:-1]

        param_dict[param_name] = _convert_param_value(
            param_value, param_name, param_config
        )
    return dict(name=function_name, arguments=param_dict)


tool_call_start = "<tool_call>"

tool_call_end = "</tool_call>"


def parse_tool_call(
    model_output: str,
    tools: Optional[Any] = None,
):
    match = _function_regex.findall(model_output)
    if not match:
        raise ValueError("No function provided.")
    return _parse_xml_function_call(match[0], tools)

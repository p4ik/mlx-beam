# Copyright © 2025 Apple Inc.

import json
from typing import Any, Optional

import regex as re

from mlx_beam.tool_schema import (
    STRING_QUOTES,
    arguments_with_bare_texts,
    declared_parameters,
)

from .gemma4 import call_regex, read_arguments

_QUOTE = STRING_QUOTES["function_gemma"]
_argument_regex = re.compile(
    rf"(?P<key>[^:]*+):"
    rf"(?:{_QUOTE}(?P<text>(?:(?!{_QUOTE}).)*+){_QUOTE}(?:,|\s|$)"
    rf"|(?P<bare>(?:(?!{_QUOTE})[^,])*+)(?:,|$))",
    re.DOTALL,
)
# One call with an open brace in a text without quotes: the last brace ends it.
_open_call_regex = re.compile(r"\A[^{}]*call:([\w-]+)(\{.*\})\s*\Z", re.DOTALL)


def _literal(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as error:
        if (text[:1], text[-1:]) in (("{", "}"), ("[", "]")):
            # No text: the API can mend it.
            raise TypeError("An object or a list that is no JSON.") from error
        raise


def _read_bare_texts(body: str, name: str, tools: Any) -> dict:
    declared = declared_parameters(tools, name)
    return arguments_with_bare_texts(body[1:-1], _argument_regex, declared, _literal)


def _parse_open_call(text: str, tools: Any) -> list[dict]:
    if (call := _open_call_regex.match(text)) is None:
        return []
    arguments = _read_bare_texts(call.group(2), call.group(1), tools)
    if any(str(value)[:1] in ("{", "[") for value in arguments.values()):
        raise ValueError("An object or a list without its end.")
    return [dict(name=call.group(1), arguments=arguments)]


def parse_tool_call(text: str, tools: Optional[Any] = None):
    calls = []
    for name, body in call_regex(_QUOTE).findall(text):
        try:
            arguments = read_arguments(body, _QUOTE)
        except ValueError:
            arguments = _read_bare_texts(body, name, tools)
        calls.append(dict(name=name, arguments=arguments))
    calls = calls or _parse_open_call(text, tools)
    if not calls:
        raise ValueError("No function provided.")
    return calls[0] if len(calls) == 1 else calls


tool_call_start = "<start_function_call>"
tool_call_end = "<end_function_call>"

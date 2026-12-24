# Copyright © 2025 Apple Inc.

import json
from typing import Any, Optional

import regex as re

from mlx_beam.tool_schema import STRING_QUOTES, HeldTexts

# A text in JSON's quotes, as a whole value or key.
_JSON_STRING = r'(?<=[{:\[,])\s*+"(?:[^"\\\x00]|\\.)*+"(?=\s*+[,:}\]])'
_json_string_regex = re.compile(_JSON_STRING, re.DOTALL)
_key_regex = re.compile(r"(?<=[{,])(\w+):")


def call_regex(quote: str) -> re.Pattern:
    """call:name{...} with balanced braces; those in a string do not count. Each
    call begins where the last one ended: a string of a broken call can hold one."""
    q = re.escape(quote)
    return re.compile(
        r"\G[^{}]*call:([\w-]++)"
        rf"(\{{(?:{q}(?:(?!{q}).)*+{q}|{_JSON_STRING}|(?!{q})[^{{}}]|(?2))*+\}})",
        re.DOTALL,
    )


def read_arguments(text: str, quote: str) -> dict:
    """The arguments of a call. The format has bare keys and its own quotes, all
    else is JSON; `ValueError` where it is not."""
    q = re.escape(quote)
    held = HeldTexts()

    def hold_string(match: re.Match) -> str:
        own = match.group("own")
        return held.hold("\x00" if own is None else json.dumps(own))

    # The strings are out of the way of the rule for the keys, and so is the
    # character that stands for one.
    text = re.sub(rf"{q}(?P<own>.*?){q}|\x00", hold_string, text, flags=re.DOTALL)
    text = _json_string_regex.sub(lambda string: held.hold(string.group()), text)
    text = _key_regex.sub(lambda key: held.hold(json.dumps(key.group(1))) + ":", text)
    return json.loads(held.restore(text))


def parse_tool_call(text: str, tools: Optional[Any] = None):
    quote = STRING_QUOTES["gemma4"]
    calls = [
        dict(name=name, arguments=read_arguments(arguments, quote))
        for name, arguments in call_regex(quote).findall(text)
    ]
    if not calls:
        raise ValueError("No function provided.")
    return calls[0] if len(calls) == 1 else calls


tool_call_start = "<|tool_call>"
tool_call_end = "<tool_call|>"

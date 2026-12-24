# Copyright © 2025 Apple Inc.

import json
from collections.abc import Collection, Iterable
from typing import Any, Optional

import regex as re

from mlx_beam.tool_schema import (
    STRING_QUOTES,
    HeldTexts,
    declared_names,
    declared_parameters,
)

# A text in JSON's quotes, as a whole value or key.
_JSON_STRING = r'(?<=[{:\[,])\s*+"(?:[^"\\\x00]|\\.)*+"(?=\s*+[,:}\]])'
_json_string_regex = re.compile(_JSON_STRING, re.DOTALL)


def call_regex(quote: str) -> re.Pattern:
    """call:name{...} with balanced braces; those in a string do not count. Each
    call begins where the last one ended: a string of a broken call can hold one."""
    q = re.escape(quote)
    return re.compile(
        r"\G(?:(?!call:)[^{}])*+call:([^{}]++)"
        rf"(\{{(?:{q}(?:(?!{q}).)*+{q}|{_JSON_STRING}|(?!{q})[^{{}}]|(?2))*+\}})",
        re.DOTALL,
    )


def tool_name(written: str, tools: Any) -> str:
    """The name between `call:` and the arguments."""
    name = written.strip()
    if name in declared_names(tools):
        return name
    # `call:` can stand there twice, or as a word in front of the call.
    return re.sub(r"^(?:.*\s)?call:\s*", "", name, flags=re.DOTALL)


def _key_regex(declared: Iterable[str]) -> re.Pattern:
    """A bare key: one the tool declares with a character of the syntax in it, or all
    up to the colon."""
    special = sorted(filter(re.compile(r"[{}\[\],:]").search, declared), key=len)
    names = "|".join(map(re.escape, reversed(special))) or r"(?!)"
    return re.compile(rf"(?<=[{{,])(?|(\s*+(?:{names})\s*+)|([^\x00{{}}\[\],:]++)):")


def read_arguments(text: str, quote: str, declared: Collection[str]) -> dict:
    """The arguments of a call. The format has bare keys and its own quotes, all
    else is JSON; `ValueError` where it is not. A key with white space at it or in
    it is one of the `declared` names, but for a nested value: it can be a part of
    a text without quotes as well."""
    q = re.escape(quote)
    held = HeldTexts()
    doubtful = set()

    def hold_string(match: re.Match) -> str:
        own = match.group("own")
        return held.hold("\x00" if own is None else json.dumps(own))

    def hold_key(match: re.Match) -> str:
        name = match.group(1).strip()
        if not name or name.startswith("'"):
            return match.group()
        if name not in declared and re.search(r"\s", match.group(1)):
            doubtful.add(name)
        return held.hold(json.dumps(name)) + ":"

    # The strings are out of the way of the rule for the keys, and so is the
    # character that stands for one.
    text = re.sub(rf"{q}(?P<own>.*?){q}|\x00", hold_string, text, flags=re.DOTALL)
    text = _json_string_regex.sub(lambda string: held.hold(string.group()), text)
    text = _key_regex(declared).sub(hold_key, text)
    arguments = json.loads(held.restore(text))
    if not doubtful.isdisjoint(arguments):
        raise ValueError(f"The tool has no parameter {doubtful & set(arguments)}.")
    return arguments


def parse_tool_call(text: str, tools: Optional[Any] = None):
    quote = STRING_QUOTES["gemma4"]
    calls = []
    for written, body in call_regex(quote).findall(text):
        name = tool_name(written, tools)
        arguments = read_arguments(body, quote, declared_parameters(tools, name))
        calls.append(dict(name=name, arguments=arguments))
    if not calls:
        raise ValueError("No function provided.")
    return calls[0] if len(calls) == 1 else calls


tool_call_start = "<|tool_call>"
tool_call_end = "<tool_call|>"

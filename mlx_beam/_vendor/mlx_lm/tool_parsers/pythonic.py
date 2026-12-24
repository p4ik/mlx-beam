# Copyright © 2026 Apple Inc.

import ast
from collections.abc import Callable, Iterator
from typing import Any

import regex as re

from mlx_beam.tool_schema import (
    HeldTexts,
    arguments_with_bare_texts,
    declared_parameters,
)

"""
Tool parser for Pythonic function call formats.

Parses assistant responses containing tool calls in formats like:
<|tool_call_start|>[function_name(arg1="value1", arg2=2)]<|tool_call_end|>
"""


ToolCall = dict[str, Any]

_TRIPLE = r"\"\"\"(?:[^\\]|\\.)*?\"\"\"|'''(?:[^\\]|\\.)*?'''"
_string_regex = re.compile(
    rf"{_TRIPLE}|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|\x00", re.DOTALL
)
# The same where a backslash is a character as any other.
_literal_string_regex = re.compile(rf"{_TRIPLE}|\"[^\"]*\"|'[^']*'|\x00", re.DOTALL)
_function_regex = re.compile(r"(?<=[\[,])([^\x00()\[\]{},=]++)(\()")
# Behind the bracket of a function, by the identifier it has then: another one can
# be a text's.
_argument_regex = re.compile(r"(?<=\bname_\d+\(|,)([^\x00(){},=]++)(=)")
# One call with a text without quotes, and an argument of it.
_bare_call_regex = re.compile(r"\s*\[([^()\[\]{},=]+)\((.*)\)\s*\]\s*", re.DOTALL)
_bare_argument_regex = re.compile(
    r"\s*+(?P<key>[^\s=,()\"']++(?:\s++[^\s=,()\"']++)*+)\s*+="
    r"(?:\s*(?|\"\"\"(?P<text>(?:(?!\"\"\").)*+)\"\"\"|'''(?P<text>(?:(?!''').)*+)'''"
    r"|\"(?P<text>[^\"]*)\"|'(?P<text>[^']*)')\s*"
    r"|(?P<bare>(?!\s*(?:\"[^\",]*\"|'[^',]*'))[^,]*+))(?:,|$)",
    re.DOTALL,
)


class _JSONLiterals(ast.NodeTransformer):
    """Chat templates render nested containers as JSON, so those hold
    true/false/null where Python expects True/False/None."""

    _values = {"true": True, "false": False, "null": None}

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id not in self._values:
            return node
        return ast.copy_location(ast.Constant(self._values[node.id]), node)


def _function_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parent = _function_name(func.value)
        return f"{parent}.{func.attr}" if parent else func.attr
    return None


def _parse_call(
    node: ast.expr, names: dict[str, str], tools: Any | None
) -> ToolCall | None:
    """The call, whose names are in `names` by the identifiers they have there."""
    if not isinstance(node, ast.Call) or node.args:
        return None

    identifier = _function_name(node.func)
    if identifier is None:
        return None
    func_name = names.get(identifier, identifier)
    declared = declared_parameters(tools, func_name)

    arguments = {}
    for keyword in node.keywords:
        name = names.get(keyword.arg, keyword.arg)
        if name is None or name in arguments:
            return None
        # One with a blank can be a part of a text without quotes as well.
        if re.search(r"\s", name) and name not in declared:
            return None
        arguments[name] = ast.literal_eval(_JSONLiterals().visit(keyword.value))

    return {"name": func_name, "arguments": arguments}


def _literal_value(text: str) -> Any:
    """The value a text without quotes is in Python or JSON."""
    try:
        node = ast.parse(text.strip(), mode="eval")
    except MemoryError as error:
        raise ValueError("Nested deeper than the parser of Python follows.") from error
    return ast.literal_eval(_JSONLiterals().visit(node))


def _parse_bare_call(text: str, tools: Any | None) -> ToolCall:
    if (call := _bare_call_regex.fullmatch(text)) is None:
        raise ValueError("No function provided.")
    name = call.group(1).strip()
    arguments = arguments_with_bare_texts(
        call.group(2),
        _bare_argument_regex,
        declared_parameters(tools, name),
        _literal_value,
    )
    return {"name": name, "arguments": arguments}


def _is_triple(string: str) -> bool:
    return string.startswith(('"""', "'''"))


def _is_literal(string: str) -> bool:
    """Whether the string has a character that Python wants as an escape."""
    return not _is_triple(string) and any(c in string[1:] for c in "\r\n\x00")


def _literal(string: str) -> str:
    """The string whose characters stand there as they are, as Python writes it. In
    brackets, as Python joins two that touch: there the text has the quote itself."""
    if _is_triple(string) or string == "\x00":
        return string
    quote = string[0]
    return f"({string[1:-1].replace(chr(92) + quote, quote)!r})"


def _as_python(
    text: str, strings: re.Pattern, write: Callable[[str], str]
) -> tuple[str, dict[str, str]]:
    """The text as Python takes it, and the names of its functions and arguments
    by the identifiers they have there, as `-n` or `from` is none. `write` gives each of
    the `strings` as Python has it."""
    held = HeldTexts()
    names = {}

    def name_identifier(match: re.Match) -> str:
        if not (name := match.group(1).strip()):
            return match.group()
        identifier = f"name_{len(names)}"
        names[identifier] = name
        return identifier + match.group(2)

    text = strings.sub(lambda string: held.hold(write(string.group())), text)
    text = _function_regex.sub(name_identifier, text)
    text = _argument_regex.sub(name_identifier, text)
    return held.restore(text), names


def _readings(text: str) -> Iterator[tuple[str, dict[str, str]]]:
    """The ways to read a call as Python, the first that gives one counts."""
    # What Python reads is not touched.
    yield text, {}
    if not any(map(_is_literal, _string_regex.findall(text))):
        yield _as_python(text, _string_regex, str)
    # What Python does not read has its strings written as they are, a backslash
    # too. In front of a quote it can hide the end.
    yield _as_python(text, _literal_string_regex, _literal)
    yield _as_python(text, _string_regex, _literal)


def _parse_pythonic_tool_call(
    text: str, names: dict[str, str], tools: Any | None
) -> ToolCall | list[ToolCall] | None:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None

    parsed = ast.parse(text[start : end + 1], mode="eval").body
    if not isinstance(parsed, ast.List) or not parsed.elts:
        return None

    # The payload can hold several calls, e.g. [a(x=1), b(y=2)].
    calls = [_parse_call(elt, names, tools) for elt in parsed.elts]
    if any(call is None for call in calls):
        return None
    return calls[0] if len(calls) == 1 else calls


def parse_tool_call(text: str, tools: Any | None = None) -> ToolCall | list[ToolCall]:
    for python, names in _readings(text):
        try:
            parsed = _parse_pythonic_tool_call(python, names, tools)
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            # MemoryError: nested deeper than the parser of Python follows.
            continue
        if parsed is not None:
            return parsed
    return _parse_bare_call(text, tools)


tool_call_start = "<|tool_call_start|>"
tool_call_end = "<|tool_call_end|>"

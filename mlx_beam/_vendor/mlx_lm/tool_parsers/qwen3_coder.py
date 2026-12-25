# Copyright © 2025 Apple Inc.

"""
Modified from:
https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/qwen3coder_tool_parser.py
"""

from collections.abc import Callable, Container
from functools import partial
from typing import Any, Optional

import regex as re

from mlx_beam.tool_schema import (
    admits_null,
    declared_parameters,
    is_python_null,
    read_text_strictly,
    split_values,
    typed_arguments,
)

_function_regex = re.compile(r"<function=(.*?)</function>(?:\r?\n)?\Z", re.DOTALL)
_parameter_start = re.compile(r"<parameter=")
_parameter_end = "</parameter>"
_tag_regex = re.compile(r"\s*+([^<>\n]++)>")
# A name whose bracket the model dropped.
_word_regex = re.compile(r"\s*+([^\s<>]++)>?")
# The line breaks the format puts around a value.
_value_edges = re.compile(r"\A\r?\n|\r?\n\Z")


def _name_and_value(
    chunk: str, declared: Container[str], is_on_lines: bool, keeps_any_name: bool
) -> tuple[str, str]:
    """The name in a parameter's tag, and the text behind it. A name with a blank is
    one the tool declares: without the bracket that ends a tag, a bracket in the
    value makes it look like one."""
    tag = _tag_regex.match(chunk)
    word = _word_regex.match(chunk)
    if word is None:
        raise ValueError("Parameter without a name.")
    if tag is None:
        return word.group(1), chunk[word.end() :]
    name, value = tag.group(1).strip(), chunk[tag.end() :]
    begins_on_line = value.startswith(("\n", "\r\n"))
    if (
        name in declared
        or not re.search(r"\s", name)
        or (keeps_any_name and begins_on_line)
    ):
        return name, value
    if begins_on_line or not is_on_lines or word.group(1) not in declared:
        raise ValueError(f"The tool has no parameter {name!r}.")
    return word.group(1), chunk[word.end() :]


def parameters_of(
    call: str, tools: Any, *, is_on_lines: bool = True, keeps_any_name: bool = False
) -> tuple[str, list[tuple[str, str]]]:
    """The name of the function a call's body names, and the name and text of each
    parameter: without the line break the format puts around a value where that
    `is_on_lines`. `keeps_any_name`: a name with a blank counts also where the tool
    does not declare it, when its value begins on the next line."""
    head = _tag_regex.match(call) or _word_regex.match(call)
    if head is None:
        raise ValueError("No function name provided.")
    function = head.group(1).strip()
    declared = declared_parameters(tools, function)
    values = []
    for _, chunk in split_values(call[head.end() :], _parameter_start, _parameter_end):
        name, value = _name_and_value(chunk, declared, is_on_lines, keeps_any_name)
        values.append((name, _value_edges.sub("", value) if is_on_lines else value))
    return function, values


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
    is_on_lines: bool = True,
):
    match = _function_regex.findall(model_output)
    if not match:
        raise ValueError("No function provided.")
    name, values = parameters_of(match[0], tools, is_on_lines=is_on_lines)
    return dict(
        name=name, arguments=typed_arguments(name, values, tools, _read)
    )


def parser_for(tokenizer: Any) -> tuple[Callable, bool]:
    """The parser of the calls the chat template writes, and whether a value has
    lines of its own there. Else it stands right between the tags, and a line break
    at its ends is the value's."""
    text = "mlx-beam-probe"
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    tool = {"name": "f", "description": text, "parameters": schema}
    call = {"name": "f", "arguments": {"x": text}}
    messages = [
        {"role": "user", "content": text},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": call}],
        },
    ]
    try:
        written = tokenizer.apply_chat_template(
            messages, tools=[{"type": "function", "function": tool}], tokenize=False
        )
    except Exception:
        # A template that renders no past call shows no other form than Qwen's.
        written = ""
    is_on_lines = f"<parameter=x>{text}</parameter>" not in written
    return partial(parse_tool_call, is_on_lines=is_on_lines), is_on_lines

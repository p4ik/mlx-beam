"""ATEM (Muse): tool calls as an XML-like block the template documents as
"not expected to be valid XML and parsed with regular expressions".

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="k">v</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

String and scalar values come as they are, lists and objects as JSON; the
tool's own schema (when handed in) says which parameters are numbers or
booleans, so "42" for an integer parameter becomes 42 and stays "42" for a
string one.
"""

from typing import Any, Optional
from xml.sax.saxutils import unescape

import regex as re

from mlx_beam.tool_schema import (
    closed_blocks,
    declared_parameters,
    read_json_first,
    tagged_values,
    typed_arguments,
)

# The tags as `response_template` in the checkpoint's tokenizer_config.json has them.
# Each run of attributes ends at the next tag.
_NAME = r'(?:(?!\bname=")[^<>])*+\bname="([^"<>]+)"'
_INVOKE_START = re.compile(rf"<atem:invoke\b{_NAME}\s*>")
_INVOKE_END = "</atem:invoke>"
_PARAMETER_START = re.compile(rf"<atem:parameter\b{_NAME}[^<>]*+>")
_PARAMETER_END = "</atem:parameter>"
# Beside &, < and >, what a template escapes in the name of an attribute.
_QUOTES = {"&quot;": '"', "&#39;": "'"}


def _unescaped(attribute: str) -> str:
    return unescape(attribute, _QUOTES)


def parse_tool_call(text: str, tools: Optional[Any] = None):
    calls = []
    for start, block in closed_blocks(text, _INVOKE_START, _INVOKE_END):
        name = _unescaped(start.group(1))
        values = tagged_values(
            block,
            _PARAMETER_START,
            _PARAMETER_END,
            declared_parameters(tools, name),
            _unescaped,
        )
        arguments = typed_arguments(name, values, tools, read_json_first)
        calls.append(dict(name=name, arguments=arguments))
    if not calls:
        raise ValueError("no <atem:invoke> block")
    return calls[0] if len(calls) == 1 else calls


# The recipient after `<|start|>assistant` opens the call as a label (the text
# assembler routes one here that is no reader and not the reasoning's).
tool_call_start = " to="
tool_call_end = "</atem:function_calls>"

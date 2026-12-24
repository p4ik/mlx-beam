"""Harmony (gpt-oss): a tool call is a commentary message with a recipient.

The text handed in is the message header plus the body: `commentary
to=functions.NAME <|constrain|>json<|message|>{...}` when the recipient
follows the channel, ` to=functions.NAME<|channel|>commentary
json<|message|>{...}` when it precedes it (how the chat template renders
history). The name is the recipient without its `functions.` namespace, the
arguments are the JSON body.
"""

import json
import re
from collections.abc import Iterable
from typing import Any, Optional

from mlx_beam.tool_schema import declared_names

# A name the request does not declare, in the characters a name mostly has.
_ANY_NAME = r"[\w.\-]+"
# The format of the body, at the end of the header.
_FORMAT = re.compile(r"(?:<\|constrain\|>|\s)json\s*$")


def _recipient(names: Iterable[str]) -> re.Pattern:
    """The recipient of a call. The name is whole: `get_weather!` does not call
    `get_weather`. Of two that fit, as `read` and `read file`, the longer counts."""
    longest_first = sorted(names, key=len, reverse=True)
    name = "|".join([*map(re.escape, longest_first), _ANY_NAME])
    return re.compile(rf"\s*functions\.({name})(?=\s|<\||$)")


def parse_tool_call(text: str, tools: Optional[Any] = None):
    header, sep, body = text.partition("<|message|>")
    if not sep:
        raise ValueError("no <|message|> after the tool call's header")
    # The first recipient counts; a tool named in another place is not called.
    _, _, recipient = _FORMAT.sub("", header).partition("to=")
    m = _recipient(declared_names(tools)).match(recipient)
    if m is None:
        raise ValueError("the header names no functions.* recipient")
    body = body.strip()
    for stop in ("<|call|>", "<|end|>"):
        if body.endswith(stop):
            body = body[: -len(stop)].rstrip()
    arguments = json.loads(body) if body else {}
    if not isinstance(arguments, dict):
        raise ValueError("the tool call's body is not a JSON object")
    return dict(name=m.group(1), arguments=arguments)


# The recipient opens the call as a label of the message header (the text
# assembler routes a label naming a recipient here); <|call|> ends it.
tool_call_start = " to="
tool_call_end = "<|call|>"

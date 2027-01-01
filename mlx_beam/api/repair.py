"""The repair ladder for tool calls: strict, then repaired, then coerced -
each rung validated against the tool's declared schema, nothing invented.

A call the dialect's parser reads and the schema accepts passes as it is.
One the parser refuses is parsed again after the usual defects of model
JSON are mended (a trailing comma, single quotes, Python's literals, a
code fence, braces left open). Arguments the schema rejects by type are
coerced where the value plainly is the declared type written another way
("42" for an integer, "true" for a boolean, a JSON text for an object);
anything else fails the rung. What each rung did is the call's
`repair_actions`. A call that no rung makes fit goes to the client as the model
wrote it, and one that cannot be read comes back as text.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from mlx_beam.api.errors import shortened
from mlx_beam.api.fields import MAX_NAME
from mlx_beam.tool_schema import HeldTexts, allowed_types, read_number

logger = logging.getLogger(__name__)

# Counters since start, for /health.tools.repairs.
STATS = {"strict": 0, "repaired": 0, "coerced": 0, "misfit": 0, "failed": 0}

# The JSON types whose check is a plain isinstance; integer and number
# exclude bool by hand (bool is an int in Python).
_TYPES = {
    "string": str,
    "boolean": bool,
    "object": dict,
    "array": list,
    "null": type(None),
}


def _matches(value: Any, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    expected = _TYPES.get(kind)
    return expected is None or isinstance(value, expected)


def validate(args: Any, schema: dict) -> list[str]:
    """What the schema objects to: not an object, a required key missing,
    a value of the wrong type, a key the schema forbids."""
    if not isinstance(args, dict):
        return ["arguments are not an object"]
    problems = []
    props = schema.get("properties") or {}
    if not isinstance(props, dict):
        props = {}
    for key in schema.get("required") or ():
        if key not in args:
            problems.append(f"missing required {key!r}")
    for key, value in args.items():
        if key not in props:
            if schema.get("additionalProperties") is False:
                problems.append(f"unknown key {key!r}")
            continue
        kinds = allowed_types(props[key])
        if kinds and not any(_matches(value, k) for k in kinds):
            problems.append(f"{key!r} is not {' or '.join(kinds)}")
    return problems


def coerce(args: dict, schema: dict) -> tuple[dict, list[str]]:
    """Values that are the declared type written another way, converted;
    the actions taken, one per key. A value that is not plainly the type
    stays as it is (and fails validation afterwards)."""
    props = schema.get("properties")
    props = props if isinstance(props, dict) else {}
    out, actions = dict(args), []
    for key, value in args.items():
        kinds = allowed_types(props.get(key))
        if any(_matches(value, k) for k in kinds):
            continue
        # A list of one value only where the value fits nothing else.
        new = _coerce_one(value, sorted(kinds, key="array".__eq__))
        kind = next((k for k in kinds if _matches(new, k)), None)
        if kind is not None:
            out[key] = new
            actions.append(f"{key}: {type(value).__name__} -> {kind}")
    return out, actions


def _coerce_one(value: Any, kinds: list[str]) -> Any:
    for kind in kinds:
        if isinstance(value, str):
            text = value.strip()
            if kind == "integer" and re.fullmatch(r"[+-]?\d+", text):
                return int(text)
            if kind == "number" and re.fullmatch(
                r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", text
            ):
                return read_number(text)
            if kind == "boolean" and text.lower() in ("true", "false"):
                return text.lower() == "true"
            if kind == "null" and text.lower() in ("null", "none"):
                return None
            if kind in ("object", "array"):
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = _loads_repaired(text)
                if parsed is not None and _matches(parsed, kind):
                    return parsed
        elif kind == "string" and isinstance(value, (int, float, bool)):
            return json.dumps(value)
        elif kind == "integer" and isinstance(value, float) and value.is_integer():
            return int(value)
        elif (
            kind == "array"
            and value is not None
            and not isinstance(value, (list, dict))
        ):
            # A lone scalar for a list is the list of it; null is no list.
            return [value]
    return value


_FENCE_START = re.compile(r"\A\s*```[a-zA-Z]*\s*")
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
_PY_LITERAL = re.compile(r"(?<![\w\"'])(True|False|None)(?![\w\"'])")
_UNESCAPED_QUOTE = re.compile(r'(?<!\\)"')
# Python's string as a whole value or key: in a format with bare keys an apostrophe
# can stand anywhere else. A string of JSON comes first, with the quotes it holds.
_PLACED_STRING = re.compile(
    r""""(?:[^"\\]|\\.)*"|([{:\[,]\s*)('(?:[^'\\]|\\.)*')(?=\s*[,:}\]])""", re.DOTALL
)


def _json_segments(text: str) -> list[tuple[str, bool]]:
    """The text cut into (segment, inside a string) pieces by JSON's own
    string rules - quotes and backslash escapes - so a repair can touch the
    syntax and leave every string's content as it came."""
    out: list[tuple[str, bool]] = []
    start = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                out.append((text[start : i + 1], True))
                start = i + 1
                in_string = False
        elif ch == '"':
            if i > start:
                out.append((text[start:i], False))
            start = i
            in_string = True
    if start < len(text):
        out.append((text[start:], in_string))
    return out


def _requote(text: str) -> str:
    """Python's single-quoted strings as JSON strings: each is read up to
    its closing quote with `\\'` as an apostrophe and a bare `"` as a
    quote to escape, decoded by JSON's own escape rules and written back
    by json.dumps - so an apostrophe inside a value stays what it was.
    Text with a string left open, or an escape JSON does not know, is
    returned as it came; the ladder then reads it unmended (2026-09-25:
    never changed arguments)."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "'":
            out.append(ch)
            i += 1
            continue
        j = i + 1
        body = []
        while j < n and text[j] != "'":
            if text[j] == "\\" and j + 1 < n:
                body.append("'" if text[j + 1] == "'" else text[j : j + 2])
                j += 2
            else:
                body.append('\\"' if text[j] == '"' else text[j])
                j += 1
        if j >= n:
            return text
        try:
            value = json.loads('"' + "".join(body) + '"')
        except json.JSONDecodeError:
            return text
        out.append(json.dumps(value, ensure_ascii=False))
        i = j + 1
    return "".join(out)


def _without_fence(text: str) -> str:
    """The text without a code fence around it."""
    text = _FENCE_START.sub("", text)
    # No pattern for the end: one that begins with white space tries each blank.
    bare = text.rstrip()
    return bare[:-3].rstrip() if bare.endswith("```") else text


def repair_json_text(text: str, quote: str = '"') -> str:
    """The usual defects of model JSON mended, in the syntax only - the
    dialect's markers stay where they are and a string's content is never
    touched: a code fence, Python's literals, single-quoted strings and
    keys, a trailing comma, braces or brackets left open at the end. `quote`
    is what the dialect writes on both sides of a string."""
    out = _without_fence(text)
    if quote != '"':
        # The format's own strings are out of the way of the rules for the syntax.
        held = HeldTexts()
        q = re.escape(quote)
        out = re.sub(
            f"{q}.*?{q}|\x00", lambda own: held.hold(own[0]), out, flags=re.DOTALL
        )
        if quote in out:
            return text  # a string left open: nothing says where it ends
        out = _PLACED_STRING.sub(
            lambda found: found[1] + _requote(found[2]) if found[2] else found[0], out
        )
        return held.restore(_mended_syntax(out))
    if "'" in out and not _UNESCAPED_QUOTE.search(out):
        # No JSON string in the text: the quoting is Python's.
        out = _requote(out)
    return _mended_syntax(out)


def _mended_syntax(text: str) -> str:
    """The text with the syntax around its JSON strings mended."""
    pieces = _json_segments(text)
    mended = []
    for segment, in_string in pieces:
        if not in_string:
            segment = _PY_LITERAL.sub(
                lambda m: {"True": "true", "False": "false", "None": "null"}[
                    m.group(1)
                ],
                segment,
            )
            segment = _TRAILING_COMMA.sub(r"\1", segment)
        mended.append(segment)
    out = "".join(mended)
    stack = []
    for segment, in_string in pieces:
        if in_string:
            continue
        for ch in segment:
            if ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack and stack[-1] == ch:
                stack.pop()
    if pieces and pieces[-1][1]:
        last = pieces[-1][0]
        if len(last) == 1 or not last.endswith('"'):
            out += '"'  # a string left open at the end
    # A comma left dangling before the closing we add.
    out = re.sub(r",\s*$", "", out) if stack else out
    out += "".join(reversed(stack))
    return out


def _loads_repaired(text: str) -> Any:
    try:
        return json.loads(repair_json_text(text))
    except json.JSONDecodeError:
        return None


def log_unread(error: Exception, text: str) -> None:
    """A call that cannot be read. No word of it: the text holds the values of its
    arguments, and so can the message of an error that is not JSON's own."""
    why = type(error).__name__
    if isinstance(error, json.JSONDecodeError):
        why = f"{error.msg} at character {error.pos}"
    logger.warning(
        "a tool call of %d characters cannot be read (%s); it stays text",
        len(text),
        why,
    )


def log_misfit(name: Any, problems: list[str], fate: str) -> None:
    """A call that does not fit the tools of the request: names, but no value of it.
    The model writes them, so their length is bounded."""
    logger.warning(
        "tool call %.*r does not fit the request's tools (%s); it %s",
        MAX_NAME,
        name,
        shortened("; ".join(problems)),
        fate,
    )


def log_repairs(calls: list[dict]) -> None:
    """One line for each repaired call. The model can write its id, and the client the
    names, so their length is bounded."""
    for call in calls:
        if "repair_actions" in call:
            logger.info(
                "tool call %.*r to %.*r repaired: %s",
                MAX_NAME,
                call["id"],
                MAX_NAME,
                call["function"]["name"],
                shortened(str(call["repair_actions"])),
            )


def repairs_of(call: dict, id_field: str) -> list[dict]:
    """What was repaired in a call, for a field of the answer that names the call in
    `id_field`. A client sends the call itself back, maybe to a server that refuses a
    field it does not know."""
    actions = call.get("repair_actions")
    return [{id_field: call["id"], "actions": actions}] if actions else []

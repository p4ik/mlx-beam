"""The arguments of a tool call by the tool's declared JSON schema: the schema of a
tool, the types a parameter names, where the values stand in a call's markup, and a
value's text read as one of its types."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Callable, Container, Iterable, Iterator
from decimal import Decimal
from typing import Any
from urllib.parse import unquote

_STRING_TYPES = {"string", "str", "text", "varchar", "char", "enum"}
_BOOLEAN_TYPES = {"boolean", "bool", "binary"}
_ARRAY_TYPES = {"array", "arr"}
_JSON_TYPES = {"string", "integer", "number", "boolean", "object", "array", "null"}
_VALUE_TYPES = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "number",
    dict: "object",
    list: "array",
    type(None): "null",
}
# The names of an integer in other languages, with a size: `uint8`, `long long`.
_INTEGER = re.compile(r"(?:(?:unsigned|long|short|u?int(?:eger)?) ?)+(?:\d\w*)?")
_INDEX = re.compile(r"0|[1-9][0-9]{0,8}")
_UNIONS = ("anyOf", "oneOf", "allOf")
# The keywords that say something about the type of a value.
_TYPE_KEYS = {"type", "enum", "const", *_UNIONS}
# A branch no value fits, as a generated schema writes it for an optional one.
_NEVER = {"not": {}}
_HELD = re.compile("\x00(\\d+)\x00")
# What a format writes on both sides of a string, where that is not JSON's quote.
STRING_QUOTES = {"gemma4": '<|"|>', "function_gemma": "<escape>"}
# What a reader raises on a text that is not its own, or is nested too deep.
_UNREADABLE = (ValueError, ArithmeticError, SyntaxError, RecursionError, MemoryError)


def _referred(reference: Any, root: dict) -> Any:
    """The schema a local reference (`#/$defs/Name`) points to in `root`, None for
    another reference."""
    if not isinstance(reference, str) or not reference.startswith("#"):
        return None
    schema = root
    for part in unquote(reference).split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(schema, list):
            index = int(part) if _INDEX.fullmatch(part) else len(schema)
            schema = schema[index] if index < len(schema) else None
        else:
            schema = schema.get(part) if isinstance(schema, dict) else None
    return schema


def _resolved(schema: Any, root: dict, followed: set[str]) -> Any:
    """The schema with what each local reference says about the type beside the
    reference. One is followed once: the types it adds are there then, and a circle
    ends."""
    if not isinstance(schema, dict):
        return schema
    schema = dict(schema)
    reference = schema.get("$ref")
    while isinstance(target := _referred(reference, root), dict):
        if reference in followed:
            break
        followed.add(reference)
        for key, value in target.items():
            schema.setdefault(key, value)
        reference = target.get("$ref")
    for union in _UNIONS:
        if isinstance(schema.get(union), list):
            schema[union] = [
                _resolved(branch, root, followed)
                for branch in schema[union]
                if not _is_followed(branch, followed)
            ]
    return schema


def _is_followed(schema: Any, followed: set[str]) -> bool:
    """Whether the schema is a reference that was followed, with no type beside it."""
    reference = schema.get("$ref") if isinstance(schema, dict) else None
    is_known = isinstance(reference, str) and reference in followed
    return is_known and _TYPE_KEYS.isdisjoint(schema)


def has_malformed_type(schema: Any) -> bool:
    """Whether the schema or a branch of it has a `type` that is no name: a call
    would be checked as if it allowed any."""
    pending = [schema]
    while pending:
        schema = pending.pop()
        if isinstance(schema, dict):
            named = schema.get("type")
            names = named if isinstance(named, list) else [named]
            # YAML reads the name `null` as null.
            if any(name is not None and not isinstance(name, str) for name in names):
                return True
            for union in _UNIONS:
                branches = schema.get(union)
                pending += branches if isinstance(branches, list) else []
    return False


def _has_reference(schema: Any) -> bool:
    """Whether the schema or a branch of it refers to another one."""
    pending = [schema]
    while pending:
        schema = pending.pop()
        if isinstance(schema, dict):
            if "$ref" in schema:
                return True
            for union in _UNIONS:
                branches = schema.get(union)
                pending += branches if isinstance(branches, list) else []
    return False


class _Parameters(dict):
    """The schema of each parameter of a tool. The local references of one are
    resolved when it is read, and once: a call reads few of them."""

    def __init__(self, properties: dict, root: dict) -> None:
        super().__init__(properties)
        self._root = root
        self._unread = set(properties)

    def __getitem__(self, name: str) -> Any:
        if name in self._unread:
            self._unread.remove(name)
            try:
                self[name] = _resolved(super().__getitem__(name), self._root, set())
            except RecursionError:
                # Nested deeper than Python follows: it says nothing.
                self[name] = {}
        return super().__getitem__(name)

    def get(self, name: str, default: Any = None) -> Any:
        return self[name] if name in self else default


def with_resolved_references(tools: Any) -> list[dict]:
    """The functions of a request's tools, with the local references in the schema of
    a parameter resolved. One list serves all calls of the request."""
    functions = []
    for tool in tools or ():
        function = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            continue
        schema = function.get("parameters") or function.get("input_schema")
        properties = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(properties, dict):
            schema = {**schema, "properties": _Parameters(properties, schema)}
        functions.append(
            {
                "name": function.get("name"),
                "parameters": schema,
                "strict": function.get("strict", tool.get("strict")),
            }
        )
    return functions


def schema_for(tools: Any, name: str) -> dict | None:
    """The declared parameters of the tool called `name`, or None when the request
    declared no such tool (nothing to validate against)."""
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function", tool)
        if isinstance(fn, dict) and fn.get("name") == name:
            params = fn.get("parameters") or fn.get("input_schema")
            return params if isinstance(params, dict) else {}
    return None


def is_strict(tools: Any, name: str) -> bool:
    """Whether the request declares the tool called `name` as `strict`."""
    for tool in tools or ():
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name") == name:
            return fn.get("strict", tool.get("strict")) is True
    return False


def declared_names(tools: Any) -> set[str]:
    """The names the request declared; empty when it named none (then any
    call the model makes is passed on, there is nothing to hold it to)."""
    names = set()
    for tool in tools or ():
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
    return names


def schema_type(schema) -> str | None:
    """The JSON type a parameter's schema names, inferred as Qwen4's
    serving parser infers it; None when it names none."""
    if not isinstance(schema, dict):
        return None
    named = schema.get("type")
    if isinstance(named, str):
        return named.lower()
    if isinstance(named, list):
        return next((str(t).lower() for t in named if t != "null"), "null")
    for union in ("anyOf", "oneOf"):
        if isinstance(schema.get(union), list):
            kinds = [schema_type(branch) for branch in schema[union]]
            return next((k for k in kinds if k and k != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [v for v in schema["enum"] if v is not None]
        if not values:
            return "null"
        if all(isinstance(v, str) for v in values):
            return "string"
        if all(isinstance(v, bool) for v in values):
            return "boolean"
        if not any(isinstance(v, bool) for v in values):
            if all(isinstance(v, int) for v in values):
                return "integer"
            if all(isinstance(v, (int, float)) for v in values):
                return "number"
    return None


def admits_null(schema) -> bool:
    """Whether a parameter's schema takes null: `null` among its types, as
    its `const`, in its `enum`, or in a branch of `anyOf`, `oneOf` or `allOf`."""
    if not isinstance(schema, dict):
        return False
    named = schema.get("type")
    if named == "null" or (isinstance(named, list) and "null" in named):
        return True
    if "const" in schema and schema["const"] is None:
        return True
    if isinstance(schema.get("enum"), list) and None in schema["enum"]:
        return True
    branches = [schema.get(union) for union in _UNIONS]
    return any(
        admits_null(branch)
        for union in branches
        if isinstance(union, list)
        for branch in union
    )


def decode_value(raw: str, schema=None):
    """A parameter's text typed by its schema: `null` is None where null is
    admitted, another type takes the JSON value of that type or else the text, and
    no type takes any JSON value. Where a text is allowed the rules are those of
    every format."""
    # The Qwen4 format writes a None argument as null, a nullable string's too.
    if raw.strip(" \t\r\n") == "null" and admits_null(schema):
        return None
    kind = schema_type(schema)
    # Its reference takes the first type of several alone, and knows no `$ref`,
    # `allOf` or `const` and no other name of a type.
    is_unknown = kind not in _JSON_TYPES or _has_reference(schema)
    if "string" in _named_types(schema) or (is_unknown and allowed_types(schema)):
        return read_json_first(raw, schema)
    kind = kind if kind in _JSON_TYPES else None
    try:
        value = json.loads(raw)
        # The arguments go out as JSON, which has no NaN or Infinity.
        json.dumps(value, allow_nan=False)
    except (ValueError, RecursionError):
        return raw
    if kind is None:
        return value
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    fits = {
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "null": value is None,
    }
    return value if fits.get(kind, True) else raw


def _json_type(name: Any) -> str | None:
    """The JSON type a schema's type name stands for, None for a name that is
    no type of JSON."""
    name = str(name).strip().lower()
    if name in _STRING_TYPES:
        return "string"
    if name in _BOOLEAN_TYPES:
        return "boolean"
    if _INTEGER.fullmatch(name):
        return "integer"
    if name.startswith(("num", "float")):
        return "number"
    if name == "object" or name.startswith("dict"):
        return "object"
    if name in _ARRAY_TYPES or name.startswith("list"):
        return "array"
    return "null" if name == "null" else None


def _named_types(schema: Any) -> list[str | None]:
    """The JSON types a parameter's schema names: in `type`, in the branches of
    `anyOf` and `oneOf`, by the values of its `enum` or `const`, or in `allOf`.
    None stands for a name or a branch that says nothing; one of `allOf` leaves
    the type to the others."""
    if not isinstance(schema, dict):
        return []
    if schema.get("type") is not None:
        names = schema["type"]
        return [_json_type(n) for n in (names if isinstance(names, list) else [names])]
    lists = {k: v for k, v in schema.items() if isinstance(v, list)}
    types: list[str | None] = []
    for branch in lists.get("anyOf", []) + lists.get("oneOf", []):
        if branch != _NEVER:
            types += _named_types(branch) or [None]
    for branch in lists.get("allOf", []):
        named = _named_types(branch)
        types += [] if None in named else named
    values = lists.get("enum", []) + ([schema["const"]] if "const" in schema else [])
    return types + [_VALUE_TYPES.get(type(v)) for v in values]


def fixed_texts(schema: Any) -> set[str] | None:
    """The texts a parameter can be where its schema names each one (`enum`, `const`),
    None where it takes any."""
    if not isinstance(schema, dict):
        return set()
    named = schema.get("enum", [schema["const"]] if "const" in schema else None)
    if isinstance(named, list):
        return {value for value in named if isinstance(value, str)}
    if schema.get("type") is not None:
        return None if "string" in _named_types(schema) else set()
    texts: set[str] = set()
    for union in _UNIONS:
        branches = schema.get(union)
        for branch in branches if isinstance(branches, list) else []:
            if (others := fixed_texts(branch)) is None:
                return None
            texts |= others
    return texts


def allowed_types(schema: Any) -> list[str]:
    """The JSON types a parameter's schema allows, empty when it leaves the type
    open."""
    types = _named_types(schema)
    return [] if None in types else list(dict.fromkeys(types))


class HeldTexts:
    """Texts out of the way of the rules for the syntax around them: each stands
    there as its number between two NUL, a NUL of the text itself too."""

    def __init__(self) -> None:
        self._texts: list[str] = []

    def hold(self, text: str) -> str:
        """What stands for the text."""
        self._texts.append(text)
        return f"\x00{len(self._texts) - 1}\x00"

    def restore(self, text: str) -> str:
        """`text` with every held one in its place."""
        return _HELD.sub(lambda number: self._texts[int(number[1])], text)


def closed_blocks(
    text: str, opening: re.Pattern, closing: str
) -> Iterator[tuple[re.Match, str]]:
    """Each block with the match of what opens it, and its text up to the next
    `closing`. The search ends where no `closing` follows: a pattern for the whole
    block looks for one from every opening."""
    end = 0
    while (start := opening.search(text, end)) is not None:
        stop = text.find(closing, start.end())
        if stop < 0:
            return
        yield start, text[start.end() : stop]
        end = stop + len(closing)


def split_values(
    text: str,
    opening: re.Pattern,
    closing: str,
    is_known: Callable[[re.Match], bool] | None = None,
) -> list[tuple[re.Match, str]]:
    """Each value of a call's markup, with the match of what opens it. A value ends
    at the last `closing` before the next opening, so one that holds the marker as
    text is whole. An opening inside a value that has not ended is text as well
    where `is_known` says that no parameter has its name. A value without an end,
    and text outside of all, are an error."""
    starts = []
    searched = 0
    for start in opening.finditer(text):
        if starts and is_known is not None and not is_known(start):
            if text.find(closing, searched, start.start()) < 0:
                searched = max(searched, start.start() - len(closing))
                continue
        starts.append(start)
        searched = start.end()
    stops = [start.start() for start in starts] + [len(text)]
    outside = [text[: stops[0]]]
    values = []
    for start, stop in zip(starts, stops[1:], strict=True):
        value, close, rest = text[start.end() : stop].rpartition(closing)
        if not close:
            raise ValueError("Parameter without a closing tag.")
        outside.append(rest)
        values.append((start, value))
    # A literal tag inside a value puts text there: to drop it would lose a part
    # of that value in silence. A line break can be written as its escape.
    if any(rest.replace("\\n", "").strip() for rest in outside):
        raise ValueError("Text outside a parameter.")
    return values


def declared_parameters(tools: Any, name: str) -> dict[str, Any]:
    """The parameters the tool called `name` declares, each with its schema."""
    properties = (schema_for(tools, name) or {}).get("properties")
    return properties if isinstance(properties, dict) else {}


def tagged_values(
    text: str,
    opening: re.Pattern,
    closing: str,
    declared: Container[str],
    name_of: Callable[[str], str] = str.strip,
) -> list[tuple[str, str]]:
    """The name and the text of each parameter of a call whose tags hold the name,
    which `name_of` reads out of the first group of `opening`."""

    def is_known(start: re.Match) -> bool:
        return not declared or name_of(start.group(1)) in declared

    values = split_values(text, opening, closing, is_known)
    return [(name_of(start.group(1)), value) for start, value in values]


def arguments_with_bare_texts(
    text: str,
    argument: re.Pattern,
    declared: Container[str],
    literal: Callable[[str], Any],
) -> dict[str, Any]:
    """The arguments of a call that has texts without quotes. `argument` matches one
    with its `key` and its `text`, or all up to the comma as `bare`: the value that
    `literal` reads, else (`ValueError`, `SyntaxError`) a text. A comma can be the
    text's own: what follows is an argument only where the tool has the name, as is
    one with a blank."""
    arguments = {}
    is_behind_text = False
    end = 0
    while end < len(text):
        if (found := argument.match(text, end)) is None:
            raise ValueError("Text outside an argument.")
        end = found.end()
        key, value = found["key"].strip(), found["text"]
        is_doubtful = is_behind_text or re.search(r"\s", found["key"])
        if key in arguments or (is_doubtful and key not in declared):
            raise ValueError(
                f"The tool has no parameter {key!r}, or it is there twice."
            )
        is_behind_text = False
        if value is None:
            value = found["bare"]
            try:
                value = literal(value)
            except (ValueError, SyntaxError):
                is_behind_text = True
        arguments[key] = value
    return arguments


def typed_arguments(
    name: str,
    values: Iterable[tuple[str, str]],
    tools: Any,
    read: Callable[[str, Any], Any],
) -> dict[str, Any]:
    """The arguments of a call to the tool `name` from the names and texts of its
    parameters, each read by its own schema."""
    schemas = declared_parameters(tools, name)
    is_closed = (schema_for(tools, name) or {}).get("additionalProperties") is False
    is_held = is_closed and is_strict(tools, name)
    arguments = {}
    for key, text in values:
        # A tag inside a value looks like another parameter: a name given twice,
        # or one the schema rules out, is that case or a broken call. But for a
        # strict tool the client tells, which sees the name that it ruled out.
        if key in arguments:
            raise ValueError(f"Parameter {key!r} given twice.")
        if is_held and key not in schemas:
            raise ValueError(f"Parameter {key!r} is not in the schema.")
        arguments[key] = read(text, schemas.get(key))
    return arguments


def read_json_first(text: str, schema: Any) -> Any:
    """A parameter's text as a value of a type its schema names; a text of none of
    them stays, and the API mends it or refuses the call. A schema that leaves the
    type open takes any JSON value, a list and an object also as Python writes
    them, or else the text."""
    return _read_value(text, schema, _open_as_json)


def read_text_first(text: str, schema: Any) -> Any:
    """As `read_json_first`, for a format whose reference keeps the text where the
    schema leaves the type open: there only null is read, and a list or an object
    unless the schema is empty."""
    return _read_value(text, schema, _open_as_text)


def read_text_strictly(text: str, schema: Any) -> Any:
    """As `read_text_first`, for a format that reads JSON alone for one plain type."""
    return _read_value(text, schema, _open_as_text, is_strict=True)


def is_python_null(text: str, schema: Any) -> bool:
    """Whether the text is the `None` a template writes for a null through Python.
    Beside a string in `anyOf` it is that string's text."""
    names = schema.get("type") if isinstance(schema, dict) else None
    return text == "None" and isinstance(names, list) and "null" in names


def _read_value(
    text: str,
    schema: Any,
    read_open: Callable[[str, Any], Any],
    is_strict: bool = False,
) -> Any:
    types = _named_types(schema)
    if "string" in types:
        if text == "null" and "null" in types:
            return None
        texts = fixed_texts(schema)
        if texts is None:
            # The templates write a list and an object as JSON, a text as it is.
            return _container_or_text(text, types, (json.loads,))
        # White space or quotes around one of its texts are not the text's own.
        bare = text.strip()
        for word in (text, bare, bare.strip("\"'")):
            if word in texts:
                return word
        # None of its texts: a value of another type, if it is one.
        if others := [kind for kind in types if kind != "string"]:
            value = _read_types(text, others, schema, read_open, is_strict)
            return text if isinstance(value, str) else value
        return text
    return _read_types(text, types, schema, read_open, is_strict)


def _read_types(
    text: str,
    types: list[str | None],
    schema: Any,
    read_open: Callable[[str, Any], Any],
    is_strict: bool,
) -> Any:
    if None in types or not types:
        return read_open(text, schema)
    bare = text.strip()
    if "null" in types and (bare.lower() == "null" or bare == "None"):
        return None
    # Python's spelling and quotes around the value.
    is_loose = (
        not is_strict
        or isinstance(schema.get("type"), list)
        or bool({"array", "object"} & set(types))
    )
    readers = (_json, ast.literal_eval) if is_loose else (_json,)
    typed = readers
    if {"integer", "number"} & set(types):
        typed = (read_number, *typed)
    if "boolean" in types:
        typed = (_boolean, *typed)
    value = _read_typed(text, types, typed)
    if isinstance(value, str) and is_loose:
        # A number in quotes keeps its digits.
        number = _read_typed(value, types, (read_number,))
        value = value if number is None else number
    if value is None and "array" in types:
        # One value for a list: the API makes a list of it, and says so.
        one = _read_typed(text, ["number", "boolean"], readers)
        value = one if isinstance(one, int | float) else None
    is_read = value is not None and (is_loose or not isinstance(value, str))
    return value if is_read else text


def _container_or_text(text: str, types: list, readers: tuple) -> Any:
    """The list or the object that a reader finds in the text, where one of the
    types is its own or can be, or else the text."""
    if text.lstrip()[:1] not in ("[", "{"):
        return text
    kinds = [kind for kind in ("array", "object") if kind in types or None in types]
    if not kinds:
        return text
    value = _read_typed(text, kinds, readers)
    try:
        # The arguments go out as JSON, which has no NaN and no set.
        json.dumps(value, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return text
    return value if isinstance(value, (list, dict)) else text


def _open_as_json(text: str, schema: Any) -> Any:
    if text.lstrip()[:1] in ("[", "{"):
        readers = (_json, ast.literal_eval)
        return _container_or_text(text, ["array", "object"], readers)
    value = decode_value(text)
    # The format writes a string without quotes: those here are the text's own.
    return text if isinstance(value, str) else value


def _open_as_text(text: str, schema: Any) -> Any:
    if text.lower() == "null":
        return None
    if not isinstance(schema, dict) or not schema:
        return text
    try:
        if "type" in schema:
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
        kind = _VALUE_TYPES.get(type(value))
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


def read_number(text: str) -> int | float:
    """The number the text is: a whole one as an integer with every digit."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("no number of JSON")
    try:
        exact = Decimal(text)
    except ArithmeticError as error:
        raise ValueError("an exponent Decimal does not take") from error
    return int(exact) if exact == exact.to_integral_value() else value

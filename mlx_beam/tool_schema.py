"""Values by a tool's declared JSON schema: the schema of a tool, the type a
parameter names, and a parameter's text read as that type."""

from __future__ import annotations

import json
from typing import Any


def schema_for(tools: Any, name: str) -> dict | None:
    """The declared parameters of the tool called `name`, or None when the
    request declared no such tool (nothing to validate against)."""
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function", tool)
        if isinstance(fn, dict) and fn.get("name") == name:
            params = fn.get("parameters") or fn.get("input_schema")
            return params if isinstance(params, dict) else {}
    return None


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
    its `const`, in its `enum`, or in a branch of `anyOf` or `oneOf`."""
    if not isinstance(schema, dict):
        return False
    named = schema.get("type")
    if named == "null" or (isinstance(named, list) and "null" in named):
        return True
    if "const" in schema and schema["const"] is None:
        return True
    if isinstance(schema.get("enum"), list) and None in schema["enum"]:
        return True
    branches = [schema.get(union) for union in ("anyOf", "oneOf")]
    return any(
        admits_null(branch)
        for union in branches
        if isinstance(union, list)
        for branch in union
    )


def decode_value(raw: str, schema=None):
    """A parameter's text typed by its schema: `null` is None where null is
    admitted, a string keeps the text, another type takes the JSON value of
    that type or else the text, and no type takes any JSON value."""
    # The Qwen4 format writes a None argument as null, a nullable string's too.
    if raw.strip(" \t\r\n") == "null" and admits_null(schema):
        return None
    kind = schema_type(schema)
    if kind == "string":
        return raw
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

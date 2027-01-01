"""Errors in the shape OpenAI clients parse."""

from __future__ import annotations

import math
from typing import Any

from mlx_beam.modalities import NOT_INSTALLED
from mlx_beam.tool_schema import has_malformed_type

# The server's own longest refusal has 386 characters (2026-12-24, M5 Ultra, over
# the test suite): only a quoted value makes one longer.
MAX_MESSAGE = 1000

# Lists and objects inside each other: a chat template's `tojson` writes 990
# levels in a request's thread (2026-12-24, M5 Ultra, Python 3.15).
MAX_NESTING = 1000


def shortened(text: str) -> str:
    """A message without the middle of a long one: the field a refusal names
    stands ahead of the quoted value, what it may be behind it. Half of a character
    in that value is U+FFFD: a strict reader of JSON would not take the error."""
    if len(text) > MAX_MESSAGE:
        half = MAX_MESSAGE // 2
        cut = len(text) - 2 * half
        text = f"{text[:half]} ... [{cut} characters left out] ... {text[-half:]}"
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


class ApiError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int = 400,
        type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ):
        message = shortened(message)
        super().__init__(message)
        self.message = message
        self.status = status
        self.type = type
        # A client can make up the name of a field too.
        self.param = param and shortened(param)
        self.code = code

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }


def unsupported(what: str, param: str | None = None) -> ApiError:
    return ApiError(f"{what} is not supported", param=param, code="unsupported")


def missing_extra(feature: str, extra: str) -> ApiError:
    """The feature lives outside the core (audio as its own package,
    structured output behind a guard). No install line until the extra
    exists: this release provides neither."""
    return ApiError(
        f"{feature} needs the '{extra}' extra, which this release does not "
        "provide yet",
        code="extra_not_installed",
    )


def no_vision(refused: str | None = None, way_out: str = "") -> ApiError:
    """Images are served by the vision package for a checkpoint with a
    tower the text trunk can take; this server has no such frontend -
    the package is missing, or the checkpoint brings no tower, or the
    provider was refused, and /health.vision says which. `refused`: the
    reason the provider was refused, when there is one. `way_out`: what else
    would let the request through."""
    way_out = way_out and f"; or {way_out}"
    if refused:
        return ApiError(
            f"image input is not served for this model: {refused}{way_out}",
            code="extra_not_installed" if refused == NOT_INSTALLED else "unsupported",
        )
    return ApiError(
        "image input needs the 'vision' extra (mlx-beam[vision]) and a "
        "checkpoint with a vision tower; this server serves text only - "
        f"/health.vision says why{way_out}",
        code="extra_not_installed",
    )


def object_field(body: dict, key: str, param: str | None = None) -> dict:
    """``body[key]`` as a JSON object; a missing or null field is ``{}``,
    anything else is the client's mistake, not the server's."""
    value = body.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ApiError(f"{key} must be a JSON object", param=param or key)
    return value


def unreadable(value: Any) -> str | None:
    """What makes a JSON value one that no field can take; None for any other."""
    # The way down as iterators: a list of a million numbers is not copied.
    inside = [iter((value,))]
    while inside:
        for item in inside[-1]:
            if isinstance(item, (dict, list)):
                if len(inside) > MAX_NESTING:
                    return f"is nested deeper than {MAX_NESTING} levels"
                inside.append(iter(item.values() if isinstance(item, dict) else item))
                break
            # JSON has no NaN and no infinity, but Python reads both, and 1e999.
            if isinstance(item, float) and not math.isfinite(item):
                return "holds a number that is not finite"
        else:
            inside.pop()
    return None


def field_of(where: str) -> str:
    """The request field a place such as `input[2].content[0]` is in."""
    return where.split("[")[0]


def text_field(part: dict, key: str, where: str) -> str:
    value = part.get(key, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ApiError(f"{where}.{key} must be text", param=field_of(where))
    return value


def bool_field(
    body: dict, key: str, default: bool = False, name: str | None = None
) -> bool:
    """A JSON boolean; "false" is not False, and 1 is not true. `name`: what an
    error calls it, where that is not its key."""
    value = body.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ApiError(f"{name or key} must be true or false", param=name or key)
    return value


def schema_key(function: dict) -> str:
    """The key of a function's schema, as `tool_schema.schema_for` reads it."""
    return "parameters" if function.get("parameters") else "input_schema"


def check_schema(schema: Any, where: str) -> None:
    """Refuses a tool's parameters whose `required` or types a call could not be
    checked by. Any other odd part declares nothing."""
    if not isinstance(schema, dict):
        return
    required = schema.get("required")
    # Some proxies write an empty list as an empty object.
    if required not in (None, {}) and (
        not isinstance(required, list) or any(not isinstance(k, str) for k in required)
    ):
        raise ApiError(f"{where}.required must be a list of names", param="tools")
    properties = schema.get("properties")
    for key, declared in properties.items() if isinstance(properties, dict) else ():
        if has_malformed_type(declared):
            raise ApiError(
                f"{where}.properties.{key}: type must be a type name or a list of them",
                param="tools",
            )

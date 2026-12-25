"""Half of a character in a request: one half of a surrogate pair alone, as a
client leaves it that cuts a text inside an emoji. UTF-8 has no form for it, so
no tokenizer has one either: some raise, some read another character."""

from __future__ import annotations

import re
from typing import Any

from mlx_beam.api.errors import ApiError

# JSON joins the two halves of a pair, so a half in a string stands alone.
_HALF = re.compile("[\ud800-\udfff]")


def holds_half(value: Any) -> bool:
    """Whether a text or a key in a JSON value has half of a character."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            try:
                item.encode()
            except UnicodeEncodeError:
                return True
        elif isinstance(item, dict):
            pending += item
            pending += item.values()
        elif isinstance(item, (list, tuple)):
            pending += item
    return False


def whole(value: Any) -> Any:
    """A JSON value, copied with U+FFFD for each half where it has one, as the web
    turns a string into one that UTF-8 can hold
    (infra.spec.whatwg.org/#javascript-string-convert). The same value gives the
    same copy, so the prompt cache still matches."""
    if not holds_half(value):
        return value
    copy = [value]
    pending: list[Any] = [copy]
    while pending:
        inside = pending.pop()
        for key, item in (
            inside.items() if isinstance(inside, dict) else enumerate(inside)
        ):
            if isinstance(item, str):
                inside[key] = _HALF.sub("\ufffd", item)
            elif isinstance(item, dict):
                inside[key] = {_HALF.sub("\ufffd", k): v for k, v in item.items()}
                pending.append(inside[key])
            elif isinstance(item, (list, tuple)):
                inside[key] = list(item)
                pending.append(inside[key])
    return copy[0]


def half_a_character(what: str, param: str | None = None) -> ApiError:
    """`param`: the field, where `what` is not its name."""
    return ApiError(
        f"{what} holds half of a character (an unpaired surrogate such as "
        "\\ud83d); send the whole character or leave it out",
        param=param or what,
    )


def encode_text(tokenizer, text: str, param: str, **kwargs) -> list[int]:
    """The ids of a string the client sent under `param`."""
    if holds_half(text):
        raise half_a_character(param)
    return list(tokenizer.encode(text, **kwargs))

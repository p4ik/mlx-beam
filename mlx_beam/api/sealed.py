"""The reasoning of a turn in a field that clients send back as it came: the signature
of a thinking block, the `encrypted_content` of a reasoning item. Nothing is stored
here, and a tool loop needs it. It is no secret: the client may have the text itself."""

from __future__ import annotations

import base64
from typing import Any

from mlx_beam.api.errors import ApiError

# How a value starts that this server wrote.
SIGNED = "beam-text:"


def seal(reasoning: str) -> str:
    data = reasoning.encode("utf-8", "surrogatepass")
    return SIGNED + base64.b64encode(data).decode("ascii")


def is_own(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(SIGNED)


def unseal(value: str, where: str, param: str) -> str:
    """The reasoning in a value that `is_own`."""
    try:
        data = base64.b64decode(value[len(SIGNED) :], validate=True)
        return data.decode("utf-8", "surrogatepass")
    except ValueError:
        raise ApiError(
            f"{where} is not the one this server sent", param=param
        ) from None

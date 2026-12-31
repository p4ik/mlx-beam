"""What stands for an image that the server cannot give the model: in a tool result,
and with `--compatibility-mode all` in what the user sends too.

A refusal would end the session: the image stays in the history of the agent. The
note is no silent replacement: the model reads it, and the log says why.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable
from typing import Any

from mlx_beam.api.compatibility import IMAGES
from mlx_beam.api.errors import ApiError, field_of

# What the chat path calls an image: of Chat and of Responses.
IMAGE_PARTS = ("image_url", "input_image")
# What is read of a `data:` URL: 32 characters of base64 hold the 24 bytes up to the
# size of a PNG, the rest is for its head and for line breaks (placeholder).
NOTED_CHARS = 256
_KINDS = (
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"\xff\xd8\xff", "JPEG"),
    (b"GIF87a", "GIF"),
    (b"GIF89a", "GIF"),
)


def with_notes(
    messages: Any, place_of: Callable[[int, int], str], adjusts: frozenset[str]
) -> tuple[Any, int, dict[str, str]]:
    """The messages with a note for each image in a tool result, and how many. An
    image in another message stays, for the parser to refuse, but where `adjusts` has
    that case one of the user gets a note too: the last value says so. `place_of`
    names a part of a message for an error."""
    if not isinstance(messages, list):
        return messages, 0, {}
    out, count, adjusted = [], 0, {}
    for i, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        role = message.get("role") if isinstance(message, dict) else None
        is_result = role == "tool"
        is_noted = is_result or (role == "user" and IMAGES in adjusts)
        if isinstance(content, list) and is_noted:
            if not is_result:
                for j, part in enumerate(content):
                    check_image(part, place_of(i, j))
            parts = [_noted(part, place_of(i, j)) for j, part in enumerate(content)]
            noted = sum(new is not old for new, old in zip(parts, content, strict=True))
            if noted:
                message = {**message, "content": parts}
                if is_result:
                    count += noted
                else:
                    adjusted[IMAGES] = "note"
        out.append(message)
    return out, count, adjusted


def _noted(part: Any, where: str) -> Any:
    """Only the first bytes are read, so a broken or huge image costs nothing here."""
    kind = part.get("type") if isinstance(part, dict) else None
    if kind not in IMAGE_PARTS:
        return part
    head = start_of_image(part, where, "text")
    return note(head, "This model cannot read images.")


def check_image(part: Any, where: str) -> None:
    """The error for an image part that a user sends and that names no image, or another
    file: a model with vision could not read it either."""
    kind = part.get("type") if isinstance(part, dict) else None
    if kind not in IMAGE_PARTS:
        return
    url = part.get("image_url")
    named = url.get("url") if isinstance(url, dict) else url
    if not any(isinstance(v, str) and v for v in (named, part.get("file_id"))):
        raise ApiError(f"{where} names no image", param=field_of(where))
    head = start_of_image(part, where, "text")
    # Only where the data begins within what is read.
    is_read = isinstance(named, str) and "," in named[:NOTED_CHARS]
    if is_read and named.startswith("data:") and not head:
        raise ApiError(f"{where} holds no base64 data", param=field_of(where))


def note(data: bytes, why: str) -> dict:
    """The part that stands for an image, the same at every turn. `data`: its bytes,
    of which the first ones are enough."""
    what = _described(data)
    about = f" ({what})" if what else ""
    return {"type": "text", "text": f"[There was an image here{about}. {why}]"}


def start_of_image(part: dict, where: str, reads: str) -> bytes:
    """The first bytes of an image part. Raises for another file that is marked as an
    image; `reads` is what this server reads, for the error."""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    declared, head = _start_of(url)
    is_pdf = head.startswith(b"%PDF-")
    # What the bytes show goes before the type: a tool may declare a wrong one.
    if is_pdf or not (_described(head) or _may_be_image(declared)):
        raise ApiError(
            f"{where} is marked as an image and holds {'a PDF' if is_pdf else declared}"
            f": this server reads {reads} only",
            param=field_of(where),
            code="unsupported",
        )
    return head


def _may_be_image(declared: str) -> bool:
    return declared.startswith("image/") or declared in ("", "application/octet-stream")


def _start_of(url: Any) -> tuple[str, bytes]:
    """The media type that a `data:` URL declares, and its first bytes."""
    if not isinstance(url, str) or not url.startswith("data:"):
        return "", b""
    about, comma, payload = url[len("data:") : NOTED_CHARS].partition(",")
    declared = about.split(";")[0].strip().lower() if comma else ""
    text = "".join(payload.split())[:32]
    try:
        return declared, base64.b64decode(text[: len(text) // 4 * 4])
    except (binascii.Error, ValueError):
        return declared, b""


def _described(head: bytes) -> str:
    """The type, and the size where it stands at a fixed place."""
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WebP"
    kind = next((name for magic, name in _KINDS if head.startswith(magic)), "")
    if kind == "PNG" and head[12:16] == b"IHDR" and len(head) >= 24:
        width, height = head[16:20], head[20:24]
        return f"PNG, {int.from_bytes(width)}x{int.from_bytes(height)}"
    if kind == "GIF" and len(head) >= 10:
        width, height = head[6:8], head[8:10]
        return (
            f"GIF, {int.from_bytes(width, 'little')}x{int.from_bytes(height, 'little')}"
        )
    return kind

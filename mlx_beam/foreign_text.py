"""Text of a checkpoint or a file on its way to a log or a terminal: it may hold
line breaks and escape sequences, and be of any length."""

from __future__ import annotations

# Characters a message may have (placeholder): the longest of the start's own
# has about 700.
MAX_MESSAGE = 2000


def one_line(text: object, limit: int = MAX_MESSAGE) -> str:
    """The text in one line of printable characters. A longer one loses its
    middle: what it is about stands at the start, the way out at the end."""
    printable = "".join(c if c.isprintable() else " " for c in str(text))
    line = " ".join(printable.split())
    if len(line) <= limit:
        return line
    return f"{line[: limit // 2]} … {line[-(limit // 2) :]}"

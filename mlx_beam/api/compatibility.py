"""What the server does in place of a wish that the model cannot fulfil.

It refuses such a request, unless `--compatibility-mode` lets it leave the wish out
or take what is nearest. Each case stands for itself; a mode is a set of them. What
was adjusted goes out in a header of the answer, into the log and to /health.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from collections.abc import Mapping

logger = logging.getLogger(__name__)

# An effort word that is no level of the model.
EFFORT = "effort"
# Thinking switched off on a model that always thinks.
ALWAYS_THINKS = "always_thinks"
# Thinking switched on on a model that does not think.
NEVER_THINKS = "never_thinks"
# An image that the user sends to a model without vision.
IMAGES = "images"
# Fields without which the answer is still right and whole.
CACHE_MODE = "cache_mode"
DISPLAY = "display"
FALLBACKS = "fallbacks"
PREDICTION = "prediction"
STORE = "store"
TIER = "tier"
TRUNCATION = "truncation"
VERBOSITY = "verbosity"

_THINKING = frozenset((EFFORT, ALWAYS_THINKS, NEVER_THINKS))
_FIELDS = frozenset(
    (CACHE_MODE, DISPLAY, FALLBACKS, PREDICTION, STORE, TIER, TRUNCATION, VERBOSITY)
)
# From the strictest on.
MODES: dict[str, frozenset[str]] = {
    "off": frozenset(),
    "reasoning": _THINKING,
    "all": _THINKING | _FIELDS | {IMAGES},
}
HEADER = "x-mlx-beam-adjusted"
# `http.server` writes a header as it is, so nothing of a client may get into one.
_HEADER_TEXT = re.compile(r"[\w.\[\]=, -]*", re.ASCII)


def way_out(case: str, does: str) -> str:
    """The first mode that lifts a refusal, for the text of that refusal."""
    mode = next(name for name, cases in MODES.items() if case in cases)
    return f"start the server with --compatibility-mode {mode}, which {does}"


def header(adjusted: Mapping[str, str]) -> dict[str, str]:
    if not adjusted:
        return {}
    text = ", ".join(f"{name}={used}" for name, used in adjusted.items())
    if not _HEADER_TEXT.fullmatch(text):
        raise ValueError(f"not for a header: {text!r}")
    return {HEADER: text}


class Adjustments:
    """Counts what was adjusted, and names each pair once per run in the log."""

    def __init__(self, mode: str):
        self.mode = mode
        self._counts: Counter[str] = Counter()
        self._named: set[tuple[str, str]] = set()
        self._lock = threading.Lock()

    def note(self, endpoint: str, adjusted: Mapping[str, str]) -> None:
        for name, used in adjusted.items():
            pair = name, used
            with self._lock:
                self._counts[name] += 1
                if pair in self._named:
                    continue
                self._named.add(pair)
            logger.warning(
                "%s: %s=%s, since this server cannot do what the request asks for "
                "(--compatibility-mode %s)",
                endpoint,
                name,
                used,
                self.mode,
            )

    def describe(self) -> dict:
        with self._lock:
            return {"mode": self.mode, "adjusted": dict(self._counts)}

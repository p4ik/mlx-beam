"""The one order in which beam decides how it works, where it can work in more than
one way: what the user sets, then what the package names, then what is known about
the model family, then a safe default."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mlx_beam.foreign_text import shown


@dataclass(frozen=True)
class Choice:
    value: Any
    # Who made it, as /health and the log name it.
    source: str


class Choices:
    """The choices of one start. What a package names here is the better way of
    several right ones. What its model needs to compute right is no choice: it
    stands in the package's parts or its `runs_from` and stops the start."""

    def __init__(self, named: object = None):
        # The package's own word, by choice; what nobody takes is not known here.
        words = named if isinstance(named, dict) else {}
        self._named = {name: word for name, word in words.items() if word is not None}
        # What the package names and this start does without, and why.
        self.missed: list[str] = []
        if not isinstance(named, dict | None):
            self.missed.append(f"choices is {shown(named)}, no object")

    def take(self, name: str) -> Any:
        """What the package names for a choice; None for nothing."""
        return self._named.pop(name, None)

    def unknown(self) -> list[str]:
        """The choices the package names and nobody took."""
        return sorted(self._named)

    def make(
        self,
        name: str,
        default: Choice,
        *,
        user: Choice | None = None,
        package: Any = None,
        family: Any = None,
        read: Callable[[Any], Any],
    ) -> Choice:
        """`read` turns a value into the one beam works with. Its ValueError says why
        beam cannot do as told: it stops the start when the user set the value; when
        the package named it, it goes to `missed` and the next in the order decides.
        `family` is a value that beam can work with, or None."""
        if user is not None:
            return Choice(read(user.value), user.source)
        if package is not None:
            try:
                return Choice(read(package), "manifest")
            except ValueError as e:
                self.missed.append(f"{name}: {e}")
        if family is not None:
            return Choice(family, "model family")
        return default

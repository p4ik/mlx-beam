"""The names of tools in groups: one flat list for the model, and back.

Most chat templates have no place for a group, so for every model a tool in one is
offered under the name of the group and its own. The client gets back the two it
sent.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mlx_beam.api.errors import ApiError, field_of

GROUP = "namespace"
# In characters. The name of a group stands once in the request, but in front of each
# of its tools here. MCP recommends at most 128 for the name of a tool, and Codex
# keeps the two names together within 128 bytes.
MAX_GROUP_NAME = 128


def joined(group: str, name: str) -> str:
    """As Codex and MCP clients write a tool of a group in one name."""
    return f"{group.rstrip('_')}__{name.lstrip('_')}"


def _is(tool: Any, kind: str) -> bool:
    return isinstance(tool, dict) and tool.get("type") == kind


def name_of(tool: dict) -> Any:
    """The name of a function tool, which stands in it or in `function`."""
    name, nested = tool.get("name"), tool.get("function")
    if name is None and isinstance(nested, dict):
        return nested.get("name")
    return name


def _called(item: Any, where: str) -> tuple[str, str] | None:
    """The group, empty for none, and the name of an item that is a call."""
    if not isinstance(item, dict) or item.get("type") != "function_call":
        return None
    group, name = item.get("namespace"), item.get("name")
    if group is not None and not isinstance(group, str):
        raise ApiError(f"{where}.namespace must be text", param=field_of(where))
    return (group or "", name) if isinstance(name, str) else None


class ToolNames:
    """The name the model has for each tool of a group. No two declared tools share
    one, and neither does the tool of an old call that names its group. An old call
    without a group keeps the name it has, and takes it from no declared tool: a
    client that once sent joined names means the same tool, whose new name would
    change the prompt in the middle of a conversation."""

    def __init__(self, tools: Sequence = ()):
        # A tool outside the groups keeps its name, wherever it stands.
        alone = [name_of(tool) for tool in tools if _is(tool, "function")]
        self._taken = {name for name in alone if isinstance(name, str)}
        self._flat: dict[tuple[str, str], str] = {}
        self._sent: dict[str, tuple[str, str]] = {}
        # Of each joined name the last number given, to go on from there.
        self._numbers: dict[str, int] = {}
        for i, tool in enumerate(tools):
            if _is(tool, GROUP):
                self._declare(tool, f"tools[{i}]")

    def _declare(self, group: dict, where: str) -> None:
        """Checks the names before it joins any; the parser checks the rest."""
        name, members = group.get("name"), group.get("tools")
        if not name or not isinstance(name, str):
            raise ApiError(f"{where}.name must be a name", param="tools")
        if len(name) > MAX_GROUP_NAME:
            raise ApiError(
                f"{where}.name is longer than {MAX_GROUP_NAME} characters",
                param="tools",
            )
        if not isinstance(members, list):
            raise ApiError(f"{where}.tools must be a list", param="tools")
        for j, member in enumerate(members):
            if not _is(member, "function"):
                continue
            own = name_of(member)
            if not own or not isinstance(own, str):
                raise ApiError(f"{where}.tools[{j}].name must be a name", param="tools")
            if (name, own) in self._flat:
                raise ApiError(
                    f"{where}.tools[{j}] is the second tool {own!r} of the namespace "
                    f"{name!r}",
                    param="tools",
                )
            self.flat(name, own)

    def flat(self, group: str, name: str) -> str:
        """The declared tools have theirs from the start; the tool of an old call
        that is no longer declared gets one when it is first asked for."""
        key = (group, name)
        if key not in self._flat:
            whole = joined(group, name)
            number = self._numbers.get(whole, 1)
            flat = whole if number == 1 else f"{whole}_{number}"
            while flat in self._taken:
                number += 1
                flat = f"{whole}_{number}"
            self._numbers[whole] = number
            self._taken.add(flat)
            self._flat[key], self._sent[flat] = flat, key
        return self._flat[key]

    def as_sent(self, flat: str) -> dict[str, str]:
        """The fields that name a call for the client."""
        if flat not in self._sent:
            return {"name": flat}
        group, name = self._sent[flat]
        return {"namespace": group, "name": name}

    def flatten_calls(self, items: Any) -> Any:
        """The input items with each call under the name the model has for it."""
        if not isinstance(items, list):
            return items
        calls = [_called(item, f"input[{i}]") for i, item in enumerate(items)]
        self._taken |= {name for group, name in filter(None, calls) if not group}
        return [
            {**item, "name": self.flat(*call)} if call and call[0] else item
            for item, call in zip(items, calls, strict=True)
        ]

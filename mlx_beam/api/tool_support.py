"""Whether a model can be given tools - measured on its template, not assumed."""

from __future__ import annotations

import re
import secrets
from functools import cache

from mlx_beam.renderer import prompt_format

_USER = {"role": "user", "content": "hi"}
# Some templates write the tools into the system message and nowhere else.
_PROBES = ([_USER], [{"role": "system", "content": "hi"}, _USER])
PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "probe",
        "description": "probe",
        "parameters": {"type": "object", "properties": {}},
    },
}
# No client can know it, so where a prompt has it, it stands in the definition of a
# tool. A tool's own name can also stand in the conversation.
_NAME = f"probe_{secrets.token_hex(8)}"


def _renamed(tool: dict, name: str) -> dict:
    function = tool.get("function")
    if isinstance(function, dict):
        return {**tool, "function": {**function, "name": name}}
    return {**tool, "name": name}


# What a tool says that leaves an optional field out.
_NOTHING = {"description": "", "parameters": {"type": "object", "properties": {}}}


def _shows(tokenizer, messages: list[dict], tools: list[dict], kwargs: dict):
    """Whether the prompt has every one of the tools; None where it does not render,
    which the request is refused for with the template's own reason."""
    renamed = [_renamed(tool, f"{_NAME}_{i}_") for i, tool in enumerate(tools)]
    as_ids = prompt_format(tokenizer).renders_ids
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tools=renamed,
            add_generation_prompt=True,
            tokenize=as_ids,
            **kwargs,
        )
        if as_ids:
            text = tokenizer.decode(text)
    except Exception:  # noqa: BLE001 - see above
        return None
    return len(set(re.findall(rf"{_NAME}_\d+_", text))) == len(tools)


def _without_images(messages: list[dict]) -> list[dict]:
    """The conversation with a word in place of each image."""
    word = {"type": "text", "text": "image"}
    out = []
    for m in messages:
        if isinstance(m.get("content"), list):
            parts = [word if p.get("type") == "image" else p for p in m["content"]]
            m = {**m, "content": parts}
        out.append(m)
    return out


@cache
def takes_tools(tokenizer) -> bool:
    """A call must come back in a format that is read, and the prompt of a probe
    must show the tools; two that do not render prove nothing."""
    return bool(getattr(tokenizer, "has_tool_calling", False)) and any(
        _shows(tokenizer, messages, [PROBE_TOOL], {}) for messages in _PROBES
    )


def _fails_without(tokenizer, messages: list[dict], field: str) -> bool:
    kept = {k: v for k, v in PROBE_TOOL["function"].items() if k != field}
    bare = {**PROBE_TOOL, "function": kept}
    return (
        _shows(tokenizer, messages, [bare], {}) is None
        and _shows(tokenizer, messages, [PROBE_TOOL], {}) is not None
    )


def _needed_fields(tokenizer) -> tuple[str, ...]:
    """The optional fields of a tool that the template fails without, kept on the
    tokenizer after the first call."""
    cached = getattr(tokenizer, "_needed_tool_fields", None)
    if cached is None:
        cached = tuple(
            field
            for field in _NOTHING
            if any(_fails_without(tokenizer, m, field) for m in _PROBES)
        )
        try:
            tokenizer._needed_tool_fields = cached
        except AttributeError:
            pass
    return cached


def _left_out(tool: dict) -> dict:
    """The optional fields that the tool has no value for, as what that says."""
    function = tool.get("function")
    if not isinstance(function, dict):
        return {}
    return {k: v for k, v in _NOTHING.items() if function.get(k) is None}


def for_template(tokenizer, tools: list[dict]) -> list[dict]:
    """The tools as this template takes them. A tool needs a name alone: only where
    the template fails without another field, the field says that there is nothing."""
    left_out = [_left_out(tool) for tool in tools]
    if not any(left_out):
        return tools
    needed = _needed_fields(tokenizer)
    out = []
    for tool, nothing in zip(tools, left_out, strict=True):
        filled = {k: v for k, v in nothing.items() if k in needed}
        if filled:
            tool = {**tool, "function": {**tool["function"], **filled}}
        out.append(tool)
    return out


def why_no_tools(
    tokenizer, messages: list[dict], tools: list[dict], kwargs: dict
) -> str | None:
    """Why the model would not see these tools in this conversation, or could
    not call them; None when it can. `kwargs`: the arguments of the template."""
    if not getattr(tokenizer, "has_tool_calling", False):
        return "this model takes no tools: its chat template has no tool calls"
    shown = _shows(tokenizer, messages, tools, kwargs)
    if shown is None and (texts := _without_images(messages)) != messages:
        # A renderer in code takes an image only with its pixels.
        shown = _shows(tokenizer, texts, tools, kwargs)
    if shown is not False:
        return None
    if not takes_tools(tokenizer):
        return "this model takes no tools: its chat template leaves them out"
    return (
        "the chat template of this model leaves the tools out of this "
        "conversation; it may need a system or a user message to write them "
        "into, thinking off, or another value in chat_template_kwargs"
    )

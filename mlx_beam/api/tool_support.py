"""Whether a model can be given tools - measured on its template, not assumed."""

from __future__ import annotations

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


# What a tool says that leaves an optional field out.
_NOTHING = {"description": "", "parameters": {"type": "object", "properties": {}}}


def _shows(tokenizer, messages: list[dict], tools: list[dict], kwargs: dict):
    """Whether the prompt is another one with the tools; None where it does not
    render, which the request is refused for with the template's own reason."""
    # As ids: mistral-common renders nothing else.
    kwargs = {**kwargs, "add_generation_prompt": True, "tokenize": True}
    try:
        with_tools = tokenizer.apply_chat_template(messages, tools=tools, **kwargs)
        return with_tools != tokenizer.apply_chat_template(messages, **kwargs)
    except Exception:  # noqa: BLE001 - see above
        return None


def _probed(tokenizer, thinking: bool | None = None) -> frozenset:
    """What the template does with a tool in each probe, with the thinking switch
    in this position; kept on the tokenizer after the first call."""
    kept = getattr(tokenizer, "_shows_tools", None)
    if kept is None:
        kept = {}
        try:
            tokenizer._shows_tools = kept
        except AttributeError:
            pass
    if thinking not in kept:
        switch = {} if thinking is None else {"enable_thinking": thinking}
        kept[thinking] = frozenset(
            _shows(tokenizer, m, [PROBE_TOOL], switch) for m in _PROBES
        )
    return kept[thinking]


def takes_tools(tokenizer) -> bool:
    """A call must come back in a format that is read, and the prompt of a probe
    must show the tools; two that do not render prove nothing."""
    return bool(
        getattr(tokenizer, "has_tool_calling", False) and True in _probed(tokenizer)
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
    not call them; None when it can."""
    if not getattr(tokenizer, "has_tool_calling", False):
        return "this model takes no tools: its chat template has no tool calls"
    if _probed(tokenizer, kwargs.get("enable_thinking")) == {True}:
        return None
    # An argument of the template or a system message may be what shows them.
    if _shows(tokenizer, messages, tools, kwargs) is not False:
        return None
    if not takes_tools(tokenizer):
        return "this model takes no tools: its chat template leaves them out"
    return (
        "the chat template of this model leaves the tools out of this "
        "conversation; it may need a system message to write them into, or "
        "thinking off"
    )

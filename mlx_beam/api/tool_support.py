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

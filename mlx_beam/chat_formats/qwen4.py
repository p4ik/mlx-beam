"""The Qwen4 chat format: a conversation as a list of text segments.

A segment is either scaffold, in which a control token's text stands for
the control token, or data, in which the same text is plain text. So
nothing a client sends can become a control token. The format has no
template file; its reference is the encoder in the family's checkpoints,
and this module raises what that encoder raises.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from mlx_beam.chat_formats.prompt_format import PromptFormat

FORMAT = PromptFormat(
    name="qwen4", is_built_in=True, checks_effort_pair=True, takes_text_parts=True
)

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO = "<|audio_start|><|audio_pad|><|audio_end|>"
# Without one of these as a control token, the served format would encode
# that marker as plain text.
FORMAT_CONTROLS = (
    IM_START,
    IM_END,
    THINK_OPEN,
    THINK_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
)

ROLES = ("system", "user", "assistant", "tool")
EFFORTS = ("xhigh", "high", "low", "off")

# (enable_thinking, reasoning_effort) -> the effort that applies; a pair
# that is not here contradicts itself.
_EFFORT = {
    (None, None): "high",
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, None): "off",
    (False, "off"): "off",
    (True, None): "high",
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}

_TOOLS_HEAD = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)
_TOOLS_TAIL = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
_TOOLS_EXAMPLE = (
    "<function={function-name}>\n"
    "<parameter={parameter-name}>\n"
    "{parameter-value}\n"
    "</parameter>\n"
    "</function>\n"
)


@dataclass
class Segment:
    text: str
    # True: scaffold, control tokens are read. False: data.
    allow_special: bool
    # Where the segment comes from, for a reader.
    tag: str = ""


def effective_effort(enable_thinking=None, reasoning_effort=None) -> str:
    """The reasoning effort the two controls ask for together."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError(
            f"unsupported enable_thinking value: {enable_thinking!r}, "
            "expected True, False, or None"
        )
    if reasoning_effort is not None and reasoning_effort not in EFFORTS:
        raise ValueError(
            f"unsupported reasoning_effort value: {reasoning_effort!r}, "
            f"expected one of {EFFORTS}"
        )
    effort = _EFFORT.get((enable_thinking, reasoning_effort))
    if effort is None:
        raise ValueError(
            f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} "
        )
    return effort


def normalize_messages(messages, *, preserve_thinking=True) -> list[dict]:
    """The messages as they are rendered; the input is not changed.

    `developer` is a system turn, `reasoning` is read as `reasoning_content`,
    and each run of tool results follows the order of the calls it answers.
    Without `preserve_thinking` the reasoning of the turns before the last
    user message is dropped.
    """
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise ValueError(
            f"unsupported preserve_thinking value: {preserve_thinking!r}, "
            "expected True, False, or None"
        )
    if preserve_thinking is None:
        preserve_thinking = True
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if m.get("role") == "developer":
            m["role"] = "system"
        if m["role"] not in ROLES:
            raise ValueError(
                f"unsupported message role: {m['role']!r}, expected {ROLES}"
            )
        if "reasoning_content" not in m and "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")
    if not preserve_thinking:
        # Only a user turn begins a new task; without one all reasoning stays.
        last_user = max(
            (i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1
        )
        for m in msgs[: max(last_user, 0)]:
            if m.get("role") == "assistant":
                m["reasoning_content"] = []
    return _reorder_tool_results(msgs)


def segments(
    messages,
    tools=None,
    *,
    add_generation_prompt=False,
    enable_thinking=None,
    reasoning_effort=None,
    preserve_thinking=True,
    continue_final_message=False,
) -> list[Segment]:
    """The whole conversation as segments, in order; with
    `continue_final_message` up to the text of the last message."""
    effort = effective_effort(enable_thinking, reasoning_effort)
    msgs = normalize_messages(messages, preserve_thinking=preserve_thinking)
    if continue_final_message and (
        add_generation_prompt or not msgs or msgs[-1].get("role") != "assistant"
    ):
        raise ValueError(
            "continue_final_message goes on with an assistant message at the end, "
            "without a generation prompt"
        )
    tool_specs = _normalize_tools(tools)
    out: list[Segment] = []
    # The effort line is always the first system turn; it carries the tools.
    line = {"role": "system", "content": f"Reasoning effort is set to {effort}."}
    _system(out, line, tool_specs)
    for m in msgs:
        role = m.get("role")
        if role == "system":
            _system(out, m, None)
        elif role == "user":
            _scaffold(out, f"{IM_START}user\n", "user/role")
            _content(out, m.get("content"), "user/content")
            _scaffold(out, f"{IM_END}\n", "user/role")
        elif role == "assistant":
            _assistant(out, m, is_open=continue_final_message and m is msgs[-1])
        else:
            _scaffold(out, f"{IM_START}tool\n", "tool/role")
            _content(out, m.get("content"), "tool/content")
            _scaffold(out, f"\n{IM_END}\n", "tool/role")
    if add_generation_prompt:
        _scaffold(out, f"{IM_START}assistant\n", "gen")
        # The model closes the block itself when it does not reason; with the
        # effort off the empty block is written for it. No line break.
        _scaffold(out, THINK_OPEN, "gen")
        if effort == "off":
            _scaffold(out, THINK_CLOSE, "gen")
    return out


def _scaffold(out: list[Segment], text, tag: str) -> None:
    if text:
        out.append(Segment(text, True, tag))


def _data(out: list[Segment], text, tag: str) -> None:
    if text:
        out.append(Segment(text, False, tag))


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _content(out: list[Segment], content, tag: str) -> None:
    if content is None:
        return
    if isinstance(content, str):
        _data(out, content, tag)
        return
    if not isinstance(content, list):
        _data(out, _as_text(content), tag)
        return
    for part in content:
        if isinstance(part, str):
            _data(out, part, tag)
            continue
        kind = part.get("type")
        if kind == "text":
            _data(out, part.get("text", ""), tag)
        elif kind in ("image", "image_url"):
            _scaffold(out, IMAGE, f"{tag}/image")
        elif kind in ("video", "video_url"):
            _scaffold(out, VIDEO, f"{tag}/video")
        elif kind in ("audio", "audio_url"):
            _scaffold(out, AUDIO, f"{tag}/audio")
        else:
            raise ValueError(f"unsupported content part type: {kind!r}")


def _system(out: list[Segment], m: dict, tool_specs) -> None:
    _scaffold(out, f"{IM_START}system\n", "sys/role")
    content: list[Segment] = []
    _content(content, m.get("content"), "sys/content")
    out.extend(content)
    if tool_specs:
        if content:
            _scaffold(out, "\n\n", "sys/sep")
        _scaffold(out, _TOOLS_HEAD, "tools/prose")
        for spec in tool_specs:
            _data(out, json.dumps(spec, ensure_ascii=False), "tools/schema")
            _scaffold(out, "\n", "tools/sep")
        _scaffold(out, _TOOLS_TAIL, "tools/prose2")
        _scaffold(out, f"{TOOL_CALL_OPEN}\n", "tools/ex")
        _data(out, _TOOLS_EXAMPLE, "tools/ex")
        _scaffold(out, TOOL_CALL_CLOSE, "tools/ex")
    _scaffold(out, f"{IM_END}\n", "sys/role")


def _trim_outer(content: list[Segment], strip) -> None:
    # Up to the first scaffold segment (media); an emptied segment stays.
    for segment in content:
        if not segment.text:
            continue
        if segment.allow_special:
            break
        segment.text = strip(segment.text)
        if segment.text:
            break


def _assistant(out: list[Segment], m: dict, is_open: bool = False) -> None:
    """`is_open`: the model goes on behind the text."""
    _scaffold(out, f"{IM_START}assistant\n", "asst/role")
    content: list[Segment] = []
    _content(content, m.get("content"), "asst/content")
    # White space a model wrote around its answer would encode another way
    # in the next request and move the prefix a cache is keyed on.
    _trim_outer(content, str.lstrip)
    if not is_open:
        content.reverse()
        _trim_outer(content, str.rstrip)
        content.reverse()
    # A past turn has exactly one think block, empty or not, no line breaks.
    _scaffold(out, THINK_OPEN, "asst/think")
    _data(out, _reasoning_text(m.get("reasoning_content")).strip(), "asst/think")
    _scaffold(out, THINK_CLOSE, "asst/think")
    out.extend(content)
    if is_open:
        return
    for call in m.get("tool_calls") or []:
        out.extend(_tool_call(call))
    _scaffold(out, IM_END, "asst/role")
    _scaffold(out, "\n", "asst/role")


def _reasoning_text(reasoning: Any) -> str:
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if not isinstance(reasoning, list):
        return _as_text(reasoning)
    out: list[str] = []
    for part in reasoning:
        if isinstance(part, str):
            out.append(part)
        elif isinstance(part, dict) and part.get("type") in (None, "text"):
            out.append(part.get("text", ""))
        else:
            out.append(_as_text(part))
    return "".join(out)


def _tool_call(call: dict) -> list[Segment]:
    if "function" in call and isinstance(call["function"], dict):
        call = call["function"]
    name, arguments = call.get("name", ""), call.get("arguments")
    # One data segment between the two control tokens: its ids are those of
    # the text tokenized in one run, as the model writes a call.
    body = ["<function=", name, ">\n"]
    for key, value in _arguments(arguments):
        body += ["<parameter=", _as_text(key), ">\n", _as_text(value)]
        body.append("\n</parameter>\n")
    body.append("</function>\n")
    return [
        Segment(f"{TOOL_CALL_OPEN}\n", True, "tc/open"),
        Segment("".join(body), False, "tc/body"),
        Segment(TOOL_CALL_CLOSE, True, "tc/close"),
    ]


def _arguments(arguments: Any) -> list[tuple[str, Any]]:
    """A call's arguments as ordered pairs: from a JSON string, an object,
    or a list of objects (each one's pairs in order, repeated keys kept)."""
    if arguments is None:
        return []
    if isinstance(arguments, str):
        text = arguments.strip()
        if text == "":
            return []
        try:
            arguments = json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(f"tool arguments not valid JSON: {arguments!r}") from None
    if isinstance(arguments, dict):
        return list(arguments.items())
    if isinstance(arguments, list):
        pairs: list[tuple[str, Any]] = []
        for item in arguments:
            if not isinstance(item, dict):
                raise ValueError(f"list argument element must be dict, got {item!r}")
            pairs.extend(item.items())
        return pairs
    raise ValueError(f"unsupported arguments type: {type(arguments)}")


def _normalize_tools(tools) -> list[dict]:
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            raise ValueError(f"unsupported tool spec: {t!r}")
        if "function" not in t:
            # A bare function schema.
            out.append({"type": "function", "function": t})
        elif t.get("type") == "function":
            out.append(t)
        else:
            out.append({"type": "function", "function": t["function"]})
    return out


def _call_ids(tool_calls: Any) -> dict[str, tuple[int, Any]]:
    """Each call id's position among the calls and its function name; the
    first call keeps an id that is used twice."""
    index: dict[str, tuple[int, Any]] = {}
    if not isinstance(tool_calls, list):
        return index
    for position, call in enumerate(tool_calls, start=1):
        if not isinstance(call, dict) or call.get("id") is None:
            continue
        function = call.get("function")
        name = function.get("name") if isinstance(function, dict) else call.get("name")
        index.setdefault(str(call["id"]), (position, name))
    return index


def _reorder_tool_results(messages: list[dict]) -> list[dict]:
    """Each run of tool messages in the order of the calls of the assistant
    turn before it, matched by id. A run with a result that matches no call
    stays as it is."""
    out: list[dict] = []
    calls: dict[str, tuple[int, Any]] = {}
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") != "tool":
            if m.get("role") == "assistant":
                calls = _call_ids(m.get("tool_calls"))
            out.append(m)
            i += 1
            continue
        run = []
        while i < len(messages) and messages[i].get("role") == "tool":
            result = messages[i]
            call_id = result.get("tool_call_id", result.get("id"))
            run.append(
                (calls.get(str(call_id)) if call_id is not None else None, result)
            )
            i += 1
        if any(matched is None for matched, _ in run):
            out.extend(result for _, result in run)
            continue
        # sorted is stable: results of one call keep their order.
        for (_, name), result in sorted(run, key=lambda entry: entry[0][0]):
            result = dict(result)
            if name is not None:
                result["tool"] = name
                if "name" in result:
                    result["name"] = name
            out.append(result)
    return out

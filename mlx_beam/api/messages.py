"""Anthropic's Messages API, natively on the same blocks as the chat
dialect: the request's system field and content blocks become the
messages the chat template renders, tools and tool results map onto the
template's tool calling, the reply is content blocks in the order
thinking, text, tool_use, streamed as Anthropic's events.

Tool arguments go out in one `input_json_delta` when the call closes: what
was streamed is out, and an unparseable call comes back as text - which
only works while the call is held back until its end (the OpenAI dialect
does the same). A client shows the tool's name from `content_block_start`,
which comes with the parsed call.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from mlx_beam.api.chat import (
    DEFAULTS,
    ChatRequest,
    Place,
    _normalise_messages,
    _number,
    build_prompt,
    parse_sampling,
)
from mlx_beam.api.chat import to_generation_request as chat_to_generation_request
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import (
    ApiError,
    bool_field,
    check_schema,
    field_of,
    unsupported,
)
from mlx_beam.api.text import TextAssembler
from mlx_beam.engine.request import GenerationRequest
from mlx_beam.modalities import Image


@dataclass
class MessagesRequest:
    chat: ChatRequest
    stream: bool = False


# -- request -----------------------------------------------------------------


def _text_blocks(content: Any, where: str) -> str | list[dict]:
    """A string, or a block list as text parts (`_normalise_messages` folds
    them); another block kind is refused."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ApiError(
            f"{where} must be a string or a list of blocks", param=field_of(where)
        )
    out = []
    for j, block in enumerate(content):
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            out.append({"type": "text", "text": str(block.get("text", ""))})
        else:
            raise ApiError(f"{where}[{j}] has an unsupported block type {kind!r}")
    return out


def _result_content(content: Any, where: str):
    """A tool result's content as the chat path takes it: text, or the
    parts, which `_normalise_messages` folds (text) or decodes (an image a
    screenshot tool took, rendered in the tool's turn)."""
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise ApiError(
            f"{where} must be a string or a list of blocks", param=field_of(where)
        )
    parts: list[dict] = []
    for j, block in enumerate(content):
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            parts.append({"type": "text", "text": str(block.get("text", ""))})
        elif kind == "image":
            parts.append(_image_part(block, f"{where}[{j}]"))
        else:
            raise ApiError(f"{where}[{j}] has an unsupported block type {kind!r}")
    return parts


def _image_part(block: dict, where: str) -> dict:
    """An Anthropic image block as the part the chat path decodes: a
    base64 source becomes a `data:` URL; nothing is fetched, so a URL
    source is refused with that reason."""
    source = block.get("source")
    if not isinstance(source, dict):
        raise ApiError(f"{where}.source must be an object", param="messages")
    kind = source.get("type")
    if kind == "url":
        raise ApiError(
            f"{where}: only base64 image sources are accepted; the server "
            "fetches nothing",
            param="messages",
        )
    if kind != "base64":
        raise ApiError(f"{where}.source.type must be base64", param="messages")
    data = source.get("data")
    if not isinstance(data, str) or not data:
        raise ApiError(f"{where}.source.data must be a base64 string", param="messages")
    media = source.get("media_type") or "image/png"
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def _convert_message(m: Any, i: int, places: list[Place]) -> list[dict]:
    """One Anthropic message into the OpenAI-shaped messages the chat path
    renders: text and thinking stay with the turn, tool_use becomes the
    turn's tool_calls, each tool_result its own tool message. `places` gets
    the place of each."""
    where = f"messages[{i}]"
    if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
        raise ApiError(f"{where}.role must be user or assistant", param="messages")
    role = m["role"]
    content = m.get("content")
    if isinstance(content, str) or content is None:
        places.append(Place(where))
        return [{"role": role, "content": content or ""}]
    if not isinstance(content, list):
        raise ApiError(f"{where}.content must be a string or blocks", param="messages")
    parts: list[dict] = []
    part_places: list[str] = []
    thinking: list[str] = []
    tool_calls: list[dict] = []
    out: list[dict] = []

    def flush() -> None:
        # The turn's own text and calls, in the order the blocks came; the
        # chat path folds the text parts and decodes an image (or refuses it
        # without a frontend).
        if parts or thinking or tool_calls:
            turn: dict[str, Any] = {"role": role, "content": list(parts)}
            if thinking:
                turn["reasoning_content"] = "".join(thinking)
            if tool_calls:
                turn["tool_calls"] = list(tool_calls)
            out.append(turn)
            places.append(Place(where, tuple(part_places)))
            for collected in (parts, part_places, thinking, tool_calls):
                collected.clear()

    # Text before a tool_result would render as a user turn before the tool
    # turn, which the templates refuse; Anthropic refuses that order too.
    first_part: str | None = None
    for j, block in enumerate(content):
        kind = block.get("type") if isinstance(block, dict) else None
        here = f"{where}.content[{j}]"
        if kind == "text":
            first_part = first_part or here
            parts.append({"type": "text", "text": str(block.get("text", ""))})
            part_places.append(here)
        elif kind == "thinking":
            first_part = first_part or here
            thinking.append(str(block.get("thinking", "")))
        elif kind == "redacted_thinking":
            continue  # nothing to render: the trace is not ours to read
        elif kind == "tool_use":
            if role != "assistant":
                raise ApiError(
                    f"{here}: tool_use belongs to the assistant", param="messages"
                )
            args = block.get("input")
            if not isinstance(args, dict):
                raise ApiError(f"{here}.input must be an object", param="messages")
            tool_calls.append(
                {
                    "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"),
                    "type": "function",
                    "function": {"name": str(block.get("name", "")), "arguments": args},
                }
            )
        elif kind == "tool_result":
            if role != "user":
                raise ApiError(
                    f"{here}: tool_result belongs to the user", param="messages"
                )
            if first_part is not None:
                raise ApiError(
                    f"{here}: a tool_result block must come before every text, "
                    f"image and thinking block of its message; {first_part} "
                    "precedes it",
                    param=first_part,
                )
            flush()
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id", "")),
                    "content": _result_content(block.get("content"), f"{here}.content"),
                }
            )
            places.append(Place(here))
        elif kind == "image":
            first_part = first_part or here
            parts.append(_image_part(block, here))
            part_places.append(here)
        elif kind == "document":
            raise unsupported("document blocks", "messages")
        else:
            raise ApiError(
                f"{here} has an unknown block type {kind!r}", param="messages"
            )
    flush()
    if not out:
        out.append({"role": role, "content": ""})
        places.append(Place(where))
    return out


def _tools_to_chat(tools: Any) -> list[dict] | None:
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ApiError("tools must be a list", param="tools")
    out = []
    for i, t in enumerate(tools):
        if not isinstance(t, dict) or not t.get("name"):
            raise ApiError(f"tools[{i}] needs a name", param="tools")
        if t.get("type") not in (None, "custom"):
            raise unsupported(f"tools[{i}].type {t['type']!r} (server tools)", "tools")
        check_schema(t.get("input_schema"), f"tools[{i}].input_schema")
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object"},
                },
            }
        )
    return out


def parse_messages_request(
    body: dict,
    default_model: str,
    defaults: RequestDefaults = DEFAULTS,
    vision: bool = False,
    images_refused: str | None = None,
) -> MessagesRequest:
    """`vision` says a frontend serves images: image blocks are decoded
    and kept; without one an image block is a 400 (as for chat, with
    `images_refused` as the reason when there is one)."""
    if not isinstance(body, dict):
        raise ApiError("the request body must be a JSON object")
    for key in ("mcp_servers", "container", "context_management"):
        if body.get(key) is not None:
            raise unsupported(key, key)
    # `cache_control` on any block is accepted and ignored: the prefix
    # store caches every turn at message boundaries by itself, and a client
    # that marks blocks (Claude Code marks its system blocks) must not be
    # refused for it.
    messages: list[dict] = []
    places: list[Place] = []
    system = body.get("system")
    if system is not None:
        messages.append({"role": "system", "content": _text_blocks(system, "system")})
        places.append(Place("system"))
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ApiError("messages must be a non-empty list", param="messages")
    for i, m in enumerate(raw):
        messages.extend(_convert_message(m, i, places))
    tools = _tools_to_chat(body.get("tools"))
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind == "none":
            tools = None
        elif kind != "auto":
            raise unsupported(f"tool_choice type {kind!r}", "tool_choice")
    elif choice is not None:
        raise ApiError("tool_choice must be an object", param="tool_choice")
    max_tokens = _number(
        body, "max_tokens", defaults.max_completion_tokens, 1, None, int
    )
    stop = body.get("stop_sequences") or []
    if not isinstance(stop, list) or any(not isinstance(s, str) for s in stop):
        raise ApiError(
            "stop_sequences must be a list of strings", param="stop_sequences"
        )
    template_kwargs: dict[str, Any] = dict(defaults.chat_template_args)
    max_reasoning = None
    thinking_requested = None
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        if thinking.get("type") == "disabled":
            template_kwargs["enable_thinking"] = False
            thinking_requested = False
        elif thinking.get("type") in ("enabled", "adaptive"):
            template_kwargs["enable_thinking"] = True
            thinking_requested = True
            budget = thinking.get("budget_tokens")
            if budget is not None:
                max_reasoning = _number(
                    thinking,
                    "budget_tokens",
                    None,
                    0,
                    None,
                    int,
                    name="thinking.budget_tokens",
                )
        else:
            raise ApiError(
                "thinking.type must be enabled or disabled", param="thinking"
            )
    elif thinking is not None:
        raise ApiError("thinking must be an object", param="thinking")
    images: list[Image] | None = [] if vision else None
    parts: dict[int, list[str]] = {}
    chat = ChatRequest(
        messages=_normalise_messages(messages, images, parts, images_refused, places),
        model=body.get("model") or default_model,
        max_tokens=max_tokens,
        sampling=parse_sampling(body, defaults),
        stream=bool_field(body, "stream"),
        stop=list(stop),
        tools=tools,
        max_reasoning_tokens=max_reasoning,
        template_kwargs=template_kwargs,
        images=images or [],
        surface="messages",
        thinking_requested=thinking_requested,
        asked_switch=thinking_requested,
        text_parts=parts,
        places=places,
    )
    return MessagesRequest(chat=chat, stream=chat.stream)


def to_generation_request(
    tokenizer,
    req: MessagesRequest,
    defaults: RequestDefaults = DEFAULTS,
    max_context: int | None = None,
    frontend=None,
) -> GenerationRequest:
    return chat_to_generation_request(
        tokenizer, req.chat, defaults, max_context, frontend=frontend
    )


def count_tokens(tokenizer, req: MessagesRequest, frontend=None) -> dict:
    """The prompt as the template renders it, counted - with images, as
    the frontend expands it."""
    return {"input_tokens": len(build_prompt(tokenizer, req.chat, frontend))}


# -- response ----------------------------------------------------------------

STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


class MessagesResponder:
    def __init__(
        self,
        tokenizer,
        req: MessagesRequest,
        prompt_tokens: list[int],
        route_thinking: bool = True,
    ):
        self.req = req
        self.id = f"msg_{uuid.uuid4().hex[:24]}"
        self.prompt_len = len(prompt_tokens)
        self.assembler = TextAssembler(
            tokenizer,
            # (assistant_start: set by build_prompt once the chat path carries
            # it; 0 until the branches meet.)
            prompt_tokens=prompt_tokens[getattr(req.chat, "assistant_start", 0) :],
            stop_words=req.chat.stop,
            tools=req.chat.tools,
            streaming=False,
            route_thinking=route_thinking,
            tools_enabled=bool(req.chat.tools),
        )

    def _usage(self, cached: int) -> dict:
        # Anthropic's input_tokens are the ones not served from a cache;
        # the total is input_tokens plus the two cache counts.
        return {
            "input_tokens": max(0, self.prompt_len - cached),
            "output_tokens": self.assembler.tokens,
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": 0,
        }

    def _stop(self, finish: str | None) -> tuple[str | None, str | None]:
        if finish is None:
            return None, None
        if finish == "stop" and self.assembler.stopped:
            # A client stop sequence matched in the text.
            return "stop_sequence", self.assembler.stopped_word
        return STOP_REASONS.get(finish, "end_turn"), None

    def _message(self, content: list[dict], stop, cached: int) -> dict:
        stop_reason, stop_sequence = stop
        return {
            "id": self.id,
            "type": "message",
            "role": "assistant",
            "model": self.req.chat.model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": stop_sequence,
            "usage": self._usage(cached),
        }

    def complete(self, events, cached: int) -> dict:
        """The same blocks the stream builds, as one message."""
        for _ in self.stream(events, cached):
            pass
        return self.final

    def stream(self, events, cached: int) -> Iterator[dict]:
        """Anthropic's stream: message_start, a ping, per block start /
        delta / stop, message_delta with the stop reason and the output
        usage, message_stop. `final` holds the whole message afterwards."""
        self.final: dict | None = None
        yield {
            "type": "message_start",
            "message": self._message([], (None, None), cached),
        }
        yield {"type": "ping"}
        content: list[dict] = []
        index = -1
        current: str | None = None  # "thinking" or "text" while open
        text = ""
        finish = None

        def close_current():
            nonlocal current, text
            if current == "thinking":
                content.append({"type": "thinking", "thinking": text, "signature": ""})
            elif current == "text":
                content.append({"type": "text", "text": text})
            if current is not None:
                yield {"type": "content_block_stop", "index": index}
            current = None
            text = ""

        for event in events:
            d = self.assembler.feed(event)
            # One block per kind change, in the order the release wrote them.
            for step in d.steps or [d]:
                if step.reasoning:
                    if current != "thinking":
                        yield from close_current()
                        index += 1
                        current = "thinking"
                        yield {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {
                                "type": "thinking",
                                "thinking": "",
                                "signature": "",
                            },
                        }
                    text += step.reasoning
                    yield {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "thinking_delta", "thinking": step.reasoning},
                    }
                for tc in step.tool_calls:
                    yield from close_current()
                    index += 1
                    block = {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": {},
                    }
                    yield {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": block,
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc["function"]["arguments"],
                        },
                    }
                    yield {"type": "content_block_stop", "index": index}
                    content.append(
                        {**block, "input": json.loads(tc["function"]["arguments"])}
                    )
                if step.content:
                    if current != "text":
                        yield from close_current()
                        index += 1
                        current = "text"
                        yield {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {"type": "text", "text": ""},
                        }
                    text += step.content
                    yield {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": step.content},
                    }
            if d.finish_reason:
                finish = d.finish_reason
                break
        yield from close_current()
        stop = self._stop(finish)
        yield {
            "type": "message_delta",
            "delta": {"stop_reason": stop[0], "stop_sequence": stop[1]},
            "usage": {"output_tokens": self.assembler.tokens},
        }
        self.final = self._message(content, stop, cached)
        yield {"type": "message_stop"}


def anthropic_error(err: ApiError) -> dict:
    """Anthropic's error envelope for the messages endpoints."""
    kinds = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
        500: "api_error",
        503: "overloaded_error",
    }
    return {
        "type": "error",
        "error": {"type": kinds.get(err.status, "api_error"), "message": err.message},
    }

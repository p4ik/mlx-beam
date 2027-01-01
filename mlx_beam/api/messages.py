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
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from mlx_beam.api import turns
from mlx_beam.api.chat import (
    DEFAULTS,
    ChatRequest,
    Place,
    _normalise_messages,
    _number,
    ask_thinking,
    begins_answer,
    build_prompt,
    parse_sampling,
    read_thinking,
    stop_strings,
)
from mlx_beam.api.chat import to_generation_request as chat_to_generation_request
from mlx_beam.api.compatibility import MODES
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import (
    ApiError,
    bool_field,
    check_schema,
    field_of,
    missing_extra,
    object_field,
    text_field,
    unsupported,
)
from mlx_beam.api.fields import MESSAGES, refuse_unserved
from mlx_beam.api.image_note import NOTED_CHARS, with_notes
from mlx_beam.api.repair import repairs_of
from mlx_beam.api.roles import says_something
from mlx_beam.api.sealed import is_own, seal, unseal
from mlx_beam.api.text import TextAssembler
from mlx_beam.engine.request import GenerationRequest
from mlx_beam.modalities import Image


@dataclass
class MessagesRequest:
    chat: ChatRequest
    stream: bool = False
    # thinking.display omitted: the blocks have a signature in place of a text.
    omit_thinking: bool = False

    def let_go(self) -> None:
        self.chat.let_go()


# -- request -----------------------------------------------------------------

# To Claude Code a ping is no event. Without one it gives a stream up after 600 s,
# and after 300 s with CLAUDE_ENABLE_BYTE_WATCHDOG=0 (measured 2026-12-24, M5 Ultra,
# Claude Code 2.1.355). The next event is due while a long step still ends before.
EVENT_LIMIT_S = 300.0
# The longest step of the worker that is taken for work and not for a hang, where
# an event is due (placeholder).
LONG_STEP_S = 60.0


def _thinking_text(block: dict, where: str) -> str:
    """The reasoning of a thinking block: its text, or for an empty one what the
    signature holds. A signature of another server holds nothing to read."""
    text = text_field(block, "thinking", where)
    signature = text_field(block, "signature", where)
    if text or not is_own(signature):
        return text
    return unseal(signature, f"{where}.signature", "messages")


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
            text = text_field(block, "text", f"{where}[{j}]")
            out.append({"type": "text", "text": text})
        else:
            raise ApiError(f"{where}[{j}] has an unsupported block type {kind!r}")
    return out


def _result_content(content: Any, where: str, vision: bool):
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
            text = text_field(block, "text", f"{where}[{j}]")
            parts.append({"type": "text", "text": text})
        elif kind == "image":
            parts.append(_result_image(block, vision))
        else:
            raise ApiError(f"{where}[{j}] has an unsupported block type {kind!r}")
    return parts


def _image_part(block: dict, where: str, vision: bool) -> dict:
    """An Anthropic image block as the part the chat path decodes: a
    base64 source becomes a `data:` URL; nothing is fetched, so a URL
    source is refused with that reason. Without `vision` the chat path judges
    each kind of source: no image is read there."""
    source = block.get("source")
    if not isinstance(source, dict):
        raise ApiError(f"{where}.source must be an object", param="messages")
    kind = source.get("type")
    if not vision and kind in ("url", "file"):
        key = "url" if kind == "url" else "file_id"
        if not isinstance(source.get(key), str) or not source[key]:
            raise ApiError(f"{where}.source.{key} must be a string", param="messages")
        return {"type": "image_url", "image_url": {"url": source[key]}}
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
    if not isinstance(media, str):
        raise ApiError(f"{where}.source.media_type must be a string", param="messages")
    data = data if vision else data[:NOTED_CHARS]
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def _result_image(block: dict, vision: bool) -> dict:
    """The image of a tool result as the chat path takes it, which judges it: a note
    takes the place of one it cannot read. Without `vision` that needs the first bytes
    alone (image_note)."""
    source = block.get("source")
    source = source if isinstance(source, dict) else {}
    kind = source.get("type")
    if vision and kind != "base64":
        url = source.get("url") if kind == "url" else None
        return {"type": "image_url", "image_url": url if isinstance(url, str) else ""}
    media, data = (
        value if isinstance(value, str) else ""
        for value in (source.get("media_type"), source.get("data"))
    )
    data = data if vision else data[:NOTED_CHARS]
    return {"type": "image_url", "image_url": f"data:{media};base64,{data}"}


def _convert_message(m: Any, i: int, places: list[Place], vision: bool) -> list[dict]:
    """One Anthropic message into the OpenAI-shaped messages the chat path
    renders: text and thinking stay with the turn, tool_use becomes the
    turn's tool_calls, each tool_result its own tool message. `places` gets
    the place of each."""
    where = f"messages[{i}]"
    if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system"):
        raise ApiError(
            f"{where}.role must be user, assistant or system", param="messages"
        )
    role = m["role"]
    content = m.get("content")
    if role == "system":
        text = _text_blocks(content, f"{where}.content")
        if not says_something(text):
            return []
        places.append(Place(where))
        return [{"role": role, "content": text}]
    if isinstance(content, str) or content is None:
        places.append(Place(where))
        return [{"role": role, "content": content or ""}]
    if not isinstance(content, list):
        raise ApiError(f"{where}.content must be a string or blocks", param="messages")
    parts: list[dict] = []
    part_places: list[str] = []
    thinking: list[str] = []
    tool_calls: list[dict] = []
    # A text as its pieces: Anthropic splits a sentence for its sources.
    order: list[tuple[str, Any]] = []
    breaks = turns.Breaks()
    is_cited = False  # the last text
    out: list[dict] = []

    def flush() -> None:
        nonlocal breaks
        # The turn's own text and calls, in the order the blocks came; the
        # chat path folds the text parts and decodes an image (or refuses it
        # without a frontend).
        if parts or thinking or tool_calls:
            turn: dict[str, Any] = {"role": role, "content": list(parts)}
            in_order = [(k, "".join(v) if k == "text" else v) for k, v in order]
            if any(thinking):
                turn["reasoning_content"] = turns.run_on(in_order, "reasoning")
            if tool_calls:
                turn["tool_calls"] = list(tool_calls)
            if role == "assistant":
                turn["turn"] = in_order
            out.append(turn)
            places.append(Place(where, tuple(part_places)))
            for collected in (parts, part_places, thinking, tool_calls, order):
                collected.clear()
            breaks = turns.Breaks()

    # Text before a tool_result would render as a user turn before the tool
    # turn, which the templates refuse; Anthropic refuses that order too.
    first_part: str | None = None
    for j, block in enumerate(content):
        kind = block.get("type") if isinstance(block, dict) else None
        here = f"{where}.content[{j}]"
        if kind == "text":
            first_part = first_part or here
            text = text_field(block, "text", here)
            if between := breaks.before("text", text):
                parts.append({"type": "text", "text": between})
                part_places.append(here)
            parts.append({"type": "text", "text": text})
            is_cited, was_cited = bool(block.get("citations")), is_cited
            if order and order[-1][0] == "text" and (is_cited or was_cited):
                order[-1][1].append(text)
            else:
                order.append(("text", [text]))
            part_places.append(here)
        elif kind == "thinking":
            first_part = first_part or here
            thinking.append(_thinking_text(block, here))
            order.append(("reasoning", thinking[-1]))
            breaks.before(*order[-1])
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
            order.append(("call", len(tool_calls)))
            breaks.before(*order[-1])
            tool_calls.append(
                {
                    "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": args,
                    },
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
                    "tool_call_id": str(block.get("tool_use_id") or ""),
                    "content": _result_content(
                        block.get("content"), f"{here}.content", vision
                    ),
                }
            )
            places.append(Place(here))
        elif kind == "image":
            first_part = first_part or here
            parts.append(_image_part(block, here, vision))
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


def _check_system_places(messages: list) -> None:
    """Anthropic's rule for a system message with content inside `messages`: it
    follows a user message, tool results included, and an assistant message or
    the end follows it. Several in a row are judged together."""

    def is_system(m: Any) -> bool:
        return isinstance(m, dict) and m.get("role") == "system"

    # The next message behind each one that is not the system's.
    behind, after = [], None
    for m in reversed(messages):
        behind.append(after)
        after = after if is_system(m) else m
    before = None
    for i, (m, after) in enumerate(zip(messages, reversed(behind), strict=True)):
        if not is_system(m):
            before = m
            continue
        if not m.get("content"):
            continue
        if before is None:
            raise ApiError(
                f"messages[{i}]: a system message cannot be the first; send it in "
                "the field system",
                param="messages",
            )
        for neighbour, role, side in (
            (before, "user", "directly follow a user message"),
            (after, "assistant", "be followed by an assistant message or nothing"),
        ):
            if isinstance(neighbour, dict) and neighbour.get("role") != role:
                raise ApiError(
                    f"messages[{i}]: a system message must {side}", param="messages"
                )


def _check_edits(edits: Any) -> None:
    """The 400 for a context edit that takes something out of the conversation.
    Claude Code sends one that keeps all thinking, which is what happens here."""
    if edits is None:
        return
    for edit in edits if isinstance(edits, list) else [edits]:
        keep = edit.get("keep") if isinstance(edit, dict) else None
        keep = keep.get("type") if isinstance(keep, dict) else keep
        kind = edit.get("type") if isinstance(edit, dict) else None
        if keep != "all" or not str(kind).startswith("clear_thinking_"):
            raise ApiError(
                "context_management.edits is not supported: this server never "
                "shortens the input",
                param="context_management",
                code="unsupported",
            )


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
                    **({"strict": True} if t.get("strict") is True else {}),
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
    `images_refused` as the reason when there is one). In a tool result a note
    takes its place."""
    if not isinstance(body, dict):
        raise ApiError("the request body must be a JSON object")
    adjusts = MODES[defaults.compatibility_mode]
    adjusted = refuse_unserved(body, MESSAGES, adjusts)
    output = object_field(body, "output_config")
    for name, schema in (
        ("output_config.format", object_field(output, "format", "output_config")),
        ("output_format", object_field(body, "output_format")),  # its older name
    ):
        if schema.get("type") not in (None, "text"):
            raise missing_extra(name, "structured")
    _check_edits(object_field(body, "context_management").get("edits"))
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
    _check_system_places(raw)
    for i, m in enumerate(raw):
        messages.extend(_convert_message(m, i, places, vision))
    tools = _tools_to_chat(body.get("tools"))
    choice, one_call = body.get("tool_choice"), False
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind == "none":
            tools = None
        elif kind != "auto":
            raise unsupported(f"tool_choice type {kind!r}", "tool_choice")
        key = "disable_parallel_tool_use"
        one_call = bool_field(choice, key, name=f"tool_choice.{key}")
    max_tokens = _number(
        body, "max_tokens", defaults.max_completion_tokens, 1, None, int
    )
    stop = body.get("stop_sequences") or []
    if not isinstance(stop, list) or any(not isinstance(s, str) for s in stop):
        raise ApiError(
            "stop_sequences must be a list of strings", param="stop_sequences"
        )
    stop = stop_strings(stop, "stop_sequences")
    asked: dict[str, Any] = {}
    if output.get("effort") is not None:
        asked["reasoning_effort"] = output["effort"]
    switch, max_reasoning = read_thinking(body)
    if switch:
        asked["enable_thinking"] = True
    elif switch is False:
        # The word steers the reasoning alone here, and there is none.
        asked = {"enable_thinking": False}
    images: list[Image] | None = [] if vision else None
    parts: dict[int, list[str]] = {}
    order = turns.take_parts(messages)
    unread = 0
    if images is None:
        messages, unread, noted = with_notes(
            messages, lambda i, j: places[i].part(j), adjusts
        )
        adjusted |= noted
    chat = ChatRequest(
        messages=_normalise_messages(messages, images, parts, images_refused, places),
        model=body.get("model") or default_model,
        max_tokens=max_tokens,
        sampling=parse_sampling(body, defaults),
        stream=bool_field(body, "stream"),
        stop=list(stop),
        tools=tools,
        one_call=one_call,
        max_reasoning_tokens=max_reasoning,
        images=images or [],
        unread_images=unread,
        adjusted=adjusted,
        surface="messages",
        text_parts=parts,
        turns=order,
        places=places,
        **ask_thinking(
            body,
            asked,
            max_reasoning,
            defaults,
            ("thinking", "output_config.effort"),
        ),
    )
    # Anthropic's prefill: the model goes on with the text, and does not think.
    chat.goes_on = begins_answer(chat.messages, order.get(len(chat.messages) - 1))
    return MessagesRequest(
        chat=chat,
        stream=chat.stream,
        omit_thinking=object_field(body, "thinking").get("display") == "omitted",
    )


def to_generation_request(
    tokenizer,
    req: MessagesRequest,
    defaults: RequestDefaults = DEFAULTS,
    max_context: int | None = None,
    frontend=None,
    **asked,
) -> GenerationRequest:
    """`asked`: what the chat path takes by name."""
    return chat_to_generation_request(
        tokenizer, req.chat, defaults, max_context, frontend, **asked
    )


def count_tokens(
    tokenizer,
    req: MessagesRequest,
    frontend=None,
    max_image_tokens: int | None = None,
    defaults: RequestDefaults = DEFAULTS,
) -> dict:
    """The prompt as the template renders it, counted - with images, as
    the frontend expands it, none of them decoded: an estimate where one turns out
    to be damaged. `ContextTooLong` as `build_prompt` raises it."""
    prompt = build_prompt(tokenizer, req.chat, frontend, max_image_tokens, defaults)
    return {"input_tokens": len(prompt)}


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
        # A reasoning that stays in the text of the answer could not be left out.
        route_thinking = route_thinking or req.omit_thinking
        self.id = f"msg_{uuid.uuid4().hex[:24]}"
        self.prompt_len = len(prompt_tokens)
        self.assembler = TextAssembler(
            tokenizer,
            # (assistant_start: set by build_prompt once the chat path carries
            # it; 0 until the branches meet.)
            prompt_tokens=prompt_tokens[getattr(req.chat, "assistant_start", 0) :],
            goes_on=req.chat.goes_on,
            stop_words=req.chat.stop,
            tools=req.chat.tools,
            streaming=False,
            route_thinking=route_thinking,
            tools_enabled=bool(req.chat.tools),
            one_call=req.chat.one_call,
        )
        # On the responder, not in stream(): a keepalive goes out in between.
        self._started = False
        self._index = -1
        self._open: str | None = None  # "thinking" or "text"
        self._last_event = time.monotonic()

        self._repairs: list[dict] = []

    def _repaired(self) -> dict:
        return {"repair_actions": self._repairs} if self._repairs else {}

    def failed(self, err: ApiError) -> list[dict]:
        """The end of a stream that fails: the calls before it are out already."""
        return [{**anthropic_error(err), **self._repaired()}]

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

    def _start(self, cached: int) -> dict:
        self._started = True
        return {
            "type": "message_start",
            "message": self._message([], (None, None), cached),
        }

    def keepalive(self, cached: int) -> list[dict]:
        """The events that tell a waiting client that the message is still
        worked on; none of them adds content."""
        if self._open is None and not self._is_due():
            return [{"type": "ping"}]
        self._last_event = time.monotonic()
        if self._open is not None:
            delta = {"type": f"{self._open}_delta", self._open: ""}
            return [
                {"type": "content_block_delta", "index": self._index, "delta": delta}
            ]
        if not self._started:
            return [self._start(cached)]
        # Only when due: LiteLLM takes a message_delta without a reason for the
        # end. No counts: LangChain adds them up, and the last one has them all.
        return [
            {
                "type": "message_delta",
                "delta": {"stop_reason": None, "stop_sequence": None},
                "usage": dict.fromkeys(self._usage(cached), 0),
            }
        ]

    def _is_due(self) -> bool:
        return time.monotonic() - self._last_event >= EVENT_LIMIT_S - LONG_STEP_S

    def event_due(self, last_step: float) -> bool:
        """Whether an event has to go out in the middle of a step: the last ping
        answered `last_step`, but the client counts no ping."""
        return self._is_due() and time.monotonic() - last_step < LONG_STEP_S

    def stream(self, events, cached: int) -> Iterator[dict]:
        """Anthropic's stream: message_start, a ping, per block start /
        delta / stop, message_delta with the stop reason and the whole
        usage, message_stop. `final` holds the whole message afterwards."""
        for payload in self._stream(events, cached):
            if payload["type"] != "ping":
                self._last_event = time.monotonic()
            yield payload

    def _stream(self, events, cached: int) -> Iterator[dict]:
        self.final: dict | None = None
        if not self._started:
            yield self._start(cached)
        yield {"type": "ping"}
        content: list[dict] = []
        text = ""
        finish = None

        def close_current():
            nonlocal text
            current, index = self._open, self._index
            if current == "thinking" and self.req.omit_thinking:
                signature = seal(text)
                content.append(
                    {"type": "thinking", "thinking": "", "signature": signature}
                )
                yield {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "signature_delta", "signature": signature},
                }
            elif current == "thinking":
                content.append({"type": "thinking", "thinking": text, "signature": ""})
            elif current == "text":
                content.append({"type": "text", "text": text})
            if current is not None:
                yield {"type": "content_block_stop", "index": index}
            self._open = None
            text = ""

        for event in events:
            d = self.assembler.feed(event)
            # One block per message of the model and per kind change, in the
            # order the release wrote them.
            for step in d.steps or [d]:
                if step.opens:
                    yield from close_current()
                if step.reasoning:
                    if self._open != "thinking":
                        yield from close_current()
                        self._index += 1
                        self._open = "thinking"
                        yield {
                            "type": "content_block_start",
                            "index": self._index,
                            "content_block": {
                                "type": "thinking",
                                "thinking": "",
                                "signature": "",
                            },
                        }
                    # Anthropic sends one delta at least, also without a text.
                    omitted = self.req.omit_thinking
                    if not (omitted and text):
                        shown = "" if omitted else step.reasoning
                        yield {
                            "type": "content_block_delta",
                            "index": self._index,
                            "delta": {"type": "thinking_delta", "thinking": shown},
                        }
                    text += step.reasoning
                for tc in step.tool_calls:
                    yield from close_current()
                    self._index += 1
                    block = {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": {},
                    }
                    yield {
                        "type": "content_block_start",
                        "index": self._index,
                        "content_block": block,
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": self._index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc["function"]["arguments"],
                        },
                    }
                    yield {"type": "content_block_stop", "index": self._index}
                    content.append(
                        {**block, "input": json.loads(tc["function"]["arguments"])}
                    )
                    self._repairs += repairs_of(tc, "tool_use_id")
                if step.content:
                    if self._open != "text":
                        yield from close_current()
                        self._index += 1
                        self._open = "text"
                        yield {
                            "type": "content_block_start",
                            "index": self._index,
                            "content_block": {"type": "text", "text": ""},
                        }
                    text += step.content
                    yield {
                        "type": "content_block_delta",
                        "index": self._index,
                        "delta": {"type": "text_delta", "text": step.content},
                    }
            if d.finish_reason:
                finish = d.finish_reason
                break
        yield from close_current()
        stop = self._stop(finish)
        delta = {"stop_reason": stop[0], "stop_sequence": stop[1]}
        yield {
            "type": "message_delta",
            "delta": {**delta, **self._repaired()},
            # Cumulative at Anthropic: it replaces the counts of message_start, and
            # LangChain for Python reads no others.
            "usage": self._usage(cached),
        }
        self.final = {**self._message(content, stop, cached), **self._repaired()}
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

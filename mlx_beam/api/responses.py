"""POST /v1/responses: the Responses format as a stateless translator.

Items in, items out. What Responses adds on top of chat completions stays
out of the core on purpose: no stored state (``previous_response_id`` and
``conversation`` are refused with the instruction to send the full input)
and no hosted tools (``function`` tools only; every other tool type is
refused). Both are services, not formats; a refusal, never a silent no-op.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from mlx_beam.api.chat import (
    DEFAULTS,
    ChatRequest,
    Place,
    _normalise_messages,
    _number,
    completion_details,
    effort_field,
    parse_sampling,
    parse_thinking,
    requested_thinking,
)
from mlx_beam.api.chat import to_generation_request as chat_to_generation_request
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import (
    ApiError,
    bool_field,
    check_schema,
    missing_extra,
    object_field,
    schema_key,
    text_field,
    unsupported,
)
from mlx_beam.api.reasoning import EFFORT_KWARGS, read_aliases
from mlx_beam.api.text import TextAssembler, TextDelta
from mlx_beam.engine.request import GenerationRequest
from mlx_beam.modalities import Image


@dataclass
class ResponsesRequest:
    chat: ChatRequest
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    # Function tools in Responses shape, echoed back in the response object.
    tools: list[dict] = field(default_factory=list)
    instructions: str | None = None
    tool_choice: str = "auto"


def _content_parts(content: Any, where: str):
    """A message's content as the chat path takes it: text, or the list of
    parts, which `_normalise_messages` folds (text) or decodes (an image,
    refused without a frontend). `where`: its place, for an error."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ApiError(f"{where} must be text or parts", param="input")
    parts: list[dict] = []
    for j, part in enumerate(content):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("input_text", "output_text", "text"):
            parts.append(
                {
                    "type": "text",
                    "text": text_field(part, "text", f"{where}[{j}]"),
                }
            )
        elif kind == "input_image":
            parts.append({"type": "input_image", "image_url": part.get("image_url")})
        elif kind in ("input_audio", "input_file"):
            raise unsupported(f"input part {kind}", "input")
        else:
            raise ApiError(
                f"{where}[{j}] has an unknown part type {kind!r}", param="input"
            )
    return parts


def items_to_messages(
    inp: Any, instructions: str | None, places: list[Place]
) -> list[dict]:
    """The items as messages; `places` gets the place of each."""
    messages: list[dict] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})
        places.append(Place("instructions"))
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
        places.append(Place("input"))
        return messages
    if not isinstance(inp, list):
        raise ApiError("input must be a string or a list of items", param="input")
    pending_calls: list[dict] = []
    # The items of the pending calls.
    called_by: list[str] = []
    pending_reasoning = ""
    pending_calls_reasoning = ""

    def flush_calls() -> None:
        nonlocal pending_calls, pending_calls_reasoning
        if not pending_calls:
            return
        turn = {"role": "assistant", "content": None, "tool_calls": pending_calls}
        if pending_calls_reasoning:
            turn["reasoning_content"] = pending_calls_reasoning
        messages.append(turn)
        calls = tuple(f"{item}.arguments" for item in called_by)
        places.append(Place(called_by[0], calls=calls))
        called_by.clear()
        pending_calls, pending_calls_reasoning = [], ""

    for i, item in enumerate(inp):
        if not isinstance(item, dict):
            raise ApiError(f"input[{i}] must be an object", param="input")
        kind = item.get("type", "message")
        if kind == "message":
            flush_calls()
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ApiError(
                    f"input[{i}] has an unknown role {role!r}", param="input"
                )
            message = {
                # `developer` stays: the template decides how it renders
                # (chat.build_prompt, roles.for_template).
                "role": role,
                "content": _content_parts(item.get("content"), f"input[{i}].content"),
            }
            if role == "assistant" and pending_reasoning:
                message["reasoning_content"] = pending_reasoning
                pending_reasoning = ""
            messages.append(message)
            places.append(Place(f"input[{i}]"))
        elif kind == "function_call":
            if pending_reasoning:
                # The block preceded the call: it belongs to that turn.
                pending_calls_reasoning = pending_reasoning
                pending_reasoning = ""
            called_by.append(f"input[{i}]")
            pending_calls.append(
                {
                    "id": item.get("call_id") or item.get("id") or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", "{}"),
                    },
                }
            )
        elif kind == "function_call_output":
            flush_calls()
            output = item.get("output")
            parts: tuple[str, ...] = ()
            if isinstance(output, list):
                parts = tuple(f"input[{i}].output[{j}]" for j in range(len(output)))
                # A tool's result may be parts (text, an image a screenshot
                # tool took): the same conversion as a message's content,
                # so the image reaches the frontend instead of the prompt
                # as serialized base64.
                output = _content_parts(output, f"input[{i}].output")
            elif not isinstance(output, str):
                output = json.dumps(output)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id"),
                    "content": output,
                }
            )
            places.append(Place(f"input[{i}]", parts))
        elif kind == "reasoning":
            # The client hands the earlier think block back; a template that
            # reads reasoning_content gets it on the assistant turn that
            # follows (mirror_reasoning fills the other keys).
            thought = item.get("content") or []
            if not isinstance(thought, list):
                raise ApiError(f"input[{i}].content must be a list", param="input")
            text = "".join(
                text_field(part, "text", f"input[{i}].content[{j}]")
                for j, part in enumerate(thought)
                if isinstance(part, dict)
            )
            if text:
                pending_reasoning = text
            continue
        else:
            raise unsupported(f"input item type {kind}", "input")
    flush_calls()
    if not messages:
        raise ApiError("input is empty", param="input")
    return messages


def _tools_to_chat(tools: list) -> list[dict] | None:
    if not tools:
        return None
    out = []
    for i, t in enumerate(tools):
        kind = t.get("type") if isinstance(t, dict) else None
        if kind != "function":
            raise ApiError(
                f"unsupported tool type {kind!r}", param="tools", code="unsupported"
            )
        fn = {
            k: t[k] for k in ("name", "description", "parameters", "strict") if k in t
        }
        if "function" in t and isinstance(t["function"], dict):
            fn = {**t["function"], **fn}
        key = schema_key(fn)
        nested = "" if key == "parameters" and key in t else ".function"
        check_schema(fn.get(key), f"tools[{i}]{nested}.{key}")
        out.append({"type": "function", "function": fn})
    return out


def parse_responses_request(
    body: dict,
    default_model: str,
    defaults: RequestDefaults = DEFAULTS,
    vision: bool = False,
    images_refused: str | None = None,
) -> ResponsesRequest:
    """`vision` and `images_refused` say how images are served (as for chat)."""
    if not isinstance(body, dict):
        raise ApiError("the request body must be a JSON object")
    for key in ("previous_response_id", "conversation"):
        if body.get(key):
            raise ApiError(
                f"{key} is not supported: this server keeps no state, send the full input",
                param=key,
                code="unsupported",
            )
    if body.get("n", 1) not in (None, 1):
        raise unsupported("n > 1", "n")
    if body.get("background"):
        # A background response is a stored one polled later: a service.
        raise unsupported("background: true", "background")
    # `store` is accepted either way and answered as `store: false` - the
    # response object says what this server keeps, which is nothing.
    text_format = object_field(object_field(body, "text"), "format", "text").get("type")
    if text_format not in (None, "text"):
        raise missing_extra("text.format", "structured")
    tool_choice = body.get("tool_choice") or "auto"  # null is the default too
    if tool_choice not in ("auto", "none"):
        raise unsupported("tool_choice other than auto or none", "tool_choice")
    # The answer repeats the tools, also when the model may not call them.
    declared = [] if body.get("tools") is None else body["tools"]
    if not isinstance(declared, list):
        raise ApiError("tools must be a list", param="tools")
    tools = _tools_to_chat(declared) if tool_choice != "none" else None
    max_tokens = _number(
        body, "max_output_tokens", defaults.max_completion_tokens, 1, None, int
    )
    template_kwargs: dict[str, Any] = dict(defaults.chat_template_args)
    aliases = read_aliases(body)
    # A refusal names the surface's field, whichever spelling the word came in.
    level, thinking = parse_thinking(aliases, effort_field("responses"))
    if thinking is not None:
        template_kwargs["enable_thinking"] = thinking
    if level is not None:
        for name in EFFORT_KWARGS:
            template_kwargs.pop(name, None)
        # A word asks for thinking: it beats a server default that switched
        # it off (the request is the more specific), not the request's own
        # enable_thinking.
        if thinking is None:
            template_kwargs.pop("enable_thinking", None)
    elif "reasoning_effort" in aliases:
        # Effort none: off, and no server-default effort word either.
        for name in EFFORT_KWARGS:
            template_kwargs.pop(name, None)
    images: list[Image] | None = [] if vision else None
    parts: dict[int, list[str]] = {}
    places: list[Place] = []
    chat = ChatRequest(
        messages=_normalise_messages(
            items_to_messages(body.get("input"), body.get("instructions"), places),
            images,
            parts,
            images_refused,
            places,
        ),
        model=body.get("model") or default_model,
        max_tokens=max_tokens,
        sampling=parse_sampling(body, defaults),
        stream=bool_field(body, "stream"),
        # This API has no stop strings; without them a release is one step,
        # so the responder reads no `TextDelta.steps`.
        stop=[],
        tools=tools,
        reasoning_effort=level,
        max_reasoning_tokens=_number(
            aliases,
            "max_reasoning_tokens",
            None,
            0,
            None,
            int,
            name="reasoning.max_tokens",
        ),
        min_response_tokens=_number(body, "min_response_tokens", None, 0, None, int),
        max_prompt_tokens=_number(body, "max_prompt_tokens", None, 1, None, int),
        template_kwargs=template_kwargs,
        images=images or [],
        surface="responses",
        thinking_requested=requested_thinking(thinking, level),
        asked_switch=aliases.get("enable_thinking"),
        asked_effort=aliases.get("reasoning_effort"),
        text_parts=parts,
        places=places,
    )
    return ResponsesRequest(
        chat=chat,
        stream=chat.stream,
        instructions=body.get("instructions") or None,
        tool_choice=tool_choice,
        metadata=object_field(body, "metadata"),
        tools=declared,
    )


def to_generation_request(
    tokenizer,
    req: ResponsesRequest,
    defaults: RequestDefaults = DEFAULTS,
    max_context: int | None = None,
    frontend=None,
) -> GenerationRequest:
    # Same prompt, budget and markers as chat; only the response shape differs.
    return chat_to_generation_request(
        tokenizer, req.chat, defaults, max_context, frontend=frontend
    )


class ResponsesResponder:
    def __init__(
        self,
        tokenizer,
        req: ResponsesRequest,
        prompt_tokens: list[int],
        route_thinking: bool = True,
    ):
        self.req = req
        self.id = f"resp_{uuid.uuid4().hex[:24]}"
        self.created = int(time.time())
        self.prompt_len = len(prompt_tokens)
        self.assembler = TextAssembler(
            tokenizer,
            prompt_tokens=prompt_tokens[req.chat.assistant_start :],
            stop_words=req.chat.stop,
            tools=req.chat.tools,
            streaming=False,
            route_thinking=route_thinking,
            tools_enabled=bool(req.chat.tools),
        )
        # The stream's state lives on the responder, not in stream(): a
        # failure once the 200 is on the wire ends the stream with the
        # numbering and the items so far (failed).
        self._seq = 0
        self._cached = 0
        self._output: list[dict] = []
        self._index = -1
        self._current: str | None = None  # "reasoning" or "message" while open
        # Every opened item has its own id and text; the model may return
        # to reasoning or text after a tool call, and that is a new item.
        self._item_id = ""
        self._item_text = ""

    def _ev(self, kind: str, **data) -> dict:
        self._seq += 1
        return {"type": kind, "sequence_number": self._seq, **data}

    def _response(
        self, status: str, output: list[dict], cached: int, incomplete=None, error=None
    ) -> dict:
        out = {
            "id": self.id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "model": self.req.chat.model,
            "output": output,
            "error": error,
            "incomplete_details": incomplete,
            "instructions": self.req.instructions,
            "metadata": self.req.metadata,
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "store": False,
            "temperature": self.req.chat.sampling.temperature,
            "top_p": self.req.chat.sampling.top_p,
            "tool_choice": self.req.tool_choice,
            "tools": self.req.tools,
            "usage": {
                "input_tokens": self.prompt_len,
                "output_tokens": self.assembler.tokens,
                "total_tokens": self.prompt_len + self.assembler.tokens,
                "input_tokens_details": {"cached_tokens": cached},
                "output_tokens_details": completion_details(self.assembler),
            },
        }
        return out

    def complete(self, events, cached: int) -> dict:
        """The same items the stream builds, without the events: the last
        stream event carries the whole response."""
        final = None
        for ev in self.stream(events, cached):
            final = ev
        return final["response"]

    def opened(self) -> Iterator[dict]:
        """The two events every stream begins with."""
        yield self._ev(
            "response.created", response=self._response("in_progress", [], self._cached)
        )
        yield self._ev(
            "response.in_progress",
            response=self._response("in_progress", [], self._cached),
        )

    def close_current(self, cut: bool = False) -> Iterator[dict]:
        """The done events of the open item, which then joins the output;
        `cut` marks a message the length limit or a failure ended."""
        index, item_id, item_text = self._index, self._item_id, self._item_text
        if self._current == "reasoning":
            item = {
                "id": item_id,
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": item_text}],
            }
            yield self._ev(
                "response.reasoning_text.done",
                item_id=item_id,
                output_index=index,
                content_index=0,
                text=item_text,
            )
            yield self._ev("response.output_item.done", output_index=index, item=item)
            self._output.append(item)
        elif self._current == "message":
            part = {"type": "output_text", "text": item_text, "annotations": []}
            item = {
                "id": item_id,
                "type": "message",
                "status": "incomplete" if cut else "completed",
                "role": "assistant",
                "content": [part],
            }
            yield self._ev(
                "response.output_text.done",
                item_id=item_id,
                output_index=index,
                content_index=0,
                text=item_text,
                logprobs=[],
            )
            yield self._ev(
                "response.content_part.done",
                item_id=item_id,
                output_index=index,
                content_index=0,
                part=part,
            )
            yield self._ev("response.output_item.done", output_index=index, item=item)
            self._output.append(item)
        self._current = None

    def failed(self, err: ApiError) -> list[dict]:
        """The end of a stream that fails: the open item closed as cut,
        response.failed with the output so far and the error, then the
        error event. Before the first event the lifecycle is opened first:
        a client's stream helper takes nothing before response.created."""
        events = list(self.opened()) if self._seq == 0 else []
        events += self.close_current(cut=True)
        code = err.code or err.type
        events.append(
            self._ev(
                "response.failed",
                response=self._response(
                    "failed",
                    self._output,
                    self._cached,
                    error={"code": code, "message": err.message},
                ),
            )
        )
        events.append(
            self._ev("error", code=code, message=err.message, param=err.param)
        )
        return events

    def stream(self, events, cached: int) -> Iterator[dict]:
        """Server-sent events of the Responses stream: created, in_progress,
        one item at a time (reasoning, message, function calls) with their
        part and text events, then completed or incomplete."""
        self._cached = cached
        yield from self.opened()
        total = TextDelta()
        for event in events:
            d = self.assembler.feed(event)
            # Calls go out before the text of the same delta: what parsed came
            # first, and a cut-off tail is what the length limit hit - it is
            # the item still open at the end, closed as incomplete below.
            if d.reasoning:
                if self._current != "reasoning":
                    yield from self.close_current()
                    self._index += 1
                    self._current = "reasoning"
                    self._item_id = f"rs_{uuid.uuid4().hex[:24]}"
                    self._item_text = ""
                    yield self._ev(
                        "response.output_item.added",
                        output_index=self._index,
                        item={
                            "id": self._item_id,
                            "type": "reasoning",
                            "summary": [],
                            "content": [],
                        },
                    )
                total.reasoning += d.reasoning
                self._item_text += d.reasoning
                yield self._ev(
                    "response.reasoning_text.delta",
                    item_id=self._item_id,
                    output_index=self._index,
                    content_index=0,
                    delta=d.reasoning,
                )
            for tc in d.tool_calls:
                yield from self.close_current()
                self._index += 1
                item = {
                    "id": f"fc_{uuid.uuid4().hex[:24]}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                }
                yield self._ev(
                    "response.output_item.added",
                    output_index=self._index,
                    item={**item, "status": "in_progress", "arguments": ""},
                )
                yield self._ev(
                    "response.function_call_arguments.done",
                    item_id=item["id"],
                    output_index=self._index,
                    name=item["name"],
                    arguments=item["arguments"],
                )
                yield self._ev(
                    "response.output_item.done", output_index=self._index, item=item
                )
                self._output.append(item)
                total.tool_calls.append(tc)
            if d.content:
                if self._current != "message":
                    yield from self.close_current()
                    self._index += 1
                    self._current = "message"
                    self._item_id = f"msg_{uuid.uuid4().hex[:24]}"
                    self._item_text = ""
                    yield self._ev(
                        "response.output_item.added",
                        output_index=self._index,
                        item={
                            "id": self._item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        },
                    )
                    yield self._ev(
                        "response.content_part.added",
                        item_id=self._item_id,
                        output_index=self._index,
                        content_index=0,
                        part={"type": "output_text", "text": "", "annotations": []},
                    )
                total.content += d.content
                self._item_text += d.content
                yield self._ev(
                    "response.output_text.delta",
                    item_id=self._item_id,
                    output_index=self._index,
                    content_index=0,
                    delta=d.content,
                    logprobs=[],
                )
            if d.finish_reason:
                total.finish_reason = d.finish_reason
                break
        # The item's status goes out with its done event; nothing already
        # on the wire is changed afterwards.
        yield from self.close_current(cut=total.finish_reason == "length")
        incomplete = (
            {"reason": "max_output_tokens"} if total.finish_reason == "length" else None
        )
        status = "incomplete" if incomplete else "completed"
        final = self._response(status, self._output, cached, incomplete)
        yield self._ev(
            "response.completed" if not incomplete else "response.incomplete",
            response=final,
        )

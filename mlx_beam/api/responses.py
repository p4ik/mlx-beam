"""POST /v1/responses: the Responses format as a stateless translator.

Items in, items out. What Responses adds on top of chat completions stays
out of the core on purpose: no stored state (``previous_response_id`` and
``conversation`` are refused with the instruction to send the full input)
and no hosted tools (``function`` tools only, alone or in a ``namespace``).
Both are services, not formats; a refusal, never a silent no-op. The one
hosted tool that agents offer on their own is left out and named in the log.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from mlx_beam.api import turns
from mlx_beam.api.characters import whole
from mlx_beam.api.chat import (
    DEFAULTS,
    ChatRequest,
    Place,
    _normalise_messages,
    _number,
    ask_thinking,
    completion_details,
    parse_sampling,
)
from mlx_beam.api.chat import to_generation_request as chat_to_generation_request
from mlx_beam.api.compatibility import MODES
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
from mlx_beam.api.fields import LEFT_OUT, RESPONSES, refuse_unserved
from mlx_beam.api.image_note import with_notes
from mlx_beam.api.reasoning import read_aliases
from mlx_beam.api.repair import repairs_of
from mlx_beam.api.roles import SYSTEM_ROLES
from mlx_beam.api.sealed import is_own, seal, unseal
from mlx_beam.api.text import TextAssembler, TextDelta
from mlx_beam.api.tool_names import GROUP, ToolNames, joined, name_of
from mlx_beam.engine.request import GenerationRequest
from mlx_beam.modalities import Image


class ReasoningPlace(NamedTuple):
    """Where a reasoning item has its text, and the names there."""

    field: str
    part: str
    part_event: str
    text_event: str
    index: str


IN_CONTENT = ReasoningPlace(
    "content",
    "reasoning_text",
    "response.content_part",
    "response.reasoning_text",
    "content_index",
)
# Clients that show a summary read these alone, such as the AI SDK.
IN_SUMMARY = ReasoningPlace(
    "summary",
    "summary_text",
    "response.reasoning_summary_part",
    "response.reasoning_summary_text",
    "summary_index",
)
SUMMARIES = ("auto", "concise", "detailed")
# `usage` counts the reasoning in the history. Codex adds an estimate of every sealed
# one, and compacts too early, where the server does not say so.
HEADERS = {"x-reasoning-included": "true"}


@dataclass
class ResponsesRequest:
    chat: ChatRequest
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    # Function tools in Responses shape, echoed back in the response object.
    tools: list[dict] = field(default_factory=list)
    names: ToolNames = field(default_factory=ToolNames)
    instructions: str | None = None
    tool_choice: str = "auto"
    reasoning_as: ReasoningPlace = IN_CONTENT
    seals_reasoning: bool = False

    def __post_init__(self) -> None:
        # The answer repeats these, and a strict JSON parser takes no half.
        self.instructions = whole(self.instructions)
        self.metadata, self.tools = whole(self.metadata), whole(self.tools)

    def let_go(self) -> None:
        self.chat.let_go()


def _content_parts(content: Any, where: str):
    """The content of a message or of a tool's output as the chat path takes it:
    text, or the list of parts, which `_normalise_messages` folds (text) or
    decodes (an image). Without a frontend an image is refused, but in an output
    a note takes its place. `where`: its place, for an error."""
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
            source = {key: part.get(key) for key in ("image_url", "file_id")}
            parts.append({"type": "input_image", **source})
        elif kind in ("input_audio", "input_file"):
            raise unsupported(f"input part {kind}", "input")
        else:
            raise ApiError(
                f"{where}[{j}] has an unknown part type {kind!r}", param="input"
            )
    return parts


@dataclass
class _OwnTurn:
    """A turn of the assistant, read item by item."""

    parts: list[turns.Part] = field(default_factory=list)
    content: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    # The items, the content's parts and the calls, as the client sent them.
    items: list[str] = field(default_factory=list)
    content_places: list[str] = field(default_factory=list)
    call_places: list[str] = field(default_factory=list)
    has_text: bool = False

    def add_text(self, content: str | list[dict] | None, item: str) -> None:
        if isinstance(content, list):
            here = [f"{item}.content[{j}]" for j in range(len(content))]
        else:
            content = [{"type": "text", "text": content or ""}]
            here = [f"{item}.content"]
        text = "".join(part.get("text", "") for part in content)
        if text and self.has_text:
            # Two items are two texts, also where a template has one place.
            self.content.append({"type": "text", "text": "\n"})
            self.content_places.append(item)
        self.has_text = self.has_text or bool(text)
        self.content += content
        self.content_places += here
        self._add("text", text, item)

    def add_reasoning(self, text: str, item: str) -> None:
        self._add("reasoning", text, item)

    def add_call(self, call: dict, item: str) -> None:
        self._add("call", len(self.calls), item)
        self.calls.append(call)
        self.call_places.append(f"{item}.arguments")

    def _add(self, kind: str, value: Any, item: str) -> None:
        self.parts.append((kind, value))
        self.items.append(item)

    def message(self) -> dict:
        reasoning = "\n".join(v for kind, v in self.parts if kind == "reasoning")
        message = {"role": "assistant", "content": self.content, "turn": self.parts}
        if reasoning:
            message["reasoning_content"] = reasoning
        if self.calls:
            message["tool_calls"] = self.calls
        return message

    def place(self) -> Place:
        content, calls = tuple(self.content_places), tuple(self.call_places)
        return Place(self.items[0], content, calls)


def _reasoning_parts(item: dict, name: str, i: int) -> list[str]:
    parts = item.get(name) or []
    if not isinstance(parts, list):
        raise ApiError(f"input[{i}].{name} must be a list", param="input")
    return [
        text_field(part, "text", f"input[{i}].{name}[{j}]")
        for j, part in enumerate(parts)
        if isinstance(part, dict)
    ]


def _reasoning_of(item: dict, i: int) -> str:
    """Its text, or what this server sealed. A summary stands for the reasoning only
    where another server sealed none beside it."""
    if text := "".join(_reasoning_parts(item, "content", i)):
        return text
    sealed = item.get("encrypted_content")
    if is_own(sealed):
        return unseal(sealed, f"input[{i}].encrypted_content", "input")
    return "" if sealed else "\n\n".join(_reasoning_parts(item, "summary", i))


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
    # A system message between a call and its output, which this API does not
    # forbid, goes behind the outputs: no template writes one between them. In
    # front of reasoning or a text of the assistant's it keeps its place.
    held: list[tuple[dict, Place]] = []
    unanswered: set[str] = set()  # call ids, which can be of any type, as text
    # The assistant's items up to the next of another role are one turn, as they
    # were in the response.
    own: _OwnTurn | None = None

    def own_turn() -> _OwnTurn:
        """The turn an item of the assistant's belongs to. A new one begins behind
        a result, and behind a system message that reasoning or a text follows: a
        call that has no result yet holds nothing back any longer."""
        nonlocal own, unanswered
        if own is None:
            release()
            own, unanswered = _OwnTurn(), set()
        return own

    def end_turn() -> None:
        nonlocal own
        if own is not None:
            messages.append(own.message())
            places.append(own.place())
        own = None

    def release() -> None:
        for message, place in held:
            messages.append(message)
            places.append(place)
        held.clear()

    for i, item in enumerate(inp):
        if not isinstance(item, dict):
            raise ApiError(f"input[{i}] must be an object", param="input")
        kind = item.get("type", "message")
        if kind == "message":
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ApiError(
                    f"input[{i}] has an unknown role {role!r}", param="input"
                )
            content = _content_parts(item.get("content"), f"input[{i}].content")
            if role == "assistant":
                last = own.parts[-1] if own is not None else None
                behind_text = last is not None and last[0] == "text" and last[1]
                if behind_text and not own.calls:
                    # Text right behind text is a message of its own; in a turn
                    # that waits for a result it is another note.
                    end_turn()
                    own = _OwnTurn()
                elif held:
                    end_turn()  # what follows a system message is another turn
                own_turn().add_text(content, f"input[{i}]")
                continue
            # `developer` stays: the template decides how it renders
            # (chat.build_prompt, roles.for_template).
            message = {"role": role, "content": content}
            if role in SYSTEM_ROLES and unanswered:
                held.append((message, Place(f"input[{i}]")))
                continue
            end_turn()
            release()
            unanswered = set()
            messages.append(message)
            places.append(Place(f"input[{i}]"))
        elif kind == "function_call":
            function = {
                "name": item.get("name", ""),
                "arguments": item.get("arguments", "{}"),
            }
            call_id = item.get("call_id") or item.get("id") or f"call_{i}"
            own_turn().add_call(
                {"id": call_id, "type": "function", "function": function},
                f"input[{i}]",
            )
            unanswered.add(repr(item.get("call_id")))
        elif kind == "function_call_output":
            end_turn()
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
                # As text, so that no character reaches the model as an escape.
                output = json.dumps(output, ensure_ascii=False)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id"),
                    "content": output,
                }
            )
            places.append(Place(f"input[{i}]", parts))
            unanswered.discard(repr(item.get("call_id")))
            if not unanswered:
                release()
        elif kind == "reasoning":
            # The client hands the earlier think block back; a template that
            # reads reasoning_content gets it on its turn (mirror_reasoning fills
            # the other keys).
            if text := _reasoning_of(item, i):
                if held:
                    end_turn()
                own_turn().add_reasoning(text, f"input[{i}]")
        elif kind == "item_reference":
            raise ApiError(
                f"input[{i}]: item_reference is not supported: this server keeps no "
                "state; send store: false, and a client that sends references sends "
                "the items themselves",
                param="input",
                code="unsupported",
            )
        else:
            raise unsupported(f"input item type {kind}", "input")
    end_turn()
    release()
    if not messages:
        raise ApiError("input is empty", param="input")
    return messages


_TOOL_FIELDS = ("name", "description", "parameters", "strict")


def _function_of(tool: dict) -> dict:
    """The function of a tool, whose fields stand in it or in `function`, for the
    template and the answer: without nulls and in one order, since a template may write
    it as JSON. So the tools of an answer give the same prompt again."""
    nested = tool.get("function")
    given = {**nested} if isinstance(nested, dict) else {}
    if given.get("input_schema") and not given.get("parameters"):
        given["parameters"] = given["input_schema"]  # as schema_for reads it
    given |= {k: v for k, v in tool.items() if v is not None}
    return {k: given[k] for k in _TOOL_FIELDS if given.get(k) is not None}


def _function_to_chat(tool: Any, where: str) -> dict:
    kind = tool.get("type") if isinstance(tool, dict) else None
    if kind != "function":
        raise ApiError(
            f"{where} has the type {kind!r}, which is not supported: this server "
            "takes function tools, alone or in a namespace",
            param="tools",
            code="unsupported",
        )
    fn = _function_of(tool)
    key = "parameters"
    if tool.get(key) is None:
        key = f"function.{schema_key(tool.get('function') or {})}"
    check_schema(fn.get("parameters"), f"{where}.{key}")
    return {"type": "function", "function": fn}


def _group_to_chat(group: dict, where: str, names: ToolNames) -> list[dict]:
    """`names` has checked the group and the names in it."""
    name = group["name"]
    # An MCP client puts the instructions of the server here. They stand once, at the
    # first tool: a flat list has no other place for them.
    about = text_field(group, "description", where)
    out = []
    for j, member in enumerate(group["tools"]):
        place = f"{where}.tools[{j}]"
        fn = _function_to_chat(member, place)["function"]
        flat = {"function": fn, "name": names.flat(name, name_of(member))}
        if about and j == 0:
            said = text_field(fn, "description", place)
            about = f"All {joined(name, '')} tools: {about}"
            flat["description"] = f"{about}\n\n{said}" if said else about
        out.append({"type": "function", "function": _function_of(flat)})
    return out


def _tools_to_chat(tools: list, names: ToolNames) -> list[dict] | None:
    """Refuses a tool that this server cannot offer."""
    out = []
    for i, tool in enumerate(tools):
        kind = tool.get("type") if isinstance(tool, dict) else None
        if kind == GROUP:
            out += _group_to_chat(tool, f"tools[{i}]", names)
        elif kind != LEFT_OUT:
            out.append(_function_to_chat(tool, f"tools[{i}]"))
    return out or None


def _as_answered(tool: Any) -> Any:
    """A tool as the response repeats it, with the fields its type requires; one of a
    type that is not offered to the model as it came."""
    kind = tool.get("type") if isinstance(tool, dict) else None
    if kind == GROUP and isinstance(tool.get("tools"), list):
        members = [_as_answered(member) for member in tool["tools"]]
        about = tool.get("description")
        return {**tool, "description": "" if about is None else about, "tools": members}
    if kind != "function":
        return tool
    nested = tool.get("function")
    if isinstance(nested, dict):
        own = {k: v for k, v in tool.items() if k != "function"}
        tool = {**own, **_function_of(tool)}
    return {"parameters": None, "strict": None, **tool}


# As OpenAI has it.
MAX_METADATA, MAX_METADATA_NAME, MAX_METADATA_TEXT = 16, 64, 512


def _metadata(body: dict) -> dict[str, str]:
    """What the answer repeats, so it has a size."""
    found = object_field(body, "metadata")
    if len(found) > MAX_METADATA or any(
        len(name) > MAX_METADATA_NAME
        or not isinstance(text, str)
        or len(text) > MAX_METADATA_TEXT
        for name, text in found.items()
    ):
        raise ApiError(
            f"metadata takes strings alone, {MAX_METADATA} at most, of up to "
            f"{MAX_METADATA_TEXT} characters, with names of up to {MAX_METADATA_NAME}",
            param="metadata",
        )
    return found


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
    adjusts = MODES[defaults.compatibility_mode]
    adjusted = refuse_unserved(body, RESPONSES, adjusts)
    include = body.get("include") or []
    if not isinstance(include, list):
        raise ApiError("include must be a list", param="include")
    for item in include:
        if item != "reasoning.encrypted_content":
            raise ApiError(
                f"include {item!r} is not supported: the response has no such part",
                param="include",
                code="unsupported",
            )
    text_format = object_field(object_field(body, "text"), "format", "text").get("type")
    if text_format not in (None, "text"):
        raise missing_extra("text.format", "structured")
    asked = object_field(body, "reasoning")
    # `generate_summary` is the older name.
    wants_summary = (asked.get("summary") or asked.get("generate_summary")) in SUMMARIES
    tool_choice = body.get("tool_choice") or "auto"  # null is the default too
    if tool_choice not in ("auto", "none"):
        raise unsupported("tool_choice other than auto or none", "tool_choice")
    # The answer repeats the tools, also when the model may not call them.
    declared = [] if body.get("tools") is None else body["tools"]
    if not isinstance(declared, list):
        raise ApiError("tools must be a list", param="tools")
    names = ToolNames(declared)
    # Checked also where the model may not call, as on the other endpoints.
    offered = _tools_to_chat(declared, names)
    tools = offered if tool_choice != "none" else None
    one_call = not bool_field(body, "parallel_tool_calls", True)
    max_tokens = _number(
        body, "max_output_tokens", defaults.max_completion_tokens, 1, None, int
    )
    aliases = read_aliases(body)
    max_reasoning = _number(
        aliases,
        "max_reasoning_tokens",
        None,
        0,
        None,
        int,
        name="reasoning.max_tokens",
    )
    images: list[Image] | None = [] if vision else None
    parts: dict[int, list[str]] = {}
    places: list[Place] = []
    # A call comes back to the prompt under the name the model wrote.
    items = names.flatten_calls(body.get("input"))
    messages = items_to_messages(items, body.get("instructions"), places)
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
        # This API has no stop strings; without them a release is one step,
        # so the responder reads no `TextDelta.steps`.
        stop=[],
        tools=tools,
        one_call=one_call,
        max_reasoning_tokens=max_reasoning,
        min_response_tokens=_number(body, "min_response_tokens", None, 0, None, int),
        max_prompt_tokens=_number(body, "max_prompt_tokens", None, 1, None, int),
        images=images or [],
        unread_images=unread,
        adjusted=adjusted,
        surface="responses",
        text_parts=parts,
        turns=order,
        places=places,
        # A refusal names the surface's field, whichever spelling the word came in.
        **ask_thinking(
            body,
            aliases,
            max_reasoning,
            defaults,
            ("enable_thinking", "reasoning.effort"),
        ),
    )
    return ResponsesRequest(
        chat=chat,
        stream=chat.stream,
        instructions=body.get("instructions") or None,
        tool_choice=tool_choice,
        reasoning_as=IN_SUMMARY if wants_summary else IN_CONTENT,
        # Some clients send a reasoning item back only with a sealed one in it.
        seals_reasoning=wants_summary or bool(include),
        metadata=_metadata(body),
        tools=[_as_answered(tool) for tool in declared],
        names=names,
    )


def to_generation_request(
    tokenizer,
    req: ResponsesRequest,
    defaults: RequestDefaults = DEFAULTS,
    max_context: int | None = None,
    frontend=None,
    **asked,
) -> GenerationRequest:
    """`asked`: what the chat path takes by name."""
    # Same prompt, budget and markers as chat; only the response shape differs.
    return chat_to_generation_request(
        tokenizer, req.chat, defaults, max_context, frontend, **asked
    )


def _failure(err: ApiError) -> dict:
    """The error of a failed response. The reference has a fixed set of codes; the one
    for a full context is not in it, but OpenAI sends it and clients act on it."""
    code = "server_error" if err.status >= 500 else "invalid_prompt"
    if err.code == "context_length_exceeded":
        code = err.code
    return {"code": code, "message": err.message}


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
            one_call=req.chat.one_call,
        )
        # The stream's state lives on the responder, not in stream(): a
        # failure once the 200 is on the wire ends the stream with the
        # numbering and the items so far (failed).
        self._seq = 0
        self._cached = 0
        self._output: list[dict] = []
        self._repairs: list[dict] = []
        self._index = -1
        self._current: str | None = None  # "reasoning" or "message" while open
        # Every opened item has its own id and text; the model may return
        # to reasoning or text after a tool call, and that is a new item.
        self._item_id = ""
        self._item_text = ""

    def _ev(self, kind: str, **data) -> dict:
        event = {"type": kind, "sequence_number": self._seq, **data}
        self._seq += 1
        return event

    def _response(
        self,
        status: str,
        output: list[dict],
        cached: int | None,
        incomplete=None,
        error=None,
    ) -> dict:
        """`cached`: None before the cache is read, and the usage is null then."""
        out = {
            "id": self.id,
            "object": "response",
            "access_programs": None,
            "created_at": self.created,
            "status": status,
            "model": self.req.chat.model,
            "output": output,
            "error": error,
            "incomplete_details": incomplete,
            "instructions": self.req.instructions,
            "metadata": self.req.metadata,
            "parallel_tool_calls": not self.req.chat.one_call,
            "previous_response_id": None,
            "store": False,
            "temperature": self.req.chat.sampling.temperature,
            "top_p": self.req.chat.sampling.top_p,
            "tool_choice": self.req.tool_choice,
            "tools": self.req.tools,
            "usage": None,
        }
        if cached is not None:
            out["usage"] = {
                "input_tokens": self.prompt_len,
                "output_tokens": self.assembler.tokens,
                "total_tokens": self.prompt_len + self.assembler.tokens,
                # Writes to the cache are not counted apart, as on /v1/messages.
                "input_tokens_details": {
                    "cached_tokens": cached,
                    "cache_write_tokens": 0,
                },
                "output_tokens_details": completion_details(self.assembler),
            }
        if self._repairs:
            out["repair_actions"] = self._repairs
        return out

    def complete(self, events, cached: int) -> dict:
        """The same items the stream builds, without the events: the last
        stream event carries the whole response."""
        final = None
        for ev in self.stream(events, cached):
            final = ev
        return final["response"]

    def opened(self, cached: int | None) -> Iterator[dict]:
        """The two events every stream begins with."""
        for kind in ("response.created", "response.in_progress"):
            yield self._ev(kind, response=self._response("in_progress", [], cached))

    def keepalive(self, cached: int) -> list[dict]:
        """The `keepalive` event that OpenAI's own SDK knows; the lifecycle is
        opened first, since that SDK takes nothing before response.created. The
        prompt waits then, so its usage is not known yet."""
        if self._seq == 0:
            return list(self.opened(None))
        return [self._ev("keepalive")]

    def close_current(self, cut: bool = False) -> Iterator[dict]:
        """The done events of the open item, which then joins the output;
        `cut` marks an item the length limit or a failure ended."""
        index, item_id, item_text = self._index, self._item_id, self._item_text
        if self._current == "reasoning" and not self.assembler.is_in_reasoning:
            cut = False  # its end marker was the last that the model wrote
        status = "incomplete" if cut else "completed"
        if self._current == "reasoning":
            place = self.req.reasoning_as
            part = {"type": place.part, "text": item_text}
            item = {
                "id": item_id,
                "type": "reasoning",
                "status": status,
                "summary": [],
                "content": [],
                place.field: [part],
            }
            if self.req.seals_reasoning:
                item["encrypted_content"] = seal(item_text)
            at = {"item_id": item_id, "output_index": index, place.index: 0}
            yield self._ev(f"{place.text_event}.done", **at, text=item_text)
            yield self._ev(f"{place.part_event}.done", **at, part=part)
            yield self._ev("response.output_item.done", output_index=index, item=item)
            self._output.append(item)
        elif self._current == "message":
            part = {"type": "output_text", "text": item_text, "annotations": []}
            item = {
                "id": item_id,
                "type": "message",
                "status": status,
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
        events = list(self.opened(self._cached)) if self._seq == 0 else []
        events += self.close_current(cut=True)
        events.append(
            self._ev(
                "response.failed",
                response=self._response(
                    "failed", self._output, self._cached, error=_failure(err)
                ),
            )
        )
        code = err.code or err.type
        events.append(
            self._ev("error", code=code, message=err.message, param=err.param)
        )
        return events

    def stream(self, events, cached: int) -> Iterator[dict]:
        """Server-sent events of the Responses stream: created, in_progress,
        one item at a time (reasoning, message, function calls) with their
        part and text events, then completed or incomplete."""
        self._cached = cached
        if self._seq == 0:
            yield from self.opened(cached)
        total, place = TextDelta(), self.req.reasoning_as
        for event in events:
            d = self.assembler.feed(event)
            # Calls go out before the text of the same delta: what parsed came
            # first, and a cut-off tail is what the length limit hit - it is
            # the item still open at the end, closed as incomplete below.
            if d.opens:
                yield from self.close_current()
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
                            "status": "in_progress",
                            "summary": [],
                            "content": [],
                        },
                    )
                    yield self._ev(
                        f"{place.part_event}.added",
                        item_id=self._item_id,
                        output_index=self._index,
                        **{place.index: 0},
                        part={"type": place.part, "text": ""},
                    )
                total.reasoning += d.reasoning
                self._item_text += d.reasoning
                yield self._ev(
                    f"{place.text_event}.delta",
                    item_id=self._item_id,
                    output_index=self._index,
                    **{place.index: 0},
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
                    **self.req.names.as_sent(tc["function"]["name"]),
                    "arguments": tc["function"]["arguments"],
                }
                self._repairs += repairs_of(tc, "call_id")
                yield self._ev(
                    "response.output_item.added",
                    output_index=self._index,
                    item={**item, "status": "in_progress", "arguments": ""},
                )
                # In one piece: a call is sent once it is checked against its schema.
                yield self._ev(
                    "response.function_call_arguments.delta",
                    item_id=item["id"],
                    output_index=self._index,
                    delta=item["arguments"],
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

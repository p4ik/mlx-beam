"""POST /v1/chat/completions: request → prompt tokens, token events → JSON."""

from __future__ import annotations

import base64
import binascii
import functools
import json
import logging
import math
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from jinja2.exceptions import TemplateError

from mlx_beam.api import compatibility, tool_support, turns
from mlx_beam.api.characters import half_a_character, holds_half, whole
from mlx_beam.api.defaults import (
    MIN_REPETITION_PENALTY,
    RequestDefaults,
    is_finite_number,
)
from mlx_beam.api.errors import (
    ApiError,
    bool_field,
    check_schema,
    field_of,
    missing_extra,
    no_vision,
    object_field,
    schema_key,
    text_field,
    unreadable,
    unsupported,
)
from mlx_beam.api.fields import CHAT, refuse_unserved
from mlx_beam.api.image_note import (
    IMAGE_PARTS,
    check_image,
    note,
    start_of_image,
    with_notes,
)
from mlx_beam.api.reasoning import (
    EFFORT_ALIASES,
    EFFORT_KWARGS,
    LEVEL_FIELD,
    OFF_WORD,
    ORDINAL,
    EffortCapability,
    always_thinks,
    by_nearness,
    can_stop_thinking,
    can_think,
    check_effort,
    default_budget,
    effort_capability,
    is_effort_off,
    is_effort_rejection,
    is_same_effort,
    lowest_effort,
    mirror_reasoning,
    names_an_effort,
    normalise_effort,
    read_aliases,
    read_effort,
    read_server_args,
    read_template_args,
    refuse_named_twice,
    refuse_own_settings,
    renderer_reasoning_keys,
    settle_effort_switch,
    switch_effect,
    template_budget,
    translate_effort,
    written_by,
)
from mlx_beam.api.roles import (
    SYSTEM_ROLES,
    check_role,
    follows_answer,
    for_template,
    last_turn,
)
from mlx_beam.api.text import (
    TextAssembler,
    TextDelta,
    eos_sequences,
    initial_state,
    logprob_entry,
    reasons_behind_close,
    route_label,
    token_bytes,
    xtc_special_ids,
)
from mlx_beam.api.tool_support import why_no_tools
from mlx_beam.chat_formats.mistral_common import mistral_tool_call_ids
from mlx_beam.engine.request import GenerationRequest, SamplingParams
from mlx_beam.engine.thinking import (
    ContextTooLong,
    NextHead,
    ReasoningLimits,
    budget,
    close_cost,
    min_block,
    opens_block,
    outside_budget,
    refuse_above,
)
from mlx_beam.engine.utf8 import UTF8Table
from mlx_beam.engine.valve import PEAK
from mlx_beam.foreign_text import one_line
from mlx_beam.modalities import Built, Image, UnreadableImages
from mlx_beam.renderer import prompt_format
from mlx_beam.tool_schema import declared_names

logger = logging.getLogger(__name__)

# What a parser falls back to when no server defaults are handed in (tests).
DEFAULTS = RequestDefaults()


@dataclass(frozen=True)
class Place:
    """Where the client sent what became a message, for an error to name."""

    turn: str
    # Of each content part, and of the arguments of each call, where they are
    # not where the chat format has them.
    parts: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()

    def part(self, j: int) -> str:
        return self.parts[j] if self.parts else f"{self.turn}.content[{j}]"

    def arguments(self, j: int) -> str:
        if self.calls:
            return self.calls[j]
        return f"{self.turn}.tool_calls[{j}].function.arguments"


@dataclass
class ChatRequest:
    messages: list[dict]
    model: str
    max_tokens: int
    sampling: SamplingParams
    stream: bool = False
    stop: list[str] = field(default_factory=list)
    tools: list[dict] | None = None
    # The client takes one tool call a turn.
    one_call: bool = False
    logprobs: bool = False
    top_logprobs: int = 0
    stream_usage: bool = False
    # The template level (low, medium, xhigh) or None: off or not asked.
    reasoning_effort: str | None = None
    # Decoder limits the request set; None means the server's value.
    max_reasoning_tokens: int | None = None
    # `thinking_budget` of its template arguments: build_prompt makes it the budget
    # above where the request sent none and the template does not read it.
    template_budget: Any = None
    min_response_tokens: int | None = None
    max_prompt_tokens: int | None = None
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    # Where the assistant's own turn begins in the prompt (set by
    # build_prompt): the marker search that seeds the reasoning state looks
    # only from here - a `<think>` or a ` to=` inside a user message is
    # text, not an open block.
    assistant_start: int = 0
    # Images in the order their parts appear in the messages, and the prompt
    # the frontend built with them (set by build_prompt).
    images: list[Image] = field(default_factory=list)
    # Of tool results, on a server that reads none: a note stands for each.
    unread_images: int = 0
    built: Built | None = None
    # The last message is the beginning of the answer: the model goes on with it.
    goes_on: bool = False
    # The API the request came in on (chat, messages, responses): a refusal
    # names that surface's own fields.
    surface: str = "chat"
    # The request's own switch: True when it switched thinking on (the
    # switch, an effort word but that of Messages, a budget above 0, Messages'
    # thinking.enabled), False when it switched it off, None when it said nothing. A server
    # budget of 0 does not bind a True.
    thinking_requested: bool | None = None
    # The request's own switch (True for a budget alone) and effort word, before
    # any server default: a format that checks the pair (Qwen4) settles them.
    asked_switch: Any = None
    asked_effort: Any = None
    # The switch or word it sent both in chat_template_kwargs and at the top,
    # as ((field, value), (field, value)): such a format refuses two that differ.
    asked_twice: tuple = ()
    # What the client called the two.
    asked_names: tuple[str, str] = ("enable_thinking", "reasoning_effort")
    # Each field with which it switched thinking on or off.
    switches: tuple[str, ...] = ()
    # The level that was asked for with its field, or True for any, the cases in which
    # another may stand for a wish, and what does, by the name of the field.
    wanted_effort: tuple[str | bool, str] | None = None
    # The same for what stands among the template arguments under another name.
    own_efforts: dict[str, tuple[Any, str]] = field(default_factory=dict)
    # The fields for thinking off in whose place the lowest level stands, and whether
    # a budget of 0 is one of them.
    lowered_by: tuple[str, ...] = ()
    lifts_zero: bool = False
    adjusts: frozenset[str] = frozenset()
    adjusted: dict[str, str] = field(default_factory=dict)
    # Each effort word it sent, with the field, for the template to judge.
    effort_words: tuple = ()
    # The text parts of each content the parse joined, by message index: a
    # format that encodes each part apart (Qwen4) takes them as a list.
    text_parts: dict[int, list[str]] = field(default_factory=dict)
    # The parts of the assistant's turns in the order the client sent them, by
    # message index (turns.take_parts); a chat message has no order to tell.
    turns: dict[int, list[turns.Part]] = field(default_factory=dict)
    # Of each message, for an error of the renderer.
    places: list[Place] = field(default_factory=list)
    # The fields where U+FFFD stands for half of a character, for the log.
    replaced: tuple[str, ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        """Half of a character in a name or a setting is a 400. In the conversation
        and the tools U+FFFD takes its place, an exception to principle 5: the history
        comes with every request, so a 400 would leave the session unusable for good.
        The log names it."""
        if holds_half(list(declared_names(self.tools))):
            raise half_a_character("a tool name", "tools")
        if holds_half(self.template_kwargs):
            raise half_a_character("chat_template_kwargs")
        found = {
            field_of(self.places[i].turn)
            for i, message in enumerate(self.messages)
            if holds_half([message, self.turns.get(i)])
        }
        if holds_half(self.tools):
            found.add("tools")
        if found:
            self.replaced = tuple(sorted(found))
            self.messages = whole(self.messages)
            self.turns = {
                i: [tuple(part) for part in whole(parts)]
                for i, parts in self.turns.items()
            }
            self.text_parts = {i: whole(parts) for i, parts in self.text_parts.items()}
            self.tools = whole(self.tools)

    def let_go(self) -> None:
        """What only the prompt needs. The rest is for the answer."""
        self.messages, self.places, self.images, self.built = [], [], [], None
        self.text_parts, self.turns = {}, {}
        self.template_kwargs, self.template_budget = {}, None
        self.own_efforts = {}


def _number(body, key, default, lo=None, hi=None, kind=float, name=None):
    """`name`: the field as the surface spells it, when that is not `key`."""
    name = name or key
    value = body.get(key, default)
    if value is None:
        return default
    if not is_finite_number(value):
        raise ApiError(f"{name} must be a finite number", param=name)
    if kind is int and int(value) != value:
        raise ApiError(f"{name} must be a whole number", param=name)
    value = kind(value)
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        bound = f"at least {lo}" if hi is None else f"between {lo} and {hi}"
        raise ApiError(f"{name} must be {bound}", param=name)
    return value


# The largest index of an MLX slice, which has 32 bits.
_MAX_WINDOW = 2**31 - 1


def _window(body: dict, key: str) -> int:
    """How many tokens a penalty looks back; one longer than every context is
    all of the text."""
    return min(_number(body, key, 20, 1, None, int), _MAX_WINDOW)


def parse_sampling(body: dict, defaults: RequestDefaults = DEFAULTS) -> SamplingParams:
    logit_bias = body.get("logit_bias")
    if logit_bias:
        try:
            if any(isinstance(v, bool) for v in logit_bias.values()):
                raise ValueError
            logit_bias = {int(k): float(v) for k, v in logit_bias.items()}
        except (TypeError, ValueError, AttributeError, OverflowError):
            raise ApiError(
                "logit_bias must map token ids to numbers", param="logit_bias"
            ) from None
        if any(
            not math.isfinite(v) or not -100 <= v <= 100 for v in logit_bias.values()
        ):
            raise ApiError("logit_bias values must be in -100..100", param="logit_bias")
    d = defaults
    penalty = _number(
        body, "repetition_penalty", d.repetition_penalty, MIN_REPETITION_PENALTY
    )
    presence = _number(body, "presence_penalty", d.presence_penalty or 0.0, -2.0, 2.0)
    frequency = _number(
        body, "frequency_penalty", d.frequency_penalty or 0.0, -2.0, 2.0
    )
    return SamplingParams(
        temperature=_number(body, "temperature", d.temperature, 0.0, 2.0),
        top_p=_number(body, "top_p", d.top_p, 0.0, 1.0),
        # -1 and 0 both mean "off" (the vLLM and HF convention).
        top_k=max(0, _number(body, "top_k", d.top_k, -1, None, int)),
        min_p=_number(body, "min_p", d.min_p, 0.0, 1.0),
        min_tokens_to_keep=_number(body, "min_tokens_to_keep", 1, 1, None, int),
        xtc_probability=_number(body, "xtc_probability", 0.0, 0.0, 1.0),
        xtc_threshold=_number(body, "xtc_threshold", 0.1, 0.0, 0.5),
        repetition_penalty=penalty if penalty not in (None, 1.0) else None,
        repetition_context_size=_window(body, "repetition_context_size"),
        presence_penalty=presence or None,
        presence_context_size=_window(body, "presence_context_size"),
        frequency_penalty=frequency or None,
        frequency_context_size=_window(body, "frequency_context_size"),
        logit_bias=logit_bias or None,
        seed=_number(body, "seed", None, 0, 2**63 - 1, int),
    )


def parse_top_logprobs(body: dict) -> int:
    """OpenAI's shape: ``logprobs: true`` plus ``top_logprobs: 0..20``."""
    n = _number(body, "top_logprobs", 0, 0, 20, int)
    if n and not body.get("logprobs"):
        raise ApiError("top_logprobs needs logprobs: true", param="top_logprobs")
    return n


def parse_stop(body: dict) -> list[str]:
    stop = body.get("stop")
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or any(not isinstance(s, str) for s in stop):
        raise ApiError("stop must be a string or a list of strings", param="stop")
    return stop_strings(stop, "stop")


# For so many the matcher takes 3.5 MiB (2026-12-31, M5 Ultra).
MAX_STOP_CHARS = 16 * 1024


def stop_strings(stop: list[str], field: str) -> list[str]:
    """The stop strings of `field`, without empty ones, which end nothing; one no
    answer can hold is refused, and so are more than the matcher has room for."""
    stop = [s for s in stop if s]
    if sum(map(len, stop)) > MAX_STOP_CHARS:
        raise ApiError(
            f"{field} may hold {MAX_STOP_CHARS} characters in all", param=field
        )
    if holds_half(stop):
        raise half_a_character(field)
    return stop


def _reject_unsupported(body: dict, adjusts: frozenset[str]) -> dict[str, str]:
    """Returns what the server leaves out instead, by the field."""
    left_out = refuse_unserved(body, CHAT, adjusts)
    if object_field(body, "response_format").get("type") not in (None, "text"):
        raise missing_extra("response_format", "structured")
    if body.get("tool_choice") not in (None, "auto", "none"):
        raise unsupported("tool_choice other than auto or none", "tool_choice")
    return left_out


def decode_image(part: dict, where: str) -> Image:
    """`_image_in` for a part whose failure is an error of the request."""
    try:
        return _image_in(part)
    except ValueError as e:
        raise ApiError(f"{where}: {e}", param=field_of(where)) from None


def _image_in(part: dict) -> Image:
    """The bytes of an image part: an OpenAI `image_url` (or a Responses
    `input_image`) whose url is a `data:` URL. Nothing is fetched - a
    remote URL is refused, the client sends the bytes. The media type is the
    client's word and not kept: the frontend reads the format from the bytes.
    A `detail` field is ignored: the model's processor decides the size.
    ValueError with the reason when the part has none."""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str):
        raise ValueError("an image_url is missing")
    if not url.startswith("data:"):
        raise ValueError("only data: URLs are accepted; the server fetches nothing")
    head, sep, payload = url[5:].partition(",")
    if not sep or ";base64" not in head:
        raise ValueError("the data URL must be base64")
    try:
        # Line breaks between the base64 lines are how some encoders wrap.
        data = base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("the data URL is not valid base64") from None
    if not data:
        raise ValueError("the image is empty")
    return Image(data)


def _of_result(part: dict, where: str, images: list[Image], absent: list[str]) -> dict:
    """The part for an image of a tool result, which goes to `images`; a note where the
    request does not have it, with the reason in `absent`."""
    head = start_of_image(part, where, "text and images")
    try:
        images.append(_image_in(part))
    except ValueError as e:
        absent.append(str(e))
        return _left_out(head, str(e))
    return {"type": "image"}


def _left_out(data: bytes, why: str) -> dict:
    return note(data, f"It was left out: {one_line(why)}.")


def _log_left_out(whys: list[str]) -> None:
    counted = "; ".join(f"{n} x {why}" for why, n in Counter(whys).items())
    logger.info(
        "the model gets a note in place of images in tool results: %s",
        one_line(counted),
    )


def _content_of(
    parts: list[dict], i: int, text_parts: dict[int, list[str]] | None
) -> list[dict] | str:
    """The content of message `i` as the template takes it: its parts where one is an
    image, else one text."""
    if any(part["type"] == "image" for part in parts):
        return parts
    texts = [part["text"] for part in parts]
    if text_parts is not None and len(texts) > 1:
        text_parts[i] = texts
    return "".join(texts)


def _normalise_messages(
    messages: Any,
    images: list[Image] | None = None,
    text_parts: dict[int, list[str]] | None = None,
    images_refused: str | None = None,
    places: list[Place] | None = None,
) -> list[dict]:
    """Messages as the template renders them. Text parts fold into a
    string, and `text_parts` keeps them by message index; with `images`
    given, image parts are decoded into it and the content stays a list of
    parts (`{"type": "image"}` in place), which is what a vision template
    renders; without it, an image is refused with the extra that serves
    it, or with `images_refused`, why the server refused its vision
    provider for this model. An error names a message by `places`, which is
    filled in the chat format's names when it is empty."""
    if not isinstance(messages, list) or not messages:
        raise ApiError("messages must be a non-empty list", param="messages")
    places = [] if places is None else places
    if not places:
        places += [Place(f"messages[{i}]") for i in range(len(messages))]
    absent: list[str] = []
    out = []
    for i, m in enumerate(messages):
        place = places[i]
        turn = place.turn
        if not isinstance(m, dict) or "role" not in m:
            raise ApiError(f"{turn} needs a role", param=field_of(turn))
        m = dict(m)
        # A role outside the format is refused here; how the template takes
        # `developer` is decided where the prompt is rendered (roles.py).
        check_role(m["role"], turn)
        if m["role"] == "assistant":
            # An SDK writes null, or an empty list, for a field it did not get. A
            # template can ask whether the key is there.
            m = {k: v for k, v in m.items() if v is not None}
            if not m.get("tool_calls"):
                m.pop("tool_calls", None)
        content = m.get("content")
        if isinstance(content, list):
            parts: list[dict] = []
            for j, part in enumerate(content):
                kind = part.get("type") if isinstance(part, dict) else None
                where = place.part(j)
                if kind == "text":
                    parts.append(
                        {"type": "text", "text": text_field(part, "text", where)}
                    )
                elif kind in IMAGE_PARTS:
                    if images is None:
                        check_image(part, where)
                        does = "gives the model a note in place of an image"
                        lifted = compatibility.way_out(compatibility.IMAGES, does)
                        is_users = m["role"] == "user"
                        raise no_vision(images_refused, lifted if is_users else "")
                    if m["role"] == "tool":
                        parts.append(_of_result(part, where, images, absent))
                    else:
                        images.append(decode_image(part, where))
                        parts.append({"type": "image"})
                elif kind in ("input_audio", "audio", "video_url"):
                    raise missing_extra("audio and video input", "audio")
                else:
                    raise ApiError(
                        f"{turn}.content has an unknown part type {kind!r}",
                        param=field_of(turn),
                    )
            m["content"] = _content_of(parts, i, text_parts)
        elif content is None:
            # A turn made of tool calls has no content; a template that trims
            # or concatenates it must see "", not None.
            m["content"] = ""
        elif not isinstance(content, str):
            raise ApiError(f"{turn}.content must be text", param=field_of(turn))
        if m.get("tool_calls"):
            if not isinstance(m["tool_calls"], list):
                raise ApiError(
                    f"{turn}.tool_calls must be a list", param=field_of(turn)
                )
            m["tool_calls"] = [
                _normalise_tool_call(tc, f"{turn}.tool_calls[{j}]", place.arguments(j))
                for j, tc in enumerate(m["tool_calls"])
            ]
        out.append(m)
    if absent:
        _log_left_out(absent)
    called = False
    for i, m in enumerate(out):
        if m["role"] not in (*SYSTEM_ROLES, "tool"):
            called = bool(m.get("tool_calls"))
        # As at OpenAI, where nothing stands between a call and its results.
        elif called and m["role"] == "tool" and out[i - 1]["role"] in SYSTEM_ROLES:
            raise ApiError(
                f"{places[i - 1].turn}: a system message stands between a tool call and "
                "its result; send it behind the results",
                param=field_of(places[i - 1].turn),
            )
    return out


def _normalise_tool_call(tc: Any, where: str, arguments: str) -> dict:
    """Arguments reach the template as a mapping. The wire carries them as a
    JSON string; templates iterate them (Qwen3.8 raises on a string, Gemma 4
    on anything that is not a mapping), and a call without arguments comes
    as "" - which is {}, not an error. `arguments`: their place, for an error."""
    if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
        raise ApiError(f"{where} needs a function", param=field_of(where))
    tc = dict(tc)
    # The server's own note on a call it sent: a template that writes the whole call
    # would show it to the model.
    tc.pop("repair_actions", None)
    fn = dict(tc["function"])
    args = fn.get("arguments")
    if args is None or args == "":
        fn["arguments"] = {}
    elif isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError as e:
            raise ApiError(
                f"{arguments} is not JSON: {e.msg}", param=field_of(arguments)
            ) from None
        except (ValueError, RecursionError):
            raise ApiError(
                f"{arguments} holds an integer of too many digits or is nested "
                "too deep",
                param=field_of(arguments),
            ) from None
        if not isinstance(parsed, dict):
            raise ApiError(
                f"{arguments} must be a JSON object", param=field_of(arguments)
            )
        # As for arguments sent as an object, which are read with the body.
        reason = unreadable(parsed)
        if reason:
            raise ApiError(f"{arguments} {reason}", param=field_of(arguments))
        fn["arguments"] = parsed
    elif not isinstance(args, dict):
        raise ApiError(
            f"{arguments} must be a JSON object or string", param=field_of(arguments)
        )
    tc["function"] = fn
    return tc


def begins_answer(messages: list[dict], parts: list[turns.Part] | None = None) -> bool:
    """Whether the last message is the assistant's, with text to go on with. One
    with a tool call waits for the result; one whose `parts`, where the API has
    them in order, end in reasoning has no text at its end."""
    last = messages[-1] if messages else {}
    if last.get("role") != "assistant" or last.get("tool_calls"):
        return False
    kinds = [kind for kind, value in parts or () if value]
    if kinds and kinds[-1] != "text":
        return False
    return bool(turns.text_of(last.get("content")).strip())


def _goes_on(body: dict, messages: list[dict]) -> bool:
    """`continue_final_message`, and `add_generation_prompt`, which clients send
    beside it: the two say one thing."""
    goes_on = bool_field(body, "continue_final_message")
    if goes_on and not begins_answer(messages):
        raise ApiError(
            "continue_final_message needs an assistant message with text, and "
            "without tool calls, at the end of messages",
            param="continue_final_message",
        )
    if bool_field(body, "add_generation_prompt", not goes_on) == goes_on:
        raise ApiError(
            (
                "add_generation_prompt: true begins a new answer; leave it out to go on "
                "with the last message"
                if goes_on
                else "add_generation_prompt: false is not supported alone; send "
                "continue_final_message: true to go on with the last message"
            ),
            param="add_generation_prompt",
        )
    return goes_on


def parse_chat_request(
    body: dict,
    default_model: str,
    defaults: RequestDefaults = DEFAULTS,
    vision: bool = False,
    images_refused: str | None = None,
) -> ChatRequest:
    """`vision` says a frontend serves images: their parts are decoded and
    kept; without one an image part is a 400 naming the extra, or
    `images_refused`, why this model's images are not served. In a tool result
    a note takes its place."""
    if not isinstance(body, dict):
        raise ApiError("the request body must be a JSON object")
    adjusts = compatibility.MODES[defaults.compatibility_mode]
    adjusted = _reject_unsupported(body, adjusts)
    images: list[Image] | None = [] if vision else None
    # max_tokens is OpenAI's old name; it is accepted here and nowhere else.
    # An explicit null under the new name does not hide a value under the old.
    key = "max_completion_tokens"
    if body.get(key) is None and body.get("max_tokens") is not None:
        key = "max_tokens"
    max_tokens = _number(body, key, defaults.max_completion_tokens, 1, None, int)
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or any(
            not isinstance(t, dict) or t.get("type") != "function" for t in tools
        ):
            raise ApiError("tools must be a list of function tools", param="tools")
        for i, tool in enumerate(tools):
            # A tool without the key is read as the function itself.
            function = tool.get("function", tool)
            if isinstance(function, dict):
                where = f"tools[{i}]" + ".function" * ("function" in tool)
                key = schema_key(function)
                check_schema(function.get(key), f"{where}.{key}")
        if body.get("tool_choice") == "none":
            tools = None
    one_call = not bool_field(body, "parallel_tool_calls", True)
    aliases = read_aliases(body)
    top_effort = (
        "reasoning_effort"
        if body.get("reasoning_effort") is not None
        else "reasoning.effort"
    )
    switch_name = _let_thinking_decide(body, aliases)
    max_reasoning = _number(aliases, "max_reasoning_tokens", None, 0, None, int)
    thinking = ask_thinking(
        body, aliases, max_reasoning, defaults, (switch_name, top_effort)
    )
    if switch_name == "thinking" and body.get("enable_thinking") is not None:
        thinking["switches"] += ("enable_thinking",)
    stream_opts = object_field(body, "stream_options")
    parts: dict[int, list[str]] = {}
    places: list[Place] = []
    messages, unread = body.get("messages"), 0
    if images is None:
        messages, unread, noted = with_notes(
            messages, lambda i, j: f"messages[{i}].content[{j}]", adjusts
        )
        adjusted |= noted
    messages = _normalise_messages(messages, images, parts, images_refused, places)
    return ChatRequest(
        messages=messages,
        goes_on=_goes_on(body, messages),
        model=body.get("model") or default_model,
        max_tokens=max_tokens,
        sampling=parse_sampling(body, defaults),
        stream=bool_field(body, "stream"),
        stop=parse_stop(body),
        tools=tools,
        one_call=one_call,
        logprobs=bool_field(body, "logprobs"),
        top_logprobs=parse_top_logprobs(body),
        stream_usage=bool(stream_opts.get("include_usage", False)),
        max_reasoning_tokens=max_reasoning,
        min_response_tokens=_number(body, "min_response_tokens", None, 0, None, int),
        max_prompt_tokens=_number(body, "max_prompt_tokens", None, 1, None, int),
        images=images or [],
        unread_images=unread,
        adjusted=adjusted,
        text_parts=parts,
        places=places,
        **thinking,
    )


def read_thinking(body: dict) -> tuple[bool | None, int | None]:
    """Whether the `thinking` of a request asks for reasoning, and for how many
    tokens of it at most; None where it says nothing."""
    thinking = object_field(body, "thinking")
    kind = thinking.get("type")
    if kind == "disabled":
        return False, None
    if kind in ("enabled", "adaptive"):
        name = "thinking.budget_tokens"
        return True, _number(thinking, "budget_tokens", None, 0, None, int, name=name)
    if kind is not None or thinking.get("budget_tokens") is not None:
        raise ApiError(
            "thinking.type must be enabled, adaptive or disabled", param="thinking"
        )
    return None, None


def _switches_in(sent: dict) -> list[str]:
    """The switches among the `chat_template_kwargs` of a request, by the names that
    it has for them."""
    names = ("enable_thinking", "thinking")
    return [f"chat_template_kwargs.{n}" for n in names if sent.get(n) is not None]


def _let_thinking_decide(body: dict, aliases: dict) -> str:
    """Puts what `thinking` says into the aliases of a chat request; returns the
    name of the field that switches thinking there."""
    switch, budget = read_thinking(body)
    if switch is None:
        return "enable_thinking"
    if "enable_thinking" in aliases:
        other = ("enable_thinking", aliases["enable_thinking"])
        refuse_named_twice([(other, ("thinking", switch))])
    # It goes before a word that says the opposite; `ask_thinking` sees to the rest.
    if switch and is_effort_off(aliases.get("reasoning_effort")):
        del aliases["reasoning_effort"]
    aliases["enable_thinking"] = switch
    if budget is not None:
        aliases.setdefault("max_reasoning_tokens", budget)
    return "thinking"


# The name of a wish that comes from the start of the server.
SERVER_ARGS = "--chat-template-args"


def ask_thinking(
    body: dict,
    fields: dict,
    budget: int | None,
    defaults: RequestDefaults,
    names: tuple[str, str],
) -> dict[str, Any]:
    """The ChatRequest fields for what a request says about thinking, the same on
    every surface. `fields`: the switch and the effort word of the surface's own
    fields, as `read_aliases` gives them, `names` what the client called them,
    `budget` its own reasoning budget. `chat_template_kwargs` goes before those,
    the request before `--chat-template-args`. An effort word switches thinking on
    or off, but not that of LEVEL_FIELD: there `thinking` says whether. Where nothing
    switches thinking on or off the template gets no switch: its own default
    applies."""
    sent = object_field(body, "chat_template_kwargs")
    own = read_template_args(sent, "chat_template_kwargs.")
    switch = fields.get("enable_thinking")
    if names[0] == "thinking" and switch is not None:
        # Most templates take any pair, and one of the two would go unseen.
        refuse_named_twice(
            ((name, own["enable_thinking"]), ("thinking", switch))
            for name in _switches_in(sent)
        )
    template_kwargs = read_server_args(defaults.chat_template_args)
    # A word that chat_template_kwargs replaces is still checked.
    parse_thinking(fields, names[1])
    is_level = names[1] == LEVEL_FIELD
    if is_level and is_effort_off(fields.get("reasoning_effort")):
        raise ApiError(
            f"{LEVEL_FIELD}: {str(fields['reasoning_effort']).lower()} is no level; "
            "send thinking: {type: disabled} to switch thinking off",
            param=LEVEL_FIELD,
        )
    # A switch among the arguments says the same here.
    by_thinking = names[0] == "thinking" and switch is not None
    words = (
        (fields.get("reasoning_effort"), names[1]),
        (own.get("reasoning_effort"), "chat_template_kwargs.reasoning_effort"),
    )
    said = dict(zip(("enable_thinking", "reasoning_effort"), names, strict=True))
    asked = {**fields, **{k: own[k] for k in said if k in own}}
    level, thinking = parse_thinking(asked, names[1])
    called = {name: f"chat_template_kwargs.{name}" for name in own}
    if "thinking" in own and sent.get("enable_thinking") is None:
        called["enable_thinking"] = called["thinking"]
    is_depth = is_level and level is not None and "reasoning_effort" not in own
    word = None if is_depth else asked.get("reasoning_effort")
    if is_depth and "enable_thinking" not in asked:
        thinking = None
    if thinking is None and (budget or names_an_effort(own)):
        asked["enable_thinking"] = thinking = True
    if "reasoning_effort" in asked:
        for name in EFFORT_KWARGS:
            template_kwargs.pop(name, None)
    by_server = template_kwargs.get("reasoning_effort")
    own_efforts = {
        name: (value, f"chat_template_kwargs.{name}" if name in own else SERVER_ARGS)
        for name, value in {**template_kwargs, **own}.items()
        if name.startswith("reasoning_") and name != "reasoning_effort"
    }
    template_kwargs.update(own)
    if thinking is not None:
        template_kwargs["enable_thinking"] = thinking
    if template_kwargs.get("enable_thinking") is False and (is_depth or by_thinking):
        level = word = None
    wanted = None
    if level is not None:
        is_on = asked["reasoning_effort"] is True
        wanted = (is_on or level, called.get("reasoning_effort", names[1]))
    elif by_server is not None and not is_effort_off(by_server):
        # A true there is the switch alone: the start says where it has no effect.
        if defaults.chat_template_args["reasoning_effort"] is not True:
            wanted = (by_server, SERVER_ARGS)
    by_field = [] if switch is None else [names[0]]
    # The word reaches the template in build_prompt, as the template takes it.
    if "reasoning_effort" in own:
        del template_kwargs["reasoning_effort"]
        if level is not None:
            template_kwargs["reasoning_effort"] = level
    return {
        "template_kwargs": template_kwargs,
        "reasoning_effort": level,
        "template_budget": own.get("thinking_budget"),
        "thinking_requested": thinking,
        "asked_switch": asked.get("enable_thinking"),
        "asked_effort": word,
        "effort_words": tuple((w, field) for w, field in words if w is not None),
        "asked_names": tuple(called.get(key, name) for key, name in said.items()),
        "switches": (*by_field, *_switches_in(sent)),
        "wanted_effort": wanted,
        "own_efforts": own_efforts,
        "adjusts": compatibility.MODES[defaults.compatibility_mode],
        "asked_twice": tuple(
            ((f"chat_template_kwargs.{key}", own[key]), (name, fields[key]))
            for key, name in said.items()
            if key in own and fields.get(key) is not None
        ),
    }


def parse_thinking(
    aliases: dict, field: str = "reasoning_effort"
) -> tuple[str | None, bool | None]:
    """(effort word, enable_thinking) from the resolved aliases: an effort
    of none switches thinking off, a word switches it on, and a switch beats
    both. A refusal of the word names `field`, the surface's own."""
    thinking = aliases.get("enable_thinking")
    if "reasoning_effort" not in aliases:
        return None, thinking
    level = read_effort(aliases["reasoning_effort"], field)
    if thinking is None:
        thinking = level is not None
    return level, thinking


def _log_refusal(e: BaseException) -> None:
    # The type too, since some refusals carry no text; the text cut in the
    # format, so the client's input never fills a log line.
    logger.info("image input refused: %s: %.300s", type(e).__name__, e)


def _turns_field(req: ChatRequest) -> str:
    return "input" if req.surface == "responses" else "messages"


IMAGES_REJECTED = "the image input was refused"


def _refusal(e: Exception, req: ChatRequest, rejected: str) -> ApiError:
    """The 400 for a renderer's refusal of the messages. With images only a
    ValueError or Jinja's TemplateError is one; anything else failed inside
    the frontend and is the server's: raised here as RuntimeError - its own,
    or one wrapping the cause, so that no handler ahead of the server's
    catch-all (the socket's OSError) takes it - answered 500 and logged
    with the traceback. Images above the context and unreadable ones are neither:
    raised as such."""
    if req.images:
        if isinstance(e, (RuntimeError, ContextTooLong, UnreadableImages)):
            raise e
        if not isinstance(e, (ValueError, TemplateError)):
            raise RuntimeError(
                f"the image frontend failed ({type(e).__name__}: {e})"
            ) from e
        _log_refusal(e)
    return ApiError(f"{rejected}: {e}", param=_turns_field(req))


def _put_notes(req: ChatRequest, e: UnreadableImages) -> None:
    """Puts a note in the place of each image in `e`, the same at every turn. Raises
    the 400 for one that is not of a tool result."""
    left = iter(req.images)
    kept: list[Image] = []
    whys: list[str] = []
    for i, message in enumerate(req.messages):
        if not isinstance(message["content"], list):
            continue
        parts = []
        for part in message["content"]:
            if part["type"] == "image":
                image, is_result = next(left), message["role"] == "tool"
                why = e.reasons.get(image.digest)
                if why is None or (e.in_results and not is_result):
                    kept.append(image)
                elif is_result:
                    part = _left_out(image.data, why)
                    whys.append(why)
                else:
                    raise _refusal(ValueError(why), req, IMAGES_REJECTED)
            parts.append(part)
        if parts != message["content"]:
            message["content"] = _content_of(parts, i, req.text_parts)
    if not whys:
        raise RuntimeError("the frontend refused an image that is not the request's")
    _log_left_out(whys)
    req.images, req.built = kept, None


def _noting_unreadable(work):
    """`work(tokenizer, req, ...)`, again with a note in place of each image of a tool
    result that it finds unreadable."""

    @functools.wraps(work)
    def noting(tokenizer, req, *args, **kwargs):
        while True:
            asked = {
                **vars(req),
                "template_kwargs": dict(req.template_kwargs),
                "adjusted": dict(req.adjusted),
            }
            # Those that a note stands for already do not come back.
            del asked["images"]
            try:
                return work(tokenizer, req, *args, **kwargs)
            except UnreadableImages as e:
                # Also what the longer prompt changed, such as thinking switched off
                # for lack of room.
                vars(req).update(asked)
                # Its frames hold the files of the images, and themselves.
                _put_notes(req, e.with_traceback(None))

    return noting


def _refuse_taken_names(tokenizer, tools: list[dict]) -> None:
    """The 400 for a tool with a name the model addresses its reasoning or its
    text to: a call would not be told from them, and never go out."""
    markers = tokenizer.think_markers
    if markers.label_names != "recipient":
        return
    written = written_by(tokenizer.get_chat_template(tools=tools))
    for name in declared_names(tools):
        taken = name.strip() in (*markers.readers, markers.reasoning_label)
        if taken and name.strip() in written:
            raise ApiError(
                f"a tool cannot have the name {name!r}: this model writes its own "
                "messages under it; give the tool another name",
                param="tools",
            )


def place_effort(req: ChatRequest, cap: EffortCapability, can_be_off: bool) -> None:
    """Puts the effort word - the request's, else the server's - under the kwarg
    this template reads, as it takes the word: unchanged when it does not
    check, the nearest rung it accepts when it does. A template without the
    kwarg gets nothing. `can_be_off`: the prompt can leave the reasoning out, so
    thinking off leaves no effort to place, but the word for off where that is what
    does it."""
    word = req.template_kwargs.pop("reasoning_effort", None)
    if can_be_off and req.template_kwargs.get("enable_thinking") is False:
        # A template may read the effort before the switch.
        req.template_kwargs.pop(cap.kwarg, None)
        if cap.takes_off:
            req.template_kwargs[cap.kwarg] = OFF_WORD
        return
    if is_effort_off(word):
        word = None
    if cap.takes_words:
        word = word or req.reasoning_effort
        if cap.needs_a_word:
            # A level switches thinking on there, so it stands where that is asked for.
            asks = req.template_kwargs.get("enable_thinking") is True
            word = (word or normalise_effort(True)) if asks else None
        # A rung the ladder settled on in an earlier render stays.
        if word in ORDINAL or word in EFFORT_ALIASES:
            word = translate_effort(word, cap)
        if word:
            req.template_kwargs.setdefault(cap.kwarg, word)


def _template_messages(tokenizer, req: ChatRequest) -> list[dict]:
    """The request's messages as this template takes them."""
    messages = turns.for_template(tokenizer, req.messages, req.turns)
    return for_template(tokenizer, messages)


def lowest(*limits: int | None) -> int | None:
    return min((limit for limit in limits if limit), default=None)


def _reasoning_budget(
    tokenizer, req: ChatRequest, defaults: RequestDefaults
) -> int | None:
    """The budget of the request, else of the server; None where only the room for
    the answer bounds the reasoning."""
    asked = req.max_reasoning_tokens
    if asked is None or (asked == 0 and req.lifts_zero):
        asked = default_budget(tokenizer, defaults)
        if asked == 0 and req.thinking_requested and not req.lowered_by:
            # A server budget of 0 is thinking switched off by default; a
            # request that switched it on is bound by its room alone.
            return None
    return None if asked == 0 and req.lifts_zero else asked


@_noting_unreadable
def build_prompt(
    tokenizer,
    req: ChatRequest,
    frontend=None,
    max_image_tokens: int | None = None,
    defaults: RequestDefaults = DEFAULTS,
) -> list[int] | Built:
    """The prompt's token ids; with images, the prompt that the modality
    frontend built (`req.built`), no image decoded and its tokens not written
    out - through the same effort ladder and checks as text. `ContextTooLong`
    when the images alone take more than `max_image_tokens`. `defaults` have the
    budget of a request that names none: one of 0 switches thinking off."""
    if not getattr(tokenizer, "has_chat_template", True):
        raise ApiError("this model has no chat template; use /v1/completions")
    refuse_own_settings(tokenizer, req.template_kwargs, "chat_template_kwargs.")
    given = {"thinking_budget": req.template_budget}
    budget = template_budget(tokenizer, given, "chat_template_kwargs.")
    if req.max_reasoning_tokens is None:
        req.max_reasoning_tokens = budget
    if req.images and frontend is None:
        raise no_vision()
    mirror_reasoning(req.messages, renderer_reasoning_keys(tokenizer))
    rendering = prompt_format(tokenizer)
    if rendering.has_nine_character_ids:
        # On the request itself: the boundary re-renders read req.messages.
        mistral_tool_call_ids(req.messages)
    if rendering.takes_text_parts:
        # On the request itself too: every later render reads the same.
        for i, texts in req.text_parts.items():
            req.messages[i]["content"] = [{"type": "text", "text": t} for t in texts]
    for word, field_name in req.effort_words:
        check_effort(tokenizer, word, field_name)
    if rendering.checks_effort_pair:
        refuse_named_twice(req.asked_twice)
        if req.asked_effort is None and req.reasoning_effort is not None:
            # A word that does not ask for thinking stands where the server's does.
            req.template_kwargs["reasoning_effort"] = req.reasoning_effort
        asked = settle_effort_switch(
            req.template_kwargs,
            req.asked_switch,
            req.asked_effort,
            effort_capability(tokenizer),
            *req.asked_names,
        )
        if asked is not None:
            # A word in chat_template_kwargs asks as the same word at the top.
            req.thinking_requested = asked
        req.reasoning_effort = req.template_kwargs.get("reasoning_effort")
    cap = effort_capability(tokenizer)
    if (
        req.template_kwargs.get("enable_thinking") is False
        and compatibility.ALWAYS_THINKS in req.adjusts
        and not req.goes_on
        and always_thinks(tokenizer)
    ):
        name = SERVER_ARGS
        if req.thinking_requested is not None:
            name = req.asked_names[0 if req.switches else 1]
        _think_after_all(tokenizer, req, name)
    effort_kwarg = cap.kwarg or "reasoning_effort"
    can_be_off = can_stop_thinking(tokenizer)
    place_effort(req, cap, can_be_off)
    is_strict = compatibility.EFFORT not in req.adjusts
    if is_strict:  # Nothing takes the place of a level: that is known here.
        _compare_effort(tokenizer, req, cap)
        _go_without_thinking(tokenizer, req)
    if can_be_off and _reasoning_budget(tokenizer, req, defaults) == 0:
        # Only here, since the checks above judge what the request itself says.
        req.template_kwargs["enable_thinking"] = False
        req.reasoning_effort = None  # A later render would place it beside the off.
        place_effort(req, cap, can_be_off)
    if "enable_thinking" in req.template_kwargs and (
        "thinking" in req.template_kwargs
        or getattr(tokenizer, "thinking_kwarg", None) == "thinking"
    ):
        # A template reads the switch under one of its two names.
        req.template_kwargs["thinking"] = req.template_kwargs["enable_thinking"]
    kwargs = dict(req.template_kwargs)
    rejected = (
        IMAGES_REJECTED if req.images else "the chat template rejected the messages"
    )
    if req.tools:
        try:
            _refuse_taken_names(tokenizer, req.tools)
        except TemplateError as e:  # no Jinja, so it renders nothing
            raise _refusal(e, req, rejected) from None
        kwargs["tools"] = tool_support.for_template(tokenizer, req.tools)

    messages = _template_messages(tokenizer, req)

    def check_tools() -> None:
        if req.tools:
            why = why_no_tools(
                tokenizer, messages, kwargs["tools"], req.template_kwargs
            )
            if why is not None:
                raise ApiError(why, param="tools", code="unsupported")

    check_tools()

    def cut_space(tokens: list[int]) -> list[int]:
        begun = turns.text_of(messages[-1]["content"])
        return _cut_space(tokenizer, begun, tokens)

    def render(add_generation_prompt=True, **extra):
        goes_on = req.goes_on and add_generation_prompt
        if goes_on:
            add_generation_prompt = False
            extra["continue_final_message"] = True
        if req.images:
            built = frontend.build(
                messages, req.images, {**kwargs, **extra}, max_image_tokens
            )
            if goes_on:
                built = built.with_text(cut_space(built.pieces[-1]))
            req.built, req.assistant_start = built, built.assistant_start
            return built
        tokens = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            **{**kwargs, **extra},
        )
        return [*tokens, *cut_space(tokens)] if goes_on else tokens

    level = kwargs.get(effort_kwarg)
    try:
        tokens = render()
    except Exception as e:  # noqa: BLE001 - judged in _refusal
        # Only a word has neighbours; what a client sends under another name of
        # the effort can be of any type.
        is_word = isinstance(level, (str, bool)) and level
        if not (is_word and is_effort_rejection(e, effort_kwarg)):
            if req.goes_on and _renders(render):
                raise _cannot_go_on(req, e) from None
            raise _refusal(e, req, rejected) from None
        if is_effort_off(level):
            name = None
            if req.thinking_requested is False:
                name = req.asked_names[0 if req.switches else 1]
            elif req.max_reasoning_tokens == 0:
                name = _ROOM_FIELDS.get(req.surface, _ROOM_FIELDS["chat"])[0]
            why = f"the chat template refuses to switch thinking off here: {e}"
            raise ApiError(f"{name}: {why}" if name else why, param=name) from None
        asked = _wanted_effort(req, cap)
        # A true asks for no certain level, so the next one is no other.
        if is_strict and asked and asked[0] is not True:
            if req.images:
                _log_refusal(e)
            name = asked[1]
            does = "takes what comes nearest"
            lifted = compatibility.way_out(compatibility.EFFORT, does)
            raise ApiError(
                f"{name}: the chat template refuses {level}: {e}; send another level, "
                f"leave it out, or {lifted}",
                param=name,
            ) from None
        # The template rejects this word after all (it answers differently
        # with tools in the context, say): climb the ladder and remember
        # the rung that rendered, so every re-render agrees.
        tokens = None
        for candidate in by_nearness(level, cap.levels or ORDINAL):
            if candidate == level:
                continue
            try:
                tokens = render(**{effort_kwarg: candidate})
            except Exception as e2:  # noqa: BLE001 - judged in _refusal
                if not is_effort_rejection(e2, effort_kwarg):
                    raise _refusal(e2, req, rejected) from None
                continue
            req.template_kwargs[effort_kwarg] = candidate
            check_tools()  # Nothing rendered with the first word.
            break
        if tokens is None:
            kwargs.pop(effort_kwarg)
            req.template_kwargs.pop(effort_kwarg, None)
            try:
                tokens = render()
            except Exception as e2:  # noqa: BLE001 - judged in _refusal
                raise _refusal(e2, req, rejected) from None
            check_tools()
    if not tokens:
        raise ApiError("the prompt is empty", param=_turns_field(req))
    if not req.images:
        tokens = list(tokens)
    # The rung the ladder settled on, so this render agrees with the last.
    # With images the frontend said where the frame begins; the probe is for
    # text prompts.
    settled = {k: v for k, v in req.template_kwargs.items() if k == effort_kwarg}
    if req.goes_on and not req.images:
        req.assistant_start = _begun_at(
            tokenizer, messages, {**kwargs, **settled}, tokens
        )
    elif not req.images:
        req.assistant_start = _assistant_start(tokenizer, render, tokens, settled)
    if kwargs.get("enable_thinking") is False and not req.goes_on:
        # Off without a word from the request: the server's default did it.
        no_switch(
            tokenizer,
            req.surface,
            by_default=req.thinking_requested is None,
            switches=req.switches,
            prompt=_from_assistant_start(tokens, req),
        )
    _compare_effort(tokenizer, req, cap)
    _go_without_thinking(tokenizer, req)
    if req.lowered_by:
        limits = reasoning_limits(tokenizer, _from_assistant_start(tokens, req), None)
        if limits is not None and opens_block(limits):
            # A block that the prompt opens can end at once: that is thinking off.
            req.max_reasoning_tokens = 0
            _forget_effort(req, cap)
    return tokens


def _go_without_thinking(tokenizer, req: ChatRequest) -> None:
    """Refuses to switch thinking on where the model has none, or notes that the
    request goes without. A budget alone holds there."""
    # Where the server's own switch has no effect, the start says so.
    if not (req.thinking_requested and req.switches) or req.goes_on:
        return
    if can_think(tokenizer):
        return
    name = req.asked_names[0]
    if compatibility.NEVER_THINKS not in req.adjusts:
        lifted = compatibility.way_out(compatibility.NEVER_THINKS, "answers without it")
        raise ApiError(
            f"{name}: this model does not think; leave it out, or {lifted}", param=name
        )
    req.adjusted[name] = "off"


def _think_after_all(tokenizer, req: ChatRequest, name: str) -> None:
    """Lets a model that always thinks do so, as little as it can, in place of what
    `name` asks for."""
    cap = effort_capability(tokenizer)
    lowest = lowest_effort(cap)
    _forget_effort(req, cap)
    req.lowered_by += (name,)
    req.own_efforts = {}
    for said in ("reasoning_effort", cap.kwarg if cap.takes_words else None):
        req.template_kwargs.pop(said, None)
    req.template_kwargs["enable_thinking"] = req.thinking_requested = True
    req.reasoning_effort, req.wanted_effort = lowest, None


def _wanted_effort(req: ChatRequest, cap: EffortCapability) -> tuple[Any, str] | None:
    """The level that is asked for, with the field. The name under which this template
    reads it goes before the others."""
    if cap.takes_words:
        return req.own_efforts.get(cap.kwarg) or req.wanted_effort
    if req.wanted_effort is not None:
        return req.wanted_effort
    for name in EFFORT_KWARGS:
        word, _ = own = req.own_efforts.get(name, (None, ""))
        if isinstance(word, (str, bool)) and not is_effort_off(word):
            return own
    return None


def _forget_effort(req: ChatRequest, cap: EffortCapability) -> None:
    """Takes back what was noted about the level: the prompt has another one now, or
    the answer does not think."""
    asked = _wanted_effort(req, cap)
    for name in (*req.lowered_by, *(asked or ())[1:]):
        req.adjusted.pop(name, None)


def _compare_effort(tokenizer, req: ChatRequest, cap: EffortCapability) -> None:
    """Compares the level that the prompt has with the one that was asked for.
    Another one is a 400, or is noted where the server may adjust it."""
    used = None
    if cap.takes_words:
        used = req.template_kwargs.get(cap.kwarg)
    if req.lowered_by:
        req.adjusted.update(dict.fromkeys(req.lowered_by, used or "on"))
        return
    asked = _wanted_effort(req, cap)
    if asked is None:
        return
    wanted, name = asked
    _forget_effort(req, cap)  # An earlier render may have had another level.
    if req.template_kwargs.get("enable_thinking") is False:
        return
    if cap.needs_a_word and used is None and isinstance(wanted, str):
        if is_same_effort(wanted, translate_effort(wanted, cap)):
            return  # It would be right if the answer thought.
    if used is None and req.goes_on:
        return  # It does not think, whatever is asked.
    thinks = can_think(tokenizer)
    if thinks if wanted is True else is_same_effort(wanted, used):
        return
    if compatibility.EFFORT not in req.adjusts:
        raise ApiError(_no_such_level(tokenizer, cap, wanted, name, used), param=name)
    if used is None:
        # On /v1/messages the level alone does not switch thinking on.
        is_on = thinks and req.template_kwargs.get("enable_thinking") is True
        used = "off" if not thinks else "on" if is_on else "ignored"
    req.adjusted[name] = used


def unmet_default(tokenizer, defaults: RequestDefaults) -> str | None:
    """Why the model cannot do what the server was started with about thinking, and
    the compatibility mode puts nothing in its place. None where it can."""
    args = read_template_args(defaults.chat_template_args)
    if not args and defaults.max_reasoning_tokens != 0:
        return None
    if thinking_default(tokenizer, defaults)["value"] == "refused":
        is_budget = args.get("enable_thinking") is not False and not is_effort_off(
            args.get("reasoning_effort")
        )
        by_flag = is_budget and defaults.max_reasoning_tokens is not None
        name = "--max-reasoning-tokens" if by_flag else SERVER_ARGS
        why = "this model cannot switch its reasoning off"
        return f"{name}: {why}; leave it out, or {_think_anyway()}"
    # A request can switch thinking on where these switch it off.
    for said in ({}, {"enable_thinking": True}):
        body = {"messages": [{"role": "user", "content": "hi"}], **said}
        try:
            build_prompt(tokenizer, parse_chat_request(body, "", defaults))
        except ApiError as e:
            if e.param == SERVER_ARGS:
                return e.message
    return None


def _no_such_level(
    tokenizer, cap: EffortCapability, wanted: Any, name: str, used: str | None
) -> str:
    """`used`: the level that the prompt has in its place."""
    wanted = str(wanted).lower()
    fix, does = "leave it out", "takes thinking on for each level"
    if cap.takes_words:
        why, does = "is no level of this model", "takes what comes nearest"
        if cap.levels:
            fix = f"send one of {', '.join(cap.levels)}"
    elif not can_think(tokenizer):
        why = "asks for thinking, and this model does not think"
        does = "answers without it"
    else:
        why = "is a level, and this model has none: it thinks or it does not"
        if name == LEVEL_FIELD:  # There it switches nothing on.
            does = "ignores it"
    lifted = compatibility.way_out(compatibility.EFFORT, does)
    return f"{name}: {wanted} {why}; {fix}, or {lifted}"


def _renders(render) -> bool:
    """Whether the template takes the messages with the last one ended."""
    try:
        return bool(render(add_generation_prompt=False))
    except Exception:  # noqa: BLE001 - the template's refusal is the verdict
        return False


def _cannot_go_on(req: ChatRequest, e: Exception) -> ApiError:
    logger.warning("the answer cannot go on from its beginning: %.300s", e)
    field_name = "messages" if req.surface == "messages" else "continue_final_message"
    return ApiError(
        "this model's chat template changes or leaves out the text of the assistant "
        "message at the end, so the answer cannot go on from it; change the text, "
        "or end messages with a user message",
        param=field_name,
        code="unsupported",
    )


def _cut_space(tokenizer, begun: str, tokens: list[int]) -> list[int]:
    """What the template cut of the white space at the end of the beginning: the
    model goes on from the text as the client wrote it."""
    text = begun.rstrip()
    space = begun[len(text) :]
    if not space:
        return []
    # A character has four tokens at most; one that the slice cuts stands ahead of
    # the last of the text.
    end = tokenizer.decode(tokens[-4 * (len(space) + 1) :])
    kept = end[len(end.rstrip()) :]
    rest = space[len(kept) :] if space.startswith(kept) else space
    return list(tokenizer.encode(rest, add_special_tokens=False)) if rest else []


def _begun_at(tokenizer, messages: list[dict], kwargs: dict, tokens: list[int]) -> int:
    """Where the turn begins that the answer goes on in, else 0."""
    try:
        ahead = tokenizer.apply_chat_template(
            messages[:-1], add_generation_prompt=False, tokenize=True, **kwargs
        )
    except Exception:  # noqa: BLE001 - the template's business
        return 0
    return min(_common_prefix(list(ahead), tokens), len(tokens) - 1)


def _from_assistant_start(prompt: list[int] | Built, req: ChatRequest) -> list[int]:
    """The tokens to search for a marker of the assistant's turn."""
    if isinstance(prompt, Built):
        return prompt.text_from(req.assistant_start)
    return prompt[req.assistant_start :]


# Per surface: the effort field, the bound, the switch as a client writes it,
# and the field a refusal names.
_SURFACE_FIELDS = {
    "chat": (
        "reasoning_effort",
        "max_reasoning_tokens",
        "enable_thinking: true",
        "enable_thinking",
    ),
    "messages": (
        "output_config.effort",
        "thinking.budget_tokens",
        "thinking: {type: enabled}",
        "thinking",
    ),
    "responses": (
        "reasoning.effort",
        "reasoning.max_tokens",
        "enable_thinking: true",
        "reasoning.effort",
    ),
}

# Per surface, what no_room asks a client to change: the bound and the
# answer's limit under the name the parser reads first, so the change wins
# over an alias also sent, and the reserve (None where there is none).
_ROOM_FIELDS = {
    "chat": ("max_reasoning_tokens", "max_completion_tokens", "min_response_tokens"),
    "messages": ("thinking.budget_tokens", "max_tokens", None),
    "responses": ("max_reasoning_tokens", "max_output_tokens", "min_response_tokens"),
}


def _ways_on(tokenizer, surface: str) -> str:
    """What a client changes to get thinking where the server switched it off."""
    effort, _, switch, _ = _SURFACE_FIELDS.get(surface, _SURFACE_FIELDS["chat"])
    ways = f"switch it on with {switch}"
    # The word of Messages asks for nothing (ask_thinking).
    cap = effort_capability(tokenizer)
    if surface != "messages" and cap.takes_words:
        ways += f" or ask for it with {effort}: {lowest_effort(cap)}"
    return ways


def effort_field(surface: str) -> str:
    """The field a refused effort word is reported under."""
    return _SURFACE_FIELDS.get(surface, _SURFACE_FIELDS["chat"])[0]


def _think_anyway() -> str:
    does = "lets the model think as little as it can"
    return compatibility.way_out(compatibility.ALWAYS_THINKS, does)


def no_switch(
    tokenizer,
    surface: str,
    by_default: bool = False,
    switches: tuple[str, ...] = (),
    prompt: list[int] | None = None,
) -> None:
    """A model that thinks but cannot be told not to: its template has no
    switch, and kept from its block it reasons in the answer (gpt-oss and
    Muse, measured). The request is refused rather than answered with a
    block in disguise; the hint names the surface's own fields, an effort
    level only where the template takes a word. `by_default`: the server's
    default switched thinking off, not the request - the hint names the
    switch, and the bound as what applies once it is on. `switches`: the
    fields with which the request did it; `thinking` goes before the others,
    so the hint begins with it, and names those that have to go. `prompt`:
    the generation prompt; where it leaves the block to the model, the bound
    is named as no_room names it, at the smallest block."""
    if not always_thinks(tokenizer):
        return
    effort, bound, switch, param = _SURFACE_FIELDS.get(surface, _SURFACE_FIELDS["chat"])
    limits = None if prompt is None else reasoning_limits(tokenizer, prompt, None)
    if keeps_its_block(tokenizer, limits):
        # A smaller bound is refused too (no_room).
        bound = _ROOM_FIELDS.get(surface, _ROOM_FIELDS["chat"])[0]
        bound = f"{bound} of at least {min_block(limits)}"
    # Without the marks of its block nothing can end it.
    is_bound = getattr(tokenizer, "has_thinking", False)
    if by_default:
        bounds = f"with it, {bound} bounds the reasoning; " if is_bound else ""
        message = (
            "this model cannot switch its reasoning off, and the server's "
            f"default switches it off: {_ways_on(tokenizer, surface)}; "
            f"{bounds}or {_think_anyway()}"
        )
    else:
        hint = f"bound it with {bound}" if is_bound else "leave it out"
        cap = effort_capability(tokenizer)
        if cap.takes_words:
            hint = f"ask for less with {effort}: {lowest_effort(cap)} or {hint}"
        if "thinking" in switches or surface == "messages":
            # With thinking off, neither of the two has an effect there.
            _, _, switch, param = _SURFACE_FIELDS["messages"]
            others = " and ".join(name for name in switches if name != "thinking")
            hint = f"send {switch}{others and f' without {others}'} and {hint}"
        message = (
            "this model cannot switch its reasoning off: the chat template "
            f"has no switch for it; {hint}, or {_think_anyway()}"
        )
    raise ApiError(message, param=param)


def keeps_its_block(tokenizer, limits: ReasoningLimits | None) -> bool:
    """A model that reasons in a message of its own, which the message's
    head names (Harmony, Muse), and has no switch to leave it out: kept from
    it, the model reasons in the answer. Not where the prompt has opened the
    message already."""
    return (
        limits is not None
        and limits.head_to_come
        and not limits.seeded
        and getattr(tokenizer, "thinking_switch", "template") is None
    )


def no_room(
    tokenizer,
    req: ChatRequest,
    limits: ReasoningLimits,
    max_reasoning: int | None,
    reasoning_cap: int | None,
    max_context: int | None,
    prompt: int,
    min_response: int,
) -> None:
    """Raises the 400 for a budget below the smallest block on a model that
    keeps its block: closed at its head, the block leaves the model at the
    answer's opener, where it reasons on (measured). The message names
    every cause and a change for each; with all of them made the request is
    served. `max_reasoning` is the bound that applies, `reasoning_cap` what
    the reserve leaves, `prompt` the prompt's length in `max_context` (None:
    no limit); a context no prompt leaves the room in names the server's
    flags."""
    switch_param = _SURFACE_FIELDS.get(req.surface, _SURFACE_FIELDS["chat"])[3]
    bound, answer, reserve = _ROOM_FIELDS.get(req.surface, _ROOM_FIELDS["chat"])
    needed = min_block(limits)
    causes: list[str] = []
    ways: list[str] = []
    param = code = None
    if max_reasoning is not None and max_reasoning < needed:
        if req.max_reasoning_tokens is None and max_reasoning == 0:
            # Thinking off by default, which a request that asks for it lifts.
            causes.append("the server's default switches it off")
            ways.append(f"{_ways_on(tokenizer, req.surface)}, or {_think_anyway()}")
            param = switch_param
        else:
            whose = "the server's default budget"
            if req.max_reasoning_tokens is not None:
                whose = "a budget"
            causes.append(f"{whose} of {max_reasoning} holds none")
            way = f"give {bound} at least {needed}"
            if req.max_reasoning_tokens == 0:
                way += f", or {_think_anyway()}"
            ways.append(way)
            param = bound
    if reasoning_cap is not None and reasoning_cap < needed:
        room = min_response + outside_budget(limits) + needed
        free = None if max_context is None else max(0, max_context - prompt)
        short, fixes = [], []
        if req.max_tokens < room:
            short.append(f"{answer} {req.max_tokens}")
            fixes.append(f"give {answer} at least {room}")
            param = param or answer
        if free is not None and free < room:
            short.append(f"the {free} tokens left in the context")
            code = "context_length_exceeded"
            if max_context > room:
                fixes.append(
                    f"shorten the prompt to leave {room} tokens in the context"
                )
            else:
                # Not even a prompt of one token leaves the room.
                server = f"--max-context at least {prompt + room}"
                lowered = free - (room - min_response)
                if req.min_response_tokens is None and lowered >= 0:
                    server += f" or --min-response-tokens at most {lowered}"
                fixes.append(f"start the server with {server}")
        kept = (
            f"the answer's reserve of {min_response} tokens"
            if reserve
            else f"the server's reserve of {min_response} tokens for the answer"
        )
        causes.append(f"{kept} leaves {' and '.join(short)} no room for one")
        way = " and ".join(fixes)
        cap = req.max_tokens if free is None else min(req.max_tokens, free)
        most = cap - (room - min_response)
        if reserve and most >= 0:
            way += f" (or give {reserve} at most {most})"
        ways.append(way)
    raise ApiError(
        "this model cannot switch its reasoning off, and its smallest reasoning "
        f"block takes {needed} tokens: {', and '.join(causes)}; "
        f"{', and '.join(ways)}",
        param=param,
        code=code,
    )


def _limits_of_a_prompt(tokenizer, defaults: RequestDefaults) -> ReasoningLimits | None:
    """The think markers in the generation prompt of one user message; None where
    the model has none, or refuses that message with the template's own reason."""
    # Thinking asked for, which a template without a switch ignores: a default
    # that switches it off is refused per request (no_switch), not here.
    probe = {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True}
    try:
        req = parse_chat_request(probe, "", defaults)
        prompt = build_prompt(tokenizer, req)
    except ApiError:
        return None
    return reasoning_limits(tokenizer, prompt[req.assistant_start :], None)


def thinking_default(tokenizer, defaults: RequestDefaults) -> dict:
    """What a request gets that says nothing about thinking, and who decided: "on",
    "off", or "refused" where a flag switches it off and the model cannot
    (no_switch, no_room). The value is None where the switch changes no prompt, and
    for a template that without it does neither of the two."""
    has_effect, own = switch_effect(tokenizer)
    cap = effort_capability(tokenizer)
    switch = read_server_args(defaults.chat_template_args).get("enable_thinking")
    is_zero = default_budget(tokenizer, defaults) == 0
    value = None
    if has_effect:
        value = "off" if is_zero or switch is False else "on" if switch else None
    elif can_think(tokenizer):
        if cap.source == "renderer":
            own = {None: None, OFF_WORD: "off"}.get(cap.default, "on")
        if switch is False and not can_stop_thinking(tokenizer):
            value = "refused"
        elif cap.source == "renderer" and switch is not None and not is_zero:
            value = "on" if switch else "off"
        elif is_zero:
            limits = _limits_of_a_prompt(tokenizer, defaults)
            goes_on = limits is None and always_thinks(tokenizer)
            goes_on = goes_on or keeps_its_block(tokenizer, limits)
            value = "refused" if goes_on else "off"
    if value is None:
        return {"value": own, "source": "chat template"}
    adjusts = compatibility.MODES[defaults.compatibility_mode]
    if value == "refused" and compatibility.ALWAYS_THINKS in adjusts:
        limits = _limits_of_a_prompt(tokenizer, defaults)
        is_off = limits is not None and opens_block(limits)
        is_kept = limits is None or keeps_its_block(tokenizer, limits)
        is_off = is_off or (is_zero and not is_kept)
        return {"value": "off" if is_off else "on", "source": "compatibility mode"}
    return {"value": value, "source": "flag"}


def _assistant_start(tokenizer, render, tokens: list[int], extra: dict) -> int:
    """Where the generation prompt begins: the prompt rendered without it is
    a prefix of the one with it, and what follows that prefix is the
    assistant's frame. A template that writes it in any case has it from the
    last frame on, in a family whose messages begin with one. A template that
    will not render without it puts the start at 0 - the whole prompt is
    searched, as before."""
    try:
        without = list(render(add_generation_prompt=False, **extra))
    except Exception:  # noqa: BLE001 - the template's business
        return 0
    start = _common_prefix(without, tokens)
    marker = tokenizer.think_markers.frame
    if start < len(tokens) or not marker:
        return start
    frame = list(tokenizer.encode(marker, add_special_tokens=False))
    places = range(len(tokens) - len(frame), -1, -1)
    return next((i for i in places if tokens[i : i + len(frame)] == frame), start)


# Boundaries are found by re-rendering message prefixes; the last few user
# turns are enough, older ones are covered by earlier stored entries.
BOUNDARY_TURNS = 4


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):  # noqa: B905 - lengths differ on purpose
        if x != y:
            break
        n += 1
    return n


def boundaries_and_system_end(
    tokenizer, req: ChatRequest, prompt: list[int]
) -> tuple[list[int], int | None]:
    """The boundaries plus, separately, where the system block ends (None
    without a system message)."""
    kwargs = dict(req.template_kwargs)
    if req.tools:
        kwargs["tools"] = tool_support.for_template(tokenizer, req.tools)
    messages = _template_messages(tokenizer, req)
    ends: set[int] = set()

    def render(msgs, generation_prompt):
        try:
            return list(
                tokenizer.apply_chat_template(
                    msgs,
                    add_generation_prompt=generation_prompt,
                    tokenize=True,
                    **kwargs,
                )
            )
        except Exception:  # noqa: BLE001 - a template that refuses a prefix
            return []

    n_system = 0
    for m in messages:
        if m["role"] != "system":
            break
        n_system += 1
    system_end = None
    if n_system:
        sys_tokens = render(
            messages[:n_system] + [{"role": "user", "content": ""}], False
        )
        system_end = _common_prefix(sys_tokens, prompt)
        ends.add(system_end)
    # An answer that the client began stands behind the last user turn as well.
    begun = ("assistant",) if req.goes_on and req.assistant_start else ()
    user_idx = [i for i, m in enumerate(messages) if m["role"] == "user"]
    for i in user_idx[-BOUNDARY_TURNS:]:
        if all(m["role"] in (*SYSTEM_ROLES, *begun) for m in messages[i + 1 :]):
            # The last user turn ends where the generation prompt begins.
            # The prompt end itself is no boundary the next round shares:
            # a template renders the finished turn differently from the
            # prompt that asked for it (Qwen3 drops the empty think block
            # from the history), and a recurrent layer resumes only from
            # a checkpoint at or before where the two agree.
            ends.add(
                req.assistant_start or _common_prefix(render(messages, False), prompt)
            )
            continue
        ends.add(_common_prefix(render(messages[: i + 1], True), prompt))
    bounds = sorted(e for e in ends if 0 < e < len(prompt))
    if system_end is not None and not 0 < system_end < len(prompt):
        system_end = None
    return bounds, system_end


@_noting_unreadable
def to_generation_request(
    tokenizer,
    req: ChatRequest,
    defaults: RequestDefaults = DEFAULTS,
    max_context: int | None = None,
    frontend=None,
    *,
    max_prompt_tokens: int | None = None,
    admit: Callable[[GenerationRequest], object] = lambda request: None,
    proceed: Callable[[], object] = lambda: None,
) -> GenerationRequest:
    """The engine's request. With images, `admit` is asked once with all of it
    but their features and raises what the engine would refuse it for;
    `proceed` is asked ahead of each image and raises when the request is not
    wanted any more. So no image is computed for nothing. `max_context` and
    `max_prompt_tokens` are the engine's."""
    prompt_cap = lowest(max_prompt_tokens, req.max_prompt_tokens)
    max_image_tokens = lowest(max_context, prompt_cap)
    prompt = build_prompt(tokenizer, req, frontend, max_image_tokens, defaults)
    min_response = (
        defaults.min_response_tokens
        if req.min_response_tokens is None
        else req.min_response_tokens
    )
    max_reasoning = _reasoning_budget(tokenizer, req, defaults)

    def limits_of(prompt: list[int] | Built) -> ReasoningLimits | None:
        turn, has_tools = _from_assistant_start(prompt, req), bool(req.tools)
        return reasoning_limits(tokenizer, turn, None, has_tools, req.goes_on)

    def with_a_little_thinking() -> GenerationRequest:
        """The request with the lowest level in place of the budget of 0."""
        name = _ROOM_FIELDS.get(req.surface, _ROOM_FIELDS["chat"])[0]
        if req.max_reasoning_tokens is None:
            by_flag = defaults.max_reasoning_tokens is not None
            name = "--max-reasoning-tokens" if by_flag else SERVER_ARGS
        _think_after_all(tokenizer, req, name)
        req.lifts_zero = True
        return to_generation_request(
            tokenizer,
            req,
            defaults,
            max_context,
            frontend,
            max_prompt_tokens=max_prompt_tokens,
            admit=admit,
            proceed=proceed,
        )

    markers = limits_of(prompt)
    try:
        completion_cap, reasoning_cap = budget(
            max_context, len(prompt), req.max_tokens, min_response
        )
    except ContextTooLong:
        if not min_response or not keeps_its_block(tokenizer, markers):
            raise
        # The reserve alone does not fit: no_room names the room of a block too.
        completion_cap, reasoning_cap = 0, 0
    if reasoning_cap is not None and markers is not None:
        reasoning_cap = max(0, reasoning_cap - outside_budget(markers))
    bounded = [v for v in (max_reasoning, reasoning_cap) if v is not None]
    limit = min(bounded) if bounded else None
    if (
        max_reasoning == 0
        and markers is None
        and not req.goes_on
        and always_thinks(tokenizer)
    ):
        # Nothing is known that could end its block: a budget of 0 is thinking off.
        if compatibility.ALWAYS_THINKS in req.adjusts:
            return with_a_little_thinking()
        no_switch(tokenizer, req.surface, req.max_reasoning_tokens is None)
    if (
        keeps_its_block(tokenizer, markers)
        and limit is not None
        and limit < min_block(markers)
    ):
        if max_reasoning == 0 and compatibility.ALWAYS_THINKS in req.adjusts:
            return with_a_little_thinking()
        no_room(
            tokenizer,
            req,
            markers,
            max_reasoning,
            reasoning_cap,
            max_context or None,
            len(prompt),
            min_response,
        )
    if limit == 0 and can_think(tokenizer):
        # No room to think: ask the template to leave the block out, which
        # a Qwen template does; then check whether it did. A model without
        # any switch keeps the budget's mask instead.
        is_on = req.template_kwargs.get("enable_thinking") is not False
        if is_on and can_stop_thinking(tokenizer):
            req.template_kwargs["enable_thinking"] = False
            if prompt_format(tokenizer).checks_effort_pair:
                # No room to think stands for the request's off in the pair.
                req.asked_switch, req.asked_effort = False, None
            prompt = build_prompt(tokenizer, req, frontend, max_image_tokens, defaults)
            completion_cap, _ = budget(
                max_context, len(prompt), req.max_tokens, min_response
            )
        _forget_effort(req, effort_capability(tokenizer))
        limits = markers = limits_of(prompt)
        if (
            limits is not None
            and opens_block(limits)
            and close_cost(limits) >= completion_cap
        ):
            raise ApiError(
                "the prompt opens a think block the template cannot switch off; "
                f"closing it takes {close_cost(limits)} tokens, the request leaves "
                f"{completion_cap} for the answer",
                code="context_length_exceeded",
            )
    if req.images:
        # The engine does it for every prompt, but takes this one written out.
        refuse_above(prompt_cap, len(prompt))
    bounds, system_end = (
        ([], None) if req.images else boundaries_and_system_end(tokenizer, req, prompt)
    )
    # Without an answer that the client began: it is no turn that ended.
    asked = req.messages[: -1 if req.goes_on else None]
    is_after_user = last_turn(for_template(tokenizer, asked)) == "user"
    request = GenerationRequest(
        # Written out here, where it is known to fit.
        tokens=prompt.tokens if isinstance(prompt, Built) else prompt,
        max_tokens=req.max_tokens,
        sampling=with_xtc_specials(tokenizer, req.sampling),
        stop_sequences=eos_sequences(tokenizer),
        boundaries=bounds,
        # A template may write the turn after a user message another way than its
        # prompt asked for; most write the next call of a tool loop as it did.
        resume_at=req.assistant_start if is_after_user or req.goes_on else None,
        # Unknown where the template writes no prompt without the opener: at the end.
        answer_start=req.assistant_start or len(prompt) - 1,
        follows_answer=follows_answer(asked),
        in_loop=not is_after_user,
        system_end=system_end,
        top_logprobs=req.top_logprobs if req.logprobs else 0,
        min_response_tokens=min_response,
        max_prompt_tokens=req.max_prompt_tokens,
        reasoning=None if markers is None else replace(markers, max_tokens=limit),
    )
    if not req.images:
        return request
    return _with_images(request, req, frontend, admit, proceed)


def _with_images(
    request: GenerationRequest,
    req: ChatRequest,
    frontend,
    admit: Callable[[GenerationRequest], object],
    proceed: Callable[[], object],
) -> GenerationRequest:
    """`request` with its images encoded."""
    built = req.built
    ended: list[Exception] = []

    def go_on() -> None:
        try:
            proceed()
        except Exception as e:
            ended.append(e)
            raise

    try:
        positions, rope_delta = frontend.positions(built)
    except Exception as e:  # noqa: BLE001 - judged in _refusal
        raise _refusal(e, req, IMAGES_REJECTED) from None
    request = replace(request, positions=positions, rope_delta=rope_delta)
    admit(request)
    try:
        with PEAK.shared():
            spans = tuple(frontend.encode(built, go_on))
    except Exception as e:  # noqa: BLE001 - judged in _refusal
        if ended:
            # Not the frontend's: a client that left is no fault of the server.
            raise ended[0] from None
        raise _refusal(e, req, IMAGES_REJECTED) from None
    # With images the message prefixes cannot be re-rendered as text
    # (the placeholders expand in the processor), so the one boundary
    # is where the generation prompt begins, which the frontend located.
    a = req.assistant_start
    is_boundary = 0 < a < len(request.tokens) and all(s.end <= a for s in spans)
    return replace(request, spans=spans, boundaries=[a] if is_boundary else [])


@functools.cache
def utf8_table(tokenizer) -> UTF8Table | None:
    """Where each token of the vocabulary leaves a character open, read
    once per tokenizer; None when no token does. ValueError: the vocabulary
    cannot finish a character a forced close would cut."""
    vocab = [
        bytes(token_bytes(tokenizer, t, tokenizer.decode([t])))
        for t in range(len(tokenizer))
    ]
    table = UTF8Table(vocab)
    return table if table.reserve else None


def forced_close(tokenizer) -> tuple[int, ...]:
    """What ends a reasoning block whose budget is spent."""
    if own := getattr(tokenizer, "think_close_tokens", None):
        return tuple(own)
    end = tuple(getattr(tokenizer, "think_end_tokens", None) or ())
    if not end:
        return ()
    # Closed the way the models were trained to close: a line break, the
    # marker, a blank line.
    newline, blank = (
        tuple(tokenizer.encode(text, add_special_tokens=False))
        for text in ("\n", "\n\n")
    )
    return newline + end + blank


def reasoning_limits(
    tokenizer,
    prompt: list[int],
    max_tokens: int | None,
    tools: bool = False,
    goes_on: bool = False,
) -> ReasoningLimits | None:
    """The think markers as ids and the budget; None for a model without.
    `tools`: the request offers tools, as the text assembler is told; a model
    that names the recipient of its messages then does so behind a spent
    budget too. `goes_on`: the prompt ends in the answer's text."""
    if not getattr(tokenizer, "has_thinking", False):
        return None
    start = tuple(getattr(tokenizer, "think_start_tokens", None) or ())
    end = tuple(getattr(tokenizer, "think_end_tokens", None) or ())
    if not start or not end:
        return None
    close = forced_close(tokenizer)
    label = tuple(getattr(tokenizer, "reasoning_label_tokens", None) or ())
    label_end = tuple(getattr(tokenizer, "think_label_end_tokens", None) or ())
    labels: tuple[tuple[int, ...], ...] = ()
    verdict = verdict_behind_close = head_may_open = None
    frame: tuple[int, ...] = ()
    at_frame = False
    opener_counted = True
    markers = tokenizer.think_markers
    if markers.frame and markers.start == markers.recipient_opener:
        # A textual opener (Muse's ` to=`) is the frame's only right after
        # it, and the assembler holds it as a prefix: not counted. The
        # vocabulary may merge its tail into the label (` to`, `=self`), so
        # the budget's opener is what the two forms share; the rest is read
        # from the head with the recipient, judged as the assembler judges.
        frame = tuple(tokenizer.encode(markers.frame, add_special_tokens=False))
        at_frame = bool(frame) and tuple(prompt[-len(frame) :]) == frame
        opener_counted = False
        plain = tuple(tokenizer.encode(markers.start, add_special_tokens=False))
        head = start[: _common_prefix(list(plain), list(start))]
        if head:
            start = head
            rest = markers.start[len(tokenizer.decode(list(head))) :].strip()

            def head_text(ids: tuple[int, ...]) -> str:
                return tokenizer.decode(list(ids)).lstrip()

            def verdict(ids: tuple[int, ...]) -> bool:
                text = head_text(ids)
                if not text.startswith(rest):
                    return False
                return route_label(tokenizer, text[len(rest) :]) == "reasoning"

            verdict_behind_close = verdict

            def head_may_open(ids: tuple[int, ...]) -> bool:
                text = head_text(ids)
                return text.startswith(rest) or rest.startswith(text)

        else:
            # No shared prefix (a vocabulary that writes the whole recipient
            # as one token): the opener's token form alone, no head to read.
            label_end = ()
    elif label and label_end:
        # The mask cuts the label as the vocabulary writes it, with and
        # without the space a word token carries; what the model writes
        # instead is judged by its text, as the assembler judges it.
        spaced = tuple(
            tokenizer.encode(
                " " + tokenizer.decode(list(label)), add_special_tokens=False
            )
        )
        labels = (label,) + ((spaced,) if spaced and spaced != label else ())

        def read_head(ids: tuple[int, ...], ahead: tuple[int, ...]) -> tuple[str, str]:
            """The label and its opener, as `route_label` takes them."""
            text, opener = tokenizer.decode(list(ids)), ""
            before = tokenizer.decode(list(ahead)) if ahead else ""
            to = (markers.recipient_opener or "").strip()
            if to and before.strip().startswith(to):
                # The recipient opened the head, as the assembler reads it.
                opener = markers.recipient_opener
                text = before.strip()[len(to) :] + markers.start + text
            return text, opener

        def verdict(ids: tuple[int, ...], ahead: tuple[int, ...] = ()) -> bool:
            return route_label(tokenizer, *read_head(ids, ahead)) == "reasoning"

        def verdict_behind_close(
            ids: tuple[int, ...], ahead: tuple[int, ...] = ()
        ) -> bool:
            return reasons_behind_close(tokenizer, *read_head(ids, ahead))

    else:
        label_end = ()
    message = tuple(tokenizer.encode(markers.frame or "", add_special_tokens=False))

    def is_blank(token: int) -> bool:
        return not tokenizer.decode([token]).strip()

    state = "normal" if goes_on else initial_state(tokenizer, prompt)[0]
    prompt_head: tuple[int, ...] | None = None
    if state == "label" and label_end:
        # The prompt ends inside a head the budget reads: what it holds of
        # the head after the opener, for the budget to start there.
        opened = tokenizer.rfind_think_start(prompt)
        prompt_head = tuple(prompt[opened + len(start) :])
    tool_start: tuple[int, ...] = ()
    if (
        tools
        and getattr(tokenizer, "has_tool_calling", False)
        and not markers.calls_via_label
        and getattr(tokenizer, "calls_end_reasoning", True)
    ):
        # The condition under which the text automaton leaves a block at
        # the tool opener (make_state_machine).
        tool_start = tuple(getattr(tokenizer, "tool_call_start_tokens", None) or ())
    next_head = None
    if tools and label_end and markers.close_before_recipient:
        names = (markers.reasoning_label, *markers.reasoning_behind_close)
        heads = [
            tokenizer.encode(markers.start + name, add_special_tokens=False)
            for name in names
        ]
        next_head = NextHead(
            reasons=verdict_behind_close,
            close=close,
            tokens=max(map(len, heads)) + len(label_end),
        )
        close = tuple(
            tokenizer.encode(markers.close_before_recipient, add_special_tokens=False)
        )

    is_plain = not (label_end or markers.label_end)
    call: tuple[tuple[int, ...], ...] = ((), ())
    if is_plain and tools and getattr(tokenizer, "has_tool_calling", False):
        ends = (
            getattr(tokenizer, f"tool_call_{name}_tokens", None)
            for name in ("start", "end")
        )
        call = tuple(tuple(ids or ()) for ids in ends)

    return ReasoningLimits(
        start=start,
        end=end,
        close=close,
        seeded=state in ("reasoning", "label"),
        max_tokens=max_tokens,
        labels=labels,
        label_end=label_end,
        label_means_reasoning=verdict,
        # Otherwise the block is let in and closed at once (ThinkingBudget).
        mask_opener=markers.can_mask_opener,
        frame=frame,
        at_frame=at_frame,
        head_to_come=not goes_on and (bool(frame) or state == "frame"),
        message=message,
        is_blank=is_blank if is_plain else None,
        answered=goes_on and is_plain,
        opener_counted=opener_counted,
        head_may_open=head_may_open,
        tool_start=tool_start,
        call_start=call[0] if call[1] else (),
        call_end=call[1],
        head=prompt_head,
        utf8=utf8_table(tokenizer),
        next_head=next_head,
    )


def with_xtc_specials(tokenizer, sampling: SamplingParams) -> SamplingParams:
    if sampling.xtc_probability <= 0.0:
        return sampling
    return replace(sampling, xtc_special_tokens=xtc_special_ids(tokenizer))


def _usage(prompt_tokens: int, assembler: TextAssembler, cached: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": assembler.tokens,
        "total_tokens": prompt_tokens + assembler.tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": completion_details(assembler),
    }


def completion_details(assembler: TextAssembler) -> dict:
    """OpenAI's reasoning_tokens plus which limit, if any, cut the output."""
    return {
        "reasoning_tokens": assembler.reasoning_tokens,
        "thinking_truncated": assembler.thinking_truncated,
        "response_truncated": assembler.response_truncated,
    }


# Where the thinking goes in a chat completion: the field name(s), or
# "none" to leave the think markers in the content for the client to parse.
REASONING_FIELDS = {
    "reasoning": ("reasoning",),
    "reasoning_content": ("reasoning_content",),
    "both": ("reasoning", "reasoning_content"),
    "none": (),
}


class ChatResponder:
    """Builds chat.completion objects (one, or a stream of chunks)."""

    def __init__(
        self,
        tokenizer,
        req: ChatRequest,
        prompt_tokens: list[int],
        reasoning_field: str = "reasoning",
        fingerprint: str | None = None,
    ):
        if reasoning_field not in REASONING_FIELDS:
            raise ValueError(f"unknown reasoning field {reasoning_field!r}")
        self.req = req
        self._tokenizer = tokenizer
        self.id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        # The served configuration's id (model, version, KV layout): the
        # same value for every answer the same set-up gives.
        self.fingerprint = fingerprint
        self.created = int(time.time())
        self.prompt_len = len(prompt_tokens)
        self._sent_role = False
        self._reasoning_keys = REASONING_FIELDS[reasoning_field]
        self.assembler = TextAssembler(
            tokenizer,
            prompt_tokens=prompt_tokens[req.assistant_start :],
            goes_on=req.goes_on,
            stop_words=req.stop,
            tools=req.tools,
            streaming=req.stream,
            route_thinking=reasoning_field != "none",
            # Without tools on offer a tool-call block is the model's text.
            tools_enabled=bool(req.tools),
            # The message has one string for all the text.
            message_break="\n",
            one_call=req.one_call,
        )

    def _envelope(self, kind: str) -> dict:
        return {
            "id": self.id,
            "object": kind,
            "created": self.created,
            "model": self.req.model,
            "system_fingerprint": self.fingerprint,
        }

    def _message(self, d: TextDelta) -> dict:
        msg: dict[str, Any] = {"role": "assistant", "content": d.content or None}
        if d.reasoning:
            for key in self._reasoning_keys:
                msg[key] = d.reasoning
        if d.tool_calls:
            msg["tool_calls"] = d.tool_calls
        return msg

    def chunk(self, d: TextDelta) -> dict:
        delta = {}
        if d.content:
            delta["content"] = d.content
        if d.reasoning:
            for key in self._reasoning_keys:
                delta[key] = d.reasoning
        if d.tool_calls:
            delta["tool_calls"] = d.tool_calls
        if not self._sent_role:
            delta = {"role": "assistant", **delta}
            self._sent_role = True
        out = self._envelope("chat.completion.chunk")
        choice = {"index": 0, "delta": delta, "finish_reason": d.finish_reason}
        if self.req.logprobs:
            choice["logprobs"] = self._logprobs()
        out["choices"] = [choice]
        return out

    def keepalive(self, cached: int) -> list[dict]:
        """A chunk with an empty delta; the API has no event for a wait. The role
        and the log probabilities stay for the first chunk of the answer."""
        choice: dict[str, Any] = {"index": 0, "delta": {}, "finish_reason": None}
        if self.req.logprobs:
            choice["logprobs"] = None
        return [{**self._envelope("chat.completion.chunk"), "choices": [choice]}]

    def _logprobs(self) -> dict:
        events, self.assembler.pending_events = self.assembler.pending_events, []
        # OpenAI's logprobs.content covers the message content: not the
        # think block, not the markers, not the stop token.
        return {
            "content": [
                logprob_entry(self._tokenizer, e) for e, content in events if content
            ]
        }

    def stream(self, events, cached: int) -> Iterator[dict]:
        """Chunks as the tokens arrive; the assembler holds a tool call's
        text until it parsed, so a delta inside one is empty - except the
        text the opener released, which goes out like the whole answer keeps it."""
        for event in events:
            d = self.assembler.feed(event)
            if d.finish_reason is None and d.empty():
                continue
            yield self.chunk(d)
            if d.finish_reason is not None:
                break  # a text-level stop ends before the engine does
        if self.req.stream_usage:
            out = self._envelope("chat.completion.chunk")
            out["choices"] = []
            out["usage"] = _usage(self.prompt_len, self.assembler, cached)
            yield out

    def complete(self, events, cached: int) -> dict:
        """One chat.completion once the generation has finished."""
        total = TextDelta()
        for event in events:
            d = self.assembler.feed(event)
            total.content += d.content
            total.reasoning += d.reasoning
            total.tool_calls += d.tool_calls
            if d.finish_reason:
                total.finish_reason = d.finish_reason
                break
        out = self._envelope("chat.completion")
        choice: dict[str, Any] = {
            "index": 0,
            "message": self._message(total),
            "finish_reason": total.finish_reason or "stop",
        }
        if self.req.logprobs:
            choice["logprobs"] = self._logprobs()
        out["choices"] = [choice]
        out["usage"] = _usage(self.prompt_len, self.assembler, cached)
        return out

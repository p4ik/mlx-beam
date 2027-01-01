"""The request fields each API has, and what the server does with them.

A field is read, or it asks for nothing the answer would show (a label, a cache
hint), or it asks for something the server cannot do. That is a 400 with the
reason, except for the values that ask for what the server does anyway. Two
kinds of field are ignored, and the log names each once per run: one that this
API does not have, and one that common clients send on their own (`Ignored`).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from mlx_beam.api import compatibility
from mlx_beam.api.errors import ApiError, field_of
from mlx_beam.api.sealed import is_own

logger = logging.getLogger(__name__)

# How much of what a client made up the server keeps and logs (placeholder).
MAX_UNKNOWN = 100
MAX_NAME = 80


def _is_one_of(value: Any, values: tuple) -> bool:
    return any(type(value) is type(usual) and value == usual for usual in values)


@dataclass(frozen=True)
class _Unserved:
    """A field the server cannot serve: why, and the values that pass because
    they ask for what it does anyway (null always does)."""

    why: str
    fine: tuple = ()

    def passes(self, value: Any) -> bool:
        return _is_one_of(value, self.fine)

    def ignores(self, value: Any) -> bool:
        return not self.passes(value)


@dataclass(frozen=True)
class Refused(_Unserved):
    """A 400 with the reason, except for the values in `logged`: they pass as
    `Ignored` does. `case`: where the compatibility mode has it, the server leaves the
    field out if its value is one of `drops`, or of that type."""

    logged: tuple = ()
    case: str | None = None
    drops: tuple | type = ()

    def ignores(self, value: Any) -> bool:
        return _is_one_of(value, self.logged)

    def may_drop(self, value: Any) -> bool:
        if isinstance(self.drops, type):
            return isinstance(value, self.drops)
        return _is_one_of(value, self.drops)


class Ignored(_Unserved):
    """Served without it, since a 400 would stop a client that sends it unasked:
    an exception to principle 5, so its reason stands beside it."""

    # What of an object a rule for all of it names.
    of = ""


class _Sealed(Ignored):
    """What this server sealed itself holds the reasoning."""

    def passes(self, value: Any) -> bool:
        return value == "" or is_own(value)


def _has_text(item: dict, name: str) -> bool:
    parts = item.get(name)
    parts = parts if isinstance(parts, list) else ()
    return any(p.get("text") for p in parts if isinstance(p, dict))


class _NoReasoning(Ignored):
    """Of an input item: reasoning without a text, where no field of it that is
    named says so."""

    def passes(self, value: dict) -> bool:
        return (
            value.get("type") != "reasoning"
            or bool(value.get("encrypted_content"))
            or _has_text(value, "content")
            or _has_text(value, "summary")
        )


class _ShortSummary(Ignored):
    """Of an input item: a summary beside the reasoning itself, open or sealed by
    another server."""

    of = ".summary"

    def passes(self, value: dict) -> bool:
        sealed = value.get("encrypted_content")
        is_foreign = bool(sealed) and not is_own(sealed)
        is_short = is_foreign or _has_text(value, "content")
        return not (is_short and value.get("summary"))


# The type of a hosted tool that agents offer on their own.
LEFT_OUT = "web_search"

# None: read by the parser, or without effect on the answer. A table stands for
# an object, a list for a list of objects: first their table, behind it the tables of
# the objects whose `type` they name, and the rules for an object as a whole.
Table = dict[str, "_Unserved | Table | list[Table | dict[str, Table] | Ignored] | None"]

# In a table: every other name reaches the parser or the chat template.
_REST: Table = {"*": None}

_UNKNOWN = "it is unknown"
_NO_STATE = "this server keeps no state"
_NOT_HOSTED = "this server hosts no such service"
_TEXT_ONLY = "this server writes text only"
_ONE_TIER = "this server has one tier for every request"
_SHOWS_THINKING = "the server sends the reasoning as the model wrote it"
_WHOLE_SUMMARY = "the summary is the whole reasoning, whatever length is asked for"
_SIZE = "the model's processor decides the size of an image"
_SEALED = "only the server that wrote it can read it"
_NO_PLACE = "no chat template has a place for it"
_VERBOSITY = "no chat template has a switch for it, ask for it in the prompt"
_NO_PADDING = Refused("this server does not pad its events", (False,))
_NO_VERBOSITY = Refused(
    _VERBOSITY,
    ("medium",),
    case=compatibility.VERBOSITY,
    drops=("low", "high"),
)

SAMPLING: Table = dict.fromkeys(
    (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "min_tokens_to_keep",
        "xtc_probability",
        "xtc_threshold",
        "repetition_penalty",
        "repetition_context_size",
        "presence_penalty",
        "presence_context_size",
        "frequency_penalty",
        "frequency_context_size",
        "logit_bias",
        "seed",
    )
)
# The server's own fields beside the APIs'.
_LIMITS: Table = dict.fromkeys(("max_prompt_tokens", "min_response_tokens"))
_THINKING: Table = dict.fromkeys(
    (
        "enable_thinking",
        "reasoning_effort",
        "max_reasoning_tokens",
        "thinking_token_budget",
        "chat_template_kwargs",
    )
)
# Who asks, and hints for a prompt cache that works without them.
_LABELS: Table = dict.fromkeys(
    (
        "metadata",
        "user",
        "safety_identifier",
        "prompt_cache_key",
    )
)
_NO_TERM = "the prompt cache keeps an entry until it needs the room"
_EARLIER_REASONING = "the chat template says which reasoning of earlier turns stays"
_OPENAI: Table = {
    **_LABELS,
    "model": None,
    "stream": None,
    "tools": None,
    "tool_choice": None,
    "parallel_tool_calls": None,
    "moderation": Refused(_NOT_HOSTED),
    "prompt_cache_options": {
        "mode": Refused(
            "the prompt cache stores every prompt",
            ("implicit",),
            case=compatibility.CACHE_MODE,
            drops=("explicit",),
        ),
        "ttl": Ignored(_NO_TERM),
        "prewarm": Refused("this server answers every request", (False,)),
        "comparison_response_id": Refused(_NO_STATE),
    },
    "prompt_cache_retention": Ignored(_NO_TERM, ("in_memory",)),
    # New tiers get names of their own.
    "service_tier": Refused(
        _ONE_TIER, ("auto", "default"), case=compatibility.TIER, drops=str
    ),
    "store": Refused(_NO_STATE, (False,), case=compatibility.STORE, drops=(True,)),
}

# The helpers of the OpenAI SDK always send it.
_STRICT = Ignored(
    "nothing holds the model to the schema; a call is checked for the types and the "
    "required fields, and one that does not fit comes back as text",
    (False,),
)
_CALLERS = Refused("only the model calls tools here", (["direct"], []))
_DEFERRED = Refused(
    "there is no tool search, so the model sees every tool from the start", (False,)
)

# The other values name a size for OpenAI's own processor.
_DETAIL = Ignored(_SIZE, ("auto",))
_SOURCES = Ignored("the model reads the text without its sources", ([],))
_CALLER = Ignored("only the model calls tools here", ({"type": "direct"},))

CHAT: Table = {
    **_OPENAI,
    **SAMPLING,
    **_LIMITS,
    **_THINKING,
    "tools": [
        {
            **_REST,
            # A tool without `function` is read as the function itself.
            "defer_loading": _DEFERRED,
            "function": {**_REST, "defer_loading": _DEFERRED, "strict": _STRICT},
        }
    ],
    "messages": [
        {
            **_REST,
            "content": [
                {
                    "type": None,
                    "text": None,
                    "image_url": {**_REST, "detail": _DETAIL},
                    "prompt_cache_breakpoint": None,
                    "cache_control": None,
                }
            ],
            "function_call": Refused("send tool_calls instead"),
        }
    ],
    "max_completion_tokens": None,
    "max_tokens": None,
    "stop": None,
    "continue_final_message": None,
    "add_generation_prompt": None,
    "n": Refused("this server gives one answer per request", (1, 1.0)),
    "logprobs": None,
    "top_logprobs": None,
    "response_format": None,
    "reasoning": {"effort": None, "max_tokens": None},
    "thinking": {
        "type": None,
        "budget_tokens": None,
        "clear_thinking": Ignored(_EARLIER_REASONING),
        "keep": Ignored(_EARLIER_REASONING),
    },
    "stream_options": {"include_usage": None, "include_obfuscation": _NO_PADDING},
    "audio": Refused(_TEXT_ONLY),
    "modalities": Refused(_TEXT_ONLY, (["text"], [])),
    "function_call": Refused("send tool_choice instead", ("auto", "none")),
    "functions": Refused("send tools instead", ([],)),
    "prediction": Refused(
        "this server takes no predicted output",
        case=compatibility.PREDICTION,
        drops=dict,
    ),
    "verbosity": _NO_VERBOSITY,
    "web_search_options": Refused(_NOT_HOSTED),
}

COMPLETIONS: Table = {
    **SAMPLING,
    **_LIMITS,
    "model": None,
    "stream": None,
    "user": None,
    "prompt": None,
    "max_tokens": None,
    "stop": None,
    "echo": None,
    "logprobs": None,
    "n": Refused("this server gives one answer per request", (1, 1.0)),
    "best_of": Refused("this server gives one answer per request", (1, 1.0)),
    "suffix": Refused("this server inserts no text", ("",)),
    "stream_options": {"include_usage": None, "include_obfuscation": _NO_PADDING},
}

_FUNCTION: Table = {
    "name": None,
    "description": None,
    "parameters": None,
    "allowed_callers": _CALLERS,
    "defer_loading": _DEFERRED,
    "output_schema": Refused("write the schema into the description", ({},)),
    "strict": _STRICT,
}
_RESPONSES_FUNCTION: Table = {
    "type": None,
    **_FUNCTION,
    # The form of /v1/chat/completions, which the parser takes too.
    "function": {**_FUNCTION, "input_schema": None},
}
# The parser refuses every other type.
_RESPONSES_TOOLS: dict[str, Table] = {
    "namespace": {
        "type": None,
        "name": None,
        "description": None,
        "defer_loading": _DEFERRED,
        "tools": [_RESPONSES_FUNCTION],
    },
    LEFT_OUT: {
        **_REST,
        "type": Ignored("this server has no web search, the model does not see it"),
    },
}
_RESPONSES_PART: Table = {
    "type": None,
    "text": None,
    "image_url": None,
    "prompt_cache_breakpoint": None,
    "annotations": _SOURCES,
    "detail": _DETAIL,
    "file_id": Ignored(_NO_STATE),
    "logprobs": Ignored(_NO_PLACE, ([],)),
}
# Every kind of item that the parser takes, in one table.
_RESPONSES_ITEM: Table = {
    "type": None,
    "id": None,
    "status": None,
    "role": None,
    "content": [_RESPONSES_PART],
    "call_id": None,
    "name": None,
    "arguments": None,
    "output": [_RESPONSES_PART],
    "async": Ignored(_NO_PLACE, (False,)),
    "caller": _CALLER,
    "encrypted_content": _Sealed(_SEALED),
    "namespace": Ignored(_NO_PLACE),
    "phase": Ignored(_NO_PLACE),
    "summary": None,
}
_RESPONSES_CALL: Table = {**_RESPONSES_ITEM, "namespace": None}
RESPONSES: Table = {
    **_OPENAI,
    **SAMPLING,
    **_LIMITS,
    **_THINKING,
    "tools": [_RESPONSES_FUNCTION, _RESPONSES_TOOLS],
    "input": [
        _RESPONSES_ITEM,
        {"function_call": _RESPONSES_CALL},
        _NoReasoning("a reasoning item without a text tells the model nothing"),
        _ShortSummary("the model reads the reasoning itself, not a summary of it"),
    ],
    "instructions": None,
    "max_output_tokens": None,
    # The parser refuses every part but the sealed reasoning.
    "include": None,
    # It counts calls of hosted tools, and the server hosts none.
    "max_tool_calls": None,
    "n": Refused("this server gives one answer per request", (1, 1.0)),
    "reasoning": {
        "effort": None,
        "max_tokens": None,
        "summary": Ignored(_WHOLE_SUMMARY, ("auto",)),
        "generate_summary": Ignored(_WHOLE_SUMMARY, ("auto",)),
        "context": Refused(
            "the chat template decides which earlier reasoning the model sees",
            ("auto",),
        ),
        "mode": Refused("this server has one mode", ("standard",)),
        "experimental": Refused(_NOT_HOSTED, ({},)),
    },
    "stream_options": {"include_obfuscation": _NO_PADDING},
    "text": {
        "format": None,
        "verbosity": _NO_VERBOSITY,
    },
    "top_logprobs": Refused("only /v1/chat/completions gives log probabilities", (0,)),
    "truncation": Refused(
        "this server never shortens the input",
        ("disabled",),
        case=compatibility.TRUNCATION,
        drops=("auto",),
    ),
    "access_programs": {"cyber": Refused(_NOT_HOSTED, ("standard",))},
    "background": Refused(_NO_STATE, (False,)),
    "background_options": Refused(_NO_STATE, ({},)),
    "context_management": Refused("this server never shortens the input", ([],)),
    "conversation": Refused(f"{_NO_STATE}, send the full input", ("", {})),
    "previous_response_id": Refused(f"{_NO_STATE}, send the full input", ("",)),
    "image": {
        "context_compression": Refused(
            "this server does not compress images", ("auto", "disabled")
        )
    },
    "prompt": Refused(f"{_NO_STATE}, send the prompt itself"),
    "storage_routing": Refused(_NO_STATE, ({},)),
}

_MESSAGES_TOOL: Table = {
    "type": None,
    "name": None,
    "description": None,
    "input_schema": None,
    "cache_control": None,
    "allowed_callers": _CALLERS,
    "defer_loading": _DEFERRED,
    # An SDK sets it on every tool of a stream.
    "eager_input_streaming": Ignored(
        "a call is sent once it is complete and checked", (False,)
    ),
    "input_examples": Refused("write the examples into the description", ([],)),
    "strict": _STRICT,
}
_TEXT: Table = {
    "type": None,
    "text": None,
    "cache_control": None,
    "citations": _SOURCES,
}
_IMAGE: Table = {
    "source": None,
    "transformations": Ignored(_SIZE, ({}, {"oversized_image": "downsize"})),
}
# Every kind of block that the parser takes, in one table.
_BLOCK: Table = {
    **_TEXT,
    **_IMAGE,
    "thinking": None,
    "signature": _Sealed(_SEALED),
    "data": Ignored(_SEALED),
    "id": None,
    "name": None,
    "input": None,
    "caller": _CALLER,
    "toolset_name": Ignored(_NO_PLACE),
    "tool_use_id": None,
    "content": [{**_TEXT, **_IMAGE}],
    # A client marks every failed tool with it.
    "is_error": Ignored("the model reads the failure in the result's text", (False,)),
    "status": Ignored("the model reads the state in the result's text", ("completed",)),
}
MESSAGES: Table = {
    **SAMPLING,
    "model": None,
    "stream": None,
    "messages": [
        {
            "role": None,
            "content": [_BLOCK],
            "clear_at": Refused("a message stays in the prompt", ("never",)),
            "output_config": Refused("the effort holds for the whole request", ({},)),
        }
    ],
    "system": [_TEXT],
    "max_tokens": None,
    "stop_sequences": None,
    "tools": [_MESSAGES_TOOL],
    "tool_choice": {
        "type": None,
        "name": None,
        "disable_parallel_tool_use": None,
    },
    "chat_template_kwargs": None,
    "metadata": None,
    "user_profile_id": None,
    "workspace_id": None,
    "cache_control": None,
    "output_format": None,
    "thinking": {
        "type": None,
        "budget_tokens": None,
        # An SDK sends it to a model it knows by name.
        "block_binding": Ignored(
            "no thinking block is checked against the conversation", ({},)
        ),
        "display": Refused(
            _SHOWS_THINKING,
            ("omitted",),
            ("summarized",),
            compatibility.DISPLAY,
            ("updates", "titles"),
        ),
    },
    "output_config": {
        "effort": None,
        "format": {"type": None, "schema": None},
        "task_budget": Refused("max_tokens is the limit here"),
    },
    "billing_policy": Refused(_NOT_HOSTED),
    "compaction": Refused("this server never shortens the input"),
    "container": Refused(_NOT_HOSTED),
    # The parser refuses an edit that shortens the input.
    "context_management": Ignored(
        "nothing is taken out, but the chat template may leave out the reasoning of "
        "earlier turns",
        ({}, {"edits": []}),
    ),
    "diagnostics": Refused(_NO_STATE),
    "fallback_credit_token": Refused(_NOT_HOSTED),
    "fallbacks": Refused(
        "this server serves one model", ([],), case=compatibility.FALLBACKS, drops=list
    ),
    "inference_geo": Refused("the server runs where it was started"),
    "mcp_servers": Refused(_NOT_HOSTED, ([],)),
    "resumption": Refused(_NO_STATE, ({"type": "disabled"},)),
    "server_timeout_minutes": Refused("max_tokens is the limit here"),
    "service_tier": Refused(
        _ONE_TIER, ("auto", "standard_only"), case=compatibility.TIER, drops=str
    ),
    "speed": Refused(_ONE_TIER, ("standard",), case=compatibility.TIER, drops=str),
    "thread": Refused(f"{_NO_STATE}, send all messages"),
}


# The value with which a field that one endpoint reads asks another for nothing.
_USUAL: dict[str, tuple] = {"parallel_tool_calls": (True,)}
_LIMIT_NAMES = ("max_tokens", "max_completion_tokens", "max_output_tokens")
_BUDGET_NAMES = ("max_reasoning_tokens", "thinking_token_budget")
# What an endpoint has in place of a field of another one.
_CALLED: tuple[tuple[Table, dict[str, str]], ...] = (
    (
        CHAT,
        {
            **dict.fromkeys(_LIMIT_NAMES, "max_completion_tokens"),
            "stop_sequences": "stop",
            "output_config": "reasoning_effort",
            "output_format": "response_format",
        },
    ),
    (
        COMPLETIONS,
        {**dict.fromkeys(_LIMIT_NAMES, "max_tokens"), "stop_sequences": "stop"},
    ),
    (
        MESSAGES,
        {
            **dict.fromkeys(_LIMIT_NAMES, "max_tokens"),
            **dict.fromkeys(_BUDGET_NAMES, "thinking.budget_tokens"),
            "stop": "stop_sequences",
            "instructions": "system",
            "enable_thinking": "thinking.type",
            "reasoning_effort": "output_config.effort",
            "reasoning": "output_config.effort",
            "response_format": "output_config.format",
            "parallel_tool_calls": "tool_choice.disable_parallel_tool_use",
        },
    ),
    (
        RESPONSES,
        {
            **dict.fromkeys(_LIMIT_NAMES, "max_output_tokens"),
            "system": "instructions",
            "thinking": "reasoning.effort",
            "output_config": "reasoning.effort",
            "output_format": "text.format",
            "response_format": "text.format",
            "verbosity": "text.verbosity",
        },
    ),
)


def _add_the_fields_of_other_endpoints() -> None:
    """Accepted, since a client may send the fields of several servers, and named
    in the log with what this endpoint has instead."""
    rules = {name: rule for table, _ in _CALLED for name, rule in table.items()}
    for table, called in _CALLED:
        for name in sorted(rules.keys() - table.keys()):
            why = "this endpoint does not have it"
            if name in called:
                why = f"this endpoint calls it {called[name]}"
            rule = rules[name]
            # An empty list asks for nothing.
            usual = _USUAL.get(name, ([],))
            fine = rule.fine if isinstance(rule, _Unserved) else usual
            table[name] = Ignored(why, fine)


_add_the_fields_of_other_endpoints()


def _table_of(item: dict, rule: list) -> Table:
    kind = item.get("type")
    if len(rule) > 1 and isinstance(kind, str):
        return rule[1].get(kind, rule[0])
    return rule[0]


def refuse_unserved(
    body: dict, table: Table, adjusts: frozenset[str] = frozenset(), prefix: str = ""
) -> dict[str, str]:
    """The 400 for the first field of `body` that asks for something the server
    cannot do. Returns the ones that it leaves out instead, since their case is in
    `adjusts`; `prefix` is where the object stands in the request."""
    left_out: dict[str, str] = {}
    for name, value in body.items():
        rule = table.get(name)
        if rule is None or value is None or isinstance(rule, Ignored):
            continue
        path = f"{prefix}{name}"
        if isinstance(rule, Refused):
            if rule.passes(value) or rule.ignores(value):
                continue
            may_drop = rule.may_drop(value)
            if may_drop and rule.case in adjusts:
                left_out[path] = "ignored"
            else:
                shown = "" if isinstance(value, (dict, list)) else f": {_shown(value)}"
                lifted = ""
                if may_drop:
                    lifted = compatibility.way_out(rule.case, "ignores it")
                    lifted = f"; leave it out, or {lifted}"
                raise ApiError(
                    f"{path}{shown} is not supported: {rule.why}{lifted}",
                    param=field_of(path),
                    code="unsupported",
                )
        elif isinstance(rule, list):
            # The parser refuses what is no list of objects, in its own words.
            for i, item in enumerate(value if isinstance(value, list) else ()):
                if isinstance(item, dict):
                    left_out |= refuse_unserved(
                        item, _table_of(item, rule), adjusts, f"{path}[{i}]."
                    )
        elif isinstance(value, dict):
            left_out |= refuse_unserved(value, rule, adjusts, f"{path}.")
        elif "*" not in rule:
            raise ApiError(f"{path} must be a JSON object", param=field_of(path))
    return left_out


def _shown(value: Any) -> str:
    if isinstance(value, str) and len(value) > MAX_NAME:
        value = f"{value[:MAX_NAME]}..."
    # As JSON, a line break stays in the line.
    return json.dumps(value)


def ignored_fields(
    body: dict, table: Table, prefix: str = ""
) -> Iterator[tuple[str, str]]:
    """Each field of a served request that the answer leaves out of account, and
    why."""
    for name, value in body.items():
        path = f"{prefix}{name}"
        if name not in table:
            if "*" not in table:
                yield path, _UNKNOWN
            continue
        rule = table[name]
        if isinstance(rule, _Unserved):
            if value is not None and rule.ignores(value):
                yield path, rule.why
        elif isinstance(rule, list):
            for item in value if isinstance(value, list) else ():
                if isinstance(item, dict):
                    yield from (
                        (f"{path}[]{r.of}", r.why)
                        for r in rule[1:]
                        if isinstance(r, Ignored) and r.ignores(item)
                    )
                    yield from ignored_fields(item, _table_of(item, rule), f"{path}[].")
        elif isinstance(rule, dict) and isinstance(value, dict):
            yield from ignored_fields(value, rule, f"{path}.")


class IgnoredFields:
    """Names each ignored field once per run in the log. A client can make up
    the unknown ones, so their number and length are bounded."""

    def __init__(self):
        self._seen: set[tuple[str, str]] = set()
        self._unknown = 0
        self._lock = threading.Lock()

    def note(self, endpoint: str, body: dict, table: Table) -> None:
        for name, why in ignored_fields(body, table):
            shown = _shown(name)
            is_unknown = why == _UNKNOWN
            with self._lock:
                if (shown, why) in self._seen:
                    continue
                if is_unknown and self._unknown >= MAX_UNKNOWN:
                    continue
                self._seen.add((shown, why))
                self._unknown += is_unknown
                last = is_unknown and self._unknown == MAX_UNKNOWN
            logger.warning("%s: request field %s is ignored: %s", endpoint, shown, why)
            if last:
                logger.warning(
                    "%d unknown request fields so far: the log names no more of them",
                    MAX_UNKNOWN,
                )

    def note_unread_images(self, endpoint: str, why: str) -> None:
        """Says once per run that notes stand for the images of tool results."""
        with self._lock:
            if ("images", why) in self._seen:
                return
            self._seen.add(("images", why))
        logger.warning(
            "%s: the model gets a note in place of an image in a tool result: %s",
            endpoint,
            why,
        )

    def note_replaced(self, endpoint: str, names: tuple[str, ...]) -> None:
        """Says once per run and field that U+FFFD stands for half of a character."""
        for name in names:
            with self._lock:
                if (name, "replaced") in self._seen:
                    continue
                self._seen.add((name, "replaced"))
            logger.warning(
                "%s: %s holds half of a character, as a text cut inside an emoji "
                "does: the model reads U+FFFD in its place",
                endpoint,
                name,
            )

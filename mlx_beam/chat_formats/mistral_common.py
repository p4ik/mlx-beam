"""mistral-common renders the prompt of a checkpoint that ships `tekken.json`
instead of a chat template: what its validator and its vocabulary ask for."""

from __future__ import annotations

import hashlib
import importlib
import random
import re
import string

from mlx_beam.chat_formats.prompt_format import PromptFormat


def _request_fields() -> frozenset[str]:
    """Every argument goes into a request object of the library, where only the
    effort is a variable of the prompt."""
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    # `seed` is its other name for `random_seed`.
    names = {*ChatCompletionRequest.model_fields, "seed"}
    return frozenset(names - {"reasoning_effort"})


FORMAT = PromptFormat(
    name="mistral-common",
    has_nine_character_ids=True,
    # Its validator refuses the whole conversation for another one.
    tool_names=re.compile(r"[a-zA-Z0-9_-]{1,64}"),
    renders_ids=True,
    finds_parser_in_vocabulary=True,
    own_arguments=_request_fields,
)

# What mistral-common's tool-call marker is called in every tekken
# vocabulary; its presence is what makes the checkpoint tool-capable.
TOOL_CALL_START = "[TOOL_CALLS]"

# The tool-call id mistral-common's validators take, in every tokenizer
# version that checks one (v3 to v11; v13 on want a non-empty id only).
TOOL_CALL_ID = re.compile(r"^[a-zA-Z0-9]{9}$")
_BASE62 = string.digits + string.ascii_uppercase + string.ascii_lowercase


def image_encoder(renderer):
    """What mistral-common turns an image into tokens and pixels with;
    AttributeError when the renderer has none."""
    return renderer.tokenizer.instruct_tokenizer.image_encoder


def image_config(renderer) -> object:
    """The settings mistral-common prepares images with; AttributeError when
    the renderer has none."""
    return image_encoder(renderer).image_config


def install_tool_parser(tokenizer) -> str | None:
    """mistral-common renders tool calls and the model answers with
    `[TOOL_CALLS]`; the parser for that is mlx-lm's `mistral` one, chosen
    from the vocabulary because there is no template to read it from. The
    marker's id comes from the vocabulary too: mistral-common encodes the
    marker's text as plain words. Returns the parser's name, or None when
    the vocabulary has no marker (the model was not trained for tools)."""
    if tokenizer.tool_parser_type is not None:
        return tokenizer.tool_parser_type
    marker = tokenizer.convert_tokens_to_ids(TOOL_CALL_START)
    if marker is None or marker == tokenizer.unk_token_id:
        return None
    module = importlib.import_module("mlx_beam._vendor.mlx_lm.tool_parsers.mistral")
    # The same fields mlx-lm's loader fills when a template names the parser.
    tokenizer._tool_parser = module.parse_tool_call
    tokenizer._tool_call_start = module.tool_call_start
    tokenizer._tool_call_end = module.tool_call_end
    tokenizer._tool_call_start_tokens = (int(marker),)
    tokenizer._tool_call_end_tokens = ()
    tokenizer._tool_parser_type = "mistral"
    return "mistral"


def use_think_marks(tokenizer) -> None:
    """For a renderer that takes an effort level, or whose default system prompt asks
    for thinking: the model thinks then, between the pair of marks that the vocabulary
    has. The pair alone proves nothing."""
    if tokenizer.think_start is not None:
        tokenizer._has_thinking = True
        # As the library writes it: no line break stands beside a mark.
        tokenizer._think_close_tokens = tuple(tokenizer.think_end_tokens)


def mistral_tool_call_id() -> str:
    """A fresh tool-call id in the form mistral-common's validators take."""
    return "".join(random.choices(_BASE62, k=9))


def mistral_tool_call_ids(messages: list[dict]) -> None:
    """Rewrite, in place, the tool-call ids mistral-common's validator would
    refuse into the nine-character form. Per turn - an assistant message's
    calls and the tool results up to the next assistant message - a call's
    valid id stays and every other non-empty id gets a substitute: a call's
    in another form, and a result's that answers no call of the turn,
    whatever its form (as sent, it could name the substitute of a call it
    never answered); the same one for a call and its result. None and ""
    stay for mistral-common to report. Per turn, since that is where the
    validator checks for duplicates, and so a later turn never changes an
    earlier one. Run once per request, when the prompt renders: a second
    run would give a result that answers no call a new substitute."""
    turn: list[dict] = []
    for m in messages:
        if m.get("role") == "assistant" and turn:
            _map_turn(turn)
            turn = []
        turn.append(m)
    _map_turn(turn)


def _needs_mapping(value) -> bool:
    return isinstance(value, str) and bool(value) and not TOOL_CALL_ID.match(value)


def _digest_id(original: str) -> str:
    # Base62 of SHA-256, most significant digit first, cut to nine.
    n = int.from_bytes(hashlib.sha256(original.encode()).digest(), "big")
    digits = ""
    while n:
        n, r = divmod(n, 62)
        digits = _BASE62[r] + digits
    return digits[:9]


def _map_turn(turn: list[dict]) -> None:
    calls = [
        c
        for m in turn
        if m.get("role") == "assistant"
        for c in m.get("tool_calls") or ()
    ]
    results = [m for m in turn if m.get("role") == "tool"]
    # String ids only: anything else is left for the validator to refuse.
    sent = {c["id"] for c in calls if isinstance(c.get("id"), str)}
    taken = {
        c["id"]
        for c in calls
        if isinstance(c.get("id"), str) and TOOL_CALL_ID.match(c["id"])
    }
    mapped: dict[str, str] = {}

    def substitute(original: str) -> str:
        if original not in mapped:
            candidate, n = _digest_id(original), 0
            # An id another call of the turn holds would pair a result with
            # a call it never answered (the client's pairing is what counts).
            while candidate in taken:
                n += 1
                candidate = _digest_id(f"{n}:{original}")
            taken.add(candidate)
            mapped[original] = candidate
        return mapped[original]

    for c in calls:
        if _needs_mapping(c.get("id")):
            c["id"] = substitute(c["id"])
    for m in results:
        rid = m.get("tool_call_id")
        # A result answering no call of the turn is mapped whatever its form.
        if _needs_mapping(rid) or (isinstance(rid, str) and rid and rid not in sent):
            m["tool_call_id"] = substitute(rid)

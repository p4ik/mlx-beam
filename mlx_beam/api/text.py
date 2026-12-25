"""From token events to text, reasoning and tool calls.

One ``TextAssembler`` per response: it detokenizes, runs the tokenizer's
text state machine (think and tool-call markers are stripped and routed) and
hands back deltas the chat, completions and responses formats all consume.
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import uuid
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from mlx_beam import renderer
from mlx_beam.api import repair
from mlx_beam.api.characters import encode_text
from mlx_beam.api.text_state_machine import TextStateMachine
from mlx_beam.chat_formats.mistral_common import mistral_tool_call_id
from mlx_beam.engine.request import TokenEvent
from mlx_beam.tool_schema import (
    STRING_QUOTES,
    declared_names,
    schema_for,
    with_resolved_references,
)

logger = logging.getLogger(__name__)


@dataclass
class TextDelta:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    # "stop", "length" or "tool_calls" on the last delta, else None.
    finish_reason: str | None = None
    # Held text released as several automaton steps: each step's part in the
    # order written (the fields above join them); empty for a single step.
    steps: list[TextDelta] = field(default_factory=list)
    # The text begins a message of the model's behind one of the same kind.
    opens: bool = False

    def empty(self) -> bool:
        return not (self.content or self.reasoning or self.tool_calls)

    def add(self, part: TextDelta, ordered: bool) -> None:
        """`part`'s text and calls joined in; `ordered`: kept as a step too."""
        self.content += part.content
        self.reasoning += part.reasoning
        self.tool_calls += part.tool_calls
        self.opens |= part.opens
        if ordered and not part.empty():
            self.steps.append(part)


def route_label(tokenizer, label: str, opener: str = "") -> str:
    """Where the text after a label goes: reasoning, normal (the answer) or
    tool. Behind a label that names nothing all is reasoning. A label that
    names the channel (Harmony) is the reasoning's or the answer's, and a
    tool call's when it has a recipient - also when the recipient comes
    first, behind its own opener, and not when it is one of the family's
    readers (`user`). A label that names the recipient (Muse) is the
    reasoning's, a reader's for the answer, or a tool's."""
    markers = tokenizer.think_markers
    label = label.strip()
    if markers.label_names == "channel":
        to = markers.recipient_opener.strip()
        if opener.strip() != to:
            channel, _, recipient = label.partition(to)
            names = "|".join(r for r in markers.readers if r)
            if re.match(rf"\s*({names})(\s|<\||$)", recipient):
                label = channel
        if to in label or label.startswith(markers.tool_namespace):
            return "tool"
        if opener.strip() == to:
            recipient, _, channel = label.partition(markers.start)
            channel = channel.strip()
            is_answer = channel.startswith(markers.answer_label)
            if recipient.strip() not in markers.readers and not is_answer:
                return "tool"
            label = channel
        return "reasoning" if label.startswith(markers.reasoning_label) else "normal"
    if markers.label_names == "recipient":
        if label == markers.reasoning_label:
            return "reasoning"
        return "normal" if label in markers.readers else "tool"
    return "reasoning"


def _without_start_of(marker: str, text: str) -> str:
    """`text` without the part of `marker` it ends in."""
    for size in range(len(marker) - 1, 0, -1):
        if text.endswith(marker[:size]):
            return text[:-size]
    return text


def initial_state(tokenizer, prompt_tokens: list[int]) -> tuple[str, str]:
    """A prompt that ends inside an open think block continues as reasoning -
    or inside the opener's label, when the label's end is still to come;
    the second value is that open marker as the prompt carries it. A label
    already complete is routed: a prompt ending in the answer's opener starts
    in the answer."""
    if getattr(tokenizer, "has_thinking", False):
        start = tokenizer.rfind_think_start(prompt_tokens)
        if start > tokenizer.rfind_think_end(prompt_tokens):
            opened = tokenizer.decode(prompt_tokens[start:])
            label_end = tokenizer.think_markers.label_end
            if label_end and label_end not in opened:
                return "label", opened
            if label_end:
                label = opened[len(tokenizer.think_start) :].split(label_end, 1)[0]
                if route_label(tokenizer, label) != "reasoning":
                    return "normal", ""
            return "reasoning", opened
    if tokenizer.think_markers.frame:
        # The generation prompt of these families ends with the message's
        # frame: what comes first is the recipient or the channel, not text.
        return "frame", ""
    return "normal", ""


def marker_stand_ins(tokenizer) -> dict[str, str]:
    """Each marker's text in `marker_tokens` and the lone surrogate written for
    its control token alone, which no UTF-8 decoding gives."""
    texts = sorted(set((getattr(tokenizer, "marker_tokens", None) or {}).values()))
    return {text: chr(0xDC80 + i) for i, text in enumerate(texts)}


# With marker stand-ins, a client's stop strings are matched on the text as
# written (TextAssembler); a match reaches the automaton as this character.
STOPPED = "\udcff"


def stop_sequence_ids(
    tokenizer, stop_words: list[str] | None, param: str = "stop"
) -> list[tuple]:
    """EOS ids plus the encoded stop words, for the engine's stop matcher.
    `param`: the field the client sent them in."""
    seqs = [(t,) for t in tokenizer.eos_token_ids]
    for w in stop_words or []:
        ids = tuple(encode_text(tokenizer, w, param, add_special_tokens=False))
        if ids:
            seqs.append(ids)
    return seqs


def xtc_special_ids(tokenizer) -> tuple[int, ...]:
    """Ids XTC must not cut: eos and the newline (mlx-lm's server does the same)."""
    ids = list(tokenizer.eos_token_ids)
    ids += list(tokenizer.encode("\n", add_special_tokens=False))
    return tuple(dict.fromkeys(ids))


# A SentencePiece byte token names its byte in hex (`<0xE2>`); the
# vendored SPM detokenizer reads it the same way.
_SPM_BYTE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def token_bytes(tokenizer, token_id: int, text: str) -> list[int]:
    """The token's bytes: the tokenizer's own where the detokenizer reads
    them (tekken); else the raw ones for a byte-level token (a piece of a
    character decodes to U+FFFD, whose bytes are not the token's) - the
    hex of a SentencePiece byte token, the byte alphabet of a BPE one -
    the text's otherwise."""
    byte_piece = getattr(getattr(tokenizer, "_detokenizer", None), "byte_piece", None)
    if byte_piece is not None:
        # A list: `bytes` does not go through json.dumps.
        return list(byte_piece(token_id))
    if "\ufffd" in text and hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            from mlx_beam._vendor.mlx_lm.tokenizer_utils import _byte_decoder

            (piece,) = tokenizer.convert_ids_to_tokens([token_id])
            spm = _SPM_BYTE.match(piece)
            if spm:
                return [int(spm.group(1), 16)]
            decoder = _byte_decoder()
            return [decoder[c] for c in piece]
        except (KeyError, ValueError, TypeError):
            pass
    return list(text.encode())


def logprob_entry(tokenizer, event: TokenEvent) -> dict:
    """One OpenAI logprobs item: the token's text, bytes and its alternatives."""

    def item(token_id: int, logprob: float) -> dict:
        text = tokenizer.decode([token_id])
        return {
            "token": text,
            "logprob": logprob,
            "bytes": token_bytes(tokenizer, token_id, text),
        }

    out = item(event.token, event.logprob)
    if event.top_logprobs is not None:
        out["top_logprobs"] = [item(t, lp) for t, lp in event.top_logprobs]
    return out


def make_state_machine(tokenizer, stop_words, tools: bool = True) -> TextStateMachine:
    """Think and tool markers switch state; a stop word ends the stream.

    The engine matches stop words on token ids, which misses a word whose
    tokenization differs in context; the text match catches those and the
    stream ends (state None) instead of merely hiding the word. With
    ``tools`` off the tool markers are ordinary text."""
    transitions: dict = {}
    thinking = getattr(tokenizer, "has_thinking", False)
    markers = tokenizer.think_markers
    label_end = markers.label_end
    via_label = markers.calls_via_label
    # A family whose opener is plain text (` to=`) gets a `frame` state:
    # entered by the marker that begins a message, left by the first
    # structural marker after it. The textual opener counts there only -
    # in the answer, `send(msg, to=addr)` is text.
    frame = markers.frame
    if thinking and label_end:
        # A labelled opener (Gemma 4's channel, Harmony's channel, Muse's
        # recipient): the label runs to its end and is part of the marker,
        # whatever tokens it comes as. The assembler finds that end itself
        # - the automaton reports one text per segment and only the state
        # after it, so an end it matched could not be told apart from the
        # reasoning text behind it - and routes by what the label says.
        for opener in markers.openers:
            textual = opener == markers.recipient_opener
            if frame:
                transitions.setdefault("frame", []).append((opener, "label"))
                if textual and opener != opener.lstrip():
                    # The detokenizer drops the space a sequence starts
                    # with: at the frame, ` to=` arrives as `to=`.
                    transitions["frame"].append((opener.lstrip(), "label"))
            if not (frame and textual):
                transitions.setdefault("normal", []).append((opener, "label"))
        transitions["label"] = [(tokenizer.think_end, "normal")]
        transitions["reasoning"] = [(tokenizer.think_end, "normal")]
        structural = getattr(tokenizer, "structural_markers", None) or ()
        if (
            markers.start != markers.recipient_opener
            and tokenizer.think_end not in structural
        ):
            # A stray end marker in the answer (a channel the budget left
            # without its opener) is cut like a structural marker, never shown.
            transitions.setdefault("normal", []).append((tokenizer.think_end, "normal"))
    elif thinking:
        transitions.setdefault("normal", []).append(
            (tokenizer.think_start, "reasoning")
        )
        transitions["reasoning"] = [(tokenizer.think_end, "normal")]
        if tokenizer.think_end not in (
            getattr(tokenizer, "structural_markers", None) or ()
        ):
            # An end marker outside a block (after a tool call that ended
            # the block, or without an opener) is cut like a stray marker.
            transitions["normal"].append((tokenizer.think_end, "normal"))
    if tools and getattr(tokenizer, "has_tool_calling", False):
        if not via_label:
            transitions.setdefault("normal", []).append(
                (tokenizer.tool_call_start, "tool")
            )
            if thinking and getattr(tokenizer, "calls_end_reasoning", True):
                # Qwen4 reads a call inside the block as reasoning (False).
                transitions["reasoning"].append((tokenizer.tool_call_start, "tool"))
            if thinking and label_end:
                # A call ends the block from the label too (Gemma 4's channel):
                # true while every family whose label the budget reads calls
                # through the label.
                transitions["label"].append((tokenizer.tool_call_start, "tool"))
        transitions["tool"] = (
            [(tokenizer.tool_call_end, "normal")] if tokenizer.tool_call_end else []
        )
        if via_label and thinking:
            # The call is a message: its end ends a call the model left open.
            transitions["tool"].append((tokenizer.think_end, "normal"))
    for w in getattr(tokenizer, "structural_markers", None) or ():
        if frame and w == frame:
            transitions.setdefault("normal", []).append((w, "frame"))
            transitions.setdefault("frame", []).append((w, "frame"))
        else:
            transitions.setdefault("normal", []).append((w, "normal"))
            if frame:
                transitions.setdefault("frame", []).append((w, "normal"))
    stand_in = marker_stand_ins(tokenizer)
    if stand_in:
        transitions = {
            state: [(stand_in.get(w, w), to) for w, to in edges]
            for state, edges in transitions.items()
        }
        stop_words = [STOPPED] if stop_words else []
    for state in set(transitions) | {"normal"}:
        for w in stop_words or []:
            transitions.setdefault(state, []).append((w, None))
    return TextStateMachine(transitions or None)


# Tool-call dialects whose call text is JSON throughout (what the text
# repair may mend), some with quotes of their own; the XML-like and
# Python-literal dialects keep their values outside JSON quotes.
JSON_DIALECTS = frozenset(
    {"json_tools", "mistral", "harmony", "gemma4", "function_gemma", "kimi_k3"}
)
# TypeError: a set or bytes literal; KeyError: no arguments; OverflowError: an
# infinite number read as an integer; RecursionError: JSON nested too deep.
_UNREADABLE = (ValueError, TypeError, KeyError, OverflowError, RecursionError)

# The id of a call with its place in the answer: `functions.f:0` of Kimi K2.
_COUNTED = re.compile(r"(.*:)\d+", re.DOTALL)


class ToolCallParser:
    """Turns the model's tool-call text into OpenAI tool_call objects.

    What does not parse is handed back as text, markers and all: the client
    sees what the model said instead of a call that never existed. A text
    that holds several calls without an end marker (Mistral) is cut at the
    longest prefix that parses, so the calls before a cut are kept."""

    def __init__(
        self,
        tool_parser,
        tools,
        streaming: bool,
        start="",
        end="",
        dialect=None,
        nine_character_ids=False,
        label_end=None,
    ):
        self._parser = tool_parser
        self._tools = with_resolved_references(tools)
        self._streaming = streaming
        self._start = start or ""
        self._end = end or ""
        self._idx = 0
        self._ids: set[str] = set()
        # The text repair mends JSON; a dialect whose call text is XML or
        # Python (values not in JSON quotes) would have its values changed
        # by it, so the rung runs for the JSON dialects only.
        self._json = dialect in JSON_DIALECTS
        self._quote = STRING_QUOTES.get(dialect, '"')
        # On the mistral-common renderer a fresh id takes the form its
        # validator accepts on the next turn.
        self._nine_character_ids = nine_character_ids
        # What stands between the head of a label family's call and its body.
        self._label_end = label_end

    def __call__(self, blocks: Iterable[tuple]) -> tuple[list[dict], list[str]]:
        """``blocks`` are (text, closed) pairs, with the opener the model
        wrote and the end marker to hand back when they are not the parser's
        own; an unclosed block was cut off and gets no end marker back."""
        calls: list[dict] = []
        unparsed: list[str] = []
        for block in blocks:
            text, closed = block[0], block[1]
            opener = block[2] if len(block) > 2 else None
            end = block[3] if len(block) > 3 else self._end if closed else ""
            parsed = self._parse(text, closed)
            if parsed is None and self._start and not self._end:
                # Try the text up to each later start marker, longest first.
                # A marker inside a JSON string is never a cut: the prefix
                # ending inside the string does not parse.
                for pos in self._marker_positions(text):
                    head = self._parse(text[:pos], closed)
                    if head is not None:
                        calls.extend(head)
                        # From the marker of the next call on, which it holds.
                        unparsed.append(text[pos:] + end)
                        break
                else:
                    unparsed.append(self._raw(text, end, opener))
                repair.STATS["failed"] += 1
                continue
            if parsed is None:
                unparsed.append(self._raw(text, end, opener))
                repair.STATS["failed"] += 1
            else:
                calls.extend(parsed)
        repair.log_repairs(calls)
        return calls, unparsed

    def _marker_positions(self, text: str) -> list[int]:
        positions = []
        pos = text.find(self._start)
        while pos > 0:
            positions.append(pos)
            pos = text.find(self._start, pos + 1)
        return positions[::-1]

    def _raw(self, text: str, end: str, opener: str | None = None) -> str:
        # The block's own marker is what the automaton removed; markers
        # inside the text are the model's and stay where they are. A label
        # family hands back the opener the model used (`<|channel|>` or the
        # recipient's ` to=`), not the parser's default.
        start = opener if opener is not None else self._start
        return start + text + end

    def _read(self, text: str) -> list[dict]:
        parsed = self._parser(text, self._tools)
        return [dict(tc) for tc in (parsed if isinstance(parsed, list) else [parsed])]

    def _mended(self, text: str) -> str:
        """The text with its JSON mended; the head of a label family's call
        holds the tool's name and stays."""
        if not self._label_end:
            return repair.repair_json_text(text, self._quote)
        head, end, body = text.partition(self._label_end)
        return head + end + repair.repair_json_text(body, self._quote)

    def _parse(self, text: str, closed: bool = True) -> list[dict] | None:
        """The repair ladder: the parser's own reading, validated against
        the tool's schema; a reading of the mended text when the parser
        refused; the values coerced to the declared types when the schema
        objected. Every rung is validated again, what a rung did is the
        call's `repair_actions`, and a call no rung makes valid is None. A
        block the stream cut off (`closed` false) gets no mending: closing
        its open string and brackets would make a call with truncated
        values look valid."""
        if self._label_end and not closed:
            if not text.partition(self._label_end)[2].strip():
                # Harmony reads no body as no arguments: here the model had
                # not begun to write them.
                logger.warning("tool call cut before its arguments: %r", text[:200])
                return None
        actions: list[str] = []
        try:
            calls = self._read(text)
        except _UNREADABLE as e:
            mended = self._mended(text) if closed and self._json else text
            if mended == text:
                logger.warning("tool call not parseable (%s): %r", e, text[:200])
                return None
            try:
                calls = self._read(mended)
            except _UNREADABLE as e2:
                logger.warning("tool call not parseable (%s): %r", e2, text[:200])
                return None
            actions.append("json repaired")
        out, rungs, given = [], [], set()
        written = {i for tc in calls if isinstance(i := tc.get("id"), str)}
        for tc in calls:
            if "arguments" not in tc or "name" not in tc:
                return None
            args = tc["arguments"]
            own, coerced = list(actions), []
            if isinstance(args, str):
                # The wire format's own shape (arguments as a JSON string),
                # which Granite writes inside its block: decoded, not refused.
                try:
                    decoded = json.loads(args)
                except (ValueError, RecursionError):
                    decoded = None
                if isinstance(decoded, dict):
                    args = decoded
                    own.append("arguments decoded")
            schema = schema_for(self._tools, tc["name"])
            if schema is None and declared_names(self._tools):
                # A tool the request never declared: the model's text, not a
                # call the client could run.
                logger.warning("tool call to an undeclared tool %r", tc["name"])
                return None
            if schema is not None:
                problems = repair.validate(args, schema)
                if problems and isinstance(args, dict):
                    try:
                        args, coerced = repair.coerce(args, schema)
                    except (ValueError, RecursionError) as e:
                        # An integer of more digits than Python converts, or
                        # JSON nested deeper than it reads.
                        logger.warning(
                            "tool call not parseable (%s): %r", e, text[:200]
                        )
                        return None
                    own += coerced
                    problems = repair.validate(args, schema)
                if problems:
                    logger.warning(
                        "tool call %.*r fails its schema (%s): %r",
                        repair.MAX_NAME,
                        tc["name"],
                        "; ".join(problems),
                        text[:200],
                    )
                    return None
            tc_id = self._id_of(tc.pop("id", None), given, written)
            given.add(tc_id)
            try:
                tc["arguments"] = json.dumps(args, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as e:
                # A literal the parser evaluated (a set, bytes), a number (NaN,
                # infinity) JSON cannot carry, or a value nested too deep.
                logger.warning("tool call not parseable (%s): %r", e, text[:200])
                return None
            item = {"id": tc_id, "type": "function", "function": tc}
            if own:
                item["repair_actions"] = own
            out.append(item)
            rungs.append("coerced" if coerced else "repaired" if actions else "strict")
        self._ids |= given
        for rung in rungs:
            repair.STATS[rung] += 1
        if self._streaming:
            for item in out:
                item["index"] = self._idx
                self._idx += 1
        return out

    def _id_of(self, own, given: set[str], written: set[str]) -> str:
        """The id that the model wrote, where no call of this answer has it. Else the
        place of the call takes the place of its number, or it is one of the server's.
        `given` in this block, `written` in all of it: those stay as they are."""
        if isinstance(own, str) and own:
            if own not in self._ids and own not in given:
                return own
            if counted := _COUNTED.fullmatch(own):
                places = itertools.count(len(self._ids) + len(given))
                taken = (self._ids, given, written)
                ids = (f"{counted[1]}{place}" for place in places)
                return next(i for i in ids if not any(i in held for held in taken))
        if self._nine_character_ids:
            return mistral_tool_call_id()
        return f"call_{uuid.uuid4().hex[:24]}"


@dataclass
class _Part:
    """Text a stop string may begin: a token's, or a marker's (`stand_in`).
    `out` counts what of it is released."""

    text: str
    stand_in: str | None
    out: int = 0


@dataclass
class _Unit:
    """One automaton step: text, then one marker or stop match at most;
    `cut` is the marker a stop match left a part of."""

    segment: str
    cut: _Part | None = None


# Fates of text that is in the content or not once the label ends or the call
# is parsed; decided text has a bool.
_LABEL, _CALL = "label", "call"


# The text of a control token, which no ordinary token writes whole.
_CONTROL = re.compile(r"<\|[^<>|]+\|>")


def _dropped(fate: bool | str) -> bool | str:
    """The fate of text a step keeps out of the content: not in it, unless a
    call still holds it."""
    return False if fate is True else fate


class TextAssembler:
    def __init__(
        self,
        tokenizer,
        *,
        prompt_tokens: list[int],
        stop_words: list[str] | None = None,
        tools: list[dict] | None = None,
        streaming: bool = False,
        route_thinking: bool = True,
        tools_enabled: bool = True,
        lead: bool = True,
        raw: bool = False,
        message_break: str = "",
    ):
        self._tokenizer = tokenizer
        # The raw endpoint: every marker the automaton cuts goes back into
        # the text where it was, structural ones included.
        self._raw = raw
        self._detok = tokenizer.detokenizer
        # The automaton always runs, whatever the routing; routing off puts
        # the markers back into the text where they were cut.
        self._sm = make_state_machine(tokenizer, stop_words, tools=tools_enabled)
        stand_in = marker_stand_ins(tokenizer)
        markers = getattr(tokenizer, "marker_tokens", None) or {}
        self._stand_in = {token: stand_in[text] for token, text in markers.items()}
        self._marker_text = {char: text for text, char in stand_in.items()}
        # A stop string may begin, end or lie inside a marker's text: with
        # stand-ins it is matched apart, on the text as written.
        self._stops = None
        if stand_in and stop_words:
            stops = TextStateMachine({"text": [(w, None) for w in stop_words]})
            self._stops = stops.make_state("text")
        # What the stop match holds.
        self._unreleased: list[_Part] = []
        start, seeded = initial_state(tokenizer, prompt_tokens)
        self._state = self._sm.make_state(start)
        self._prev = self._state[0]
        # Whether the last event was a suppressed block's.
        self._suppressed = False
        self._route = route_thinking
        self._think_start = getattr(tokenizer, "think_start", None) or ""
        self._think_end = getattr(tokenizer, "think_end", None) or ""
        self._markers = markers = tokenizer.think_markers
        self._label_end = markers.label_end or ""
        # Behind the frame of a message: its text begins one of its own. With a
        # `message_break` that stands between two of a kind, else the delta says so.
        self._message_break = message_break
        self._frame = markers.frame if route_thinking and not raw else None
        self._behind_frame = False
        self._kinds_out: set[str] = set()
        # A family whose opener is plain text at the frame (` to=`): text
        # there shuts the opener's window, as the budget reads it.
        self._frame_window = bool(markers.start) and (
            markers.start == markers.recipient_opener
        )
        # The opener's label so far, until its line end shows up.
        self._label = seeded[len(self._think_start) :] if start == "label" else ""
        # A think block the template opened: with routing off the client
        # sees its opener once, up front - not for a raw prompt the client
        # wrote itself (completions), where the opener is already theirs.
        self._lead = seeded if lead and not route_thinking else ""
        # Routing off: the content holds an opener that no end marker closed
        # yet. A structural end marker ends the message and is never shown.
        self._opener_shown = False
        structural = getattr(tokenizer, "structural_markers", None) or ()
        self._stray_end = self._think_end not in structural
        # What the automaton cuts, but for a call's own start and end.
        self._cut = (*markers.openers, self._think_end, *structural)
        self._tool_text = ""
        # A family that calls through the label: whether an unended label is
        # in the content shows at its end. With routing off it is, unless the
        # call goes out as one: its text is held until then.
        via_label = markers.calls_via_label
        self._label_may_call = via_label and (tools_enabled or route_thinking)
        self._hold_label = via_label and tools_enabled and not route_thinking
        self._label_out = ""
        # The names of the tools where the label is a name, read as it is.
        by_name = tools_enabled and markers.label_names == "recipient"
        names = declared_names(tools) if by_name else ()
        self._tool_names = {name.strip() for name in names}
        # The label's opener as the model wrote it (Harmony's channel or
        # recipient), or the prompt, when the client gets the prompt's part:
        # a call that does not go out as one is handed back behind it.
        self._label_opener = (
            self._think_start if self._lead and start == "label" else ""
        )
        self._tool_opener: str | None = None
        # The markers that end a call in a label family, by their control token.
        ends = {
            self._think_end: getattr(tokenizer, "think_end_tokens", None),
            getattr(tokenizer, "tool_call_end", None): getattr(
                tokenizer, "tool_call_end_tokens", None
            ),
        }
        self._call_ends = {
            marker: ids[0]
            for marker, ids in ends.items()
            if via_label and marker and ids and len(ids) == 1
        }
        call_end = getattr(tokenizer, "tool_call_end_tokens", None) or ()
        self._call_end = call_end[0] if len(call_end) == 1 else None
        self._made_tool_call = False
        # The engine's stop matcher holds the eos ids and the stop words
        # alike; only an eos token is dropped unseen (feed).
        self._eos = set(getattr(tokenizer, "eos_token_ids", None) or ())
        # Tokens not booked yet, each with where its text lies in the stream,
        # and the fates of the stream's text from `_fates_from` on, each up to
        # its end; `_read` is the detokenizer's text so far, `_ahead` what it
        # holds back.
        self._spans: deque[tuple[TokenEvent, int, int]] = deque()
        self._fates: deque[list] = deque()
        self._fates_from = 0
        self._read = 0
        self._ahead = self._detok.held
        self._parse_tools = ToolCallParser(
            getattr(tokenizer, "tool_parser", None),
            tools,
            streaming,
            start=getattr(tokenizer, "tool_call_start", None),
            end=getattr(tokenizer, "tool_call_end", None),
            dialect=getattr(tokenizer, "tool_parser_type", None),
            nine_character_ids=renderer.prompt_format(tokenizer).has_nine_character_ids,
            label_end=markers.label_end if via_label else None,
        )
        self.tokens = 0
        # Events since the last chunk went out, each with whether text of its
        # own went to the content; the responder drains them for logprobs.
        self.pending_events: list[tuple[TokenEvent, bool]] = []
        # True once a text-level stop word ended the stream early, and
        # which word it was (the longest that fits the text's tail).
        self.stopped = False
        self.stopped_word: str | None = None
        self._stop_words = sorted(stop_words or [], key=len, reverse=True)
        self._tail = ""
        self._pieces: list = []
        # What the budget booked, summed over the events: the one count.
        self.reasoning_tokens = 0
        # From the engine's last event: which limit cut what.
        self.thinking_truncated = False
        self.response_truncated = False

    def feed(self, event: TokenEvent) -> TextDelta:
        """One token in, the text it releases out."""
        if self.stopped:
            return TextDelta()
        self.tokens += 1
        self.reasoning_tokens += event.reasoning_counted
        self.thinking_truncated |= event.thinking_truncated
        self.response_truncated |= event.response_truncated
        delta = TextDelta()

        # An eos is no text or marker. A stop word's last token is read, else its held
        # start comes out as text; what stays held at the end is what the model said.
        stop = event.finish_reason == "stop"
        unread = stop and event.token in self._eos
        if not unread:
            self._detok.add_token(event.token)
        if stop or event.finish_reason == "length":
            self._detok.finalize()
        written = self._detok.last_segment
        self._locate(event, written)
        self._tail = self._tail[-self._tail_len() :] + written
        end = event.finish_reason is not None
        units = self._units(event, written, end, unread)
        ordered = len(units) > 1
        for i, unit in enumerate(units):
            part = self._assemble(event, unit, i == len(units) - 1)
            delta.add(self._opened(part), ordered)
            self._behind_frame |= (self._frame, "marker") in (
                piece[:2] for piece in self._pieces
            )

        if self.stopped or end:
            # A label the stream ended in is the model's text, as written.
            label = TextDelta(content=self._flush_label())
            delta.add(self._opened(label), ordered)
            if self._prev == "tool" and self._tool_text:
                # A call still open when the stream ended was cut, unless its
                # own end marker is the eos, which is never text (gpt-oss).
                part = TextDelta()
                by_marker = unread and event.token == self._call_end
                is_whole = by_marker and not self.stopped
                self._end_call(part, closed=is_whole, end="")
                delta.add(self._opened(part), ordered)
            delta.finish_reason = "stop" if self.stopped else event.finish_reason
            if delta.finish_reason == "stop" and self._made_tool_call:
                # Only calls that really parsed make this a tool-call turn; a
                # cut-off one keeps the engine's reason and its text.
                delta.finish_reason = "tool_calls"
        self._book(last=self.stopped or end)
        self._suppressed = event.suppressed
        return delta

    def _opened(self, part: TextDelta) -> TextDelta:
        """`part`, told apart from an earlier message's text of its kind."""
        for kind in ("reasoning", "content"):
            text = getattr(part, kind)
            if not text:
                continue
            if self._behind_frame and kind in self._kinds_out:
                if self._message_break:
                    setattr(part, kind, self._message_break + text)
                else:
                    part.opens = True
            self._behind_frame = False
            self._kinds_out.add(kind)
        return part

    def _assemble(self, event: TokenEvent, unit: _Unit, last: bool) -> TextDelta:
        """One step of the automaton over `unit`: its text routed by the
        state it was written in."""
        delta = TextDelta()
        segment = unit.segment
        if unit.cut is not None and self._shows(unit.cut.stand_in):
            # The client sees this marker as text: what the stop string
            # left of it is text too.
            segment = segment[:-1] + unit.cut.text[: unit.cut.out] + STOPPED
        current = self._step(segment)
        if current is None:
            # The output ends where the stop string begins, as a stream that
            # ends there.
            current = self._cut_at_stop()
            self.stopped = True
        elif last and event.finish_reason in ("stop", "length"):
            # Text held as a marker's start is text the model wrote.
            current = self._flush()
        before, markers, after = self._split()
        clean = before + after

        # The fates of the step's text: before its first marker, of the
        # markers, and behind them (all of it without one) by length.
        # A stop string that ends the output at the opener leaves no block to hide.
        hidden = (
            event.suppressed and self._route and (self._suppressed or not self.stopped)
        )
        returned = ""
        opens_label = bool(markers) and current == "label" and self._prev != "label"
        # What comes before a block's opener is the answer's, hidden or not.
        opens_block = current == "reasoning" and self._prev not in (
            "reasoning",
            "label",
        )
        answer_before = opens_label or (bool(markers) and opens_block)
        if markers:
            fate = answer_before or self._fate(self._prev)
            self._decide(
                len(before), _dropped(fate) if hidden and not answer_before else fate
            )
        marker_fate = self._markers_shown(markers, current)
        rest_fates = [(len(after if markers else clean), self._fate(current))]
        if current == "label":
            # The label is the opener's, not text (routing off shows it);
            # text held back before the opener is the old state's.
            held = before if opens_label else ""
            text = after if opens_label else clean
            if held and self._prev == "frame" and self._frame_window:
                # Text stood between the frame and the opener: there the
                # opener is none, it and the recipient are the answer's.
                self._state = self._enter("normal")
                current = "normal"
                self._label = ""
                delta.content = held + markers[-1] + text
                marker_fate = True
                rest_fates = [(len(text), True)]
            else:
                opened = ""
                if self._prev != "label":
                    self._label = ""
                    opened = self._label_opener = self._written_opener(markers[-1])
                shown = ""
                if not self._route:
                    # With routing off the block goes out as the model wrote
                    # it, label and opener included - unless the label turns
                    # out a tool call, which is parsed, not shown.
                    lead = self._take_lead() if text else ""
                    shown = (lead or opened) + text
                    self._opener_shown |= bool(lead or opened)
                delta.content = held + shown
                if opens_label:
                    marker_fate = self._fate("label")
                label = self._label
                rest = self._after_label(text)
                if rest is not None:
                    # The label's end may arrive in one segment with the
                    # label, or with the first text behind it: that text
                    # goes where the label says - reasoning, the answer, or
                    # a tool call (the header stays with the call's text
                    # for the parser).
                    label = (label + text).split(self._label_end, 1)[0]
                    target = self._target(label)
                    named = _CALL if target == "tool" else not self._route
                    if target == "tool" and "tool" not in self._state[2]:
                        # Tools off: the message as the model wrote it.
                        target, named = "normal", True
                        if not shown:
                            delta.content += self._label_opener
                            delta.content += label + self._label_end
                    self._state = self._enter(target)
                    current = target
                    self._resolve(_LABEL, named)
                    if opens_label:
                        marker_fate = named
                    rest_fates = [
                        (len(text) - len(rest), named),
                        (len(rest), self._fate(target)),
                    ]
                    if target == "reasoning":
                        if self._route:
                            delta.reasoning = rest
                    elif target == "tool":
                        self._tool_text = label + self._label_end + rest
                        self._tool_opener = self._label_opener
                        own = ("", self._think_start.strip())
                        if self._tool_opener.strip() not in own:
                            # Harmony's recipient in the channel's place: the
                            # parser reads the tool behind it.
                            self._tool_text = self._tool_opener + self._tool_text
                            self._tool_opener = ""
                        if shown:
                            delta.content = delta.content[: -len(shown)]
                    elif not shown:  # the label opened the answer; with
                        delta.content += rest  # routing off `text` holds it
                if self._hold_label:
                    if rest is None:
                        self._label_out += delta.content[len(held) :]
                        delta.content = held
                    else:
                        if target != "tool":
                            delta.content = (
                                held + self._label_out + delta.content[len(held) :]
                            )
                        self._label_out = ""
        elif current == "reasoning":
            entered = self._prev not in ("reasoning", "label")
            head = before if entered and markers else ""
            body = after if entered and markers else clean
            if self._route:
                delta.content = head
                delta.reasoning = body
            else:
                opened = self._think_start if self._prev != "reasoning" else ""
                if head or body:
                    # The prompt's opener goes out with text, not with a
                    # token held as the possible start of a call.
                    opened = self._take_lead() or opened
                delta.content = head + opened + body
                self._opener_shown |= bool(opened)
        elif current == "tool":
            if self._prev != "tool" and markers:
                # What the opener released was written before it: the
                # block's when a think block ended in the call.
                if self._prev == "reasoning" and self._route:
                    delta.reasoning = before
                elif not (self._prev == "label" and self._route):
                    # A routed label is no text; held text goes out behind
                    # the opener the prompt wrote.
                    opened = self._take_lead() if before else ""
                    delta.content = opened + before
                    self._opener_shown |= bool(opened)
                # A block the prompt opened and the call ends at once was
                # never shown: its opener does not come out later.
                self._lead = ""
                self._tool_text += after
                marker_fate = _CALL
            else:
                self._tool_text += clean
        else:
            if (
                current == "frame"
                and self._frame_window
                and self._pieces
                and self._pieces[-1][1:] == ("text", "frame")
            ):
                # Text at the frame is the answer's and shuts the opener's
                # window: a ` to=` after it is text, as the budget reads it.
                self._state = self._enter("normal")
                current = "normal"
            head, body = (before, after) if markers else ("", clean)
            if self._prev == "tool":
                # The end marker may sit inside a text segment (ATEM's is
                # plain text): what the automaton released with it is the
                # call's last text, not the answer's - and what follows the
                # marker is the answer's, not the call's.
                self._tool_text += head
                head = ""
                # A label family's message can end before its call does.
                message_ended = markers[:1] == [self._think_end]
                if message_ended:
                    self._tool_text += self._think_end
                marker_fate = self._end_call(delta, closed=not message_ended)
                returned = delta.content
            elif self._prev in ("reasoning", "label"):
                # Text held back before the end marker (a `<` that could
                # have begun it) is the block's, released with the marker.
                if self._route:
                    delta.reasoning = (
                        self._after_label(head) or "" if self._prev == "label" else head
                    )
                    head = self._flush_label(is_whole=True)
                    if head:
                        # The message of a call ended in its head.
                        head += self._think_end
                        marker_fate = True
                else:
                    # A block the prompt opened may close on the first token.
                    head = (
                        self._flush_label() + self._take_lead() + head + self._think_end
                    )
                self._opener_shown = False
            elif self._raw and markers:
                # The raw endpoint: a structural marker (the frame's, a
                # message's) is what the model wrote and goes back where it
                # was cut - the automaton only tracked it.
                head, body = "", self._verbatim()
            elif self._think_end in markers and self._prev == "normal":
                if self._opener_shown and self._stray_end:
                    head += self._think_end
                    marker_fate = True
                self._opener_shown = False
            self._label = ""
            delta.content += head + body
        self._prev = current
        if hidden:
            # A block the budget closed at once shows nothing with routing on:
            # only the text held from before its opener stays, and a refused
            # call the block stood in.
            delta.content = before if answer_before else returned
            delta.reasoning = ""
            if not returned:
                marker_fate = _dropped(marker_fate)
            rest_fates = [(length, _dropped(fate)) for length, fate in rest_fates]
        self._decide_pieces(marker_fate, rest_fates)
        return delta

    def _end_call(
        self, delta: TextDelta, *, closed: bool, end: str | None = None
    ) -> bool:
        """Parses the call whose text is all there (`closed` by its marker, or
        cut off): its calls into the delta, and the text of one that does not
        parse back into the content, with `end` in place of a closed call's
        marker. Returns whether text came back."""
        block = (self._tool_text, closed, self._tool_opener)
        if end is not None:
            block += (end,)
        self._tool_text = ""
        calls, unparsed = self._parse_tools([block])
        back = "".join(unparsed)
        delta.tool_calls += calls
        delta.content += back
        self._made_tool_call |= bool(calls)
        # Behind calls that parsed only the text's last part comes back.
        self._resolve(_CALL, bool(back), self._decided - len(back) if calls else 0)
        return bool(back)

    def _fate(self, state: str | None) -> bool | str:
        """What becomes of text released in `state`: the answer's and the
        text at a message's frame go to the content, a block's and its label
        when the reasoning is not routed apart (the client gets the block as
        written), a call's when it does not parse."""
        if state == "tool":
            return _CALL
        if state == "label" and self._label_may_call:
            return _LABEL
        return state in ("normal", "frame") or not self._route

    def _markers_shown(self, markers: list[str], current: str | None) -> bool:
        """The segment's markers went back into the content: every one on
        the raw endpoint; with the reasoning not routed apart, the block's
        opener on the way in and its end on the way out - judged by the
        transition, not the text: Harmony's `<|end|>` also ends a message,
        and there it is cut. A tool call's marker stays with the call."""
        if self._raw:
            return bool(markers)
        if self._route or not markers:
            return False
        block = ("reasoning", "label")
        entering = current in block and self._prev not in block
        leaving = current == "normal" and self._prev in block
        return entering or leaving

    @property
    def is_in_reasoning(self) -> bool:
        """Whether the text so far ends in a block of the model that is still open."""
        return self._state[0] == "reasoning"

    def _locate(self, event: TokenEvent, written: str) -> None:
        """Where the event's own text lies in the stream, `written` being what
        the detokenizer gave out for it: behind the text held for earlier
        tokens, up to what it holds back now. A character written by several
        tokens belongs to each of them."""
        held, unfinished = self._ahead
        self._ahead = self._detok.held
        ahead, still_unfinished = self._ahead
        text = written + ahead
        start = 0
        while start < len(held) and held[start] == text[start : start + 1]:
            start += 1
        if start < len(held):
            # The tokenizer dropped a space it held: no token's text.
            self._drop(self._read + start, len(held) - start)
        elif unfinished and len(text) + still_unfinished <= len(held):
            # The character is whole and cut from the start of the output.
            self._drop(self._read + start, 1)
        if (
            unfinished
            and not self._detok.continued
            and text[start : start + 1] == "\ufffd"
        ):
            start += 1  # U+FFFD stands for the character the tokens before cut
        end = len(text) + still_unfinished
        if unfinished and not (written or self._detok.continued or ahead != held):
            end = start  # the token has no text of its own
        self._spans.append((event, self._read + start, self._read + end))
        self._read += len(written)

    def _drop(self, at: int, length: int) -> None:
        """Takes `length` characters at `at` out of the booked tokens' text."""

        def moved(place: int) -> int:
            return max(at, place - length) if place > at else place

        for i in range(len(self._spans) - 1, -1, -1):
            event, start, end = self._spans[i]
            if end <= at:
                break
            self._spans[i] = (event, moved(start), moved(end))

    @property
    def _decided(self) -> int:
        """Where the stream's text without a fate begins."""
        return self._fates[-1][0] if self._fates else self._fates_from

    def _decide(self, length: int, fate: bool | str) -> None:
        """The fate of the stream's next `length` characters."""
        if not length:
            return
        end = self._decided + length
        if self._fates and self._fates[-1][1] == fate:
            self._fates[-1][0] = end
        else:
            self._fates.append([end, fate])

    def _decide_pieces(
        self, marker_fate: bool | str, rest_fates: list[tuple[int, bool | str]]
    ) -> None:
        """The fates of the step's pieces from its first marker on."""
        kinds = [kind for _, kind, _ in self._pieces]
        first = kinds.index("marker") if "marker" in kinds else 0
        rest = list(rest_fates)
        for text, kind, _ in self._pieces[first:]:
            if kind == "marker":
                self._decide(len(text), marker_fate)
                continue
            left = len(text)
            while left:
                length, fate = rest.pop(0)
                taken = min(left, length)
                self._decide(taken, fate)
                left -= taken
                if taken < length:
                    rest.insert(0, (length - taken, fate))

    def _resolve(self, open_fate: str, fate: bool | str, since: int = 0) -> None:
        """Decides the text of an open fate; what lies before `since` is not
        in the content."""
        begin, fates = self._fates_from, deque()
        for end, known in self._fates:
            if known == open_fate:
                if begin < since:
                    fates.append([min(end, since), False])
                if end > since:
                    fates.append([end, fate])
            else:
                fates.append([end, known])
            begin = end
        self._fates = fates

    def _book(self, last: bool) -> None:
        """The tokens whose fate is known into `pending_events`, in order,
        each with whether text of its own went to the content: known once
        some did, or once all its text is decided. `last`: the output ended,
        what was not released is in no text. The stop token is never content."""
        while self._spans:
            event, start, end = self._spans[0]
            shown, begin = False, self._fates_from
            is_open = False
            for fate_end, fate in self._fates:
                if begin >= end:
                    break
                if fate_end > start and start < end:
                    shown |= fate is True
                    is_open |= isinstance(fate, str)
                begin = fate_end
            if not (shown or last) and (is_open or begin < end):
                break
            self._spans.popleft()
            self.pending_events.append((event, shown and event.finish_reason != "stop"))
            while self._fates and self._fates[0][0] <= start:
                self._fates_from = self._fates.popleft()[0]

    def _step(self, segment: str) -> str | None:
        """The automaton's step: its pieces, released text and the markers cut
        on the way, are kept in order; returns the state it ends in."""
        self._state, pieces, current = TextStateMachine.step_pieces(
            self._state, segment
        )
        if self._prev == "tool" and self._call_ends:
            pieces, current = self._keep_call_open(pieces, current)
        if self._marker_text:
            pieces = [(self._spelled(text), *rest) for text, *rest in pieces]
        self._pieces = pieces
        return current

    def _flush(self) -> str | None:
        """The automaton's buffer when the stream ends is text the model
        wrote (a marker that never completed), released in the state the
        segment ended in. The start of a message or a marker is none, and
        what beam wrote at its end, the start of the close of a spent budget,
        goes with routing on."""
        self._state, flushed, current = TextStateMachine.flush(self._state)
        if flushed and self._is_cut_marker(flushed, current):
            flushed = ""
        if self._route:
            flushed = flushed[: max(0, len(flushed) - self._forced_length())]
        if flushed:
            self._pieces.append((flushed, "text", current))
        return current

    def _is_cut_marker(self, held: str, state: str | None) -> bool:
        """Whether the output ended inside a marker of the family whose start is
        `held`: a control token began it, or it is the recipient's opener right
        behind a message's frame. The raw endpoint and a call's text keep it."""
        if self._raw or state == "tool":
            return False
        if state == "frame" and self._route:
            opener, frame = self._markers.recipient_opener or "", self._markers.frame
            if opener.startswith(held) or opener.lstrip().startswith(held):
                written = self._tokenizer.decode(self._detok.tokens)
                before = written.removesuffix(held).rstrip()
                return not before or before.endswith(frame)
        begin = self._read - len(held)
        return any(marker.startswith(held) for marker in self._cut) and any(
            start == begin and _CONTROL.fullmatch(held[: end - start])
            for _, start, end in self._spans
        )

    def _forced_length(self) -> int:
        """How much text the forced tokens at the end of the stream wrote."""
        begin = self._read
        for event, start, _end in reversed(self._spans):
            if not event.forced:
                break
            begin = start
        return self._read - begin

    def _split(self) -> tuple[str, list[str], str]:
        """The step's text before its first marker, its markers, and the text
        behind that marker."""
        before, markers, after = [], [], []
        for text, kind, _ in self._pieces:
            if kind == "marker":
                markers.append(text)
            else:
                (after if markers else before).append(text)
        return "".join(before), markers, "".join(after)

    def _cut_at_stop(self) -> str:
        """Takes the stop string off the step's pieces; returns the state the
        output ends in."""
        # The match ended inside the last segment; the tail keeps the
        # longest stop word's worth of text before it, so the word that
        # matched is in there whole (the longest that is, when nested).
        self.stopped_word = next((w for w in self._stop_words if w in self._tail), None)
        pieces, state = self._pieces[:-1], self._pieces[-1][2]
        kinds = [kind for _, kind, _ in pieces]
        if "marker" in kinds:
            at = kinds.index("marker")
            marker, _, marker_state = pieces[at]
            begin = sum(len(text) for text, _, _ in pieces[:at])
            written = "".join(text for text, _, _ in self._pieces)
            # The automaton starts over behind the marker: of the stop
            # words that end at its end or behind it, the first to end
            # (the longest there) ends the text, where it begins.
            hits = [
                (found + len(w), -len(w), found, w)
                for w in self._stop_words
                if w
                and (found := written.find(w, max(0, begin + len(marker) - len(w))))
                >= 0
            ]
            if hits and min(hits)[2] < begin + len(marker):
                _, _, found, self.stopped_word = min(hits)
                # What the stop string leaves of a marker the client sees as
                # text is text too.
                led_to = self._pieces[at + 1][2]
                if found > begin and not self._marker_visible(marker, led_to):
                    found = begin
                state = marker_state
                pieces = [(written[:found], "text", state)] if found else []
        self._pieces = pieces
        return state

    def _marker_visible(self, marker: str, led_to: str | None) -> bool:
        """Whether the marker, read where the automaton stood, goes back into
        the content: as `_markers_shown`, or as the end of an opener the
        content holds."""
        return self._markers_shown([marker], led_to) or (
            marker == self._think_end
            and self._prev == "normal"
            and self._opener_shown
            and self._stray_end
        )

    def _verbatim(self) -> str:
        """The segment as the model wrote it: text and markers in order."""
        return "".join(text for text, _, _ in self._pieces)

    def _units(
        self, event: TokenEvent, written: str, end: bool, unread: bool
    ) -> list[_Unit]:
        """The automaton's steps for `written`, the token's text, with a control
        token as its stand-in (not an eos). Stop strings are matched here on the
        text as written: what may begin one is held, unless `end`."""
        parts = [(written, None)]
        stand_in = None if unread else self._stand_in.get(event.token)
        if stand_in is not None:
            marker = self._marker_text[stand_in]
            # Bytes the detokenizer held come out before it.
            if not written.endswith(marker):
                raise RuntimeError(
                    f"the control token {event.token} decoded as {written!r}, "
                    f"which does not end in {marker!r}"
                )
            parts = [(written[: len(written) - len(marker)], None), (marker, stand_in)]
        if self._stops is None:
            return [_Unit("".join(char or text for text, char in parts))]
        self._unreleased += [_Part(text, char) for text, char in parts if text]
        self._stops, pieces, state = TextStateMachine.step_pieces(self._stops, written)
        n = sum(len(t) for t, kind, _ in pieces if kind == "text")
        if state is not None and end:
            self._stops, rest, _ = TextStateMachine.flush(self._stops)
            n += len(rest)
        units = self._release(n)
        if state is None or end:
            last = units[-1]
            if state is None:
                last.segment += STOPPED
                first = self._unreleased[0] if self._unreleased else None
                if first is not None and first.stand_in and first.out:
                    last.cut = first
            self._unreleased = []
        return units

    def _release(self, n: int) -> list[_Unit]:
        """The first `n` characters the stop match held, cut after each
        marker: a marker goes in as its stand-in once all its text is out."""
        units = [_Unit("")]
        while n:
            part = self._unreleased[0]
            taken = min(n, len(part.text) - part.out)
            n -= taken
            if part.stand_in is None:
                units[-1].segment += part.text[part.out : part.out + taken]
            part.out += taken
            if part.out == len(part.text):
                self._unreleased.pop(0)
                if part.stand_in is not None:
                    units[-1].segment += part.stand_in
                    units.append(_Unit(""))
        return units

    def _shows(self, stand_in: str) -> bool:
        """Whether a marker reaches the client as text where the automaton
        stands: no transition here, or one whose marker goes back into the
        content (`_marker_visible`)."""
        if self._raw:
            return True
        _, pieces, current = TextStateMachine.step_pieces(self._state, stand_in)
        if all(kind == "text" for _, kind, _ in pieces):
            return True
        return self._marker_visible(self._marker_text[stand_in], current)

    def _spelled(self, text: str) -> str:
        """`text` with each stand-in as the marker's own text."""
        for char, marker in self._marker_text.items():
            text = text.replace(char, marker)
        return text

    def _tail_len(self) -> int:
        return max((len(w) for w in self._stop_words), default=0)

    def _keep_call_open(
        self, pieces: list[tuple[str, str, str]], current: str | None
    ) -> tuple[list[tuple[str, str, str]], str | None]:
        """The pieces and the state of a step that began in a call. Ordinary
        tokens that write an end marker write a value's text: the call goes on
        behind it."""
        call_text = ""
        while True:
            kinds = [kind for _, kind, _ in pieces]
            if "marker" not in kinds:
                break
            behind = kinds.index("marker") + 1
            if current is None and behind == len(pieces):
                break  # a stop string of the client, which may be the marker
            text = "".join(text for text, _, _ in pieces[:behind])
            end = self._decided + len(call_text) + len(text)
            if not self._is_plain_text(pieces[behind - 1][0], end):
                break
            call_text += text
            rest = "".join(text for text, _, _ in pieces[behind:]) + self._state[3]
            name, root, states, _ = self._enter("tool")
            self._state, pieces, current = TextStateMachine.step_pieces(
                (name, root, states, ""), rest
            )
        if call_text:
            pieces = [(call_text, "text", "tool"), *pieces]
        return pieces, current

    def _is_plain_text(self, marker: str, end: int) -> bool:
        """Whether ordinary tokens wrote the call's end marker that ends at
        `end` in the stream, not its control token."""
        control = self._call_ends.get(marker)
        if control is None:
            return False
        for event, start, stop in reversed(self._spans):
            if stop <= end - len(marker):
                break
            if start < end and event.token == control:
                return False
        return True

    def _reader_labels(self, name: str) -> set[str]:
        """The labels of no call that the recipient begun in `name` can still
        become."""
        head, recipient = "", name.strip()
        # Without an opener of the model's the prompt wrote the family's.
        opener = self._markers.recipient_opener.strip()
        if (self._label_opener or self._think_start).strip() != opener:
            # A recipient behind the channel; none begun is a call's.
            channel, to, recipient = name.partition(opener)
            head, recipient = channel + to, recipient.strip()
            if not recipient:
                return set()
        labels = set(self._markers.readers)
        if self._markers.label_names == "recipient":
            labels.add(self._markers.reasoning_label)
        return {head + r for r in labels if r.startswith(recipient)}

    def _target(self, label: str) -> str:
        """Where the text behind the label goes. A reader's name is the tool's
        that has it: the request is refused where the template writes the name
        for the reader."""
        target = route_label(self._tokenizer, label, self._label_opener)
        is_tool = target == "normal" and label.strip() in self._tool_names
        return "tool" if is_tool else target

    def _flush_label(self, *, is_whole: bool = False) -> str:
        """The label as text, when its block or the stream ends before the
        label does: held with routing off, else that of a call cut in its
        head - a name that could yet become a reader's or Muse's `self` is
        none, unless it `is_whole` (the message ended behind it)."""
        out, self._label_out = self._label_out, ""
        if self._route and self._label_may_call:
            name = self._label
            if self.stopped:
                # A stop string can leave the start of the marker behind the name.
                for marker in (self._label_end, self._think_start, self._think_end):
                    name = _without_start_of(marker, name)
            names = {name.strip()}
            if name == self._label and not is_whole:
                # No marker ends the name: it may go on.
                names |= self._reader_labels(name)
            if {self._target(name) for name in names} == {"tool"}:
                out = self._label_opener + self._label
        self._resolve(_LABEL, bool(out) or not self._route)
        return out

    def _written_opener(self, marker: str) -> str:
        """The label's opener `marker` as the model wrote it: the detokenizer
        drops the space a stream starts with (` to=`)."""
        if self._decided:
            return marker
        written = self._tokenizer.decode(self._detok.tokens)
        openers = self._markers.openers
        whole = (o for o in openers if o.lstrip() == marker.lstrip())
        return next((o for o in whole if written.startswith(o)), marker)

    def _take_lead(self) -> str:
        lead, self._lead = self._lead, ""
        return lead

    def _after_label(self, clean: str) -> str | None:
        """Adds ``clean`` to the label; the text behind the label's line end
        once it is there (the label is dropped), None while it is not."""
        self._label += clean
        if self._label_end not in self._label:
            return None
        rest = self._label.split(self._label_end, 1)[1]
        self._label = ""
        return rest

    def _enter(self, state: str):
        """The automaton moved to ``state`` by the assembler's own decision:
        same buffer, trie at its root - a partial match held in the buffer
        is scanned again from there on the next step."""
        _, _, states, buf = self._state
        return (state, states[state][0], states, buf)

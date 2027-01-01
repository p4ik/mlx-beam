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
from mlx_beam.api.text_state_machine import TextStateMachine
from mlx_beam.chat_formats.mistral_common import mistral_tool_call_id
from mlx_beam.engine.request import TokenEvent
from mlx_beam.tool_schema import (
    STRING_QUOTES,
    declared_names,
    is_strict,
    schema_for,
    with_resolved_references,
)

logger = logging.getLogger(__name__)

# A name that the request does not declare, in the characters a name has, and no longer
# than Anthropic's rule lets one be: what is left of a broken call can stand there.
_PLAIN_NAME = re.compile(r"[\w.\-]{1,128}")


@dataclass
class TextDelta:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    # "stop", "length" or "tool_calls" on the last delta, else None.
    finish_reason: str | None = None
    # Its parts in the order the model wrote them, which the fields above join;
    # empty for a single part.
    steps: list[TextDelta] = field(default_factory=list)
    # The text begins a message of the model's behind one of the same kind.
    opens: bool = False

    def empty(self) -> bool:
        return not (self.content or self.reasoning or self.tool_calls)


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
            if reader := re.match(rf"\s*({names})(?=\s|<\||$)", recipient):
                label = channel.strip() + recipient[reader.end() :]
        if to in label or label.startswith(markers.tool_namespace):
            return "tool"
        if opener.strip() == to:
            recipient, _, channel = label.partition(markers.start)
            channel = _named_channel(markers, channel)
            is_answer = channel.startswith(markers.answer_label)
            if recipient.strip() not in markers.readers and not is_answer:
                return "tool"
            label = channel
        label = _named_channel(markers, label)
        return "reasoning" if label.startswith(markers.reasoning_label) else "normal"
    if markers.label_names == "recipient":
        if label == markers.reasoning_label:
            return "reasoning"
        return "normal" if label in markers.readers else "tool"
    return "reasoning"


def _named_channel(markers, label: str) -> str:
    """The label from the channel on that names its text: gpt-oss at times
    writes another ahead of it (`commentary<|channel|>analysis`)."""
    first, again, rest = label.strip().partition(markers.start)
    named = first.startswith((markers.reasoning_label, markers.answer_label))
    return rest.strip() if again and not named else label.strip()


def reasons_behind_close(tokenizer, label: str, opener: str = "") -> bool:
    """Whether a head that names the channel opens a block right behind
    `close_before_recipient`: also one of `reasoning_behind_close`, and the
    reasoning's channel that follows the head of a call."""
    if route_label(tokenizer, label, opener) == "reasoning":
        return True
    markers = tokenizer.think_markers
    to = markers.recipient_opener.strip()
    channel = _named_channel(markers, label)
    if opener.strip() == to or to in channel:
        return False
    # gpt-oss wrote reasoning under such a call, 1 of 24 (2026-12-25, M5 Ultra).
    names = (
        (markers.reasoning_label,) if to in label else markers.reasoning_behind_close
    )
    return channel.startswith(names)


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


def prompt_closes_block(tokenizer, prompt_tokens: list[int]) -> bool:
    """The prompt ends behind a think block, one it opened itself or none."""
    if not getattr(tokenizer, "has_thinking", False):
        return False
    end = tokenizer.rfind_think_end(prompt_tokens)
    return end > tokenizer.rfind_think_start(prompt_tokens)


def marker_stand_ins(tokenizer) -> dict[str, str]:
    """The text of each control token that writes a marker, and the lone
    surrogate the automaton reads for that token alone: no UTF-8 decoding gives
    one, so the same text from ordinary tokens is text."""
    texts = set((getattr(tokenizer, "marker_tokens", None) or {}).values())
    longest_first = sorted(texts, key=lambda text: (-len(text), text))
    return {text: chr(0xDC80 + i) for i, text in enumerate(longest_first)}


def eos_sequences(tokenizer) -> list[tuple[int]]:
    """What ends a generation in the engine: the eos ids. The client's stop
    strings are matched on the content, which only the API knows."""
    return [(token,) for token in tokenizer.eos_token_ids]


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


def make_state_machine(tokenizer, tools: bool = True) -> TextStateMachine:
    """The markers that lead from one state to another. A marker that leads to
    the state it stands in is cut there, or ends the label. With ``tools`` off
    the tool markers are ordinary text."""
    transitions: dict = {}
    thinking = getattr(tokenizer, "has_thinking", False)
    markers = tokenizer.think_markers
    label_end = markers.label_end
    via_label = markers.calls_via_label
    structural = getattr(tokenizer, "structural_markers", None) or ()
    # A family whose opener is plain text (` to=`) gets a `frame` state:
    # entered by the marker that begins a message, left by the first
    # structural marker after it. The textual opener counts there only -
    # in the answer, `send(msg, to=addr)` is text.
    frame = markers.frame
    if thinking and label_end:
        # A labelled opener (Gemma 4's channel, Harmony's channel, Muse's
        # recipient): the label runs to its end, and what it says decides the
        # state behind it (TextAssembler._end_label).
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
        transitions["label"] = [(label_end, "label"), (tokenizer.think_end, "normal")]
        transitions["reasoning"] = [(tokenizer.think_end, "normal")]
        if frame:
            # The next message ends one that the model left open.
            transitions["label"].append((frame, "frame"))
            transitions["reasoning"].append((frame, "frame"))
            # A message that names neither its channel nor a recipient.
            transitions["frame"].append((label_end, "normal"))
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
        if tokenizer.think_end not in structural:
            # An end marker outside a block (after a tool call that ended
            # the block, or without an opener).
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
            # The call is a message: its end, or the next message, ends a call
            # the model left open.
            transitions["tool"].append((tokenizer.think_end, "normal"))
            if frame:
                transitions["tool"].append((frame, "frame"))
    for w in structural:
        to = "frame" if frame and w == frame else "normal"
        transitions.setdefault("normal", []).append((w, to))
        if frame:
            transitions.setdefault("frame", []).append((w, to))
    stand_in = marker_stand_ins(tokenizer)
    return TextStateMachine(
        {
            state: [(_written_with(stand_in, w), to) for w, to in edges]
            for state, edges in transitions.items()
        }
    )


def _written_with(stand_in: dict[str, str], marker: str) -> str:
    """`marker` with the stand-in for each control token in it."""
    for text, char in stand_in.items():
        marker = marker.replace(text, char)
    return marker


# Tool-call dialects whose call text is JSON throughout (what the text
# repair may mend), some with quotes of their own; the XML-like and
# Python-literal dialects keep their values outside JSON quotes.
JSON_DIALECTS = frozenset(
    {"json_tools", "mistral", "harmony", "gemma4", "function_gemma", "kimi_k3"}
)
# What ends one call of a block that has several, by dialect. The others write a
# block for each call, or have to be read to the end of the block.
CALL_ENDS = {
    "atem": "</atem:invoke>",
    "kimi_k2": "<|tool_call_end|>",
    "kimi_k3": "<|close|>call<|sep|>",
    "minimax_m2": "</invoke>",
    "muse_spark": "</atem:invoke>",
}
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
        names=None,
    ):
        """`names`: those that the renderer takes of a tool, where it is particular."""
        self._parser = tool_parser
        self._names = names or _PLAIN_NAME
        self._tools = with_resolved_references(tools)
        self._streaming = streaming
        self._start = start or ""
        self._end = end or ""
        # Without an end marker, the start of the next call ends one.
        self._call_end = CALL_ENDS.get(dialect, "" if self._end else self._start)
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

    def __call__(
        self, blocks: Iterable[tuple], *, in_thought: bool = False
    ) -> tuple[list[dict], list[str]]:
        """``blocks`` are (text, closed) pairs, with the opener the model
        wrote and the end marker to hand back when they are not the parser's
        own; an unclosed block was cut off and gets no end marker back.
        `in_thought`: they stood in the reasoning, where a name that the request
        does not declare is no call."""
        calls: list[dict] = []
        unparsed: list[str] = []
        for block in blocks:
            text, closed = block[0], block[1]
            opener = block[2] if len(block) > 2 else None
            end = block[3] if len(block) > 3 else self._end if closed else ""
            parsed = self._parse(text, closed, in_thought)
            if parsed is None and self._start and not self._end:
                # Try the text up to each later start marker, longest first.
                # A marker inside a JSON string is never a cut: the prefix
                # ending inside the string does not parse.
                for pos in self._marker_positions(text):
                    if self._is_call(text[:pos], closed, in_thought=in_thought):
                        calls.extend(self._parse(text[:pos], closed, in_thought))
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

    def first_of(
        self, text: str, begin: int, *, in_thought: bool = False
    ) -> list[dict]:
        """The first call of a block that is still open, once it is whole; `text` is
        new from `begin` on. Empty also where the end of a call is a part of its
        text."""
        mark, at = self._call_end, max(0, begin - len(self._call_end) + 1)
        while mark and (at := text.find(mark, at)) >= 0:
            whole = text[: at + len(mark)] if self._end else text[:at]
            if self._is_call(whole, in_thought=in_thought):
                return self([(whole, True)], in_thought=in_thought)[0]
            at += 1
        return []

    def _is_call(
        self, text: str, closed: bool = True, *, in_thought: bool = False
    ) -> bool:
        """A look ahead: it leaves nothing in the log and the counters. 4,096 markers
        in an argument of 100 KiB cost 0.14 s (Mistral, 2027-01-01, M5 Ultra)."""
        return bool(self._parse(text, closed, in_thought, is_try=True))

    def _is_name(self, name: object) -> bool:
        return isinstance(name, str) and self._names.fullmatch(name) is not None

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

    def _parse(
        self,
        text: str,
        closed: bool = True,
        in_thought: bool = False,
        is_try: bool = False,
    ) -> list[dict] | None:
        """The repair ladder: the parser's own reading, validated against
        the tool's schema; a reading of the mended text when the parser
        refused; the values coerced to the declared types when the schema
        objected. Every rung is validated again, and what a rung did is the
        call's `repair_actions`. A call that fits no tool of the request, or not
        the schema of its tool, goes out as the model wrote it: the client
        answers with the error, and the model corrects itself. None for what
        cannot be read, and for a call that does not fit a `strict` tool. A
        block the stream cut off (`closed` false) gets no mending: closing
        its open string and brackets would make a call with truncated
        values look valid. `is_try`: the block goes on, so nothing is mended, and
        neither the log nor the counters nor the call's id take note."""
        if self._label_end and not closed:
            if not text.partition(self._label_end)[2].strip():
                # Harmony reads no body as no arguments: here the model had
                # not begun to write them.
                if not is_try:
                    logger.warning(
                        "a tool call was cut before its arguments, after %d characters",
                        len(text),
                    )
                return None
        actions: list[str] = []
        try:
            calls = self._read(text)
        except _UNREADABLE as e:
            # Without an end marker nothing says that the model wrote it all.
            may_mend = closed and self._json and self._end and not is_try
            mended = self._mended(text) if may_mend else text
            if mended == text:
                if not is_try:
                    repair.log_unread(e, text)
                return None
            try:
                calls = self._read(mended)
            except _UNREADABLE as e2:
                if not is_try:
                    repair.log_unread(e2, text)
                return None
            actions.append("json repaired")
        out, rungs, given, unfit = [], [], set(), []
        written = {i for tc in calls if isinstance(i := tc.get("id"), str)}
        for tc in calls:
            if "arguments" not in tc or "name" not in tc:
                return None
            args = tc["arguments"]
            own, coerced, misfits = list(actions), [], []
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
                misfits = ["no such tool"]
            if schema is not None:
                misfits = repair.validate(args, schema)
                if misfits and isinstance(args, dict):
                    try:
                        fitted, coerced = repair.coerce(args, schema)
                    except (ValueError, RecursionError):
                        # An integer of more digits than Python converts, or
                        # JSON nested deeper than it reads.
                        fitted, coerced = args, []
                    if not repair.validate(fitted, schema):
                        args, misfits = fitted, []
                        own += coerced
            if misfits:
                coerced = []  # A call that does not fit keeps each value.
                unfit.append((tc["name"], misfits))
                # What had to be mended and still does not fit is the rest of a call.
                if (
                    not closed
                    or actions
                    or not isinstance(args, dict)
                    or is_strict(self._tools, tc["name"])
                    or (
                        schema is None and (in_thought or not self._is_name(tc["name"]))
                    )
                ):
                    if not is_try:
                        repair.log_misfit(tc["name"], misfits, "stays text")
                    return None
            tc_id = self._id_of(tc.pop("id", None), given, written)
            given.add(tc_id)
            try:
                tc["arguments"] = json.dumps(args, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError, RecursionError):
                # A literal the parser evaluated (a set, bytes), a number (NaN,
                # infinity) JSON cannot carry, or a value nested too deep.
                if not is_try:
                    why = ["JSON has no form for a value"]
                    repair.log_misfit(tc["name"], why, "stays text")
                return None
            item = {"id": tc_id, "type": "function", "function": tc}
            if own:
                item["repair_actions"] = own
            out.append(item)
            rungs.append(
                "misfit"
                if misfits
                else "coerced" if coerced else "repaired" if actions else "strict"
            )
        if is_try:
            return out
        for name, misfits in unfit:
            repair.log_misfit(name, misfits, "goes out as it is")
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


# Fates of text that is in the content or not once the label ends, the call is
# parsed or the stop string is complete; decided text has a bool.
_LABEL, _CALL, _HELD = "label", "call", "held"


# The text of a control token, which no ordinary token writes whole.
_CONTROL = re.compile(r"<\|[^<>|]+\|>")


class TextAssembler:
    """Reads the output in two steps: the automaton cuts the markers and says
    whose text stands between them; what goes to the content then ends at the
    client's first stop string (`_content`)."""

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
        goes_on: bool = False,
        message_break: str = "",
        one_call: bool = False,
    ):
        """`goes_on`: the prompt ends in the answer's text. `one_call`: the output
        ends behind the first call that goes out."""
        self._tokenizer = tokenizer
        self._detok = tokenizer.detokenizer
        if raw or goes_on:
            self._follow(prompt_tokens)
        # The automaton runs whatever the routing: routing off puts the markers
        # back where they were cut. The raw endpoint returns what the model
        # wrote, so there it looks for none.
        self._sm = (
            TextStateMachine()
            if raw
            else make_state_machine(tokenizer, tools=tools_enabled)
        )
        # The control tokens that write a marker, and what the automaton reads
        # for each: the same text from ordinary tokens is text.
        stand_in = {} if raw else marker_stand_ins(tokenizer)
        self._control = (
            (getattr(tokenizer, "marker_tokens", None) or {}) if stand_in else {}
        )
        self._stand_in = stand_in
        self._spelling = {ord(char): text for text, char in stand_in.items()}
        # The match of the client's stop strings, on the content alone, and the
        # one that ended the output.
        self._stop_machine = (
            TextStateMachine({"text": [(w, "text") for w in stop_words]})
            if stop_words
            else None
        )
        self._match = None
        # Whether the held text begins with a space that no text has (`_content`).
        self._unseen = 0
        self.stopped_word: str | None = None
        self._one_call = one_call
        self._ended_by_call = False
        # Behind the end of a block or a call, up to the next text.
        self._behind_end = False
        self._restart_match()
        start, seeded = "normal", ""
        if not (raw or goes_on):
            start, seeded = initial_state(tokenizer, prompt_tokens)
        self._state = self._sm.make_state(start)
        self._event: TokenEvent | None = None
        self._route = route_thinking
        self._think_start = getattr(tokenizer, "think_start", None) or ""
        self._think_end = getattr(tokenizer, "think_end", None) or ""
        self._markers = markers = tokenizer.think_markers
        self._label_end = markers.label_end or ""
        # Behind the frame of a message: its text begins one of its own. With a
        # `message_break` that stands between two of a kind, else the delta says so.
        self._message_break = message_break
        self._frame = markers.frame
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
        # Whether the answer has begun, with text or a call, and whether an end
        # marker in it can still be a block's: none ended the last one yet.
        self._answered = goes_on
        self._end_is_due = not (
            goes_on or prompt_closes_block(tokenizer, prompt_tokens)
        )
        # A family that calls through the label: whether an unended label is
        # in the content shows at its end. With routing off it is, unless the
        # call goes out as one: its text is held until then.
        self._label_may_call = markers.calls_via_label and (
            tools_enabled or route_thinking
        )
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
        # Whether a call stands in the reasoning. One that does ends it for the
        # automaton, but the model can go on, up to the end that it writes.
        self._is_call_in_thought = False
        call_end = getattr(tokenizer, "tool_call_end_tokens", None) or ()
        self._call_end = call_end[0] if len(call_end) == 1 else None
        # A format without an end marker (Mistral's): the end of the output is it.
        self._ends_with_output = not getattr(tokenizer, "tool_call_end", None)
        self._made_tool_call = False
        # An eos token ends the output unseen (feed).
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
            label_end=markers.label_end if markers.calls_via_label else None,
            names=renderer.prompt_format(tokenizer).tool_names,
        )
        self.tokens = 0
        # Events since the last chunk went out, each with whether text of its
        # own went to the content; the responder drains them for logprobs.
        self.pending_events: list[tuple[TokenEvent, bool]] = []
        self._steps: list[TextDelta] = []
        # What the budget booked, summed over the events: the one count.
        self.reasoning_tokens = 0
        # From the engine's last event: which limit cut what.
        self.thinking_truncated = False
        self.response_truncated = False

    def _follow(self, prompt_tokens: list[int]) -> None:
        """The text goes on from the prompt's, so that it does not start here, and
        the detokenizer has no space to drop."""
        token = prompt_tokens[-1] if prompt_tokens else None
        if token is None or token in getattr(self._tokenizer, "all_special_ids", ()):
            return
        self._detok.trim_space = False
        try:
            self._detok.add_token(token)
            _ = self._detok.last_segment  # what is read here is the prompt's
            if self._detok.held != ("", False):
                self._detok.finalize()
                _ = self._detok.last_segment
        except (LookupError, OverflowError):
            # No id of this vocabulary: the engine refuses the request.
            self._detok = self._tokenizer.detokenizer

    @property
    def stopped(self) -> bool:
        """Whether the output ended here, whatever the model still writes: at a stop
        string of the client, or behind the one call that it takes."""
        return self.stopped_word is not None or self._ended_by_call

    def feed(self, event: TokenEvent) -> TextDelta:
        """One token in, the text it releases out."""
        if self.stopped:
            return TextDelta()
        self.tokens += 1
        self.reasoning_tokens += event.reasoning_counted
        self.thinking_truncated |= event.thinking_truncated
        self._event, self._steps = event, []

        # An eos is no text or marker.
        unread = event.finish_reason == "stop" and event.token in self._eos
        end = event.finish_reason is not None
        if not unread:
            self._detok.add_token(event.token)
        written = self._detok.last_segment
        if end:
            whole, is_cut = self._detok.held
            self._detok.finalize()
            rest = self._detok.last_segment
            # A character the output ends in is no text without its last bytes.
            written += whole if is_cut else rest
        self._locate(event, written)
        self._go_on(written if unread else self._marked(event.token, written))
        if self._held_completes_stop():
            self._detok.finalize()
            held = self._detok.last_segment
            self._read += len(held)
            self._go_on(held)
        if end and not self.stopped:
            # A call its own end marker ends is whole, also where that marker
            # is the eos (gpt-oss).
            is_end = self._ends_with_output or event.token == self._call_end
            self._finish(is_whole=unread and is_end)

        # A call that is whole has nothing behind it that the limit cut.
        self.response_truncated |= event.response_truncated and not self._ended_by_call
        delta = self._joined()
        if self.stopped or end:
            delta.finish_reason = "stop" if self.stopped else event.finish_reason
            if delta.finish_reason == "stop" and self._made_tool_call:
                # Only calls that really parsed make this a tool-call turn; a
                # cut-off one keeps the engine's reason and its text.
                delta.finish_reason = "tool_calls"
        self._book(last=self.stopped or end)
        return delta

    # -- the markers --------------------------------------------------------

    def _marked(self, token: int, written: str) -> str:
        """`written` as the automaton reads it: a control token of a marker as
        its stand-in."""
        marker = self._control.get(token)
        if marker is None:
            return written
        # Bytes the detokenizer held come out before it.
        if not written.endswith(marker):
            raise RuntimeError(
                f"the control token {token} decoded as {written!r}, "
                f"which does not end in {marker!r}"
            )
        return written[: len(written) - len(marker)] + self._stand_in[marker]

    def _go_on(self, text: str) -> None:
        """The automaton over `text`: what stands before each marker, then the
        marker."""
        marker: str | None = ""
        while marker is not None and not self.stopped:
            state = self._state[0]
            self._state, before, marker = TextStateMachine.step(self._state, text)
            text = ""
            if before and state == "frame" and self._frame_window:
                # Text at the frame is the answer's and shuts the opener's
                # window: a ` to=` after it is text, as the budget reads it.
                _, _, states, buffer = self._state
                self._state = (
                    "normal",
                    states["normal"][0],
                    states,
                    (marker or "") + buffer,
                )
                state = "normal"
                marker = marker and ""
            before = self._spelled(before)
            if before:
                self._text(state, before, opens=bool(marker) and self._opens(state))
            if marker and not self.stopped:
                self._marker(state, self._spelled(marker))

    def _opens(self, state: str) -> bool:
        """Whether the marker just read opened a block or its label."""
        block = ("reasoning", "label")
        return state not in block and self._state[0] in block

    def _text(self, state: str, text: str, opens: bool = False) -> None:
        """The stream's next characters, written in `state`; `opens`: what
        follows is the opener of a block."""
        if state == "tool":
            begin = len(self._tool_text)
            self._tool_text += text
            self._decide(len(text), _CALL)
            if self._one_call:
                self._end_first_call(begin)
        elif state == "label":
            self._label += text
            self._label_text(text)
        elif state == "reasoning" and not self._route:
            self._decide(len(text), True)
            self._content(text)
        else:
            for part, is_hidden in self._by_writer(text, opens):
                shown = state != "reasoning" and not is_hidden
                self._decide(len(part), shown)
                if shown:
                    self._answered |= bool(part.strip())
                    self._content(part)
                elif not is_hidden:
                    self._out("reasoning", part)

    def _by_writer(self, text: str, opens: bool) -> Iterable[tuple[str, bool]]:
        """`text` in parts, each with whether a token of a block that the budget
        closed at once wrote it: with routing on none of that is shown. What the
        opener's own token holds before the opener is the answer's."""
        at, end = self._decided, self._decided + len(text)
        begin = at
        if self._route:
            hidden = []
            for event, start, stop in reversed(self._spans):
                if stop <= begin:
                    break
                hides = event.suppressed and not (opens and event is self._event)
                start, stop = max(start, begin), min(stop, end)
                if hides and start < stop:
                    hidden.append((start, stop))
            for start, stop in reversed(hidden):
                if at < start:
                    yield text[at - begin : start - begin], False
                # The tokens of one character share its place.
                if (start := max(start, at)) < stop:
                    yield text[start - begin : stop - begin], True
                    at = stop
        if at < end:
            yield text[at - begin :], False

    def _marker(self, state: str, marker: str) -> None:
        """A marker that was read in `state`."""
        to = self._state[0]
        if marker in (self._think_end, self._frame):
            self._is_call_in_thought = False
        if state == "label" and marker == self._label_end:
            self._end_label()
        elif to == "label":
            if self._route:
                self._restart_match()
            self._label = ""
            self._label_opener = self._written_opener(marker)
            self._label_text(marker, self._label_opener)
            self._opener_shown = not self._route
        elif to == "tool":
            # Gemma can write one right behind the name of its channel.
            self._is_call_in_thought |= state in ("reasoning", "label")
            self._cut_marker(marker, _CALL)
            # A block the prompt opened and the call ends at once was never
            # shown: its opener does not come out later.
            self._lead = self._label = ""
            self._answered = True
        elif state == "tool":
            self._end_call_at(marker)
            self._ended_by_call = self._one_call and self._made_tool_call
        elif state in ("reasoning", "label"):
            self._end_block(state, marker)
        elif to == "reasoning":
            self._open_block(marker)
        else:
            self._stray(marker)
        if marker == self._frame and self._route:
            self._behind_frame = True

    def _cut_marker(self, marker: str, fate: bool | str = False) -> None:
        """A marker the content does not hold: no stop string goes across it."""
        self._restart_match()
        self._decide(len(marker), fate)

    def _open_block(self, marker: str) -> None:
        """The opener of a block without a label. It opens one only ahead of
        the answer, or right behind a call: a model that writes about its own
        markers writes the same token."""
        if self._answered:
            self._state = self._enter("normal")
        else:
            self._end_is_due = True
            self._opener_shown = not self._route
        if self._answered or not self._route:
            self._decide(len(marker), True)
            self._content(marker)
        else:
            self._cut_marker(marker)

    def _end_block(self, state: str, marker: str) -> None:
        """A marker that ends a block, or the message in its label."""
        ended = marker == self._think_end
        # Forced, the model may not have been done: its own end can follow.
        self._end_is_due = self._event.forced
        if state == "label":
            self._end_head(marker if ended else "", is_whole=True)
            if not ended:
                self._cut_marker(marker)
        elif ended and not self._route:
            self._decide(len(marker), True)
            self._content(marker)
        else:
            self._cut_marker(marker)
            self._behind_end = True
        self._opener_shown = False

    def _stray(self, marker: str) -> None:
        """A marker in the answer that begins or ends no block."""
        if marker == self._think_end:
            is_text = self._stray_end and (
                self._opener_shown
                or (self._answered and not self._end_is_due and not self._label_end)
            )
            self._opener_shown = self._end_is_due = False
            if is_text:
                self._decide(len(marker), True)
                self._content(marker)
                return
        self._cut_marker(marker)

    # -- the label ----------------------------------------------------------

    def _label_text(self, text: str, opener: str = "") -> None:
        """Text of the label, its opener (`opener`: as the model wrote it) or its
        end. Routing off shows it, once it is known to open no call."""
        shown = opener or text
        if self._label_may_call:
            self._decide(len(text), _LABEL)
            if not self._route:
                self._label_out += shown
        elif self._route:
            self._decide(len(text), False)
        else:
            self._decide(len(text), True)
            self._content(shown)

    def _end_label(self) -> None:
        """The label is complete: what it says decides where the text behind it
        goes."""
        label, self._label = self._label, ""
        self._label_text(self._label_end)
        # The budget closes this block at once, whatever its label says elsewhere;
        # a label that it forced is that of the answer.
        is_closed = self._event.suppressed and not self._event.forced
        target = "reasoning" if is_closed else self._target(label)
        if target == "tool" and "tool" in self._state[2]:
            self._restart_match()
            self._resolve(_LABEL, _CALL)
            self._lead = self._label_out = ""
            self._is_call_in_thought = False  # A message of its own.
            self._tool_opener = self._label_opener
            self._tool_text = label + self._label_end
            if self._tool_opener.strip() not in ("", self._think_start.strip()):
                # Harmony's recipient in the channel's place: the parser reads
                # the tool behind it.
                self._tool_text = self._tool_opener + self._tool_text
                self._tool_opener = ""
        elif target == "tool" and self._route:
            # Tools off: the message as the model wrote it.
            target = "normal"
            self._give_back(self._label_opener + label + self._label_end, _LABEL)
        elif target == "tool":
            target = "normal"
        elif self._label_may_call and not self._route:
            self._show_label()
        else:
            self._resolve(_LABEL, False)
        self._state = self._enter(target)

    def _show_label(self) -> None:
        """The label held with routing off, as the model wrote it."""
        out, self._label_out = self._label_out, ""
        self._give_back(out, _LABEL)

    def _end_head(self, marker: str = "", *, is_whole: bool = False) -> None:
        """The message or the stream ended before the label did, `marker` its
        end. With routing on the label is text where it is that of a call cut in
        its head - a name that could yet become a reader's or Muse's `self` is
        none, unless it `is_whole`."""
        if marker:
            self._label_text(marker)
        if not self._label_may_call:
            return
        if not self._route:
            self._show_label()
            return
        names = {self._label.strip()}
        if not is_whole:
            # No marker ends the name: it may go on.
            names |= self._reader_labels(self._label)
        if {self._target(name) for name in names} == {"tool"}:
            self._give_back(self._label_opener + self._label + marker, _LABEL)
        else:
            self._resolve(_LABEL, False)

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

    def _written_opener(self, marker: str) -> str:
        """The label's opener `marker` as the model wrote it: the detokenizer
        drops the space a stream starts with (` to=`)."""
        if self._decided:
            return marker
        written = self._tokenizer.decode(self._detok.tokens)
        openers = self._markers.openers
        whole = (o for o in openers if o.lstrip() == marker.lstrip())
        return next((o for o in whole if written.startswith(o)), marker)

    # -- the call -----------------------------------------------------------

    def _end_call_at(self, marker: str) -> None:
        """A marker that ends a call. A label family's message can end, or the
        next one begin, before its call does."""
        if marker == self._frame:
            self._end_call(closed=False)
            self._cut_marker(marker)
            return
        self._decide(len(marker), _CALL)
        message_ended = marker == self._think_end
        if message_ended:
            self._tool_text += marker
        self._end_call(closed=not message_ended)
        # A model can think again between a call and its answer. The budget does
        # not know whether the call went out as one.
        self._answered = False

    def _end_first_call(self, begin: int) -> None:
        """The client takes one call, so the next one of the same block is not waited
        for. The block's text is new from `begin` on. The start of the next one, which
        ends a call of Mistral's, counts in the usage: the model wrote it."""
        calls = self._parse_tools.first_of(
            self._tool_text, begin, in_thought=self._is_call_in_thought
        )
        if calls:
            self._send_calls(calls)
            self._ended_by_call = True

    def _send_calls(self, calls: list[dict]) -> None:
        self._made_tool_call = True
        sent = calls[:1] if self._one_call else calls
        self._steps.append(TextDelta(tool_calls=sent))

    def _end_call(self, *, closed: bool, end: str | None = None) -> None:
        """Parses the call whose text is all there (`closed` by its marker, or
        cut off): its calls go out, and the text of one that does not parse is
        the answer's, with `end` in place of a closed call's marker."""
        block = (self._tool_text, closed, self._tool_opener)
        if end is not None:
            block += (end,)
        self._tool_text = ""
        calls, unparsed = self._parse_tools(
            [block], in_thought=self._is_call_in_thought
        )
        back = "".join(unparsed)
        self._behind_end = True
        if calls:
            self._send_calls(calls)
        # Behind calls that parsed only the text's last part comes back.
        self._give_back(back, _CALL, self._decided - len(back) if calls else 0)

    # -- the output ---------------------------------------------------------

    def _finish(self, is_whole: bool) -> None:
        """The output ended: text held as a marker's start is the model's, and
        the head or the call it ended in was cut (`is_whole`: the call was not)."""
        held = self._spelled(self._state[3])
        if held and self._is_cut_marker(held, self._state[0]):
            held = ""
        if self._route:
            # What beam wrote at the end, the start of the close of a spent
            # budget, is no text.
            held = held[: max(0, len(held) - self._forced_length())]
        self._state = (*self._state[:3], "")
        if held:
            self._text(self._state[0], held)
        if self._state[0] == "label":
            self._end_head()
        elif self._state[0] == "tool":
            self._end_call(closed=is_whole, end="")
        self._restart_match()

    def _is_cut_marker(self, held: str, state: str) -> bool:
        """Whether the output ended inside a marker of the family whose start is
        `held`: a control token began it, or it is the recipient's opener right
        behind a message's frame. A call's text keeps it."""
        if state == "tool":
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

    def _give_back(self, text: str, fate: str, since: int = 0) -> None:
        """`text`, held in `fate` until now, as the answer's; without a text the
        content holds none of it. What lies before `since` is not in it."""
        written, begin = 0, self._fates_from
        for end, known in self._fates:
            if known == fate:
                written += max(0, end - max(begin, since))
            begin = end
        self._resolve(fate, bool(text), since)
        if text:
            self._answered = True
            added = text[: max(0, len(text) - written)]
            if added.strip():
                # The prompt wrote it. A space the detokenizer dropped is the model's.
                self._out("content", added)
                text = text[len(added) :]
            self._content(text)

    def _content(self, text: str) -> None:
        """Text for the content, up to the first stop string of the client. What
        may begin one is held; its fate is decided when that is."""
        if self._stop_machine is None:
            self._out("content", text)
            return
        if text and self._decided == len(text) and self._detok.dropped_space:
            # The model wrote it, so a stop string can begin in it.
            text, self._unseen = " " + text, 1
        self._match, shown, self.stopped_word = TextStateMachine.step(
            self._match, text, self._breaks_ahead
        )
        if shown and self._unseen:
            shown, self._unseen = shown[1:], 0
        self._behind_end &= not shown.strip("\r\n")
        held = len(self._match[3])
        if self.stopped_word is None:
            self._withhold(held, _HELD)
        else:
            self._withhold(held + len(self.stopped_word), False)
        self._out("content", shown)

    def _breaks_ahead(self, text: str) -> int:
        """How many characters at the start of `text` are no more than the line
        breaks that the model writes between a block or a call and its text."""
        return len(text) - len(text.lstrip("\r\n")) if self._behind_end else 0

    def _restart_match(self) -> None:
        """No stop string goes on from here: what was held is text."""
        if self._stop_machine is None or self.stopped:
            return
        held = self._match[3][self._unseen :] if self._match else ""
        self._match, self._unseen = self._stop_machine.make_state("text"), 0
        if held:
            self._resolve(_HELD, True)
            self._out("content", held)

    def _held_completes_stop(self) -> bool:
        """Whether a space the detokenizer holds for the next token completes a
        stop string: the output ends here, not a token later."""
        held, unfinished = self._detok.held
        state = self._state[0]
        shows = state in ("normal", "frame") or (
            state == "reasoning" and not self._route
        )
        if self._stop_machine is None or self.stopped or unfinished:
            return False
        if not (held and shows):
            return False
        _, text, _ = TextStateMachine.step(self._state, held)
        _, _, word = TextStateMachine.step(self._match, text, self._breaks_ahead)
        return word is not None

    def _out(self, kind: str, text: str) -> None:
        """Text for the client, told apart from an earlier message's of its
        kind."""
        if not text:
            return
        if kind == "content" and self._lead:
            # The opener the prompt wrote, once, ahead of the block's first text.
            text, self._lead = self._lead + text, ""
            self._opener_shown = True
        opens = False
        if self._behind_frame and kind in self._kinds_out:
            opens = not self._message_break
            text = self._message_break + text
        self._behind_frame = False
        self._kinds_out.add(kind)
        last = self._steps[-1] if self._steps else None
        if last is not None and getattr(last, kind) and not opens:
            setattr(last, kind, getattr(last, kind) + text)
        else:
            self._steps.append(TextDelta(**{kind: text, "opens": opens}))

    def _joined(self) -> TextDelta:
        """What the token released, as one delta."""
        steps = self._steps
        return TextDelta(
            content="".join(step.content for step in steps),
            reasoning="".join(step.reasoning for step in steps),
            tool_calls=[call for step in steps for call in step.tool_calls],
            steps=steps if len(steps) > 1 else [],
            opens=any(step.opens for step in steps),
        )

    def _spelled(self, text: str) -> str:
        """`text` with each stand-in as the marker's own text."""
        return text.translate(self._spelling) if self._spelling else text

    def _enter(self, state: str):
        """The automaton moved to ``state`` by the assembler's own decision:
        same buffer, trie at its root - a partial match held in the buffer
        is scanned again from there on the next step."""
        _, _, states, buf = self._state
        return (state, states[state][0], states, buf)

    # -- each token's own text ----------------------------------------------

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

    def _withhold(self, length: int, fate: bool | str) -> None:
        """The content's last `length` characters get `fate`; what was held
        before them is out."""
        self._resolve(_HELD, True)
        behind: deque[list] = deque()
        while length and self._fates:
            end, known = self._fates.pop()
            begin = self._decided
            if known is not True:
                behind.appendleft([end, known])
                continue
            taken = min(length, end - begin)
            length -= taken
            if not behind or behind[0][1] != fate:
                behind.appendleft([end, fate])
            if begin < end - taken:
                self._fates.append([end - taken, True])
        self._fates += behind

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
            self.pending_events.append((event, shown))
            while self._fates and self._fates[0][0] <= start:
                if self._fates[0][1] == _HELD:
                    break
                self._fates_from = self._fates.popleft()[0]

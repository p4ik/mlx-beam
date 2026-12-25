"""The assistant's earlier turns on their way back into the prompt. A turn holds
reasoning, text for the user and calls in any order. The template is given it so
that the prompt shows the parts in the order the model wrote them - measured on
the template, not assumed."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from typing import Any

from jinja2 import TemplateError

from mlx_beam.api.reasoning import (
    REASONING_KEYS,
    mirror_reasoning,
    renderer_reasoning_keys,
    written_by,
)
from mlx_beam.api.text import route_label
from mlx_beam.api.tool_support import PROBE_TOOL

logger = logging.getLogger(__name__)

# ("reasoning", text), ("text", text) or ("call", index into `tool_calls`).
Part = tuple[str, Any]

# How the template is given text that stands in front of a call.
AS_WRITTEN = "as the model writes it"
TOGETHER = "in the message of the call"
APART = "in a message in front of the call"
BEHIND = "in the message of the call, which the template writes behind the result"
AS_REASONING = "behind the reasoning"
LEFT_OUT = "left out, the template takes none"
# What becomes of the reasoning of earlier turns.
KEPT = "in the prompt, for the turns the template writes it for"

_WHY, _NOTE, _ARGUMENT, _RESULT = (
    f"beam-probe-{word}" for word in ("why", "note", "argument", "result")
)
_CALL = {
    "id": "probe0001",
    "type": "function",
    "function": {"name": "probe", "arguments": {"a": _ARGUMENT}},
}
_RETURNS = {"role": "tool", "tool_call_id": "probe0001", "content": _RESULT}
# A name as functions have it; a client may send a title for people instead.
_PLAIN_NAME = re.compile(r"[^\s<>|]+")


def take_parts(messages: list[dict]) -> dict[int, list[Part]]:
    """What a wire format noted in its messages under `turn`, taken out of them:
    the parts of the turn in their order, by message index."""
    return {i: m.pop("turn") for i, m in enumerate(messages) if "turn" in m}


class Breaks:
    """The line breaks between the texts of one kind in a turn, for a template
    with one place for all of them. Empty parts are none."""

    def __init__(self):
        self._kinds: set[str] = set()
        self._last = ""

    def before(self, kind: str, value: Any) -> str:
        """What goes in front of the turn's next part: a line break where another
        kind stands between it and the last one of its own."""
        if value == "":
            return ""
        is_apart = kind in self._kinds and self._last != kind
        self._kinds.add(kind)
        self._last = kind
        return "\n" if is_apart else ""


def run_on(parts: list[Part], kind: str) -> str:
    """The texts of one kind in one string, with their line breaks."""
    breaks, out = Breaks(), []
    for other, value in parts:
        between = breaks.before(other, value)
        if other == kind and value:
            out += [between, value]
    return "".join(out)


def _message(text: str = "", reasoning: str = "", calls: list | None = None) -> dict:
    message: dict = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    return message


def text_of(content: Any) -> str:
    """The text of a message's content, parts joined."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or ())


def _without(m: dict, *keys: str) -> dict:
    return {k: v for k, v in m.items() if k not in keys}


class _Writer:
    """How one template is given a turn."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._heads = _heads(tokenizer.think_markers)
        self._keys = renderer_reasoning_keys(tokenizer)
        later = {"role": "user", "content": _NOTE}
        markers = tokenizer.think_markers
        edits = getattr(tokenizer, "template_edits", None)
        # What a message of the client's does not tell the template.
        self._unread = edits.keys if edits else ()
        behind = self._render(_message(_NOTE, _WHY), later)
        if not behind and self._render(_message(_NOTE), later):
            # Like a template that reads none, which leaves it out.
            self._unread += REASONING_KEYS
            self._keys = ()
        in_a_loop = self._render(_message(reasoning=_WHY, calls=[_CALL]), _RETURNS)
        self.reasoning = KEPT if _WHY in in_a_loop + behind else LEFT_OUT
        note = next(filter(self._writes, markers.note_keys), None)
        reasoning = next(filter(self._writes, markers.reasoning_keys), None)
        # The keys that make a message one part of a turn, by the part's kind.
        self._part_keys = (
            {"text": note, "reasoning": reasoning} if note and reasoning else {}
        )
        # The edits read these keys, whatever the measurement says.
        has_keys = bool(self._part_keys or (edits and edits.keys))
        if has_keys:
            # Which part of a turn a message is, the server says.
            parts = (*markers.reasoning_keys, *markers.note_keys)
            self._unread += tuple({key for keys in parts for key in keys})
        self.places = {
            reasons: (
                AS_WRITTEN
                if self._part_keys
                else self._place(reasons and "reasoning" not in self._unread)
            )
            for reasons in (True, False)
        }
        # Each call of a turn is a message of its own then, and each result has to
        # name its call.
        self.names_results = has_keys
        self._behind_reasoning = self._probe_behind_reasoning()
        self._takes_empty = bool(self._render(_message(), later))
        if LEFT_OUT in self.places.values():
            logger.warning(
                "the chat template takes no text beside a tool call: a turn that "
                "has both comes back into the prompt without the text"
            )
        elif AS_REASONING in self.places.values():
            logger.warning(
                "the chat template takes no text beside reasoning and a tool call: "
                "a turn that has all three comes back with its text as reasoning"
            )

    def _render(self, *behind: dict, prompt: bool = True) -> str:
        """The conversation of a question and these messages, `prompt` with the
        start of the next turn; nothing where the template refuses it."""
        messages = [{"role": "user", "content": "hi"}, *(dict(m) for m in behind)]
        mirror_reasoning(messages, self._keys)
        try:
            ids = self._tokenizer.apply_chat_template(
                messages,
                tools=[PROBE_TOOL],
                add_generation_prompt=prompt,
                tokenize=True,
            )
            return self._tokenizer.decode(list(ids))
        except Exception:  # noqa: BLE001 - the template's refusal is the verdict
            return ""

    def _writes(self, keys: Mapping) -> bool:
        """Whether the template writes a message with these keys as the part they
        name: behind that name, up to the marker after which a turn goes on."""
        markers = self._tokenizer.think_markers
        name = next(iter(keys.values()))
        template = self._tokenizer.get_chat_template(tools=[PROBE_TOOL])
        try:
            if name not in written_by(template):
                return False
        except TemplateError:
            return False  # it renders nothing, as each chat request will say
        call = _message(calls=[_CALL])
        text = self._render({**_message(_NOTE), **keys}, call, _RETURNS)
        head, _, rest = "".join(text.split()).partition(_NOTE)
        return head.endswith(name + markers.label_end) and rest.startswith(markers.end)

    def _place(self, reasons: bool) -> str:
        """Where text in front of a call goes, in a turn with reasoning or one
        without."""
        why = _WHY if reasons else ""
        order = [_NOTE, _ARGUMENT, _RESULT]
        bare = _message(reasoning=why, calls=[_CALL])
        if why and why in self._render(bare, _RETURNS):
            order.insert(0, why)

        def in_order(*turn: dict) -> bool:
            text = self._render(*turn, _RETURNS)
            places = [text.find(words) for words in order]
            return places[0] >= 0 and places == sorted(set(places))

        together = _message(_NOTE, why, [_CALL])
        if in_order(together):
            return TOGETHER
        apart = (_message(_NOTE, why), _message(calls=[_CALL]))
        if in_order(*apart):
            # Not where the template ends the turn behind the text.
            end = self._render(apart[0], prompt=False).partition(_NOTE)[2].strip()
            behind = self._render(*apart, _RETURNS).partition(_NOTE)[2]
            if not end or end not in behind.partition(_ARGUMENT)[0]:
                return APART
        if _NOTE in self._render(together, _RETURNS):
            return BEHIND  # never lost, unlike the reasoning of earlier turns
        if in_order(_message(reasoning=_joined(why, _NOTE), calls=[_CALL])):
            return AS_REASONING
        return LEFT_OUT if self._render(bare, _RETURNS) else TOGETHER

    def _probe_behind_reasoning(self) -> str:
        """The line break the template itself writes between the reasoning and its
        end marker. The model writes it too, so the reasoning sent out ends in it."""
        end = getattr(self._tokenizer, "think_end", None)
        if not end:
            return ""
        text = self._render(_message(reasoning=_WHY, calls=[_CALL]), _RETURNS)
        between, found, _ = text.partition(_WHY)[2].partition(end)
        return between if found and not between.strip() else ""

    def write(self, m: dict, parts: list[Part] | None, goes_on: bool) -> Iterator[dict]:
        """The assistant's message `m` as the template takes it. `goes_on`: the
        turn has another message behind it."""
        m = _without(m, *self._unread)
        reasoning = next((m[k] for k in REASONING_KEYS if m.get(k)), "")
        calls = m.get("tool_calls") or []
        if parts is None:
            parts = [("reasoning", reasoning), ("text", text_of(m.get("content")))]
            parts += [("call", i) for i in range(len(calls))]
        if not reasoning and self._keys:
            read = [p for part in parts for p in self._read_back(part)]
            if read != parts:
                parts = read
                reasoning = run_on(parts, "reasoning")
                text = run_on(parts, "text")
                m = {**m, "content": text, "reasoning_content": reasoning}
        m = {**m, **{k: self._trimmed(m[k]) for k in REASONING_KEYS if k in m}}
        if self._part_keys:
            parts = [part for part in parts if part[1] != ""]
            yield from self._write_parts(m, parts, goes_on)
            return
        text = text_of(m.get("content"))
        place = self.places[bool(reasoning)] if text and calls else TOGETHER
        if place == APART:
            yield _without(m, "tool_calls")
            yield _message(calls=calls)
        elif place == AS_REASONING:
            joined = self._trimmed(_joined(self._trimmed(reasoning), text))
            bare = _without(m, *REASONING_KEYS)
            yield {**bare, "content": "", "reasoning_content": joined}
        elif place == LEFT_OUT:
            yield {**m, "content": ""}
        elif not (text or calls or (reasoning and self._keys) or self._takes_empty):
            return  # nothing the template writes, and it refuses that
        else:
            yield m

    def _trimmed(self, reasoning: Any) -> Any:
        """The reasoning without the line break the template writes behind it."""
        if isinstance(reasoning, str):
            return reasoning.removesuffix(self._behind_reasoning)
        return reasoning

    def _write_parts(self, m: dict, parts: list[Part], goes_on: bool) -> Iterator[dict]:
        """A message for each part. The last text is the answer, unless the turn
        goes on behind it or waits for the result of a call."""
        kinds = [kind for kind, _ in parts]
        if kinds and kinds[0] == "reasoning":
            kinds = kinds[1:]
        if not parts or (not goes_on and kinds in (["text"], ["call"])):
            yield self._with_call_text(m)  # the template's own form
            return
        ends = not goes_on and not m.get("tool_calls")
        for i, (kind, value) in enumerate(parts):
            if kind == "call":
                yield _message(calls=[m["tool_calls"][value]])
            elif kind == "text" and i == len(parts) - 1 and ends:
                yield self._with_call_text(_message(value))
            else:
                yield {**self._with_call_text(_message(value)), **self._part_keys[kind]}

    def _with_call_text(self, m: dict) -> dict:
        """The answer `m`, which says when each head of a message in it is that of
        a call that did not go out as one: the model wrote it as text."""
        heads = self._heads.finditer(text_of(m.get("content")))
        targets = {self._target(head) for head in heads}
        return {**m, "holds_call_text": True} if targets == {"tool"} else m

    def _target(self, head: re.Match) -> str:
        return route_label(self._tokenizer, head["label"], head["opener"])

    def _read_back(self, part: Part) -> list[Part]:
        """The parts of a text that begins with a block as the model writes it,
        which `--reasoning-field none` sends out; else the part itself."""
        kind, text = part
        markers = self._tokenizer.think_markers
        openers = tuple(o.strip() for o in markers.openers)
        begin = len(text) - len(text.lstrip()) if kind == "text" else 0
        if kind != "text" or not openers or not text.startswith(openers, begin):
            return [part]
        if not markers.label_end:
            block, end, body = text[begin:].partition(markers.end)
            if not end:
                return [part]  # text about the marker, or a block cut in it
            return [("reasoning", block.removeprefix(markers.start)), ("text", body)]
        out: list[Part] = []
        heads = list(self._heads.finditer(text))
        if heads and text[: heads[0].start()].strip():
            out.append(("text", text[: heads[0].start()]))
        for i, head in enumerate(heads):
            is_last = i + 1 == len(heads)
            body = text[head.end() : None if is_last else heads[i + 1].start()]
            target = self._target(head)
            if target == "reasoning":
                block, _, body = body.partition(markers.end)
                out.append(("reasoning", block))
            elif target == "tool":
                body = head.group() + body  # a call that did not go out as one
            out.append(("text", body))
        return out or [part]


def _heads(markers) -> re.Pattern:
    """The heads of messages in a text: an opener with its label, on one line
    and in front of the message's end. A pattern that matches nothing for a
    family without labels."""
    if not markers.label_end:
        return re.compile(r"(?!)")
    to = re.escape((markers.recipient_opener or "").strip()) or r"(?!)"
    end, label_end = re.escape(markers.end), re.escape(markers.label_end)
    control = [o.strip() for o in markers.openers if o != markers.recipient_opener]
    marker = "|".join(map(re.escape, control)) or r"(?!)"
    words = rf"(?:(?!{end}|{marker})[^\n])*?"
    name = rf"(?:(?!{end}|{marker}|{to})[^\n])*?"
    # A recipient with a channel behind it counts where a message begins: in a
    # text about calls, the channel can be the next message's.
    begins = rf"(?:\A\s*|(?<=\n)|(?<={end}))\s?"
    opener = rf"{begins}{to}(?={name}(?:{marker}){words}{label_end})"
    opener += rf"|\s?{to}(?={name}{label_end})|(?:{marker})"
    label = rf"{words}(?:(?:{marker}){words})?"
    return re.compile(rf"(?P<opener>{opener})(?P<label>{label}){label_end}")


def _joined(reasoning: str, text: str) -> str:
    return f"{reasoning}\n\n{text}" if reasoning else text


def _writer(tokenizer) -> _Writer:
    """Kept on the tokenizer after the first call; it has a chat template."""
    cached = getattr(tokenizer, "_turn_writer", None)
    if cached is None:
        cached = _Writer(tokenizer)
        try:
            tokenizer._turn_writer = cached
        except AttributeError:
            pass
    return cached


class _Calls:
    """The calls so far, for the name of the tool that each result has."""

    def __init__(self):
        self._by_id: dict[str, list] = {}  # of the last turn that has the id
        self.end_turn()

    def end_turn(self) -> None:
        self._ids: dict[str, list] = {}
        self._in_order: list = []
        self._answered = 0

    def add(self, calls: list[dict]) -> None:
        if calls and self._answered:
            self.end_turn()
        for call in calls:
            name = call["function"].get("name")
            self._in_order.append(name)
            if call.get("id"):
                names = self._ids.setdefault(str(call["id"]), [])
                names.append(name)
                self._by_id[str(call["id"])] = names

    def named(self, m: dict) -> dict:
        """The result `m` with the name of its tool. The id of the call tells.
        Without one, or with one that two calls have, the client's own word does, if
        it can stand in the head of a message, and else the place."""
        own, call_id = m.get("name"), m.get("tool_call_id")
        names = self._by_id.get(str(call_id), []) if call_id else []
        place, self._answered = self._answered, self._answered + 1
        name = None
        if len(set(map(str, names))) == 1:
            name = names[0]
        elif (
            isinstance(own, str)
            and _PLAIN_NAME.fullmatch(own)
            and (own in names or not names)
        ):
            name = own
        elif (names or not call_id) and place < len(self._in_order):
            name = self._in_order[place]
        m = _without(m, "name")
        return {**m, "name": name} if name else m


def for_template(
    tokenizer, messages: list[dict], parts: dict[int, list[Part]]
) -> list[dict]:
    """The messages with each turn of the assistant as the template writes it in
    the model's order; `parts` as `take_parts` gives them."""
    if not any(m.get("role") in ("assistant", "tool") for m in messages):
        return messages
    writer = _writer(tokenizer)
    out: list[dict] = []
    calls = _Calls()
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            if m.get("role") == "user":
                calls.end_turn()
            elif writer.names_results and m.get("role") == "tool":
                m = calls.named(m)
            out.append(m)
            continue
        calls.add(m.get("tool_calls") or [])
        out.extend(writer.write(m, parts.get(i), i in parts and i + 1 in parts))
    mirror_reasoning(out, renderer_reasoning_keys(tokenizer))
    return out


def describe(tokenizer) -> dict | None:
    """Where text in front of a call goes, by whether the turn has reasoning;
    None without a chat template."""
    if not getattr(tokenizer, "has_chat_template", True):
        return None
    places = _writer(tokenizer).places
    return {"with_reasoning": places[True], "without_reasoning": places[False]}


def describe_reasoning(tokenizer) -> str | None:
    """What becomes of the reasoning of earlier turns; None without a chat
    template."""
    if not getattr(tokenizer, "has_chat_template", True):
        return None
    return _writer(tokenizer).reasoning


def describe_edits(tokenizer) -> dict | None:
    """The version of the authors' chat template whose edits are active, and those
    there are edits for; None for a family without edits."""
    known = tokenizer.think_markers.template_edits
    if not known or not getattr(tokenizer, "has_chat_template", True):
        return None
    active = tokenizer.template_edits
    return {
        "active": active.version if active else None,
        "known": [edits.version for edits in known],
    }

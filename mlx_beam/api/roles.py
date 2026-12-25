"""Message roles: which ones the wire formats admit, and how a template
renders `developer`, several system messages at the start and one inside the
conversation - measured on the template, not assumed."""

from __future__ import annotations

import itertools
import logging
import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

from jinja2 import UndefinedError

from mlx_beam.api.errors import ApiError
from mlx_beam.api.tool_support import PROBE_TOOL

logger = logging.getLogger(__name__)

# OpenAI's chat roles; `developer` is the newer name for `system`.
CHAT_ROLES = ("system", "developer", "user", "assistant", "tool")
SYSTEM_ROLES = ("system", "developer")

_PROBE = [{"role": "developer", "content": "probe"}, {"role": "user", "content": "hi"}]


def check_role(role, where: str, allowed: Sequence[str] = CHAT_ROLES) -> str:
    """The role, or a 400 naming the ones the format admits: a role the
    format does not know is the client's error, whatever a template would
    make of it."""
    if role not in allowed:
        raise ApiError(
            f"{where}.role must be one of {', '.join(allowed)}, not {role!r}",
            param="messages",
        )
    return role


def probe_developer(tokenizer) -> str:
    """How this template takes a `developer` message: "native" when it
    renders it as its own thing (gpt-oss does), "as system" when it
    refuses the role or only renders it the way it renders any unknown
    role (a Qwen template writes the word into the frame; the model never
    saw it). The verdict is the template's source and its rendering, not a
    table."""
    render = getattr(tokenizer, "apply_chat_template", None)
    if render is None:
        return "as system"
    # Compared as ids: a renderer without template text (mistral-common)
    # only renders ids, and warns when asked for text.
    try:
        as_developer = render(_PROBE, add_generation_prompt=True, tokenize=True)
    except Exception:  # noqa: BLE001 - the template's refusal is the verdict
        return "as system"
    as_system = render(
        [{"role": "system", "content": "probe"}, _PROBE[1]],
        add_generation_prompt=True,
        tokenize=True,
    )
    if as_developer == as_system:
        return "native"
    from mlx_beam.api.reasoning import _template_source

    return "native" if "developer" in _template_source(tokenizer) else "as system"


def developer_rendering(tokenizer) -> str:
    """The probe's result, kept on the tokenizer after the first call."""
    cached = getattr(tokenizer, "_developer_rendering", None)
    if cached is None:
        cached = probe_developer(tokenizer)
        try:
            tokenizer._developer_rendering = cached
        except AttributeError:
            pass
    return cached


# Several system messages at the start.
ONE_BY_ONE = "one by one"
AS_ONE = "joined into one"
# Where a system message inside the conversation is written.
IN_PLACE = "in place"
IN_USER = "in the user message"
AS_USER = "as a user message"
IN_NEXT = "in the next user message"
IN_RESULT = "in the tool result"
# Without a template that keeps its place. Behind a tool or an assistant message
# a user message that follows takes it, else it is a user message of its own.
_FALLBACK = {"user": IN_USER, "tool": AS_USER, "assistant": IN_NEXT}

# Three words that no template writes, no two with the same first letter: what a
# prompt has more than another one then never starts or ends inside a word.
_LAST, _NOTE, _NEXT = "vanilla", "hearsay", "quartz"
_HEAD = {"role": "system", "content": "hi"}
_ASKS = {"role": "user", "content": "hi"}
_ANSWERS = {"role": "assistant", "content": "hi"}
_CALLS = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "hm",
    "tool_calls": [
        {
            "id": "probe0001",
            "type": "function",
            "function": {"name": "probe", "arguments": {"a": "b"}},
        }
    ],
}
_TOOLS: tuple[dict, dict] = ({}, {"tools": [PROBE_TOOL]})
_RETURNS = {"role": "tool", "tool_call_id": "probe0001", "content": _LAST}
# By the role in front of the system message: the turns up to it, and what may
# follow it.
_CONVERSATIONS: dict[str, tuple[list[dict], list[dict]]] = {
    "user": (
        [{**_ASKS, "content": _LAST}],
        [{**_ANSWERS, "content": _NEXT}, _ASKS],
    ),
    "tool": (
        [_ASKS, _CALLS, _RETURNS],
        [{**_ANSWERS, "content": _NEXT}, _ASKS],
    ),
    "assistant": (
        [_ASKS, {**_ANSWERS, "content": _LAST}],
        [{**_ASKS, "content": _NEXT}],
    ),
}


@dataclass(frozen=True)
class Coverage:
    """How much of a template a measurement tried: of the names it reads, each only
    as true and as false, and of the combinations of the switches among them."""

    names: int = 0
    names_tried: int = 0
    combinations: int = 0
    combinations_tried: int = 0

    @property
    def is_full(self) -> bool:
        return (self.names, self.combinations) == (
            self.names_tried,
            self.combinations_tried,
        )


@dataclass(frozen=True)
class SystemPlaces:
    """How a template takes system messages: several at the start, and one inside
    the conversation by the role of the message in front of it. `developer`: where
    a `developer` message stands as one, "start" for behind another one there.
    `unmeasured`: where no prompt told, so that the fallback holds."""

    start: str = AS_ONE
    inside: Mapping[str, str] = MappingProxyType(_FALLBACK)
    developer: frozenset[str] = frozenset()
    unmeasured: frozenset[str] = frozenset({"start", *_FALLBACK})
    coverage: Coverage = Coverage()

    def role_at(self, place: str, role: str) -> str | None:
        """What the template gets a system message of `role` as; None: no system
        message can stand there."""
        if role == "developer" and place in self.developer:
            return role
        taken = self.start if place == "start" else self.inside[place]
        return "system" if taken in (ONE_BY_ONE, IN_PLACE) else None


class _Probe:
    """Compares whole prompts of a template, one with a message more, in one
    position of its switches."""

    def __init__(self, tokenizer, switches: Mapping[str, Any]):
        from mlx_beam.api.reasoning import renderer_reasoning_keys

        self.tokenizer = tokenizer
        self.switches = switches
        self.reasoning_keys = renderer_reasoning_keys(tokenizer)

    def render(self, turns: list[dict], prompt: bool = False, **more) -> list[int]:
        return list(
            self.tokenizer.apply_chat_template(
                turns,
                add_generation_prompt=prompt,
                tokenize=True,
                **{**self.switches, **more},
            )
        )

    def renders(self, turns: list[dict]) -> bool:
        try:
            self.render(turns)
        except Exception:  # noqa: BLE001 - the template's refusal is the verdict
            return False
        return True

    def is_marked(self, role: str, turns: list[dict]) -> bool:
        """Whether the prompt tells a message of `role` from one of the user."""
        try:
            return self.render([*turns, {"role": role, "content": _NOTE}]) != (
                self.render([*turns, {"role": "user", "content": _NOTE}])
            )
        except Exception:  # noqa: BLE001 - one of the two is refused
            return True

    def conversation(self, role: str) -> list[dict]:
        return self.prepared(_CONVERSATIONS[role][0])

    def prepared(self, turns: list[dict]) -> list[dict]:
        """The turns with their reasoning where this format reads it."""
        from mlx_beam.api.reasoning import REASONING_KEYS, mirror_reasoning

        turns = [dict(m) for m in turns]
        mirror_reasoning(turns, self.reasoning_keys)
        if not self.renders([_HEAD, *turns]):  # a format may take no reasoning
            for m in turns:
                for key in REASONING_KEYS:
                    m.pop(key, None)
        return turns

    def adds_only(
        self, turns: list[dict], note: dict, later: list[dict], tools: dict
    ) -> bool | None:
        """Whether `note` between `turns` and `later` adds itself to the prompt and
        nothing else; None where the template refuses the two without it."""
        try:
            without = self.render([*turns, *later], **tools)
        except Exception:  # noqa: BLE001 - no such prompt
            return None
        last = turns[-1]
        reminded = {**last, "content": _joined(last["content"], _as_reminder(_NOTE))}
        try:
            written = self.render([*turns, note, *later], **tools)
            if not later:
                asked = self.render([*turns, note], prompt=True, **tools)
                if asked[: len(written)] != written:
                    return False
            # Some templates write the tools again behind every system message: it
            # may take no more room than the reminder in its place.
            room = len(self.render([*turns[:-1], reminded, *later], **tools))
        except Exception:  # noqa: BLE001 - the template's refusal is the verdict
            return False
        start = _common(without, written)
        end = start + len(written) - len(without)
        return (
            written[end:] == without[start:]
            and len(written) <= room
            and _LAST in self.tokenizer.decode(written[:start])
            and self.tokenizer.decode(written[start:end]).count(_NOTE) == 1
        )

    def keeps(self, role: str, turns: list[dict], laters, heads) -> bool | None:
        """Whether a message of `role` behind `turns` adds only itself in every
        conversation: with and without tools and a system prompt, at the end and
        once the conversation goes on. None where the template takes none."""
        note = {"role": role, "content": _NOTE}
        kept = None
        for head, later, tools in itertools.product(heads, laters, _TOOLS):
            verdict = self.adds_only([*head, *turns], note, later, tools)
            if verdict is False:
                return False
            kept = kept or verdict
        return kept

    def inside(self, role: str, note_role: str) -> bool | None:
        later = _CONVERSATIONS[role][1]
        turns = self.conversation(role)
        if note_role != "user" and not self.is_marked(note_role, [_HEAD, *turns]):
            return False
        return self.keeps(note_role, turns, ([], later), ([_HEAD], []))

    def start(self, note_role: str) -> bool | None:
        first = {**_HEAD, "content": _LAST}
        return self.keeps(note_role, [first], ([{**_ASKS, "content": _NEXT}],), ([],))


def _common(a: list[int], b: list[int]) -> int:
    pairs = enumerate(zip(a, b, strict=False))
    return next((i for i, (x, y) in pairs if x != y), min(len(a), len(b)))


# How many names of a template, and how many positions of the switches among them,
# a measurement tries. At both bounds it took 2230 renders of a few turns, each up
# to 0.8 ms on 17 tokenizers (2026-12-24, M5 Ultra).
_MAX_NAMES = 32
_MAX_POSITIONS = 8
# What stands for a prompt that the template refuses, and for one where it does with
# a value what a boolean cannot, such as adding it to a text.
_REFUSED = None
_UNFIT = ()


def _positions(
    tokenizer, args: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], Coverage]:
    """`args`, then with the switches changed that make this template write the
    same conversation another way: one, two, and so on."""
    from mlx_beam.api.reasoning import template_variables

    usual = _Probe(tokenizer, args)
    turns = usual.conversation("tool")
    if not usual.renders([_HEAD, *turns]):  # a format without tools
        turns = usual.prepared([_ASKS, {**_ANSWERS, "reasoning_content": "hm"}])
    asks, note = ({"role": r, "content": _NOTE} for r in ("user", "system"))
    bare, tools = _TOOLS
    asked = [
        ([_HEAD, *turns], tools),
        (turns, tools),
        ([_HEAD, *turns, note], tools),
        ([_HEAD, *turns, asks], tools),
        ([_HEAD, *turns, asks], bare),
    ]

    def written(position: Mapping[str, Any]) -> list[list[int] | tuple | None]:
        probe, prompts = _Probe(tokenizer, position), []
        for conversation, more in asked:
            try:
                prompts.append(probe.render(conversation, prompt=True, **more))
            except (TypeError, UndefinedError):
                prompts.append(_UNFIT)
            except Exception:  # noqa: BLE001 - a refusal is a way to write it too
                prompts.append(_REFUSED)
        return prompts

    def says(prompts: list[list[int] | tuple | None], value: bool) -> int:
        return tokenizer.decode(prompts[0] or []).count(str(value))

    def changes(base, name: str) -> Iterator[tuple[tuple[str, bool], bool]]:
        """The values of `name` that change a prompt, each with whether every
        conversation without the message still renders."""
        position, before = base
        for value in (True, False):
            after = written({**position, name: value})
            pairs = list(zip(after, before, strict=True))
            # A text or a table to fill in is no switch.
            is_filled_in = says(after, value) > says(before, value) or any(
                a == _UNFIT and b for a, b in pairs
            )
            # Where nothing renders, no conversation needs a place.
            if after != before and any(after) and not is_filled_in:
                yield (name, value), not any(b and not a for a, b in pairs[:2])

    bases = [(dict(args), written(args))]
    found = dict(changes(bases[0], "enable_thinking"))
    # A switch may count only with thinking on, or only with it off.
    for name, value in [change for change, fits in found.items() if fits][:1]:
        other = {**args, name: value}
        bases.append((other, written(other)))
    others = (n for n in template_variables(tokenizer) if n != "enable_thinking")
    names = ["enable_thinking", *others]
    for name in names[1:_MAX_NAMES]:
        for change, fits in itertools.chain(*(changes(b, name) for b in bases)):
            found[change] = found.get(change, False) or fits
    changed = [change for change, fits in found.items() if fits]
    positions = (
        {**args, **dict(some)}
        for size in range(len(changed) + 1)
        for some in itertools.combinations(changed, size)
        if len(dict(some)) == size
    )
    tried = list(itertools.islice(positions, _MAX_POSITIONS))
    # A value that breaks a conversation is not tried, and counts as left out.
    values = Counter(name for name, _ in found)
    combinations = math.prod(count + 1 for count in values.values())
    names_tried = min(len(names), _MAX_NAMES)
    return tried, Coverage(len(names), names_tried, combinations, len(tried))


def _measure(tokenizer, args: Mapping[str, Any]) -> SystemPlaces:
    """A place holds in every position of the switches: a conversation can change
    one, and a message that moved then would change the prompt in front of it."""
    positions, coverage = _positions(tokenizer, args)
    probes = [_Probe(tokenizer, position) for position in positions]

    def holds(asked: Callable[[_Probe], bool | None]) -> bool | None:
        kept = None
        for probe in probes:
            verdict = asked(probe)
            if verdict is False:
                return False
            kept = kept or verdict
        return kept

    inside, unmeasured = {}, set()
    for role, fallback in _FALLBACK.items():
        verdict = holds(lambda p, role=role: p.inside(role, "system"))
        if verdict is None:
            unmeasured.add(role)
        elif verdict:
            fallback = IN_PLACE
        elif role == "tool" and not holds(lambda p: p.inside("tool", "user")):
            # A user message here would change what stands in front of it:
            # templates drop the reasoning before the last user message, or move
            # the tools.
            if probes[0].renders([_HEAD, *probes[0].conversation(role)]):
                fallback = IN_RESULT
        inside[role] = fallback
    developer: set[str] = set()
    if developer_rendering(tokenizer) == "native":
        developer = {
            role
            for role in inside
            if holds(lambda p, role=role: p.inside(role, "developer"))
        }
        if holds(lambda p: p.start("developer")):
            developer.add("start")
    verdict = holds(lambda p: p.start("system"))
    if verdict is None:
        unmeasured.add("start")
    start = ONE_BY_ONE if verdict else AS_ONE
    return SystemPlaces(
        start, inside, frozenset(developer), frozenset(unmeasured), coverage
    )


def measure_system_places(tokenizer, args: Mapping[str, Any]) -> SystemPlaces:
    """Where this template takes system messages, with `args` for every render, as
    the server hands them on; kept on the tokenizer."""
    from mlx_beam.api.reasoning import EFFORT_KWARGS

    if getattr(tokenizer, "apply_chat_template", None) is None:
        return SystemPlaces()
    # An effort word goes to the template translated, and moves no message.
    args = {name: v for name, v in args.items() if name not in EFFORT_KWARGS}
    places = _measure(tokenizer, args)
    if not (tried := places.coverage).is_full:
        logger.warning(
            "the place of a system message was measured with %d of %d names that the "
            "chat template reads and %d of %d combinations of its switches",
            tried.names_tried,
            tried.names,
            tried.combinations_tried,
            tried.combinations,
        )
    try:
        tokenizer._system_places = places
    except AttributeError:
        pass
    return places


def system_places(tokenizer) -> SystemPlaces:
    """What the server measured at its start."""
    kept = getattr(tokenizer, "_system_places", None)
    return measure_system_places(tokenizer, {}) if kept is None else kept


def _as_reminder(content: Any) -> Any:
    """A system message for a place where the user or a tool speaks: marked as
    agent clients mark such text for servers without the role."""
    head, tail = "<system-reminder>\n", "\n</system-reminder>"
    if isinstance(content, str):
        return f"{head}{content}{tail}"
    text = {"type": "text"}
    return [{**text, "text": head}, *content, {**text, "text": tail}]


def _joined(*contents: Any) -> Any:
    contents = [c for c in contents if c]
    if len(contents) < 2:
        return contents[0] if contents else ""
    if all(isinstance(c, str) for c in contents):
        return "\n\n".join(contents)
    parts: list[dict] = []
    for content in contents:
        if parts:
            parts.append({"type": "text", "text": "\n\n"})
        text = [{"type": "text", "text": content}]
        parts += text if isinstance(content, str) else content
    return parts


def says_something(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    return any(p.get("type") != "text" or p["text"].strip() for p in content or ())


def _place(turns: list[dict], places: SystemPlaces) -> list[dict]:
    """The turns with the system messages where the template can write them, those
    in a row together. What stands in front of them never changes with a later
    turn, so the prompt cache keeps reading it."""
    rows = itertools.groupby(turns, lambda m: m["role"] in SYSTEM_ROLES)
    groups = [(is_system, list(row)) for is_system, row in rows]
    out: list[dict] = []
    before = ""
    held: Any = ""  # for the user message that follows
    for i, (is_system, row) in enumerate(groups):
        if not is_system:
            if held:
                row[0] = {**row[0], "content": _joined(held, row[0]["content"])}
                held = ""
            out += row
            before = row[-1]["role"]
            continue
        taken = [places.role_at(before, m["role"]) for m in row]
        if None not in taken:
            pairs = zip(row, taken, strict=True)
            out += ({**m, "role": role} for m, role in pairs)
            continue
        said = [m["content"] for m in row if says_something(m["content"])]
        if not said:
            continue
        reminders = _joined(*map(_as_reminder, said))
        after = groups[i + 1][1][0]["role"] if i + 1 < len(groups) else ""
        if places.inside[before] not in (AS_USER, IN_NEXT):
            out[-1] = {**out[-1], "content": _joined(out[-1]["content"], reminders)}
        elif after == "user":
            held = reminders
        else:
            out.append({"role": "user", "content": reminders})
    return out


def for_template(tokenizer, messages: list[dict]) -> list[dict]:
    """The messages as the template should see them: `developer` stays
    where the template knows it, becomes `system` where it does not, and each
    system message goes where the template can write it."""
    if developer_rendering(tokenizer) != "native":
        messages = [
            {**m, "role": "system"} if m.get("role") == "developer" else m
            for m in messages
        ]
    first = next(
        (i for i, m in enumerate(messages) if m.get("role") not in SYSTEM_ROLES),
        len(messages),
    )
    start, turns = messages[:first], messages[first:]
    inside = any(m.get("role") in SYSTEM_ROLES for m in turns)
    if len(start) < 2 and not inside:
        return messages
    places = system_places(tokenizer)
    taken = [places.role_at("start", m["role"]) for m in start[1:]]
    if None in taken:
        content = _joined(*(m["content"] for m in start))
        start = [{**start[0], "content": content}]
    else:
        pairs = zip(start[1:], taken, strict=True)
        start = [*start[:1], *({**m, "role": role} for m, role in pairs)]
    return [*start, *_place(turns, places)]


def last_turn(messages: list[dict]) -> str:
    """The role of the message the model answers; a system message behind it
    belongs to its turn."""
    roles = (m["role"] for m in reversed(messages) if m["role"] not in SYSTEM_ROLES)
    return next(roles, "")


def follows_answer(messages: list[dict]) -> bool:
    """Whether the message to answer is the user's, after a turn that ended: neither
    the first question nor one in the middle of a loop of tools."""
    turns = [m for m in messages if m["role"] not in SYSTEM_ROLES]
    before = list(turns)
    while before and before[-1]["role"] == "user":
        before.pop()
    if not before or len(before) == len(turns):
        return False
    return before[-1]["role"] == "assistant" and not before[-1].get("tool_calls")


def describe(tokenizer) -> dict:
    """The places that were measured, null for the others."""
    places = system_places(tokenizer)
    found = {
        place: None if place in places.unmeasured else taken
        for place, taken in {"start": places.start, **places.inside}.items()
    }
    return {
        "developer": developer_rendering(tokenizer),
        "system_at_start": found.pop("start"),
        "system_inside": {f"after_{role}": taken for role, taken in found.items()},
        # Where fewer were tried than there are, a place may not hold for the rest.
        "system_measured": asdict(places.coverage),
    }

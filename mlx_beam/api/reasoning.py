"""What a request says about thinking, and what the chat template can take.

Three things live here: the aliases clients use for the same limits, the
effort levels mapped onto what a template accepts, and the mirroring of a
conversation's earlier reasoning into the message keys the renderer reads.
The engine never invents reasoning; it only copies what the client sent
into a key the client left empty.
"""

from __future__ import annotations

import contextlib
import inspect
import re
from dataclasses import dataclass
from functools import lru_cache

from jinja2 import Environment, TemplateSyntaxError, meta, nodes
from jinja2.ext import Extension
from jinja2.parser import Parser

from mlx_beam.api.errors import ApiError
from mlx_beam.renderer import prompt_format

# The effort words a request may send, in order of strength; `ultra` sits
# with `max`. What a template makes of them is measured at load, not
# assumed (probe_effort).
ORDINAL = ("minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_ALIASES = {"ultra": "max"}
# Words that mean thinking off.
EFFORT_OFF = ("none", "false", "off")
# The keys earlier assistant turns carry their thinking in, most specific
# first: that order decides which value fills a key the client left empty.
REASONING_KEYS = ("reasoning_content", "thinking", "reasoning")
# Kwarg names a template may take the effort under, searched in its source.
EFFORT_KWARGS = ("reasoning_effort", "reasoning_strength", "thinking_budget")
# Words the probe renders with, the client's vocabulary plus what some
# templates call the rungs; a template that validates says which it takes.
PROBE_WORDS = ORDINAL + ("ultra", "moderate")

# When a validating template rejects a level at request time after all
# (tools in the context, say), the next rung is tried: up first, then down.
EFFORT_LADDER = {
    "minimal": ("minimal", "low", "medium"),
    "low": ("low", "minimal", "medium"),
    "medium": ("medium", "moderate", "high", "low"),
    "high": ("high", "xhigh", "medium"),
    "xhigh": ("xhigh", "max", "high", "medium"),
    "max": ("max", "ultra", "xhigh", "high"),
    "ultra": ("ultra", "max", "xhigh", "high"),
}


@dataclass(frozen=True)
class EffortCapability:
    """What the loaded model's template does with an effort: nothing (no
    kwarg in its source), takes it under `kwarg` without checking, or
    checks it against a set (`levels` - the words it rendered, `rejected`
    the ones it refused)."""

    source: str  # "template" or "none"
    kwarg: str | None = None
    validates: bool = False
    levels: tuple[str, ...] = ()

    @property
    def takes_words(self) -> bool:
        """Whether the kwarg takes an effort word at all: a `reasoning_*`
        name does, a token budget (`thinking_budget`) does not."""
        return bool(self.kwarg) and self.kwarg.startswith("reasoning_")

    def describe(self) -> dict:
        if self.source == "none":
            return {"source": "none"}
        out = {"source": self.source, "kwarg": self.kwarg, "validates": self.validates}
        if not self.takes_words:
            out["takes"] = "tokens"
        if self.validates:
            out["levels"] = list(self.levels)
        return out


# message.thinking, message["thinking"], msg.get("thinking"): an access, not
# the word in prose (an ellipsis before it is prose).
_KEY_READ = re.compile(
    r"""(?:(?<!\.)\.|\[\s*['"]|get\(\s*['"])(reasoning_content|thinking|reasoning)(?![\w])"""
)


def _template_source(tokenizer) -> str:
    renderer = getattr(tokenizer, "_chat_template", None)
    if callable(renderer):
        try:
            return inspect.getsource(inspect.getmodule(renderer))
        except (OSError, TypeError):
            return ""
    template = getattr(tokenizer, "chat_template", None)
    return template if isinstance(template, str) else ""


def _declared(tokenizer, name: str, kind: type):
    """What a renderer of the engine's own declares it reads (Qwen4's
    format): its effort kwarg, its reasoning keys. None for a template."""
    value = getattr(tokenizer, name, None)
    return value if isinstance(value, kind) else None


def probe_effort(tokenizer) -> EffortCapability:
    """Measured once per model: the kwarg the template reads the effort
    from (found in its source), then a one-turn conversation rendered with
    every probe word - what renders is accepted, what raises is rejected.
    A template that rejects nothing does not check; its accepted set says
    nothing about the model and is not reported as levels."""
    source = _template_source(tokenizer)
    kwarg = _declared(tokenizer, "effort_kwarg", str) or next(
        (k for k in EFFORT_KWARGS if k in source), None
    )
    if kwarg is None:
        # Another reasoning_* name read as a variable, not a message key
        # (`message.reasoning_content` is the turn's own field).
        for m in re.finditer(r"""(?<![\.\w'"\[])(reasoning_[a-z_]+)\b""", source):
            if m.group(1) not in REASONING_KEYS:
                kwarg = m.group(1)
                break
    if kwarg is None:
        return EffortCapability("none")
    if not kwarg.startswith("reasoning_"):
        # A budget in tokens, not a word: reported, never probed with words.
        return EffortCapability("template", kwarg, False)
    accepted, rejected = [], []
    for word in PROBE_WORDS:
        try:
            tokenizer.apply_chat_template(
                [{"role": "user", "content": "hi"}],
                add_generation_prompt=True,
                tokenize=False,
                **{kwarg: word},
            )
            accepted.append(word)
        except Exception:  # noqa: BLE001 - the template's verdict is the data
            rejected.append(word)
    return EffortCapability("template", kwarg, bool(rejected), tuple(accepted))


def effort_capability(tokenizer) -> EffortCapability:
    """The probe's result, kept on the tokenizer after the first call."""
    cached = getattr(tokenizer, "_effort_capability", None)
    if cached is None:
        cached = probe_effort(tokenizer)
        try:
            tokenizer._effort_capability = cached
        except AttributeError:
            pass
    return cached


def normalise_effort(effort, field: str = "reasoning_effort") -> str | None:
    """The request's effort word, checked against the vocabulary; None for
    thinking off. Unknown words are refused with the list that applies,
    under `field`, the name the surface gives the word."""
    if effort is None:
        return None
    if isinstance(effort, bool):
        return "xhigh" if effort else None
    word = str(effort).lower()
    if word in EFFORT_OFF:
        return None
    if word not in ORDINAL and word not in EFFORT_ALIASES:
        raise ApiError(
            f"unknown {field} {effort!r}; one of "
            f"{', '.join(EFFORT_OFF + ORDINAL + tuple(EFFORT_ALIASES))}",
            param=field,
        )
    return word


def _rank(word: str) -> int:
    return ORDINAL.index(EFFORT_ALIASES.get(word, word))


def translate_effort(word: str, cap: EffortCapability) -> str | None:
    """The value the template gets for the client's word: the word itself
    when the template takes it unchecked (OpenAI's vocabulary, which such
    models were trained on) or accepts it; else the nearest accepted rung
    on the ordinal ladder, up first, then down. None: the template knows
    no effort, the kwarg stays out."""
    if cap.source == "none" or not cap.takes_words:
        return None  # no kwarg, or one that takes a token count, not a word
    if not cap.validates or word in cap.levels:
        return word
    accepted = [w for w in cap.levels if w in ORDINAL or w in EFFORT_ALIASES]
    if not accepted:
        return word  # it rejected everything we know: leave it to the ladder
    rank = _rank(word)
    up = sorted((w for w in accepted if _rank(w) >= rank), key=_rank)
    down = sorted((w for w in accepted if _rank(w) < rank), key=_rank, reverse=True)
    return (up or down)[0]


def is_effort_rejection(error: BaseException) -> bool:
    text = str(error).lower()
    # Qwen4's error for a switch and a word that contradict each other: no
    # other rung renders the pair, the request fails.
    if "conflict thinking settings" in text:
        return False
    return "reasoning effort" in text or "reasoning_effort" in text


def effort_candidates(level: str) -> tuple[str, ...]:
    return EFFORT_LADDER.get(level, (level,))


def effort_contradiction(
    switch,
    word,
    switch_field: str = "enable_thinking",
    effort_field: str = "reasoning_effort",
) -> str | None:
    """Why a thinking switch and an effort word say both ways at once, or
    None when they agree or one is missing. An unknown word is a 400."""
    if switch is None or word is None:
        return None
    level = normalise_effort(word, effort_field)
    if switch is False and level is not None:
        return (
            f"{switch_field}: false and {effort_field}: {str(word).lower()} "
            f"contradict each other; send one of them ({effort_field}: off "
            "also switches the reasoning off)"
        )
    if switch is True and level is None:
        return (
            f"{switch_field}: true and {effort_field}: {str(word).lower()} "
            "contradict each other; send one of them"
        )
    return None


def server_effort_problem(args: dict) -> str | None:
    """Why `--chat-template-args` cannot be the switch and effort word of a
    format that checks the pair (Qwen4): a switch that is no boolean, an
    unknown word, or a pair that contradicts itself. None when it can."""
    switch, word = args.get("enable_thinking"), args.get("reasoning_effort")
    if switch is not None and not isinstance(switch, bool):
        return "enable_thinking must be true or false"
    try:
        normalise_effort(word)
        return effort_contradiction(switch, word)
    except ApiError as e:
        return e.message


class _Generation(Extension):
    """The tag transformers adds for training, `{% generation %}`: its body is
    rendered as if it stood without."""

    tags = {"generation"}

    def parse(self, parser: Parser) -> list[nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


# The tags a template may use under transformers.
_JINJA = Environment(extensions=["jinja2.ext.loopcontrols", _Generation])
# The arguments beam reads itself, whatever the template does with them.
THINKING_ARGS = ("enable_thinking", "thinking", *EFFORT_KWARGS)


def _names_read(template: str) -> set[str]:
    return meta.find_undeclared_variables(_JINJA.parse(template))


def unread_template_args(
    tokenizer, args: dict, image_template: str | None = None
) -> list[str]:
    """The entries of `--chat-template-args` that neither this tokenizer's template
    nor the one for requests with images reads. None of them where nothing tells
    what it reads."""
    render = getattr(
        getattr(tokenizer, "_tokenizer", None), "apply_chat_template", None
    )
    template = getattr(tokenizer, "chat_template", None)
    if render is None or callable(getattr(tokenizer, "_chat_template", None)):
        return []
    if isinstance(template, str):
        try:
            read = _names_read(template)
        except TemplateSyntaxError:  # It renders nothing, whatever the names.
            return []
        if image_template is not None:
            with contextlib.suppress(TemplateSyntaxError):
                read |= _names_read(image_template)
    elif prompt_format(tokenizer).is_built_in:
        read = set()  # Its signature names all it reads.
    else:
        return []
    known = {*read, *THINKING_ARGS, *inspect.signature(render).parameters}
    return [name for name in args if name not in known]


def _server_error(problem: str) -> ApiError:
    # The start refuses these arguments (cli.check_effort_default); a caller that
    # builds the defaults itself still gets the server's error, not the client's.
    return ApiError(f"--chat-template-args: {problem}", status=500, type="server_error")


def _level(word) -> str | None:
    level = normalise_effort(word)
    return None if level is None else EFFORT_ALIASES.get(level, level)


def refuse_named_twice(twice) -> None:
    """A 400 when the request sent its switch or its effort word under two
    names that say two things; `twice` holds ((field, value), (field,
    value)) pairs. A word that is unknown is refused on its own."""
    for (field, value), (other, other_value) in twice:
        if field.endswith("enable_thinking"):
            same = not isinstance(value, bool) or value == other_value
        else:
            try:
                same = _level(value) == _level(other_value)
            except ApiError:
                same = True
        if not same:
            raise ApiError(
                f"{field}: {str(value).lower()} and {other}: "
                f"{str(other_value).lower()} contradict each other; send one of them",
                param=field,
            )


def settle_effort_switch(
    kwargs: dict,
    switch,
    word,
    cap: EffortCapability,
    switch_field: str = "enable_thinking",
    effort_field: str = "reasoning_effort",
) -> bool | None:
    """For a format whose effort word `off` is its switch and in which any
    other word contradicts a switch that is off (Qwen4): `kwargs`, changed
    in place, end with one pair the format takes. `switch` and `word` are
    what the request itself sent; a server default in `kwargs` yields to
    either, and a request that says both ways at once is a 400 naming both
    fields. A server default the start would refuse is a 500. Returns
    whether the request asked for thinking (None: it said nothing)."""
    if switch is not None and not isinstance(switch, bool):
        return None  # the format refuses such a value with its own words
    conflict = effort_contradiction(switch, word, switch_field, effort_field)
    if conflict:
        raise ApiError(conflict, param=effort_field)
    if word is not None:
        level = normalise_effort(word, effort_field)
        on, asked = level is not None, level is not None
    elif switch is not None:
        on = asked = switch
        level = None
        default = kwargs.get("reasoning_effort")
        if on and default is not None:
            # The server's level stands under the request's switch; its off yields.
            try:
                level = normalise_effort(default)
            except ApiError as e:
                raise _server_error(e.message) from None
    else:
        asked = None
        problem = server_effort_problem(kwargs)
        if problem:
            raise _server_error(problem)
        default_switch = kwargs.get("enable_thinking")
        default_word = kwargs.get("reasoning_effort")
        level = None if default_word is None else normalise_effort(default_word)
        on = default_switch is not False and (default_word is None or level is not None)
    kwargs.pop("reasoning_effort", None)
    kwargs["enable_thinking"] = on
    if on and level is not None:
        kwargs["reasoning_effort"] = translate_effort(level, cap) or level
    return asked


# The words clients send for the switch, read as vllm-mlx and oMLX read them.
SWITCH_WORDS = {
    **dict.fromkeys(("true", "yes", "on", "1", "t", "y"), True),
    **dict.fromkeys(("false", "no", "off", "0", "f", "n"), False),
}


def read_switch(value, field: str = "enable_thinking") -> bool:
    """The thinking switch as a bool: JSON true or false, 1 or 0 (also as
    1.0 or 0.0), or one of `SWITCH_WORDS` in any case; anything else is a
    400 that names `field`."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.lower() in SWITCH_WORDS:
        return SWITCH_WORDS[value.lower()]
    raise ApiError(f"{field} must be true or false, not {value!r}", param=field)


def read_aliases(body: dict) -> dict:
    """The four request aliases, resolved to our names. An explicit name wins
    over its alias, so a client sending both gets what it wrote out."""
    out: dict = {}
    reasoning = body.get("reasoning")
    reasoning = reasoning if isinstance(reasoning, dict) else {}
    if body.get("reasoning_effort") is not None:
        out["reasoning_effort"] = body["reasoning_effort"]
    elif reasoning.get("effort") is not None:
        out["reasoning_effort"] = reasoning["effort"]
    for key in ("max_reasoning_tokens", "thinking_token_budget"):
        if body.get(key) is not None:
            out["max_reasoning_tokens"] = body[key]
            break
    else:
        if reasoning.get("max_tokens") is not None:
            out["max_reasoning_tokens"] = reasoning["max_tokens"]
    if body.get("enable_thinking") is not None:
        out["enable_thinking"] = read_switch(body["enable_thinking"])
    return out


@lru_cache(maxsize=16)
def _keys_in_source(source: str) -> tuple[str, ...]:
    found = set(_KEY_READ.findall(source))
    return tuple(k for k in REASONING_KEYS if k in found)


def renderer_reasoning_keys(tokenizer) -> tuple[str, ...]:
    """Which of the reasoning keys the chat template reads from a message:
    looked up in the Jinja text or the source of a Python renderer, or as
    a renderer of the engine's own declares them."""
    declared = _declared(tokenizer, "reasoning_keys_read", tuple)
    if declared is not None:
        return declared
    return _keys_in_source(_template_source(tokenizer))


def mirror_reasoning(messages: list[dict], keys_read: tuple[str, ...]) -> None:
    """Copy an assistant turn's reasoning into the keys the renderer reads
    and the client left empty; keys the client filled stay as sent."""
    if not keys_read:
        return
    for m in messages:
        if m.get("role") != "assistant":
            continue
        source = next(
            (m[k] for k in REASONING_KEYS if isinstance(m.get(k), str) and m[k]),
            None,
        )
        if source is None:
            continue
        for key in keys_read:
            if not m.get(key):
                m[key] = source

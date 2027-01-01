"""What a request says about thinking, and what the chat template can take.

Four things live here: the aliases clients use for the same limits, the
template arguments a client or the server may give, the effort levels mapped
onto what a template accepts, and the mirroring of a conversation's earlier
reasoning into the message keys the renderer reads.
The engine never invents reasoning; it only copies what the client sent
into a key the client left empty.
"""

from __future__ import annotations

import contextlib
import inspect
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache, lru_cache
from types import MappingProxyType
from typing import Any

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
OFF_WORD = "none"
EFFORT_OFF = (OFF_WORD, "false", "off")
# The effort that says how much a model thinks and never whether, as at Anthropic:
# clients send it with every request. It takes no word for off.
LEVEL_FIELD = "output_config.effort"
# The keys earlier assistant turns carry their thinking in, most specific
# first: that order decides which value fills a key the client left empty.
REASONING_KEYS = ("reasoning_content", "thinking", "reasoning")
# Kwarg names a template may take the effort under, searched in its source.
EFFORT_KWARGS = ("reasoning_effort", "reasoning_strength", "thinking_budget")
# The names templates have for the thinking switch.
SWITCH_KWARGS = frozenset({"enable_thinking", "thinking"})
# Words the probe renders with, the client's vocabulary plus what some
# templates call the rungs; a template that validates says which it takes.
PROBE_WORDS = ORDINAL + ("ultra", "moderate")


@dataclass(frozen=True)
class EffortCapability:
    """What the loaded model's template does with an effort: nothing (no
    kwarg in its source), takes it under `kwarg` without checking, or
    checks it against a set (`levels` - the words it rendered, `rejected`
    the ones it refused). A renderer without a template's text shows it in its
    prompts: whether it takes the word for off, and which word it stands for without
    one."""

    source: str  # "template", "renderer" or "none"
    kwarg: str | None = None
    validates: bool = False
    levels: tuple[str, ...] = ()
    takes_off: bool = False
    default: str | None = None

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
        if self.source == "renderer":
            out |= {"takes_off": self.takes_off, "default": self.default}
        return out

    @property
    def needs_a_word(self) -> bool:
        """Of a renderer: whether only a level is known to ask for thinking."""
        return self.source == "renderer" and self.default in (None, OFF_WORD)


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
    if isinstance(template, dict):  # One for chats with tools beside the default.
        template = "\n".join(t for t in template.values() if isinstance(t, str))
    return template if isinstance(template, str) else ""


@lru_cache(maxsize=16)
def written_by(template: str) -> str:
    """The text a Jinja template has for the prompt: no code and no comment."""
    parts = Environment().lex(template)
    return "\n".join(text for _, kind, text in parts if kind in ("data", "string"))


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
    declared = _declared(tokenizer, "effort_kwarg", str)
    if declared is None and not source:
        return _probe_renderer(tokenizer)
    kwarg = declared or next((k for k in EFFORT_KWARGS if k in source), None)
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
    accepted = tuple(w for w in PROBE_WORDS if _renders(tokenizer, kwarg, w))
    checks = len(accepted) < len(PROBE_WORDS)
    return EffortCapability("template", kwarg, checks, accepted)


def _renders(tokenizer, kwarg: str, word: str) -> bool:
    try:
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            tokenize=False,
            # As a request's word renders; a template may check it only then.
            enable_thinking=True,
            **{kwarg: word},
        )
    except Exception:  # noqa: BLE001 - the template's verdict is the data
        return False
    return True


def _probe_renderer(tokenizer) -> EffortCapability:
    """The same for a renderer that has no text to look at, such as mistral-common. One
    that takes several words and writes the same prompt for them does not read it."""

    def prompt(**effort) -> Any:
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": "hi"}],
                add_generation_prompt=True,
                tokenize=True,
                **effort,
            )
        except Exception:  # noqa: BLE001 - the renderer's verdict is the data
            return None

    plain = prompt()
    if plain is None or plain != prompt():
        return EffortCapability("none")  # Two prompts of its own cannot be compared.
    written = {word: prompt(reasoning_effort=word) for word in (OFF_WORD, *PROBE_WORDS)}
    taken = {word: text for word, text in written.items() if text is not None}
    levels = tuple(word for word in PROBE_WORDS if word in taken)
    texts = list(taken.values())
    is_read = len(texts) == 1 or any(text != texts[0] for text in texts[1:])
    if not levels or not is_read:
        return EffortCapability("none")
    return EffortCapability(
        "renderer",
        "reasoning_effort",
        validates=len(levels) < len(PROBE_WORDS),
        levels=levels,
        takes_off=OFF_WORD in taken,
        default=next((word for word, text in taken.items() if text == plain), None),
    )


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


def can_think(tokenizer) -> bool:
    return (
        getattr(tokenizer, "has_thinking", False)
        or getattr(tokenizer, "thinking_switch", "template") is not None
        or effort_capability(tokenizer).source != "none"
    )


def can_stop_thinking(tokenizer) -> bool:
    """Whether a prompt can switch thinking off: by the switch of the template, or by
    the word for off of a renderer."""
    has_switch = getattr(tokenizer, "thinking_switch", "template") is not None
    return has_switch or effort_capability(tokenizer).takes_off


def always_thinks(tokenizer) -> bool:
    by_renderer = effort_capability(tokenizer).source == "renderer"
    thinks = getattr(tokenizer, "has_thinking", False) or by_renderer
    return thinks and not can_stop_thinking(tokenizer)


@cache
def switch_effect(tokenizer) -> tuple[bool, str | None]:
    """Whether the thinking switch changes the prompt, and which of its sides, "on"
    or "off", the chat template takes without it; None for neither."""

    def render(**switch) -> list[int]:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            tokenize=True,
            **switch,
        )

    try:
        unset, on, off = (
            render(),
            render(enable_thinking=True),
            render(enable_thinking=False),
        )
    except Exception:  # noqa: BLE001 - the template's refusal is no default
        return False, None
    if on == off:
        return False, None
    return True, "on" if unset == on else "off" if unset == off else None


def _is_count(value) -> bool:
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and value >= 0 and value % 1 == 0


def template_budget(tokenizer, args: Mapping, prefix: str = "") -> int | None:
    """The `thinking_budget` among template arguments, where the template does not
    read it: it is then the budget that `max_reasoning_tokens` is. A 400 for a value
    that is no count; `prefix` is where the arguments stand in the request."""
    value = args.get("thinking_budget")
    if value is None or "thinking_budget" in _read_and_assigned(tokenizer)[0]:
        return None
    if not _is_count(value):
        name = f"{prefix}thinking_budget"
        raise ApiError(f"{name} must be a whole number of at least 0", param=name)
    return int(value)


def default_budget(tokenizer, defaults) -> int | None:
    """The reasoning budget of a request that names none: that of the flag, else
    of `--chat-template-args`, which is checked in any case."""
    try:
        budget = template_budget(tokenizer, defaults.chat_template_args)
    except ApiError as e:
        raise _server_error(e.message) from None
    if defaults.max_reasoning_tokens is not None:
        return defaults.max_reasoning_tokens
    return budget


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
        words = () if field == LEVEL_FIELD else EFFORT_OFF
        raise ApiError(
            f"unknown {field} {effort!r}; one of "
            f"{', '.join(words + ORDINAL + tuple(EFFORT_ALIASES))}",
            param=field,
        )
    return word


def read_effort(effort, field: str = "reasoning_effort") -> str | None:
    """As `normalise_effort`; a word it does not know stays as it was sent, since
    only the loaded template can tell (`check_effort`)."""
    try:
        return normalise_effort(effort, field)
    except ApiError:
        if isinstance(effort, str):
            return effort
        raise


def check_effort(tokenizer, word, field: str = "reasoning_effort") -> None:
    """The 400 for a word that is neither in the vocabulary nor a level of the
    loaded template. One that checks no word proves none."""
    try:
        normalise_effort(word, field)
    except ApiError:
        cap = effort_capability(tokenizer)
        checks = cap.takes_words and cap.validates
        if not (checks and _renders(tokenizer, cap.kwarg, word)):
            raise


def is_effort_off(word) -> bool:
    return word is not None and str(word).lower() in EFFORT_OFF


def names_an_effort(args: Mapping) -> bool:
    """Whether template arguments carry an effort word or a token budget above 0,
    under any name templates have for them: either asks for thinking."""
    given = {name: args[name] for name in EFFORT_KWARGS if args.get(name)}
    budget = given.pop("thinking_budget", 0)
    if budget and _is_count(budget):
        return True
    return any(not is_effort_off(word) for word in given.values())


# What else some templates call the levels.
_CALLED = {"moderate": "medium", **EFFORT_ALIASES}


def _rank(word: str) -> int:
    return ORDINAL.index(_CALLED.get(word, word))


def _has_rank(word: Any) -> bool:
    return isinstance(word, str) and _CALLED.get(word, word) in ORDINAL


def is_same_effort(word: Any, other: Any) -> bool:
    """Whether two words are one level under two names."""
    words = [_CALLED.get(w, w) if isinstance(w, str) else w for w in (word, other)]
    return words[0] == words[1]


def lowest_effort(cap: EffortCapability) -> str | None:
    """The lowest level of the model; None where it has none."""
    if not cap.takes_words:
        return None
    levels = [w for w in cap.levels if _has_rank(w)]
    # A template that checks no word takes each: gpt-oss has low, medium and high.
    return min(levels, key=_rank) if levels and cap.validates else "low"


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
    # Without one it rejected everything we know: leave it to the ladder.
    return next(iter(by_nearness(word, cap.levels)), word)


def by_nearness(word: Any, levels: Iterable[str]) -> list[str]:
    """Those of the levels that have a place on the ordinal ladder, the ones above
    `word` first, then the ones below."""
    known = [w for w in levels if _has_rank(w)]
    if not _has_rank(word):
        return known
    rank = _rank(word)
    up = sorted((w for w in known if _rank(w) >= rank), key=_rank)
    down = sorted((w for w in known if _rank(w) < rank), key=_rank, reverse=True)
    return up + down


def is_effort_rejection(error: BaseException, kwarg: str = "reasoning_effort") -> bool:
    """Whether a renderer refuses the level that it got as `kwarg`. An error of its
    own is a RuntimeError, whatever the text says."""
    if isinstance(error, RuntimeError):
        return False
    text = str(error).lower()
    # Qwen4's error for a switch and a word that contradict each other: no
    # other rung renders the pair, the request fails.
    if "conflict thinking settings" in text:
        return False
    names = ("reasoning_effort", kwarg)
    return any(name in text or name.replace("_", " ") in text for name in names)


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


def server_args_problem(args: dict, checks_pair: bool = False) -> str | None:
    """Why `--chat-template-args` cannot be the template arguments of every
    request; `checks_pair`: the format is built in, has no words of its own, and
    refuses a switch and an effort word that contradict each other (Qwen4). None
    when they can."""
    try:
        args = read_template_args(args)
        if checks_pair:
            normalise_effort(args.get("reasoning_effort"))
            return effort_contradiction(
                args.get("enable_thinking"), args.get("reasoning_effort")
            )
    except ApiError as e:
        return e.message
    return None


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


# Kept by the text: a request with a `thinking_budget` asks up to three times.
@cache
def _names_read(template: str) -> frozenset[str]:
    """What a template takes from outside, also where it assigns the name too."""
    return frozenset(meta.find_undeclared_variables(_JINJA.parse(template)))


def unread_template_args(tokenizer, args: dict) -> list[str]:
    """The entries of `--chat-template-args` that this tokenizer's template, which
    renders requests with images too, does not read. None of them where nothing
    tells what it reads."""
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
    elif prompt_format(tokenizer).is_built_in:
        read = set()  # Its signature names all it reads.
    else:
        return []
    known = {*read, *THINKING_ARGS, *inspect.signature(render).parameters}
    return [name for name in args if name not in known]


def _server_error(problem: str) -> ApiError:
    # The start refuses these arguments (cli.check_template_args); a caller that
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
        if field.endswith("thinking"):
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
    fields. A server default the start would refuse is a 500. Without a word
    from either, `kwargs` stay as they are. Returns whether the request asked
    for thinking (None: it said nothing)."""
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
        problem = server_args_problem(kwargs, checks_pair=True)
        if problem:
            raise _server_error(problem)
        default_switch = kwargs.get("enable_thinking")
        default_word = kwargs.get("reasoning_effort")
        if default_switch is None and default_word is None:
            return None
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


# Arguments of the renderers that a template reads as variables.
_VARIABLES = frozenset({"documents", "reasoning_effort"})
# What the server itself hands a renderer, where that is not the default.
_PASSED = {
    "add_generation_prompt": True,
    "messages": None,
    "return_dict": False,
    "tokenize": True,
    "tools": [],
}


@lru_cache(maxsize=1)
def render_settings() -> Mapping[str, Any]:
    """The arguments of `apply_chat_template` that are no variable of a template,
    each with the value that asks for what the server does anyway. Read from the
    signatures, so that one a later transformers adds is refused too: some
    replace the template, cut the prompt or change what comes back. The special
    tokens are the tokenizer's: an empty one would leave out the begin marker."""
    from transformers import PreTrainedTokenizerBase, ProcessorMixin
    from transformers.processing_utils import ProcessingKwargs
    from transformers.tokenization_mistral_common import MistralCommonBackend

    settings: dict[str, Any] = dict.fromkeys(
        (
            *PreTrainedTokenizerBase.SPECIAL_TOKENS_ATTRIBUTES,
            # A processor finds its own settings among the template's arguments.
            *ProcessingKwargs.__annotations__,
        )
    )
    for renderer in (PreTrainedTokenizerBase, ProcessorMixin, MistralCommonBackend):
        for p in inspect.signature(renderer.apply_chat_template).parameters.values():
            if p.kind is not p.VAR_KEYWORD and p.name not in _VARIABLES:
                settings.setdefault(p.name, None if p.default is p.empty else p.default)
    return MappingProxyType({**settings, **_PASSED})


# The functions a template finds there.
_FUNCTIONS = ("raise_exception", "strftime_now")


@cache
def _names_assigned(template: str) -> frozenset[str]:
    """What a template assigns itself, without a default for a value from outside
    or a test for being there."""
    tree = _JINJA.parse(template)
    asked = [
        *(t.node for t in tree.find_all(nodes.Test) if t.name.endswith("defined")),
        *(f.node for f in tree.find_all(nodes.Filter) if f.name in ("default", "d")),
    ]
    assigned = {n.name for n in tree.find_all(nodes.Name) if n.ctx != "load"}
    taken = {node.name for node in asked if isinstance(node, nodes.Name)}
    return frozenset(assigned - taken)


def _read_and_assigned(tokenizer) -> tuple[set[str], set[str]]:
    """Every name that the renderer of this tokenizer may read, and those that its
    template assigns."""
    renderer = getattr(tokenizer, "_chat_template", None)
    template = getattr(tokenizer, "chat_template", None)
    read: set[str] = set()
    assigned: set[str] = set()
    if callable(renderer):
        module = inspect.getmodule(renderer)
        read = {*getattr(module, "VARIABLES", ()), "enable_thinking"}
    elif isinstance(template, (str, dict)):
        # Named templates: the tools of a request decide which one renders.
        for text in template.values() if isinstance(template, dict) else [template]:
            with contextlib.suppress(TemplateSyntaxError):  # It renders nothing.
                read |= _names_read(text)
                assigned |= _names_assigned(text)
    else:
        inner = getattr(tokenizer, "_tokenizer", tokenizer)
        read = set(inspect.signature(inner.apply_chat_template).parameters)
    return read, assigned


def template_variables(tokenizer) -> tuple[str, ...]:
    """The names that the renderer of this tokenizer may read beside the messages,
    the tools, the effort word and its own settings. Those that its template also
    assigns come last: few of them have a value from outside."""
    read, assigned = _read_and_assigned(tokenizer)
    own = {*render_settings(), *EFFORT_KWARGS, *_JINJA.globals, *_FUNCTIONS}
    own |= {"args", "kwargs"}
    own |= set(getattr(tokenizer, "special_tokens_map", None) or ())
    return tuple(sorted(read - own, key=lambda name: (name in assigned, name)))


def _refuse_setting(name: str, prefix: str) -> ApiError:
    return ApiError(
        f"{prefix}{name} is a setting of the renderer, not a variable of "
        "the chat template",
        param=prefix.rstrip(".") or None,
    )


def check_server_args(tokenizer, args: dict) -> None:
    """The error for what `server_args_problem` leaves to the loaded tokenizer."""
    refuse_own_settings(tokenizer, args)
    check_effort(tokenizer, args.get("reasoning_effort"))
    template_budget(tokenizer, args)


def refuse_own_settings(tokenizer, args: dict, prefix: str = "") -> None:
    """The 400 for what only the loaded tokenizer tells to be a setting: a special
    token of its own, and what its renderer keeps for itself."""
    own = set(getattr(tokenizer, "special_tokens_map", None) or ())
    own |= prompt_format(tokenizer).own_arguments()
    renderer = getattr(tokenizer, "_chat_template", None)
    if callable(renderer):
        own |= getattr(inspect.getmodule(renderer), "SETTINGS", set())
    for name, value in args.items():
        if value is not None and name in own:
            raise _refuse_setting(name, prefix)


def read_template_args(args: dict, prefix: str = "") -> dict:
    """What a template gets of `args`, its thinking switch and effort word read
    as the request fields of those names. A 400 for a setting of the renderer;
    `prefix` is where the arguments stand in the request. Whether an effort word
    is one, `check_effort` says."""
    # JSON null is no value: it replaces neither a server default nor an alias.
    out = {name: value for name, value in args.items() if value is not None}
    settings = render_settings()
    for name in [name for name in out if name in settings]:
        value, usual = out.pop(name), settings[name]
        # An empty object asks for nothing, as null does.
        if value != usual and (usual is not None or value != {}):
            raise _refuse_setting(name, prefix)
    switches = {
        name: read_switch(out[name], f"{prefix}{name}")
        for name in sorted(SWITCH_KWARGS & out.keys())
    }
    if len(set(switches.values())) > 1:
        raise ApiError(
            f"{prefix}enable_thinking and {prefix}thinking contradict each other; "
            "send one of them",
            param=f"{prefix}enable_thinking",
        )
    out.update(switches)
    if "thinking" in switches:
        out["enable_thinking"] = switches["thinking"]
    documents = out.get("documents", [])
    if not isinstance(documents, list) or any(
        not isinstance(d, dict) for d in documents
    ):
        raise ApiError(
            f"{prefix}documents must be a list of objects",
            param=prefix.rstrip(".") or None,
        )
    # A boolean stands for on or off, as it does in the field of that name.
    if not isinstance(out.get("reasoning_effort", ""), (str, bool)):
        raise ApiError(
            f"{prefix}reasoning_effort must be a word such as low or high, or a "
            "boolean",
            param=prefix.rstrip(".") or None,
        )
    return out


def read_server_args(args: dict) -> dict:
    """What every render gets of `--chat-template-args`; an effort word is the
    switch too, as it is in a request."""
    try:
        out = read_template_args(args)
    except ApiError as e:
        raise _server_error(e.message) from None
    if "reasoning_effort" in out:
        level = read_effort(out["reasoning_effort"])
        if level is not None:
            out["reasoning_effort"] = level
        elif not out.get("enable_thinking"):
            del out["reasoning_effort"]
            out["enable_thinking"] = False
    if "enable_thinking" not in out and names_an_effort(out):
        out["enable_thinking"] = True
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

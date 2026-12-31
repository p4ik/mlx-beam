"""Renders a chat template and keeps track of which text the template wrote itself.

Every text in a template becomes a `Traced` one, and what is made of it stays one:
joined, cut or replaced, it knows its ranges. All else is the request's. To the
template a traced text is the text it is, so the prompt has the same characters as
without a trace; `client_text` compares the two."""

from __future__ import annotations

import itertools
import re
import secrets
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping
from operator import itemgetter
from typing import Any

from jinja2 import nodes, pass_eval_context
from jinja2.filters import make_attrgetter
from jinja2.runtime import Macro
from jinja2.visitor import NodeTransformer


def secret() -> str:
    """A text that no client can know. Its digits stay as they are in JSON and in
    upper and lower case."""
    return str(10**24 + secrets.randbelow(9 * 10**24))


def changed(value: Any, change: Callable[[str], str], order: Callable = iter) -> Any:
    """`value` with each text in it changed, the keys of its objects in this order.
    As deep as JSON can be, so without a call for each level."""
    whole = [None]
    todo: list[tuple[Any, Any, Any]] = [(whole, 0, value)]
    while todo:
        place, at, value = todo.pop()
        if isinstance(value, str):
            place[at] = change(value)
        elif isinstance(value, Mapping):
            place[at] = made = {}
            for key in order(value):
                name = change(key) if isinstance(key, str) else key
                made[name] = None
                todo.append((made, name, value[key]))
        elif isinstance(value, (list, tuple)):
            place[at] = items = [None] * len(value)
            todo += zip(itertools.repeat(items), itertools.count(), value)
        else:
            place[at] = value
    return whole[0]


class Traced(str):
    """A text and the ranges of it that the template wrote, in their order."""

    own: tuple[tuple[int, int], ...]

    def __new__(cls, text: str = "", own: Iterable[tuple[int, int]] = ()):
        made = super().__new__(cls, text)
        made.own = tuple(own)
        return made

    @classmethod
    def written(cls, text: str) -> Traced:
        return cls(text, [(0, len(text))] if text else [])

    @classmethod
    def of(cls, value: Any) -> Traced:
        return value if isinstance(value, cls) else cls(_as_text(value))

    def _cut(self, start: int, end: int) -> Traced:
        own, at = [], bisect_right(self.own, start, key=itemgetter(1))
        while at < len(self.own) and self.own[at][0] < end:
            a, b = self.own[at]
            own.append((max(a, start) - start, min(b, end) - start))
            at += 1
        return Traced(str.__getitem__(self, slice(start, end)), own)

    def _found(self, parts: Iterable[str], between: str | None) -> list[Traced]:
        """`parts` of this text in their order, with `between` or blanks between."""
        out, at = [], 0
        for part in parts:
            if between is None:
                at = str.index(self, part, at)
            out.append(self._cut(at, at + len(part)))
            at += len(part) + len(between or "")
        return out

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, end, step = key.indices(len(self))
            if step == 1:
                return self._cut(start, max(start, end))
        return super().__getitem__(key)

    def __add__(self, other):
        return joined((self, other)) if isinstance(other, str) else NotImplemented

    def __radd__(self, other):
        return joined((other, self)) if isinstance(other, str) else NotImplemented

    def join(self, items):
        out: list[Any] = []
        for item in items:
            out += [self, item] if out else [item]
        return joined(out)

    def lstrip(self, chars=None):
        return self._cut(len(self) - len(super().lstrip(chars)), len(self))

    def rstrip(self, chars=None):
        return self._cut(0, len(super().rstrip(chars)))

    def strip(self, chars=None):
        return self.lstrip(chars).rstrip(chars)

    def split(self, sep=None, maxsplit=-1):
        return self._found(super().split(sep, maxsplit), sep)

    def rsplit(self, sep=None, maxsplit=-1):
        return self._found(super().rsplit(sep, maxsplit), sep)

    def replace(self, old, new, count=-1):
        if old not in self:
            return self
        if not old:
            raise NotImplementedError("replace of an empty text")
        return Traced.of(new).join(self.split(old, count))


def _in_place(name: str):
    plain = getattr(str, name)

    def method(self):
        text = plain(self)
        if not self.own or len(text) == len(self):
            return Traced(text, self.own)
        # A letter can become two or three, as "İ" and "ß" do. Of the letters around
        # it, only the one before it can tell which.
        raw, at, moved, edges = str(self), 0, 0, []
        for edge in itertools.chain(*self.own):
            before = raw[max(at - 1, 0) : at]
            moved += len(plain(before + raw[at:edge])) - len(plain(before))
            edges.append(moved)
            at = edge
        return Traced(text, zip(edges[::2], edges[1::2], strict=True))

    return method


def _untraced(name: str):
    plain = getattr(str, name)

    def method(self, *args, **kwargs):
        if self.own:
            raise NotImplementedError(f"{name} loses who wrote the text")
        return plain(self, *args, **kwargs)

    return method


for _name in ("lower", "upper", "title", "capitalize", "swapcase"):
    setattr(Traced, _name, _in_place(_name))
for _name in (
    *("__mod__", "__mul__", "__rmul__", "format", "format_map", "center", "ljust"),
    *("rjust", "zfill", "expandtabs", "translate", "casefold", "splitlines"),
    *("partition", "rpartition", "removeprefix", "removesuffix"),
):
    setattr(Traced, _name, _untraced(_name))

_METHODS = frozenset(
    name for name in vars(Traced) if hasattr(str, name) and not name.startswith("_")
)


def _as_text(value: Any = "") -> str:
    return value if isinstance(value, str) else str(value)


def joined(pieces: Iterable[Any]) -> Traced:
    """The pieces as one text. One that is not traced is the request's."""
    texts, own, at = [], [], 0
    for piece in pieces:
        if type(piece) is not str:
            piece = _as_text(piece)
            ranges = getattr(piece, "own", ())
            if at:  # A template can add to one text many times: that one is not read.
                ranges = [(at + a, at + b) for a, b in ranges]
            if own and ranges and own[-1][1] == ranges[0][0]:
                own[-1] = (own[-1][0], ranges[0][1])
                ranges = ranges[1:]
            own += ranges
        texts.append(piece)
        at += len(piece)
    return Traced("".join(texts), own)


@pass_eval_context
def _join(eval_ctx, value, d="", attribute=None):
    if attribute is not None:
        value = map(make_attrgetter(eval_ctx.environment, attribute), value)
    return Traced.of(d).join(value)


def _replace(s, old, new, count=None):
    return Traced.of(s).replace(
        _as_text(old), _as_text(new), -1 if count is None else count
    )


# Behind `tojson` many templates have `safe`, which makes another text of it.
_FILTERS = {"join": _join, "replace": _replace, "safe": Traced.of}
_HELD = secret()


def _json_of(to_json: Callable[..., str]) -> Callable[..., Traced]:
    """The filter `tojson` of transformers, by which a text of the template stays its
    own."""

    def filtered(
        value, ensure_ascii=False, indent=None, separators=None, sort_keys=False
    ):
        given = {"ensure_ascii": ensure_ascii, "separators": separators}

        def quoted(text: str) -> str:
            return _as_text(to_json(str(text), **given))[1:-1]

        held: list[Traced] = []

        def hold(text: str) -> str:
            pieces, at = [], 0
            for a, b in getattr(text, "own", ()):
                pieces += [quoted(text[at:a]), Traced.written(quoted(text[a:b]))]
                at = b
            if not pieces:
                return text
            held.append(joined([*pieces, quoted(text[at:])]))
            return f"{_HELD}{len(held) - 1:08d}"

        # What stands in for a key has another place among them.
        value = changed(value, hold, sorted if sort_keys else iter)
        out = _as_text(to_json(value, indent=indent, **given))
        parts: list[Any] = re.split(rf"{_HELD}(\d{{8}})", out)
        parts[1::2] = [held[int(n)] for n in parts[1::2]]
        return joined(parts)

    return filtered


class _Texts(NodeTransformer):
    """Hangs the texts of a template on the environment, traced."""

    def __init__(self, env):
        self._env = env
        self._held = 0

    def _hold(self, node, text: str):
        name = f"mlx_beam_text_{self._held}"
        self._held += 1
        setattr(self._env, name, Traced.written(text))
        return nodes.EnvironmentAttribute(name).set_lineno(node.lineno)

    def visit_Const(self, node):
        return self._hold(node, node.value) if isinstance(node.value, str) else node

    def visit_TemplateData(self, node):
        return self._hold(node, node.data)


class _Macro(Macro):
    def _invoke(self, arguments, autoescape):
        # Its body has joined the traced pieces already.
        return super()._invoke(arguments, False)


class Trace:
    """One chat template. The autoescape of Jinja is the way in: with it the compiled
    code hands every value it writes or joins to a function, and these are replaced.
    Raises whatever the libraries raise when they are not as this expects."""

    def __init__(self, source: str):
        from transformers.utils.chat_template_utils import _compile_jinja_template

        plain = _compile_jinja_template(source).environment
        env = plain.overlay(autoescape=True, optimized=False)
        to_json = _json_of(env.filters["tojson"])
        env.filters = {**env.filters, **_FILTERS, "tojson": to_json}
        env.concat = joined

        def call(context, called, *args, **kwargs):
            text = getattr(called, "__self__", None)
            if type(text) is str and called.__name__ in _METHODS:
                called = getattr(Traced(text), called.__name__)
            return type(env).call(env, context, called, *args, **kwargs)

        env.call = call
        tree = _Texts(env).visit(env.parse(source))
        tree.set_environment(env)
        code = env.compile(tree)
        self._compiled = env.template_class.from_code(env, code, env.make_globals(None))
        self._compiled.root_render_func.__globals__.update(
            escape=_as_text, Markup=_as_text, markup_join=joined, Macro=_Macro
        )

    def render(
        self,
        messages: Iterable[Mapping],
        given: Mapping[str, Any],
        special: Mapping[str, str],
    ) -> Traced:
        """The prompt for the arguments that a tokenizer of transformers hands to a
        template; `special`: the names it gives its special tokens."""
        usual = {"tools": None, "documents": None, "add_generation_prompt": False}
        named = {
            k: Traced.written(v) if isinstance(v, str) else v
            for k, v in special.items()
        }
        turns = [_as_rendered(m) for m in messages]
        goes_on = bool(given.get("continue_final_message"))
        if goes_on:
            turns[-1]["content"] = _with_end(turns[-1]["content"])
        context = {**usual, **named, **given, "messages": turns}
        rendered = self._compiled.root_render_func(self._compiled.new_context(context))
        text = joined(rendered)
        return _up_to_end(text) if goes_on else text


# Behind an answer that goes on, as transformers finds its end: a template that cuts
# the blank from it cuts those of the answer too.
_END = "MLX_BEAM_END_OF_THE_ANSWER "


def _with_end(content: Any) -> Any:
    if isinstance(content, str):
        return content + _END
    return [*content[:-1], {**content[-1], "text": content[-1]["text"] + _END}]


def _up_to_end(text: Traced) -> Traced:
    at = str.rindex(text, _END.strip())
    whole = str.startswith(text, _END, at)
    return text[:at] if whole else text[:at].rstrip()


_REASONING = ("reasoning_content", "thinking", "reasoning")


def _as_rendered(message: Mapping) -> dict:
    """A message as transformers hands it on. The server takes the roles of its APIs
    alone, and a template builds tokens from them, so a role is the template's."""
    m = {k: v for k, v in message.items() if v is not None}
    reasoning = next((m[k] for k in _REASONING if k in m), None)
    if reasoning is not None:
        m = {"thinking": reasoning, **m, "reasoning_content": reasoning}
    if isinstance(m.get("role"), str):
        m["role"] = Traced.written(m["role"])
    return m

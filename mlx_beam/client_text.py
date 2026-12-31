"""Sees to it that a text of a request is text in the prompt too.

A tokenizer reads the name of a control token as that token wherever it stands in
the rendered prompt, so a user, the result of a tool or the schema of a tool could
write one. Here a name is a token only where the chat template wrote all of it
(`template_trace` tells). In any other the text gets a mark, and `encode` reads a
name with a mark in it as ordinary text. No mark is in a prompt.

There are three kinds of renderer: a Jinja template, which is traced; one in code,
whose texts go in with their marks; and one that keeps the two apart itself. With a
Jinja template that cannot be traced, the server still starts, and checks: it refuses
a request where it finds a name in a text. That is no proof. A name that the template
puts together from parts, or changes, can pass; so it is with a renderer in code.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import cached_property
from typing import Any

from mlx_beam.template_trace import Trace, Traced, Untraced, changed, secret

logger = logging.getLogger(__name__)


# No client can know them, so none can write a mark or the stand-in of a token.
MARK = secret()
_TOKEN = secret()
_BARS = re.compile(r"<[|｜].*[|｜]>", re.DOTALL)
_WORDS = re.compile(r"\w+")

TRACED = "the chat template is traced"
MARKED = "the renderer in code gets the texts with marks: no proof for a joined name"
ITSELF = "the renderer keeps them apart itself"
CHECKED = "no trace, only a check: a request is refused where it finds one in a text"
OPEN = "not kept apart"


def _either(names: Iterable[str]) -> str:
    """A pattern for the longest of the names at a place, in one walk."""
    tree: dict = {}
    for name in names:
        node = tree
        for c in name:
            node = node.setdefault(c, {})
        node[""] = {}

    def pattern(node: dict) -> str:
        run = ""
        while len(node) == 1 and "" not in node:
            [(c, node)] = node.items()
            run += re.escape(c)
        ways = [re.escape(c) + pattern(node[c]) for c in sorted(node) if c]
        if not ways:
            return run
        return f"{run}(?:{'|'.join(ways)}){'?' if '' in node else ''}"

    return pattern(tree) or r"(?!)"


_ASKS = {"role": "user", "content": "Hi"}
_FUNCTION = {"name": "probe", "arguments": {"a": "b"}}
_CALL = {"id": "probe0001", "type": "function", "function": _FUNCTION}
_TOOL = {
    "type": "function",
    "function": {
        "name": "probe",
        "description": "d",
        "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
    },
}
# Conversations without a control token in a text, in the forms the server hands on.
_PROBES = (
    [{"role": "system", "content": "Be brief."}, _ASKS],
    [_ASKS, {"role": "assistant", "content": "Yes.", "reasoning": "Hm."}, _ASKS],
    [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": None, "tool_calls": [_CALL]},
        {"role": "tool", "tool_call_id": "probe0001", "content": "c"},
    ],
)


class _Prompts:
    """The prompts of one tokenizer and chat template; None for a renderer in code.
    `render` gives the text of a prompt for the messages and the other arguments."""

    def __init__(
        self, tokenizer, tokens: dict[str, tuple[int, Any]], known, render, template
    ):
        self._tokenizer = tokenizer
        self._tokens = tokens
        self._render = render
        self._template = template
        self._names = {
            n for n, (_, token) in tokens.items() if self._steers(n, token, known)
        }
        self._token = re.compile(_either(tokens))
        self._name = re.compile(_either(self._names))
        self._trace: Trace | None = None
        self._varies = False
        self.way, self.why = MARKED, None
        if template is not None:
            self.way, self.why = TRACED, self._untraceable()
        if self.why is not None:
            self._trace, self.way = None, CHECKED
            logger.warning(
                "the chat template cannot be traced (%s): the server refuses a request "
                "where it finds the name of a control token in a text, and can miss one "
                "that the template puts together",
                self.why,
            )

    def _steers(self, name: str, token: Any, known: frozenset[str]) -> bool:
        """Whether an added token steers the model. Others are pieces of ordinary
        text, such as a run of blanks or a tag of HTML, and stay what they are."""
        if len(name) < 2 or name.isspace():
            return False
        named = token.special or name in known or name in (self._template or "")
        return named or _BARS.fullmatch(name) is not None

    def _untraceable(self) -> str | None:
        """Why the template cannot be traced, None when it can: the probes have to
        come out as they do without a trace, with all of their names its own."""
        given = {"tools": [_TOOL], "add_generation_prompt": True}
        texts = []
        for messages in _PROBES:
            try:
                texts.append((messages, self._render(messages, **given)))
                if self._writes_anew(messages, given):
                    return "it writes another text each time"
            except Exception:  # noqa: BLE001 - it takes other conversations
                continue
        try:
            self._trace = Trace(self._template)
        except Exception as e:  # noqa: BLE001 - whatever the libraries raise
            return f"{type(e).__name__}: {e}"
        for messages, text in texts:
            try:
                traced = self._traced(messages, given)
            except Exception as e:  # noqa: BLE001 - a method that is not traced
                return f"{type(e).__name__}: {e}"
            if MARK in traced:
                return "it writes the name of a control token in parts"
            if not self._is_the_prompt(traced, text, messages, given):
                return "its trace is another text"
        return None

    def _writes_anew(self, messages: list[dict], given: Mapping[str, Any]) -> bool:
        """Whether the template writes another text each time, as with a random choice
        or the microsecond. A clock of seconds goes on once at most in this time."""
        # Eight miss one choice of two in a sixteenth of the cases, and in 10 ms a
        # clock of milliseconds goes on ten times.
        last, times, changes, end = None, 0, -1, time.monotonic() + 0.01
        while not self._varies and (times < 8 or time.monotonic() < end):
            text = self._render(messages, **given)
            times, changes, last = times + 1, changes + (text != last), text
            self._varies = changes > 1
        return self._varies

    # -- the text ---------------------------------------------------------------

    def write(self, messages: list[dict], given: Mapping[str, Any]) -> str:
        """The prompt as text, with a mark in each name of a control token that the
        template did not write. ValueError where the two cannot be told apart."""
        text = self._render(messages, **given)
        if not self._names:
            return text
        if self._trace is not None:
            try:
                traced = self._traced(messages, given)
                if self._is_the_prompt(traced.replace(MARK, ""), text, messages, given):
                    return traced
                why = "is another text"
            except Untraced as e:
                why = f"ends early ({e})"
            except Exception as e:  # noqa: BLE001 - its words can have a text in them
                why = f"ends early ({type(e).__name__})"
            if self.why is None:
                self.why = f"the trace of a prompt {why}: it was only checked"
                logger.warning(
                    "the trace of the chat template %s for the prompt of a request: the "
                    "server refuses such a request where it finds the name of a control "
                    "token in a text, and can miss one",
                    why,
                )
        return self._checked_without_trace(text, messages, given)

    def _is_the_prompt(self, plain: str, text: str, messages, given) -> bool:
        # Rendered again, since a template can write the time.
        return plain == text or plain == self._render(messages, **given)

    def _traced(self, messages: list[dict], given: Mapping[str, Any]) -> str:
        special = getattr(self._tokenizer, "special_tokens_map", None) or {}
        text = self._trace.render(messages, given, special)
        out, done = [], 0
        for at in self._foreign(text):
            out += [str.__getitem__(text, slice(done, at + 1)), MARK]
            done = at + 1
        return "".join([*out, str.__getitem__(text, slice(done, None))])

    def _foreign(self, text: Traced) -> Iterator[int]:
        """Where a name begins that the template did not write alone."""
        ranges, a, b = iter(text.own), 0, 0
        found = self._name.search(text)
        while found:
            start, end = found.span()
            while b <= start and (following := next(ranges, None)):
                a, b = following
            is_own = a <= start and end <= b
            if not is_own:
                yield start
            # A name of the template is a token, so none begins in it.
            found = self._name.search(text, end if is_own else start + 1)

    def _checked_without_trace(
        self, text: str, messages: list[dict], given: Mapping[str, Any]
    ) -> str:
        """The prompt, or a ValueError where a name in it seems to be the request's.
        It is rendered with a mark behind all that a name could begin with: when it is
        the same but for the marks, and has as many names, they are taken to be the
        template's."""
        texts: list[str] = []

        def mark(value: str) -> str:
            texts.append(value)
            return self._marked(value)

        turns = [
            {k: v if k == "role" else changed(v, mark) for k, v in m.items()}
            for m in messages
        ]
        try:
            marked = self._render(
                turns, **{k: changed(v, mark) for k, v in given.items()}
            )
        except Exception:  # noqa: BLE001 - the mark is in the way of the template
            marked = ""
        plain, count = marked.replace(MARK, ""), len(self._name.findall(marked))
        # A template can take out a mark and leave the name.
        has_name = any(map(self._name.search, texts))
        if self._is_the_prompt(plain, text, messages, given):
            if count == len(self._name.findall(plain)) and not has_name:
                return plain
            if self._template is None:
                return marked
        elif self._writes_anew(messages, given):
            if count == len(self._name.findall(text)) and not has_name:
                return text
        raise ValueError(
            "a text of the request writes the name of a control token of this model, or "
            "a part of one, and the server cannot tell it from those of the chat template"
            + (", which writes another text each time" if self._varies else "")
        )

    @cached_property
    def _begins(self) -> re.Pattern:
        """What a text could give to a name: its first character, and for a template
        that writes that itself, the words in the name."""
        firsts = _either({n[0] for n in self._names})
        if self._template is None:
            return re.compile(firsts)
        words = _either({w for n in self._names for w in _WORDS.findall(n) if w[2:]})
        return re.compile(rf"{firsts}|\b(?:{words})\b")

    def _marked(self, text: str) -> str:
        quoted = (f"'{text}'", f'"{text}"') if _WORDS.fullmatch(text) else ()
        if any(q in (self._template or "") for q in quoted):
            return text  # The template asks for this very word.
        return self._begins.sub(lambda m: m[0][0] + MARK + m[0][1:], text)

    # -- the ids ----------------------------------------------------------------

    def tokenizer_can_read(self, text: str) -> bool:
        """Whether the tokenizer can read the text itself."""
        return MARK not in text and not self._normalizes_first

    def encode(self, text: str) -> list[int]:
        """The ids of a prompt: a name is a control token only without a mark."""
        if self.tokenizer_can_read(text):
            return list(self._tokenizer.encode(text, add_special_tokens=False))
        if self._tokenizer_without_names is None:
            raise ValueError(
                "a text of the request has the name of a control token of this model, "
                "and its tokenizer cannot read it as ordinary text"
            )
        plain, stand_ins, ids = self._tokenizer_without_names
        out, done, written = [], 0, 0
        for found in self._token.finditer(text):
            if (name := found.group()) in stand_ins:
                out += [text[done : found.start()], stand_ins[name]]
                done, written = found.end(), written + 1
        text = "".join([*out, text[done:]]).replace(MARK, "")
        got = [ids.get(i, i) for i in plain.encode(text, add_special_tokens=False).ids]
        # Any text that the vocabulary lacks is the unknown token.
        control = {self._tokens[n][0] for n in stand_ins}
        control.discard(getattr(self._tokenizer, "unk_token_id", None))
        if sum(i in control for i in got) != written:
            raise ValueError(
                "a text of the request has the name of a control token of this model, "
                "which its vocabulary has as a piece of ordinary text too"
            )
        return got

    @cached_property
    def _normalizes_first(self) -> bool:
        """Whether the tokenizer looks for a name in a text it has changed: it can
        find one there that the prompt does not have, such as one in wide letters."""
        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        late = any(self._tokens[n][1].normalized for n in self._names)
        return late and getattr(backend, "normalizer", None) is not None

    @cached_property
    def _tokenizer_without_names(
        self,
    ) -> tuple[Any, dict[str, str], dict[int, int]] | None:
        """A tokenizer over the same vocabulary that knows the control tokens by
        stand-ins alone, the stand-ins, and the ids it gives the added tokens; None
        where it reads a prompt in another way than the tokenizer."""
        from tokenizers import AddedToken, Tokenizer

        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        if not isinstance(backend, Tokenizer):
            return None
        plain = Tokenizer(backend.model)
        for part in ("normalizer", "pre_tokenizer"):
            if getattr(backend, part) is not None:
                setattr(plain, part, getattr(backend, part))
        stand_ins = {n: f"{_TOKEN}{self._tokens[n][0]:08d}" for n in self._names}
        plain.add_tokens(
            [
                AddedToken(
                    stand_ins.get(name, name),
                    lstrip=token.lstrip,
                    rstrip=token.rstrip,
                    normalized=token.normalized,
                    single_word=token.single_word and name not in stand_ins,
                    special=token.special,
                )
                for name, (_, token) in self._tokens.items()
            ]
        )
        ids = {
            plain.token_to_id(stand_ins.get(name, name)): i
            for name, (i, _) in self._tokens.items()
        }
        name = min(stand_ins, default="")
        want = self._tokenizer.encode(
            f"Hi ,b\n\n  12{name}x y", add_special_tokens=False
        )
        text = f"Hi ,b\n\n  12{stand_ins.get(name, '')}x y"
        got = [ids.get(i, i) for i in plain.encode(text, add_special_tokens=False).ids]
        return (plain, stand_ins, ids) if got == list(want) else None


class ClientText:
    """The prompts of one tokenizer, by chat template. `render` gives the text of a
    prompt, `template` the Jinja source for the tools of a request, None for a
    renderer in code; `known`: names the server reads in an answer, whatever the
    template."""

    def __init__(
        self,
        tokenizer,
        render: Callable[..., str],
        template: Callable[[Any], str | None],
        known: Iterable[str | None] = (),
    ):
        self._tokenizer = tokenizer
        self._render = render
        self._template = template
        self.known = frozenset(filter(None, known))
        self._prompts: dict[str | None, _Prompts] = {}
        tokens = getattr(tokenizer, "added_tokens_decoder", None)
        self._tokens = None
        # mistral-common reads a text without control tokens, and has no such mapping.
        self._keeps = type(tokenizer).__name__ == "MistralCommonBackend" or getattr(
            tokenizer, "keeps_client_text", False
        )
        if isinstance(tokens, Mapping) and not self._keeps:
            self._tokens = {t.content: (i, t) for i, t in tokens.items() if t.content}

    @property
    def is_needed(self) -> bool:
        return self._tokens is not None

    def prompts(self, tools: Any = None) -> _Prompts:
        template = self._template(tools)
        if template not in self._prompts:
            self._prompts[template] = _Prompts(
                self._tokenizer, self._tokens, self.known, self._render, template
            )
        return self._prompts[template]

    @property
    def described(self) -> dict[str, str | None]:
        """How the names of control tokens in a text are kept apart, and why not. A
        request can change it."""
        if not self.is_needed:
            return self._without_tokens
        found = self._at_start
        worst = max(found, key=lambda p: p.way == CHECKED, default=None)
        whys = dict.fromkeys([*(p.why for p in found), self._in_vocabulary])
        return {
            "way": worst and worst.way,
            "why": "; ".join(filter(None, whys)) or None,
        }

    @cached_property
    def _at_start(self) -> list[_Prompts]:
        found = []
        for tools in (None, [_TOOL]):  # A checkpoint can have a template for each.
            try:
                found.append(self.prompts(tools))
            except ValueError as e:  # It has none here, and no such prompt.
                logger.warning(
                    "a prompt %s tools: %s", "with" if tools else "without", e
                )
        return found

    @cached_property
    def _in_vocabulary(self) -> str | None:
        """Which names of the server are one piece of ordinary text to the tokenizer,
        which can then find the token in a text."""

        def is_piece(name: str) -> bool:
            unknown = getattr(self._tokenizer, "unk_token_id", None)
            ids = self._tokenizer.encode(name, add_special_tokens=False)
            token = self._tokenizer.convert_tokens_to_ids(name)
            # A piece can have the blank in front of a word in it.
            is_whole = len(ids) == 1 and ids[0] != unknown
            return is_whole or (token not in (None, unknown) and token in ids)

        others = sorted(n for n in self.known - self._tokens.keys() if len(n) > 1)
        names = list(filter(is_piece, others))
        if not names:
            return None
        why = f"the vocabulary has {', '.join(names)} as ordinary text"
        logger.warning("a control token in a text of a request is read as one: %s", why)
        return why

    @cached_property
    def _without_tokens(self) -> dict[str, str | None]:
        if self._keeps:
            return {"way": ITSELF, "why": None}
        why = f"the class {type(self._tokenizer).__name__} names no control tokens"
        logger.warning("a control token in a text of a request is read as one: %s", why)
        return {"way": OPEN, "why": why}


class MarkedTokenizer:
    """The tokenizer of a processor, which hands it the prompt as text, with marks."""

    def __init__(self, tokenizer, client_text: ClientText):
        self._tokenizer = tokenizer
        self._client_text = client_text

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)

    def __len__(self) -> int:
        return len(self._tokenizer)

    def __call__(self, text=None, *args, **kwargs):
        from transformers import BatchEncoding

        prompts = self._client_text.prompts()
        texts = [text] if isinstance(text, str) else text or []
        if all(map(prompts.tokenizer_can_read, texts)):
            return self._tokenizer(text, *args, **kwargs)
        ids = list(map(prompts.encode, texts))
        if kwargs.get("add_special_tokens", True):
            ids = list(map(self._with_ends, ids))
        masks = [[1] * len(row) for row in ids]
        return BatchEncoding(
            {"input_ids": ids, "attention_mask": masks},
            tensor_type=kwargs.get("return_tensors"),
        )

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> list[int]:
        prompts = self._client_text.prompts()
        if prompts.tokenizer_can_read(text):
            return self._tokenizer.encode(
                text, add_special_tokens=add_special_tokens, **kwargs
            )
        ids = prompts.encode(text)
        return self._with_ends(ids) if add_special_tokens else ids

    def _with_ends(self, ids: list[int]) -> list[int]:
        """With the tokens this tokenizer puts around every text."""
        bare = self._tokenizer.encode("a", add_special_tokens=False)
        full = self._tokenizer.encode("a", add_special_tokens=True)
        at = next(i for i in range(len(full)) if full[i : i + len(bare)] == bare)
        return [*full[:at], *ids, *full[at + len(bare) :]]

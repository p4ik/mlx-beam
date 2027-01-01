"""The system prompt that the maker of a Mistral model gives to a chat without one.
The chat template writes it; mistral-common, which renders in its place, does not."""

from __future__ import annotations

import itertools
import logging
import os
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache
from pathlib import Path

logger = logging.getLogger(__name__)

# Where the tokenizer arguments name what loads the tokenizer itself.
BACKEND_KEY = "backend_loader"
FILE = "SYSTEM_PROMPT.txt"
BEGIN, END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
# Plain words in this format. The reasoning between them could be told from the answer,
# but no budget finds them: the line break behind one is in the same token.
WORDS_FOR_MARKS = ("<think>", "</think>")
BEGIN_THINK, END_THINK = "[THINK]", "[/THINK]"


@dataclass(frozen=True)
class MakerPrompt:
    """From the chat template of the checkpoint, else from its `SYSTEM_PROMPT.txt`."""

    template: str | None = None
    # With `{today}`, `{yesterday}` and `{name}`, as the maker's file has them.
    text: str = ""
    name: str = ""

    @classmethod
    def read(cls, folder: Path, template: str | None) -> MakerPrompt:
        if template is not None:
            return cls(template=template)
        file = folder / FILE
        text = file.read_text("utf-8") if file.is_file() else ""
        return cls(text=text, name=_model_name(folder))

    @property
    def source(self) -> str | None:
        """Where it comes from; None when the maker gives none."""
        if not self.written():
            return None
        return FILE if self.template is None else "chat template"

    def written(self) -> str:
        """As it stands in a prompt of today."""
        if self.template is not None:
            # Each time, for its date: 0.3-0.9 ms (2027-01-01, M5 Ultra).
            return _default_of(self.template)
        today = date.today()
        text = self.text.replace("{today}", today.isoformat())
        text = text.replace("{yesterday}", (today - timedelta(days=1)).isoformat())
        return text.replace("{name}", self.name)


def _model_name(folder: Path) -> str:
    """The model's name in its repository, also from the Hub's cache."""
    folder = Path(os.path.abspath(folder))  # `.` has no name.
    if folder.parent.name == "snapshots":
        return folder.parent.parent.name.split("--", 2)[-1]
    return folder.name


def _default_of(template: str) -> str:
    from transformers.utils.chat_template_utils import render_jinja_template

    [prompt], _ = render_jinja_template(
        conversations=[[{"role": "user", "content": "hi"}]],
        chat_template=template,
        add_generation_prompt=True,
        bos_token="<s>",
        eos_token="</s>",
    )
    _, _, rest = prompt.partition(BEGIN)
    text, end, _ = rest.partition(END)
    return text if end else ""


def _is_system(turn: dict) -> bool:
    return turn["role"] in ("system", "developer")


def _has_thought(turn: dict) -> bool:
    """Whether a text of a client has a pair of think marks, in linear time."""
    content = turn.get("content") or ""
    texts = [content] if isinstance(content, str) else [p.get("text") for p in content]
    for text in filter(None, texts):
        start = text.find(BEGIN_THINK)
        if start >= 0 and text.find(END_THINK, start) >= 0:
            return True
    return False


def _in_parts(text: str) -> list[dict]:
    """A text of the maker with what stands between think marks as parts of their own,
    since mistral-common writes a mark in a text as plain words. Never for a text of a
    client: a mark of it would become a control token."""
    parts = []
    while True:
        before, _, rest = text.partition(BEGIN_THINK)
        thinking, end, after = rest.partition(END_THINK)
        if not end:
            break
        if before:
            parts.append({"type": "text", "text": before})
        parts.append({"type": "thinking", "thinking": thinking})
        text = after
    return [*parts, {"type": "text", "text": text}] if text else parts


def _asks_to_think(parts: list[dict]) -> bool:
    return any(part["type"] == "thinking" for part in parts)


@cache
def _backend_class() -> type:
    from transformers.tokenization_mistral_common import MistralCommonBackend as Library

    class MistralCommonBackend(Library):
        """The library's, which others know by its name, with the maker's prompt."""

        maker_prompt = MakerPrompt()
        # Whether that prompt is what makes the model think.
        thinks_by_prompt = False

        def apply_chat_template(self, conversation, *args, **kwargs):
            asked = None
            if self.thinks_by_prompt:
                asked = kwargs.pop("enable_thinking", None)
            n_own = sum(1 for _ in itertools.takewhile(_is_system, conversation))
            if n_own == 0 and asked is not False:
                conversation = [*self._maker_turn(), *conversation]
            elif n_own and asked:
                conversation = [*conversation]
                conversation[n_own - 1] = self._with_instructions(conversation[:n_own])
            return super().apply_chat_template(conversation, *args, **kwargs)

        def _maker_turn(self) -> list[dict]:
            parts = _in_parts(self.maker_prompt.written())
            return [{"role": "system", "content": parts}] if parts else []

        def _with_instructions(self, own: list[dict]) -> dict:
            """The last system message with the maker's behind it, as the model card
            has it: without, the model does not think (0 of 48 answers; 48 of 48
            with it; 2027-01-01, M5 Ultra, Ministral 3 3B Reasoning)."""
            last = own[-1]
            if any(map(_has_thought, own)):
                return last  # It has instructions of its own.
            content = last.get("content") or []
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            # The library puts a blank line between two texts.
            instructions = _in_parts(self.maker_prompt.written())
            return {**last, "content": [*content, *instructions]}

    return MistralCommonBackend


def load_backend(folder: Path, *, template: str | None, **settings: object) -> object:
    """The renderer of a tekken checkpoint; `template`: the one it ships."""
    backend = _backend_class().from_pretrained(folder, **settings)
    prompt = MakerPrompt.read(Path(folder), template)
    try:
        text = prompt.written()
    except Exception as e:
        # Jinja raises its own errors, and what the template raises.
        raise ValueError(
            "the chat template does not render, and the system prompt for a chat "
            f"without one comes from it: {e}"
        ) from e
    backend.maker_prompt = prompt
    backend.thinks_by_prompt = _asks_to_think(_in_parts(text))
    if why := _reason_to_leave_out(backend, text):
        logger.warning(
            "template: the system prompt that the %s gives asks the model to think "
            "and is left out: %s. A chat without a system prompt gets none",
            prompt.source,
            why,
        )
        backend.maker_prompt, backend.thinks_by_prompt = MakerPrompt(), False
    return backend


def _reason_to_leave_out(backend, text: str) -> str | None:
    """Why the reasoning that the text asks for could not be told from the answer, or
    bounded."""
    if not backend.thinks_by_prompt:
        if all(word in text for word in WORDS_FOR_MARKS):
            return f"{' and '.join(WORDS_FOR_MARKS)} are plain words in this format"
        return None
    try:
        backend.apply_chat_template([{"role": "user", "content": "hi"}])
    except Exception as e:  # noqa: BLE001 - the library's verdict, of any kind
        return f"this version of the format has no place for think marks there ({e})"
    return None

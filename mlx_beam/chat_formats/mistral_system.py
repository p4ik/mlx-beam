"""The system prompt that the maker of a Mistral model gives to a chat without one.
The chat template writes it; mistral-common, which renders in its place, does not."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache
from pathlib import Path

# Where the tokenizer arguments name what loads the tokenizer itself.
BACKEND_KEY = "backend_loader"
FILE = "SYSTEM_PROMPT.txt"
BEGIN, END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
THOUGHT = re.compile(r"\[THINK\](.*?)\[/THINK\]", re.DOTALL)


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


def _in_parts(text: str) -> list[dict] | None:
    """The text with what stands between think marks as parts of their own, since
    mistral-common writes a mark in a text as plain words; None without a pair."""
    texts_and_thoughts = THOUGHT.split(text)
    if len(texts_and_thoughts) == 1:
        return None
    parts = []
    for i, part in enumerate(texts_and_thoughts):
        kind = "thinking" if i % 2 else "text"
        if part or kind == "thinking":
            parts.append({"type": kind, kind: part})
    return parts


@cache
def _backend_class() -> type:
    from transformers.tokenization_mistral_common import MistralCommonBackend as Library

    class MistralCommonBackend(Library):
        """The library's, which others know by its name, with the maker's prompt."""

        maker_prompt = MakerPrompt()
        # Whether that prompt is what makes the model think.
        thinks_by_prompt = False

        def apply_chat_template(self, conversation, *args, **kwargs):
            is_on = True
            if self.thinks_by_prompt:
                is_on = kwargs.pop("enable_thinking", None) is not False
            has_own = conversation and conversation[0]["role"] in (
                "system",
                "developer",
            )
            if is_on and not has_own:
                conversation = [*self._maker_turn(), *conversation]
            return super().apply_chat_template(conversation, *args, **kwargs)

        def _maker_turn(self) -> list[dict]:
            text = self.maker_prompt.written()
            if not text:
                return []
            return [{"role": "system", "content": _in_parts(text) or text}]

    return MistralCommonBackend


def load_backend(folder: Path, *, template: str | None, **settings: object) -> object:
    """The renderer of a tekken checkpoint; `template`: the one it ships."""
    backend = _backend_class().from_pretrained(folder, **settings)
    prompt = MakerPrompt.read(Path(folder), template)
    try:
        parts = _in_parts(prompt.written())
    except Exception as e:
        # Jinja raises its own errors, and what the template raises.
        raise ValueError(
            "the chat template does not render, and the system prompt for a chat "
            f"without one comes from it: {e}"
        ) from e
    backend.maker_prompt = prompt
    backend.thinks_by_prompt = parts is not None
    try:
        backend.apply_chat_template([{"role": "user", "content": "hi"}])
    except Exception as e:  # The library's own errors, an AssertionError among them.
        raise ValueError(
            f"mistral-common does not write the system prompt of {prompt.source}, "
            f"which a chat without one gets; with --chat-template FILE that template "
            f"renders in its place: {e}"
        ) from e
    return backend

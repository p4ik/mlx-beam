"""Which renderer turns a request's messages into the prompt: the
checkpoint's Jinja chat template through the tokenizer, mistral-common
for a checkpoint that ships `tekken.json` instead of a template (every
official Mistral release), or the engine's own encoder for a family whose
format has no template (Qwen4). Decided from the files before the model
loads, since the choice is a tokenizer argument."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from mlx_beam import chat_formats, families
from mlx_beam.chat_formats import PromptFormat
from mlx_beam.package import read_object
from mlx_beam.tokenization.qwen4 import LOADER_KEY, Qwen4Tokenizer, load_wrapper

JINJA = "jinja"
MISTRAL_COMMON = "mistral-common"
QWEN4 = "qwen4"


@dataclass
class Renderer:
    name: str
    # Handed to the tokenizer at load (transformers' `mistral_format`, the
    # loader of a format of the engine's own).
    tokenizer_kwargs: dict = field(default_factory=dict)
    note: str | None = None

    @property
    def format(self) -> PromptFormat:
        return chat_formats.by_name(self.name)


def ships_tekken(model_path: Path) -> bool:
    return (model_path / "tekken.json").is_file()


def ships_template(model_path: Path) -> bool:
    """A Jinja template the tokenizer would pick up: the file, or the
    field in tokenizer_config.json."""
    if (model_path / "chat_template.jinja").is_file():
        return True
    for name in ("chat_template.json", "tokenizer_config.json"):
        file = model_path / name
        if not file.is_file():
            continue
        try:
            if json.loads(file.read_text()).get("chat_template"):
                return True
        except (OSError, RecursionError, ValueError):
            continue
    return False


def image_template(model_path: Path) -> str | None:
    """The template by which the checkpoint's processor renders a request with
    images, where a file gives it one that the tokenizer does not read; in the
    order of transformers. None without one."""
    for name in ("processor_config.json", "chat_template.json"):
        file = model_path / name
        try:
            template = (
                read_object(file).get("chat_template") if file.is_file() else None
            )
        except (OSError, ValueError):
            continue  # The image package says what is wrong with it.
        if isinstance(template, dict):
            template = template.get("default")
        if isinstance(template, str):
            return template
    return None


def native_format(model_path: Path) -> str | None:
    """The engine's own format this checkpoint is served with, by the
    model type in its config.json; None for every other checkpoint. The
    checkpoint has the format as Python, which never runs."""
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, RecursionError, ValueError):
        return None  # The loader reads it next, and names it.
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if not isinstance(model_type, str):
        return None
    family = families.by_model_type(model_type)
    return family.prompt_format if family else None


def check_flags(model_path: Path, template_flag: str | None = None) -> None:
    """`ValueError` for a flag the checkpoint's format cannot take. It
    reads config.json alone, so it can run before the weights are there."""
    name = native_format(model_path)
    if name is not None and template_flag is not None:
        raise ValueError(
            "--chat-template cannot replace the prompt format of this "
            f"checkpoint: the {name} format is built into mlx-beam and has no "
            "template, and its token ids do not come from a rendered text"
        )


def choose(model_path: Path, template_flag: str | None = None) -> Renderer:
    """The renderer for this checkpoint. A family with a format of the
    engine's own gets it, and refuses a template (`check_flags`). For the
    others a template given on the command line always renders (and keeps
    the tokenizer on the Jinja path, since mistral-common takes no
    template). Otherwise a tekken checkpoint renders through
    mistral-common - also when a conversion added a Jinja template beside
    it, since the template is a reconstruction and the tokenizer the
    original."""
    check_flags(model_path, template_flag)
    if native_format(model_path) == QWEN4:
        return Renderer(QWEN4, {LOADER_KEY: load_wrapper})
    if template_flag is not None or not ships_tekken(model_path):
        return Renderer(JINJA, {"mistral_format": False})
    note = None
    if ships_template(model_path):
        note = (
            "tekken.json and a chat template both present: rendering "
            "through mistral-common, the template is left aside"
        )
    return Renderer(MISTRAL_COMMON, {"mistral_format": True}, note)


def prompt_format(tokenizer) -> PromptFormat:
    """How the prompt of this tokenizer renders, by the object behind the
    engine's wrapper: the built-in one of Qwen4, transformers'
    MistralCommonBackend (the mark the vision package reads too), or the
    tokenizer that renders a Jinja template."""
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    if isinstance(inner, Qwen4Tokenizer):
        name = QWEN4
    elif type(inner).__name__ == "MistralCommonBackend":
        name = MISTRAL_COMMON
    else:
        name = JINJA
    return chat_formats.by_name(name)

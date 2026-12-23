"""The ways to render a prompt, one file per format."""

from __future__ import annotations

from mlx_beam.chat_formats import jinja, mistral_common, qwen4
from mlx_beam.chat_formats.prompt_format import PromptFormat

__all__ = ["PromptFormat", "by_name"]

_FORMATS = {f.name: f for f in (jinja.FORMAT, mistral_common.FORMAT, qwen4.FORMAT)}


def by_name(name: str) -> PromptFormat:
    """The prompt format of that name; KeyError for another name."""
    return _FORMATS[name]

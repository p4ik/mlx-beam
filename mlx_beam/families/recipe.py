"""What a recipe can say about a model family."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Family:
    """What is special about one model family, as data. A field left out says
    that the family has nothing special there."""

    name: str
    # `model_type` in config.json of the checkpoints the recipe is for.
    model_types: tuple[str, ...] = ()
    # The built-in prompt format they are served with (chat_formats/).
    prompt_format: str | None = None
    # Control tokens behind the last rank of the vocabulary, and the text of
    # one the checkpoint gives no name.
    control_slots: int = 0
    reserved_token: str = ""
    # Model packages whose n-gram table can stay on disk, and where a decoder
    # layer has the table in the names of the checkpoint's tensors.
    ngram_table_packages: tuple[str, ...] = ()
    ngram_table_path: str = ""

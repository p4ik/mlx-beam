"""What is special about a way to render a prompt."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class PromptFormat:
    """The properties shared code asks a prompt format for, as data."""

    # As /health and the log show it.
    name: str
    # Code of beam's own renders it: no template, and no code of the
    # checkpoint runs.
    is_built_in: bool = False
    # A thinking switch and an effort word are checked as a pair, and a pair
    # that contradicts itself is refused.
    checks_effort_pair: bool = False
    # A message's text parts reach the renderer one by one, not joined.
    takes_text_parts: bool = False
    # Tool-call ids have nine characters; the validator refuses another form.
    has_nine_character_ids: bool = False
    # The names of tools that it takes in an earlier turn; None: any.
    tool_names: re.Pattern | None = None
    # The renderer gives ids. For a text it decodes them, with a warning each time.
    renders_ids: bool = False
    # No template names the tool-call parser: the vocabulary's marker does.
    finds_parser_in_vocabulary: bool = False
    # Names that the renderer reads for itself among the template arguments. A
    # call, since only a loaded library tells them.
    own_arguments: Callable[[], frozenset[str]] = frozenset

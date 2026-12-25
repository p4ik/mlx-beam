"""What a recipe can say about a model family."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class TemplateEdits:
    """Passages of one version of a chat template, each with what beam renders
    in its place; the recipe says why."""

    version: str
    passages: tuple[tuple[str, str], ...]
    # The keys of a message that only the edits read, beside those of a part
    # (`Markers.reasoning_keys`, `Markers.note_keys`).
    keys: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Markers:
    """How a model marks its reasoning in the text it writes. A field left out
    says what holds for a plain pair of markers, `Markers()` that the model
    marks none."""

    # As /health shows it.
    name: str | None = None
    # What opens the block, or the label before it, and what ends it.
    start: str | None = None
    end: str | None = None
    # Every text that opens the block or its label, `start` first.
    openers: tuple[str, ...] = ()
    # The control tokens that show these markers in a vocabulary, and those
    # that show another family's.
    vocabulary: tuple[str, ...] = ()
    vocabulary_without: tuple[str, ...] = ()
    # The vocabulary alone shows that the model thinks. Without it, the
    # template has to switch the block or open it.
    vocabulary_proves_thinking: bool = False
    # What ends the label behind an opener; None: no label.
    label_end: str | None = None
    # What the label says: "channel" (a recipient can stand before it or in
    # it), "recipient", or None: nothing, every block is reasoning.
    label_names: str | None = None
    # The label that means reasoning, and the channel of the answer.
    reasoning_label: str | None = None
    answer_label: str | None = None
    # The opener that is plain text and names the recipient. It counts only
    # behind `frame`, up to the next marker; elsewhere it is the answer's text.
    recipient_opener: str | None = None
    # The recipients that are no tool: a message to one is not a call.
    readers: tuple[str, ...] = ("", "user", "assistant")
    # A tool call is opened by the label too, by no marker of its own.
    calls_via_label: bool = False
    # The namespace that shows a tool in a label without a recipient.
    tool_namespace: str | None = None
    # A spent budget can forbid the opener. Where it cannot, the block is let
    # in and closed at once.
    can_mask_opener: bool = True
    # What the budget writes to end the block and open the answer; None: a
    # line break, `end` and a blank line.
    forced_close: str | None = None
    # What it writes instead with tools on offer: up to the head of the next
    # message, where the model itself names the recipient. None: `forced_close`.
    close_before_recipient: str | None = None
    # The channels that are reasoning right behind `close_before_recipient`, and
    # nowhere else, when they name no recipient.
    reasoning_behind_close: tuple[str, ...] = ()
    # The marker that begins an assistant message.
    frame: str | None = None
    # The markers of a message, cut from the answer.
    structural: tuple[str, ...] = ()
    # The keys by which the family's chat template writes an assistant message
    # as one part of a turn that goes on: its reasoning, and text for the user.
    # Several: the first that the checkpoint's template knows. The first value
    # is the name in the part's head.
    reasoning_keys: tuple[Mapping[str, object], ...] = ()
    note_keys: tuple[Mapping[str, object], ...] = ()
    # What beam changes in the authors' chat template, for each version of it.
    template_edits: tuple[TemplateEdits, ...] = ()
    # Tool-call parsers a checkpoint may name, each with the one that reads
    # the family's calls in its place; read for a family with a `frame`.
    parser_instead_of: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, kw_only=True)
class DecodeBuffer:
    """Larger GPU command buffers for the decode steps of a family. They pay where
    a step has so many small operations that the GPU waits between its buffers,
    which MLX does not tell. They cost copies of the KV cache, more with its size."""

    operations: int
    # Of the arrays they read, each array whole: millions of elements.
    elements: int
    # Up to this size of the caches of all rows they were measured to pay.
    kv_bytes: int


@dataclass(frozen=True, kw_only=True)
class KVBits:
    """Bits for the KV cache that were measured on a family, against none."""

    bits: int
    # Whether `--kv-bits auto` takes them: they save memory, and cost accuracy and
    # time.
    released: bool


@dataclass(frozen=True, kw_only=True)
class Family:
    """What is special about one model family, as data. A field left out says
    that the family has nothing special there."""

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
    # None: the limits of MLX.
    decode_buffer: DecodeBuffer | None = None
    kv_bits: KVBits | None = None
    # How the model marks its reasoning, when no plain pair does.
    markers: Markers | None = None

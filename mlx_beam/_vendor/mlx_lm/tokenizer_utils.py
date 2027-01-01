# Copyright © 2024 Apple Inc.

import abc
import codecs
import copy
import functools
import importlib
import inspect
import json
from functools import partial
from json import JSONDecodeError
from typing import Any, Dict, List, Optional, Tuple

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from mlx_beam import families
from mlx_beam.client_text import ClientText


class StreamingDetokenizer(abc.ABC):
    """The streaming detokenizer interface so that we can detokenize one token at a time.

    Example usage is as follows:

        detokenizer = ...

        # Reset the tokenizer state
        detokenizer.reset()

        for token in generate(...):
            detokenizer.add_token(token.item())

            # Contains the whole text so far. Some tokens may not be included
            # since it contains whole words usually.
            detokenizer.text

            # Contains the printable segment (usually a word) since the last
            # time it was accessed
            detokenizer.last_segment

            # Contains all the tokens added so far
            detokenizer.tokens

        # Make sure that we detokenize any remaining tokens
        detokenizer.finalize()

        # Now detokenizer.text should match tokenizer.decode(detokenizer.tokens)
    """

    # Set by reset(); text is a property on some subclasses.
    text: str
    tokens: List[int]
    offset: int

    @abc.abstractmethod
    def reset(self):
        """Drop all streaming state, keeping data derived from the tokenizer."""

    @abc.abstractmethod
    def add_token(self, token):
        """Consume one token id."""

    @abc.abstractmethod
    def finalize(self):
        """Flush any text held back waiting for more tokens."""

    @property
    @abc.abstractmethod
    def held(self) -> tuple[str, bool]:
        """Text held back for the next token, and whether an unfinished
        character follows it. (Local: the API books each token's own text.)"""

    # (Local) Whether the last token went on with the character held before it.
    continued = False
    # (Local) False for a text that goes on from another one: its first space stands
    # between two words.
    trim_space = True
    # (Local) Whether the space that the text starts with was dropped.
    dropped_space = False

    @property
    def last_segment(self):
        """Return the last segment of readable text since last time this property was accessed."""
        text = self.text
        segment = text[self.offset :]
        self.offset = len(text)
        return segment

    def _add(self, text):
        """(Local) `text` behind the text so far."""
        trimmed = self._maybe_trim_space(text)
        self.dropped_space |= len(trimmed) < len(text)
        self.text += trimmed


def _split_held(data: bytes) -> tuple[str, bool]:
    """(Local) `data` as text, and whether an unfinished character ends it."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    return decoder.decode(data), bool(decoder.getstate()[0])


def _continues(data: bytes, more: bytes) -> bool:
    """(Local) Whether `more` goes on with the character `data` ends in."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    decoder.decode(data)
    unfinished = decoder.getstate()[0]
    try:
        codecs.getincrementaldecoder("utf-8")().decode(unfinished + more[:1])
    except UnicodeDecodeError:
        return False
    return bool(unfinished and more)


class NaiveStreamingDetokenizer(StreamingDetokenizer):
    """NaiveStreamingDetokenizer relies on the underlying tokenizer
    implementation and should work with every tokenizer.

    Its complexity is O(T^2) where T is the longest line since it will
    repeatedly detokenize the same tokens until a new line is generated.
    """

    def __init__(self, tokenizer):
        super().__init__()
        self._tokenizer = tokenizer
        self._tokenizer.decode([0])
        probe = tokenizer.encode("a ,b", add_special_tokens=False)
        self._clean_spaces = " ," not in tokenizer.decode(probe)
        self.reset()

    def reset(self):
        self.offset = 0
        self.tokens = []
        self._text = ""
        self._current_tokens = []
        self._current_text = ""
        self._held = ("", False)
        self._line = ""

    @property
    def held(self):
        # As of the last read of `text`, which decodes the whole line.
        return self._held

    def add_token(self, token):
        unfinished, before = self._held[1], self._line
        self._current_tokens.append(token)
        self.tokens.append(token)
        self._line = None
        # (Local) One character of two tokens makes their text shorter together.
        self.continued = unfinished and (
            len(self._decode_line()) < len(before) + len(self._tokenizer.decode([token]))
        )

    def _decode_line(self):
        """(Local) The text of the current tokens, decoded once per token: None
        until then."""
        if self._line is None:
            self._line = self._tokenizer.decode(self._current_tokens)
        return self._line

    def finalize(self):
        self._text += self._decode_line()
        self._current_tokens = []
        self._line = ""
        self._current_text = ""
        self._held = ("", False)

    @property
    def text(self):
        if self._current_tokens:
            self._held = ("", False)
            self._current_text = self._decode_line()
            if self._current_text.endswith("\ufffd"):
                # An incomplete character can decode to several replacements.
                whole = self._current_text.rstrip("\ufffd")
                # (Local) The last one stands for the unfinished character.
                self._held = (self._current_text[len(whole) + 1 :], True)
                self._current_text = whole
            elif (
                self._clean_spaces
                and len(self._current_text) > 0
                and self._current_text[-1] == " "
            ):
                self._current_text = self._current_text[:-1]
                self._held = (" ", False)
        if self._current_text and self._current_text[-1] == "\n":
            self._text += self._current_text
            self._current_tokens.clear()
            self._line = ""
            self._current_text = ""
        return self._text + self._current_text


class SPMStreamingDetokenizer(StreamingDetokenizer):
    """A streaming detokenizer for SPM models.

    It adds tokens to the text if the next token starts with the special SPM
    underscore which results in linear complexity.
    """

    _sep = "\u2581".encode("utf-8")

    def __init__(self, tokenizer, trim_space=True):
        super().__init__()
        self.trim_space = trim_space

        ids = list(range(len(tokenizer)))
        tokens = tokenizer.convert_ids_to_tokens(ids)
        self.tokenmap = [
            # Byte tokens carry their value in hex.
            bytes([int(t[3:5], 16)]) if t.startswith("<0x") else t.encode("utf-8")
            for t in tokens
        ]

        self.reset()

    def reset(self):
        self.offset = 0
        self.dropped_space = False
        self._unflushed = b""
        self.text = ""
        self.tokens = []

    @property
    def held(self):
        if not self._unflushed:
            return "", False
        text, unfinished = _split_held(self._unflushed.replace(self._sep, b" "))
        return self._maybe_trim_space(text), unfinished

    def _maybe_trim_space(self, text):
        if not self.text and self.trim_space and text and text[0] == " ":
            return text[1:]
        return text

    def _try_flush(self, force=False):
        text = self._unflushed.replace(self._sep, b" ").decode("utf-8", "replace")
        if not force and text.endswith("\ufffd"):
            return
        self._add(text)
        self._unflushed = b""

    def add_token(self, token):
        self.tokens.append(token)
        v = self.tokenmap[token]
        self.continued = bool(self._unflushed) and _continues(self._unflushed, v)
        self._unflushed += v
        self._try_flush()

    def finalize(self):
        self._try_flush(force=True)
        self._unflushed = b""


@functools.lru_cache(maxsize=1)
def _byte_decoder():
    """See https://github.com/openai/gpt-2/blob/master/src/encoder.py for the rationale."""
    char_to_bytes = {}
    limits = [
        0,
        ord("!"),
        ord("~") + 1,
        ord("¡"),
        ord("¬") + 1,
        ord("®"),
        ord("ÿ") + 1,
    ]
    n = 0
    for i, (start, stop) in enumerate(zip(limits, limits[1:])):
        if i % 2 == 0:
            for b in range(start, stop):
                char_to_bytes[chr(2**8 + n)] = b
                n += 1
        else:
            for b in range(start, stop):
                char_to_bytes[chr(b)] = b
    return char_to_bytes


class BPEStreamingDetokenizer(StreamingDetokenizer):
    """A streaming detokenizer for OpenAI style BPE models.

    It adds tokens to the text if the next token starts with a space similar to
    the SPM detokenizer.
    """

    def __init__(self, tokenizer):
        super().__init__()
        ids = list(range(len(tokenizer)))
        self.tokenmap = tokenizer.convert_ids_to_tokens(ids)

        self.reset()

    def reset(self):
        self.offset = 0
        self.dropped_space = False
        self._unflushed = ""
        self.text = ""
        self.tokens = []

    @property
    def held(self):
        if not self._unflushed:
            return "", False
        text, unfinished = _split_held(self._encode_pieces(self._unflushed))
        return self._maybe_trim_space(text), unfinished

    def _decode_bytes(self, seq):
        return self._encode_pieces(seq).decode("utf-8", "replace")

    def _encode_pieces(self, seq):
        byte_decoder = _byte_decoder()
        barr = bytearray()
        for c in seq:
            res = byte_decoder.get(c, False)
            if res:
                barr.append(res)
            else:
                barr.extend(bytes(c, "utf-8"))
        return barr

    def _maybe_trim_space(self, current_text):
        if len(current_text) == 0:
            return current_text
        elif current_text[0] != " ":
            return current_text
        elif not self.text and self.trim_space:
            return current_text[1:]
        return current_text

    def add_token(self, token):
        self.tokens.append(token)
        # Undocumented fallback from #418, likely for a padded model vocab.
        # TODO(michalk8): check whether this is still needed.
        v = self.tokenmap[token] if token < len(self.tokenmap) else "!"
        self.continued = bool(self._unflushed) and _continues(
            self._encode_pieces(self._unflushed), self._encode_pieces(v)
        )
        self._unflushed += v
        text = self._decode_bytes(self._unflushed)

        # For multi-byte utf-8 wait until they are complete
        # For single spaces wait until the next token to clean it if needed
        if not text.endswith("\ufffd") and not (
            len(v) == 1 and _byte_decoder().get(v[0]) == 32
        ):
            self._add(text)
            self._unflushed = ""

    def finalize(self):
        byte_decoder = _byte_decoder()
        current_text = bytearray(byte_decoder[c] for c in self._unflushed).decode(
            "utf-8",
            "replace",
        )
        self._add(current_text)
        self._unflushed = ""


class BytePieceStreamingDetokenizer(StreamingDetokenizer):
    """A streaming detokenizer over the tokenizer's own byte pieces (tekken).

    ``byte_piece(id)`` is the token's bytes; they go through an incremental
    UTF-8 decoder, so a character spread over tokens waits for its last byte
    and a byte no sequence can start comes out as U+FFFD at once.
    """

    def __init__(self, tokenizer, byte_piece):
        super().__init__()
        self.byte_piece = byte_piece
        self.reset()

    def reset(self):
        self.offset = 0
        self.text = ""
        self.tokens = []
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    @property
    def held(self):
        return "", bool(self._decoder.getstate()[0])

    def add_token(self, token):
        self.tokens.append(token)
        # An id outside the vocabulary raises, as the SPM detokenizer does.
        piece = self.byte_piece(token)
        unfinished = self._decoder.getstate()[0]
        self.continued = bool(unfinished) and _continues(unfinished, piece)
        self.text += self._decoder.decode(piece)

    def finalize(self):
        self.text += self._decoder.decode(b"", final=True)


def _infer_thinking(tokenizer):
    vocab = tokenizer.get_vocab()
    THINK_TOKENS = [
        ("<think>", "</think>"),
        ("<longcat_think>", "</longcat_think>"),
        ("<|think:start|>", "<|think:end|>"),
        ("[THINK]", "[/THINK]"),
    ]

    # Single token thinking modes
    for think_start, think_end in THINK_TOKENS:
        if think_start in vocab and think_end in vocab:
            return (
                _pair("think", think_start, think_end),
                (vocab[think_start],),
                (vocab[think_end],),
            )

    markers = families.think_markers(vocab)
    # A family's own pair goes before xtml, a family's message frame after it.
    if _is_xtml_vocab(vocab) and (markers is None or markers.frame):
        markers = _pair("xtml", "<|open|>think<|sep|>", "<|close|>think<|sep|>")
        return (
            markers,
            tuple(tokenizer.encode(markers.start, add_special_tokens=False)),
            tuple(tokenizer.encode(markers.end, add_special_tokens=False)),
        )
    if markers is not None:
        textual = markers.start == markers.recipient_opener
        return (
            markers,
            (
                tuple(tokenizer.encode(markers.start, add_special_tokens=False))
                if textual
                else (vocab[markers.start],)
            ),
            (vocab[markers.end],),
        )

    # Text markers, for chat templates that write them without a vocab token.
    if "<think>" in _chat_template_text(tokenizer):
        markers = _pair("think", "<think>", "</think>")
        return (
            markers,
            tuple(tokenizer.encode(markers.start, add_special_tokens=False)),
            tuple(tokenizer.encode(markers.end, add_special_tokens=False)),
        )

    return families.Markers(), None, None


def _pair(name, start, end):
    return families.Markers(name=name, start=start, end=end, openers=(start,))


def _is_xtml_vocab(vocab):
    return all(
        t in vocab for t in ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>")
    )


def _chat_template_text(tokenizer) -> str:
    """The Jinja chat template, or an empty string."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        template = template.get("default")
    return template if isinstance(template, str) else ""


def _infer_structural_markers(tokenizer):
    vocab = tokenizer.get_vocab()
    if _is_xtml_vocab(vocab):
        return (
            "<|open|>response<|sep|>",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
        )
    markers = families.frame_markers(vocab)
    return markers.structural if markers else ()


def _infer_thinking_switch(tokenizer, chat_template, kwarg):
    """How a request switches the reasoning off: "template" when the
    template takes the kwarg, else None - then the model thinks as it was
    trained to, or not at all."""
    renderers = [chat_template] if callable(chat_template) else []
    if (
        getattr(type(tokenizer), "apply_chat_template", None)
        is not PreTrainedTokenizerBase.apply_chat_template
    ):
        renderers.append(type(tokenizer).apply_chat_template)
    for renderer in renderers:
        try:
            if kwarg in inspect.signature(renderer).parameters:
                return "template"
        except (ValueError, TypeError):
            pass
    return "template" if kwarg in _chat_template_text(tokenizer) else None


def _template_opens_thinking(tokenizer, chat_template, think_start, think_end):
    """A template that writes the marker itself (the distilled reasoning
    models open `<think>` in the generation prompt) makes the model think
    without any switch."""
    if not (think_start and think_start in _chat_template_text(tokenizer)):
        return False
    vocab = tokenizer.get_vocab()
    from_text = think_start == "<think>" and not (
        think_start in vocab and think_end in vocab
    )
    if think_start != "[THINK]" and not from_text:
        return True
    # The name proves nothing here: the template's text selected `<think>`
    # itself, and a template writes `[THINK]` around a past message's thinking.
    return _prompt_opens_thinking(tokenizer, chat_template, think_start, think_end)


def _prompt_opens_thinking(tokenizer, chat_template, think_start, think_end):
    """Whether the generation prompt after one user message ends inside the
    block."""
    probe = "mlx-beam-probe"
    messages = [{"role": "user", "content": probe}]
    try:
        if callable(chat_template):
            prompt = chat_template(messages, add_generation_prompt=True)
        else:
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
    except Exception:
        # A template that renders no lone user message shows no opened block.
        return False
    if not isinstance(prompt, str):
        return False
    tail = prompt.rsplit(probe, 1)[-1]
    return think_start in tail and think_end not in tail.rsplit(think_start, 1)[-1]


def _infer_thinking_kwarg(tokenizer):
    custom_renderer = (
        getattr(type(tokenizer), "apply_chat_template", None)
        is not PreTrainedTokenizerBase.apply_chat_template
    )
    if custom_renderer:
        try:
            params = inspect.signature(type(tokenizer).apply_chat_template).parameters
            if "thinking" in params and "enable_thinking" not in params:
                return "thinking", custom_renderer
        except (ValueError, TypeError):
            pass
    template = _chat_template_text(tokenizer)
    if " thinking is defined" in template and "enable_thinking" not in template:
        return "thinking", custom_renderer
    return "enable_thinking", custom_renderer


class TokenizerWrapper:
    """A wrapper that combines an HF tokenizer and a detokenizer.

    Accessing any attribute other than the ``detokenizer`` is forwarded to the
    huggingface tokenizer.
    """

    def __init__(
        self,
        tokenizer,
        detokenizer_class=NaiveStreamingDetokenizer,
        eos_token_ids=None,
        chat_template=None,
        tool_call_start=None,
        tool_call_end=None,
        tool_parser=None,
        response_format: Optional[Dict[str, Any]] = None,
        keep_template: bool = False,
    ):
        self._tokenizer = tokenizer
        # Built once, since building the token map is expensive.
        self._detokenizer = detokenizer_class(tokenizer)
        self._eos_token_ids = set(eos_token_ids or [])
        if tokenizer.eos_token_id is not None:
            self._eos_token_ids.add(tokenizer.eos_token_id)
        (
            self._think_markers,
            self._think_start_tokens,
            self._think_end_tokens,
        ) = _infer_thinking(tokenizer)
        markers = self._think_markers
        template = getattr(tokenizer, "chat_template", None)
        self._template_edits = None
        # (Local) A template that the caller gives is rendered as it is.
        if markers.template_edits and isinstance(template, str) and not keep_template:
            tokenizer.chat_template, self._template_edits = families.edit_template(
                markers, template
            )
        self._think_start, self._think_end = markers.start, markers.end
        self._structural_markers = _infer_structural_markers(tokenizer)
        self._response_format = response_format or {}
        self._think_close_tokens = (
            tuple(tokenizer.encode(markers.forced_close, add_special_tokens=False))
            if markers.forced_close
            else None
        )
        label, label_end = markers.reasoning_label, markers.label_end
        self._reasoning_label_tokens = ()
        if label:
            # The label as the model writes it after the opener. A vocabulary
            # may merge the opener's tail into it (Muse: ` to=self` is
            # ` to`, `=self`); then the opener's token form is the pair, and
            # there is no label to read on the token side.
            joined = tuple(
                tokenizer.encode(self._think_start + label, add_special_tokens=False)
            )
            plain = tuple(self._think_start_tokens or ())
            if plain and joined[: len(plain)] == plain:
                self._reasoning_label_tokens = joined[len(plain) :]
            else:
                self._think_start_tokens = joined
        self._think_label_end_tokens = (
            tuple(tokenizer.encode(label_end, add_special_tokens=False))
            if label and label_end
            else ()
        )
        self._tool_parser_type = None
        self._tool_values_on_lines = None

        self._chat_template = chat_template
        self._thinking_kwarg, has_custom_renderer = _infer_thinking_kwarg(tokenizer)
        self._thinking_switch = _infer_thinking_switch(
            tokenizer, chat_template, self._thinking_kwarg
        )
        # A reserved marker pair in the vocabulary is no capability: the
        # model thinks when its template can switch it, opens it, or the
        # family's frame carries it (Granite 4.0 has <think> tokens and
        # never thinks).
        self._has_thinking = self._think_start is not None and (
            self._thinking_switch is not None
            or markers.vocabulary_proves_thinking
            or _template_opens_thinking(
                tokenizer, chat_template, self._think_start, self._think_end
            )
        )
        self.has_chat_template = (
            tokenizer.chat_template is not None
            or chat_template is not None
            or has_custom_renderer
        )
        self._tool_parser = tool_parser
        self._tool_call_start = tool_call_start
        self._tool_call_end = tool_call_end
        self._tool_call_start_tokens = None
        self._tool_call_end_tokens = None
        if tool_call_start is not None:
            self._tool_call_start_tokens = tuple(
                tokenizer.encode(tool_call_start, add_special_tokens=False)
            )
            self._tool_call_end_tokens = tuple(
                tokenizer.encode(tool_call_end, add_special_tokens=False)
            )
        # (Local) A tokenizer of ours names them itself; else found when asked.
        self._marker_tokens = getattr(tokenizer, "marker_tokens", None)

    def _find_marker_tokens(self) -> Dict[int, str]:
        """(Local) The control tokens that the markers are written with, by id.
        Line breaks are none: some vocabularies have them as added tokens and
        write them with others too."""
        inner = self._tokenizer
        markers = [*self._think_markers.openers, *self._structural_markers]
        markers += [self._think_end, self._think_markers.label_end]
        markers += [self._tool_call_start, self._tool_call_end]
        control = dict(getattr(inner, "get_added_vocab", dict)())
        special = getattr(inner, "all_special_tokens", ())
        control.update(zip(special, getattr(inner, "all_special_ids", ())))
        return {
            token: text
            for text, token in control.items()
            if text.strip()
            and any(text in marker for marker in markers if marker)
            and inner.decode([token]) == text
        }

    def apply_chat_template(self, *args, tokenize=True, return_dict=False, **kwargs):
        if return_dict:
            raise ValueError("return_dict: this wrapper returns ids or text alone")
        if self._thinking_kwarg != "enable_thinking" and "enable_thinking" in kwargs:
            kwargs[self._thinking_kwarg] = kwargs.pop("enable_thinking")

        # (Local) No text of a request becomes a control token.
        if tokenize and self.client_text.is_needed:
            prompts = self.client_text.prompts(kwargs.get("tools"))
            return prompts.encode(prompts.write(*args, kwargs))

        if self._chat_template is not None:
            out = self._chat_template(*args, **kwargs)
            if tokenize:
                out = self._tokenizer.encode(out, add_special_tokens=False)
            return out

        return self._tokenizer.apply_chat_template(
            *args, tokenize=tokenize, return_dict=False, **kwargs
        )

    def _written(self, messages, **kwargs) -> str:
        return self.apply_chat_template(messages, tokenize=False, **kwargs)

    def _template_for(self, tools) -> Optional[str]:
        template = self._tokenizer.chat_template
        if self._chat_template is not None or not template:
            return None
        if isinstance(template, str):
            return template
        return self._tokenizer.get_chat_template(tools=tools)

    @functools.cached_property
    def client_text(self) -> ClientText:
        known = (self._think_start, self._think_end, *self._structural_markers)
        calls = (self._tool_call_start, self._tool_call_end)
        return ClientText(
            self._tokenizer, self._written, self._template_for, (*known, *calls)
        )

    def add_eos_token(self, token: str):
        token_id = None
        try:
            token_id = int(token)
        except ValueError:
            token_id = self._tokenizer.convert_tokens_to_ids(token)

        if token_id is None:
            raise ValueError(f"'{token}' is not a token for this tokenizer")

        self._eos_token_ids.add(token_id)

    @staticmethod
    def _find(tokens, sequence, start=None, end=None, reverse=False):
        start = max(start or 0, 0)
        end = end or len(tokens)
        outer_loop = (
            range(end - len(sequence), start - 1, -1)
            if reverse
            else range(start, end - len(sequence) + 1)
        )
        for i in outer_loop:
            if tokens[i] == sequence[0]:
                if all(tokens[i + j] == sequence[j] for j in range(1, len(sequence))):
                    return i
        return -1

    def find_think_start(self, tokens, start=None, end=None):
        return self._find(tokens, self._think_start_tokens, start=start, end=end)

    def rfind_think_start(self, tokens, start=None, end=None):
        return self._find(
            tokens, self._think_start_tokens, start=start, end=end, reverse=True
        )

    def find_think_end(self, tokens, start=None, end=None):
        return self._find(tokens, self._think_end_tokens, start=start, end=end)

    def rfind_think_end(self, tokens, start=None, end=None):
        return self._find(
            tokens, self._think_end_tokens, start=start, end=end, reverse=True
        )

    @property
    def has_thinking(self):
        return self._has_thinking

    @property
    def thinking_switch(self):
        return self._thinking_switch

    @property
    def thinking_kwarg(self):
        """The name under which the template reads the thinking switch."""
        return self._thinking_kwarg

    @property
    def think_start(self):
        return self._think_start

    @property
    def think_start_id(self):
        if self._think_start_tokens is None:
            return None
        if len(self._think_start_tokens) > 1:
            raise ValueError("The start thinking sequence is more than 1 token")
        return self._think_start_tokens[0]

    @property
    def think_start_tokens(self):
        return self._think_start_tokens

    @property
    def think_markers(self):
        """How the model marks its reasoning (`mlx_beam.families.Markers`)."""
        return self._think_markers

    @property
    def template_edits(self):
        """What beam changed in the checkpoint's chat template
        (`mlx_beam.families.TemplateEdits`); None: nothing."""
        return self._template_edits

    @property
    def think_close_tokens(self):
        """The sequence a budget forces to end the block, when the family
        closes with more than the end marker; None: the caller's default."""
        return self._think_close_tokens

    @property
    def reasoning_label_tokens(self):
        """The label (after the opener) that means reasoning, as ids; empty
        for a family without labels or whose opener needs none."""
        return self._reasoning_label_tokens

    @property
    def think_label_end_tokens(self):
        """The ids that end a label, for the budget; empty without labels."""
        return self._think_label_end_tokens

    @property
    def tool_parser_type(self):
        return self._tool_parser_type

    @property
    def tool_values_on_lines(self):
        """Whether each value of a call is on lines of its own; None for a format
        that marks the ends of a value otherwise."""
        return self._tool_values_on_lines

    @property
    def think_end(self):
        return self._think_end

    @property
    def think_end_id(self):
        if self._think_end_tokens is None:
            return None
        if len(self._think_end_tokens) > 1:
            raise ValueError("The end thinking sequence is more than 1 token")
        return self._think_end_tokens[0]

    @property
    def think_end_tokens(self):
        return self._think_end_tokens

    @property
    def has_tool_calling(self):
        return self._tool_call_start is not None

    @property
    def tool_call_start(self):
        return self._tool_call_start

    @property
    def tool_call_start_tokens(self):
        return self._tool_call_start_tokens

    @property
    def tool_call_end(self):
        return self._tool_call_end

    @property
    def tool_call_end_tokens(self):
        return self._tool_call_end_tokens

    @property
    def structural_markers(self):
        return self._structural_markers

    @property
    def marker_tokens(self) -> Dict[int, str]:
        """(Local) The control tokens in the markers, by id: the same text
        from ordinary tokens is text."""
        if self._marker_tokens is None:
            self._marker_tokens = self._find_marker_tokens()
        return self._marker_tokens

    @property
    def response_transitions(self) -> Dict[str, List[Tuple[str, str]]]:
        return self._response_format.get("transitions", {})

    @property
    def response_initial_state(self) -> Optional[str]:
        return self._response_format.get("initial_state")

    @property
    def tool_parser(self):
        return self._tool_parser

    @property
    def detokenizer(self):
        """
        Get a stateful streaming detokenizer.
        """
        # A copy per caller, since requests are detokenized concurrently.
        detokenizer = copy.copy(self._detokenizer)
        detokenizer.reset()
        return detokenizer

    @property
    def eos_token_ids(self):
        return self._eos_token_ids

    @eos_token_ids.setter
    def eos_token_ids(self, value):
        self._eos_token_ids = set(value) if value is not None else set()

    def __len__(self):
        # Special methods bypass __getattr__, so proxy this one explicitly.
        return len(self._tokenizer)

    def __getattr__(self, attr):
        # Names this class defines are not delegated, so a property that
        # raises reports its own error.
        if attr.startswith("_") or hasattr(type(self), attr):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {attr!r}"
            )
        return getattr(self._tokenizer, attr)

    def __setattr__(self, attr, value):
        # Defer to the class so properties keep their setters.
        if attr.startswith("_") or hasattr(type(self), attr):
            super().__setattr__(attr, value)
        else:
            setattr(self._tokenizer, attr, value)


class NewlineTokenizer(PreTrainedTokenizerFast):
    """A tokenizer that replaces newlines with <n> and <n> with new line."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _preprocess_text(self, text):
        return text.replace("\n", "<n>")

    def _postprocess_text(self, text):
        return text.replace("<n>", "\n")

    def encode(self, text, **kwargs):
        return super().encode(self._preprocess_text(text), **kwargs)

    def encode_batch(self, texts, **kwargs):
        return super().encode_batch([self._preprocess_text(t) for t in texts], **kwargs)

    def decode(self, *args, **kwargs):
        return self._postprocess_text(super().decode(*args, **kwargs))

    def batch_decode(self, *args, **kwargs):
        decoded = super().batch_decode(*args, **kwargs)
        return [self._postprocess_text(d) for d in decoded]


AutoTokenizer.register(NewlineTokenizer, fast_tokenizer_class=NewlineTokenizer)


def _match(a, b):
    if type(a) != type(b):
        return False
    if isinstance(a, dict):
        return len(a) == len(b) and all(k in b and _match(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_match(ai, bi) for ai, bi in zip(a, b))

    return a == b


def _is_spm_decoder(decoder):
    _target_description = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }
    return _match(_target_description, decoder)


def _is_spm_decoder_no_space(decoder):
    _target_description = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
        ],
    }
    return _match(_target_description, decoder)


def _is_bpe_decoder(decoder):
    return isinstance(decoder, dict) and decoder.get("type", None) == "ByteLevel"


def _infer_tool_parser(tokenizer):
    """Attempt to auto-infer a tool parser from the chat template or vocab."""
    chat_template = tokenizer.chat_template
    if isinstance(chat_template, dict):
        # The one that renders a request with tools.
        chat_template = chat_template.get("tool_use", chat_template.get("default"))
    if isinstance(chat_template, str):
        if "<minimax:tool_call>" in chat_template:
            return "minimax_m2"
        elif (
            "<|channel|>commentary" in chat_template
            or "<|constrain|>" in chat_template
        ):
            return "harmony"
        # Ahead of upstream's muse_spark branch for the same marker: atem.py
        # types the values by the tool's schema (VENDORED.md, marker families).
        elif "<atem:function_calls>" in chat_template:
            return "atem"
        elif "<|tool_call>" in chat_template and "<tool_call|>" in chat_template:
            return "gemma4"
        elif "<start_function_call>" in chat_template:
            return "function_gemma"
        elif "<longcat_tool_call>" in chat_template:
            return "longcat"
        elif "<arg_key>" in chat_template:
            return "glm47"
        elif (
            "<|tool_list_start|>" in chat_template
            or "<|tool_call_start|>" in chat_template
        ):
            return "pythonic"
        elif all(
            tag in chat_template
            for tag in ("<tool_call>", "<function=", "<parameter=")
        ):
            return "qwen3_coder"
        elif "<|tool_calls_section_begin|>" in chat_template:
            return "kimi_k2"
        elif '<function name="' in chat_template and '<param name="' in chat_template:
            return "minicpm5"
        elif "[TOOL_CALLS]" in chat_template:
            return "mistral"
        elif "<atem:function_calls>" in chat_template:
            return "muse_spark"
        elif "<tool_call>" in chat_template and "tool_call.name" in chat_template:
            return "json_tools"

    # No template match, so fall back to the vocab. LFM2.5 conversions for
    # example have the tool-call tokens but do not name them in the template.
    vocab = tokenizer.get_vocab()
    if _is_xtml_vocab(vocab):
        return "kimi_k3"
    elif "<|tool_call_start|>" in vocab and "<|tool_call_end|>" in vocab:
        return "pythonic"

    return None


def load(
    model_path,
    tokenizer_config_extra: Optional[Dict[str, Any]] = None,
    eos_token_ids=None,
    defaults: Optional[Dict[str, Any]] = None,
) -> TokenizerWrapper:
    """Load a huggingface tokenizer and try to infer the type of streaming
    detokenizer to use.

    Note, to use a fast streaming tokenizer, pass a local file path rather than
    a Hugging Face repo ID.

    ``defaults`` are the model's settings for checkpoints without them.
    """
    # A format the caller carries itself: its loader builds the wrapper, and
    # no tokenizer code of the checkpoint runs (VENDORED.md, native loader).
    tokenizer_config_extra = dict(tokenizer_config_extra or {})
    native_loader = tokenizer_config_extra.pop("native_loader", None)
    if native_loader is not None:
        return native_loader(model_path, eos_token_ids=eos_token_ids)

    detokenizer_class = NaiveStreamingDetokenizer

    tokenizer_file = model_path / "tokenizer.json"

    if tokenizer_file.exists():
        with open(tokenizer_file, "r", encoding="utf-8") as fid:
            try:
                tokenizer_content = json.load(fid)
            except JSONDecodeError as e:
                raise JSONDecodeError(
                    "Failed to parse tokenizer.json", e.doc, e.pos
                ) from e

        if "decoder" in tokenizer_content:
            if _is_spm_decoder(tokenizer_content["decoder"]):
                detokenizer_class = SPMStreamingDetokenizer
            elif _is_spm_decoder_no_space(tokenizer_content["decoder"]):
                detokenizer_class = partial(SPMStreamingDetokenizer, trim_space=False)
            elif _is_bpe_decoder(tokenizer_content["decoder"]):
                detokenizer_class = BPEStreamingDetokenizer

    defaults = defaults or {}
    if eos_token_ids is None:
        eos_token_ids = defaults.get("eos_token_ids")
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]

    chat_template = None
    response_format = None

    # (Local) The caller may bring its own class (VENDORED.md, backend loader).
    load_backend = tokenizer_config_extra.pop(
        "backend_loader", AutoTokenizer.from_pretrained
    )
    tokenizer = load_backend(model_path, **tokenizer_config_extra)

    if type(tokenizer).__name__ == "MistralCommonBackend":
        # The backend's text comes from tekken's byte pieces; a tokenizer.json
        # beside tekken.json describes another tokenizer and chose BPE above.
        from mistral_common.tokens.tokenizers.tekken import (
            SpecialTokenPolicy,
            Tekkenizer,
        )

        tekken = tokenizer.tokenizer.instruct_tokenizer.tokenizer
        if isinstance(tekken, Tekkenizer):
            # KEEP: a special token comes out as its text, so [TOOL_CALLS]
            # reaches the tool parser.
            detokenizer_class = partial(
                BytePieceStreamingDetokenizer,
                byte_piece=lambda i: tekken.id_to_byte_piece(
                    i, SpecialTokenPolicy.KEEP
                ),
            )

    tokenizer_config = tokenizer.init_kwargs

    chat_template_type = tokenizer_config.get(
        "chat_template_type", defaults.get("chat_template_type")
    )
    if chat_template_type:
        module = importlib.import_module(f"mlx_beam._vendor.mlx_lm.chat_templates.{chat_template_type}")
        # A template in the checkpoint replaces only the default template.
        if "chat_template_type" in tokenizer_config or tokenizer.chat_template is None:
            chat_template = module.apply_chat_template
        response_format = getattr(module, "RESPONSE_FORMAT", None)

    tool_parser_type = tokenizer_config.get(
        "tool_parser_type", defaults.get("tool_parser_type")
    )
    if tool_parser_type is None:
        tool_parser_type = _infer_tool_parser(tokenizer)
    # A checkpoint or a model package can name a parser that a family's own
    # replaces (VENDORED.md, marker families).
    markers = families.frame_markers(tokenizer.get_vocab())
    for named, own in markers.parser_instead_of if markers else ():
        if tool_parser_type == named:
            tool_parser_type = own

    values_on_lines = None
    if tool_parser_type is not None:
        tool_module = importlib.import_module(f"mlx_beam._vendor.mlx_lm.tool_parsers.{tool_parser_type}")
        tool_parser = tool_module.parse_tool_call
        if hasattr(tool_module, "parser_for"):
            tool_parser, values_on_lines = tool_module.parser_for(tokenizer)
        tool_call_start = tool_module.tool_call_start
        tool_call_end = tool_module.tool_call_end
        tokenizer_config["tool_parser_type"] = tool_parser_type
    else:
        tool_parser = None
        tool_call_start = None
        tool_call_end = None

    wrapper = TokenizerWrapper(
        tokenizer,
        detokenizer_class,
        eos_token_ids=eos_token_ids,
        chat_template=chat_template,
        tool_parser=tool_parser,
        tool_call_start=tool_call_start,
        tool_call_end=tool_call_end,
        response_format=response_format,
        keep_template="chat_template" in tokenizer_config_extra,
    )
    wrapper._tool_parser_type = tool_parser_type
    wrapper._tool_values_on_lines = values_on_lines
    return wrapper


def no_bos_or_eos(sequence: List, bos: int, eos: int) -> List:
    removed_bos = sequence if sequence[0] != bos else sequence[1:]
    return removed_bos[:-1] if removed_bos[-1] == eos else removed_bos

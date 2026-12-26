"""The tokenizer object of a Qwen4 checkpoint, with the methods the engine's
tokenizer wrapper and the API call on a transformers tokenizer, and the
wrapper around it as the server loads it: with what the wrapper cannot read
from a template - the tool-call parser, the bytes of a token for the stream,
and the close a reasoning budget forces."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from functools import partial

from mlx_beam.chat_formats import qwen4 as chat
from mlx_beam.tokenization import vocabulary
from mlx_beam.tokenization.bpe import RankBPE
from mlx_beam.tool_parsers.qwen4 import parse_tool_call

logger = logging.getLogger(__name__)

# The key the tokenizer loader takes this module's `load_wrapper` under.
LOADER_KEY = "native_loader"

# Content parts whose placeholder a processor must expand to the features'
# length; rendered as they are, the prompt would hold one pad token each.
MEDIA_PARTS = ("image", "image_url", "video", "video_url", "audio", "audio_url")

# What transformers' callers may ask of the output; the tokenizer refuses
# every form other than one list of ids.
_OUTPUT_ARGUMENTS = (
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
    "return_dict",
)


class Qwen4Tokenizer:
    """Encodes text and conversations to ids and decodes ids, on bytes.

    A conversation is encoded segment by segment: control tokens come from
    the format's scaffold only, never from a message's text.
    """

    # The engine's tokenizer wrapper reads this attribute at construction.
    chat_template = None
    bos_token = bos_token_id = None
    unk_token = unk_token_id = None

    def __init__(self, vocab: vocabulary.Vocabulary):
        self._bpe = RankBPE(vocab.tokens, vocab.controls)
        self._controls = dict(vocab.controls)
        self.vocabulary_source = vocab.source
        self.eos_token = vocab.eos_token
        self.eos_token_id = self._controls[vocab.eos_token]
        self.pad_token = vocab.pad_token
        self.pad_token_id = self._controls.get(vocab.pad_token)
        self.init_kwargs = dict(vocab.config)
        self._vocab: dict[str, int] | None = None
        self._pieces: list[str] | None = None

    def __len__(self) -> int:
        return len(self._bpe)

    @property
    def vocab_size(self) -> int:
        return len(self._bpe)

    def token_bytes(self, token_id: int) -> bytes:
        """The bytes of one id, for a detokenizer that joins bytes; a
        control token gives its text. `KeyError` outside the vocabulary."""
        return self._bpe.token_bytes(token_id)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        """The ids of one segment: scaffold with `allow_special`, else data."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self._bpe.encode(text, allow_special=allow_special)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        *,
        allow_special_tokens: bool = True,
    ) -> list[int]:
        """The ids of a plain text. A control token's text gives its id
        unless `allow_special_tokens` is false. `add_special_tokens` is
        taken and changes nothing: the family has no token to add."""
        return self.tokenize_segment(text, allow_special=allow_special_tokens)

    def decode(self, token_ids: int | Iterable[int]) -> str:
        """The text of the ids, control tokens as their text; bytes that form
        no character become U+FFFD."""
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self._bpe.decode(token_ids)

    def get_vocab(self) -> dict[str, int]:
        """Every token's text and id, the text in the byte-level alphabet
        (a byte that does not print stands as a character past U+0100)."""
        if self._vocab is None:
            self._vocab = {piece: i for i, piece in enumerate(self._alphabet_pieces())}
        return dict(self._vocab)

    def convert_tokens_to_ids(self, tokens: str | Iterable[str]):
        if self._vocab is None:
            self.get_vocab()
        if isinstance(tokens, str):
            return self._vocab.get(tokens)
        return [self._vocab.get(token) for token in tokens]

    def convert_ids_to_tokens(self, ids: int | Iterable[int]):
        pieces = self._alphabet_pieces()
        if isinstance(ids, int):
            return pieces[ids] if 0 <= ids < len(pieces) else None
        return [pieces[i] if 0 <= i < len(pieces) else None for i in ids]

    def _alphabet_pieces(self) -> list[str]:
        if self._pieces is None:
            written = [""] * 256
            for char, byte in vocabulary.byte_alphabet().items():
                written[byte] = char
            self._pieces = [
                "".join([written[b] for b in self._bpe.token_bytes(i)])
                for i in range(len(self._bpe))
            ]
        return self._pieces

    def apply_chat_template(
        self,
        conversation,
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        padding=False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors=None,
        return_dict: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        continue_final_message: bool = False,
        **kwargs,
    ):
        """The prompt of one conversation: its ids with `tokenize`, else its
        text. The text is for reading; encoding it again does not give the
        ids, since it no longer tells scaffold from data.

        `reasoning_effort` is xhigh, high, low or off; `enable_thinking`
        false means off. A pair that contradicts itself and a message the
        format does not take raise `ValueError`. One conversation gives one
        list of ids: a batch, padding, truncation, tensors and
        `return_dict` raise `ValueError` too.
        """
        refused = {
            "padding": bool(padding),
            "truncation": bool(truncation),
            "return_tensors": return_tensors is not None,
            "return_dict": bool(return_dict),
        }
        if any(refused.values()):
            names = ", ".join(name for name, given in refused.items() if given)
            raise ValueError(f"apply_chat_template does not support: {names}")
        conversation = list(conversation)
        if conversation and isinstance(conversation[0], (list, tuple)):
            raise ValueError(
                "apply_chat_template takes one conversation, not a batch of them"
            )
        if kwargs:
            logger.warning(
                "Ignoring unsupported apply_chat_template arguments: %s",
                ", ".join(sorted(kwargs)),
            )
        parts = chat.segments(
            conversation,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            continue_final_message=continue_final_message,
        )
        if not tokenize:
            return "".join(part.text for part in parts)
        ids: list[int] = []
        for part in parts:
            ids.extend(self._bpe.encode(part.text, allow_special=part.allow_special))
        return ids


def load(folder: str | os.PathLike) -> Qwen4Tokenizer:
    """The tokenizer of the checkpoint in `folder`, from its files alone;
    `vocabulary.VocabularyError` when they give no vocabulary."""
    return Qwen4Tokenizer(vocabulary.read(folder))


class ServedTokenizer(Qwen4Tokenizer):
    """The tokenizer as the API calls it: text parts in `apply_chat_template`, image
    parts too in `encode_with_images`, and the template arguments the format reads."""

    # What the format reads, for the API: no template text to search.
    effort_kwarg = "reasoning_effort"
    reasoning_keys_read = ("reasoning_content",)
    # It encodes the data of a message without control tokens.
    keeps_client_text = True
    # A tool call inside the think block is reasoning: the family's reference
    # parser reads the block first. The text and the budget both follow this.
    calls_end_reasoning = False

    @property
    def marker_tokens(self) -> dict[int, str]:
        """The format's markers by control-token id. The family's reference
        parser finds its boundaries by these ids: the same text written with
        ordinary tokens is text."""
        markers = (chat.THINK_OPEN, chat.THINK_CLOSE)
        markers += (chat.TOOL_CALL_OPEN, chat.TOOL_CALL_CLOSE)
        return {self._controls[text]: text for text in markers}

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        continue_final_message: bool = False,
        **kwargs,
    ):
        conversation = list(conversation)
        _refuse_media(conversation, (), "this renderer is text only")
        # A Jinja template ignores a variable it does not read, and a request
        # may carry any; the base would warn on every render.
        output = {k: kwargs[k] for k in _OUTPUT_ARGUMENTS if k in kwargs}
        return super().apply_chat_template(
            conversation,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            continue_final_message=continue_final_message,
            **output,
        )

    def encode_with_images(
        self,
        conversation,
        tools=None,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        continue_final_message: bool = False,
        **kwargs,
    ) -> list[int]:
        """The ids of `conversation` with one vision-start, image-pad and
        vision-end per `{"type": "image"}` part, the pads in `image_order`;
        a video or audio part raises `ValueError`."""
        conversation = list(conversation)
        _refuse_media(conversation, ("image",), "only images are served")
        output = {k: kwargs[k] for k in _OUTPUT_ARGUMENTS if k in kwargs}
        return super().apply_chat_template(
            conversation,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            continue_final_message=continue_final_message,
            **output,
        )

    def image_order(
        self, conversation, preserve_thinking: bool | None = True, **kwargs
    ) -> list[int]:
        """Each `{"type": "image"}` part's index in `conversation`, in the
        order `encode_with_images` writes their pads: the format puts each
        run of tool results into the order of its calls."""
        tagged, n = [], 0
        for message in conversation:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image":
                        part = {**part, "index": n}
                        n += 1
                    parts.append(part)
                message = {**message, "content": parts}
            tagged.append(message)
        rendered = chat.normalize_messages(tagged, preserve_thinking=preserve_thinking)
        return [
            part["index"]
            for message in rendered
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if isinstance(part, dict) and part.get("type") == "image"
        ]


def _refuse_media(conversation, allowed: tuple[str, ...], why: str) -> None:
    for message in conversation:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else ():
            kind = part.get("type") if isinstance(part, dict) else None
            if kind in MEDIA_PARTS and kind not in allowed:
                raise ValueError(
                    f"a content part of type {kind!r} cannot be rendered: {why}, "
                    "and nothing expands the part's placeholder"
                )


def load_wrapper(model_path: str | os.PathLike, eos_token_ids=None):
    """The engine's tokenizer wrapper for the checkpoint in `model_path`,
    from its vocabulary files alone; `vocabulary.VocabularyError` when they
    give no vocabulary."""
    from mlx_beam._vendor.mlx_lm.tokenizer_utils import (
        BytePieceStreamingDetokenizer,
        TokenizerWrapper,
    )
    from mlx_beam._vendor.mlx_lm.tool_parsers import qwen3_coder

    tokenizer = ServedTokenizer(vocabulary.read(model_path))
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    wrapper = TokenizerWrapper(
        tokenizer,
        # A token may end inside a character: the stream joins bytes.
        partial(BytePieceStreamingDetokenizer, byte_piece=tokenizer.token_bytes),
        eos_token_ids=eos_token_ids,
        # No template names the parser; the format's call is the one this
        # parser reads, and the two markers are one control token each.
        tool_parser=parse_tool_call,
        tool_call_start=qwen3_coder.tool_call_start,
        tool_call_end=qwen3_coder.tool_call_end,
    )
    # The parser that runs is tool_parsers/qwen4.py; the name is no JSON
    # dialect, so the call's markup is not mended as JSON, as for qwen3_coder.
    wrapper._tool_parser_type = "qwen4"
    wrapper._tool_values_on_lines = True
    # The format writes no line break around the end marker.
    wrapper._think_close_tokens = tuple(wrapper.think_end_tokens)
    return wrapper

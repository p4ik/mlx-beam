"""The tokenizer object of a Qwen4 checkpoint, with the methods the engine's
tokenizer wrapper and the API call on a transformers tokenizer."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable

from mlx_beam.qwen4 import chat, vocabulary
from mlx_beam.qwen4.bpe import RankBPE

logger = logging.getLogger(__name__)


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
        # transformers' field: mlx-lm's loader reads the parser and template type here.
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

"""The Qwen4 tokenizer as the server loads it: the engine's tokenizer
wrapper around the native object, with what the wrapper cannot read from
a template - the tool-call parser, the bytes of a token for the stream,
and the close a reasoning budget forces."""

from __future__ import annotations

import inspect
import os
from functools import partial

from mlx_beam.qwen4 import chat
from mlx_beam.qwen4 import tokenizer as native
from mlx_beam.qwen4 import vocabulary
from mlx_beam.qwen4.tokenizer import Qwen4Tokenizer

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


class ServedTokenizer(Qwen4Tokenizer):
    """The tokenizer as the API calls it: text only, and silent about a
    template argument the format does not know."""

    @property
    def renderer_source(self) -> str:
        """The source of the format, for the API's look-ups in a renderer:
        the keyword it reads the effort from, a message's reasoning keys."""
        try:
            return inspect.getsource(chat) + inspect.getsource(native)
        except OSError:
            return ""

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        **kwargs,
    ):
        conversation = list(conversation)
        for message in conversation:
            content = message.get("content") if isinstance(message, dict) else None
            for part in content if isinstance(content, list) else ():
                kind = part.get("type") if isinstance(part, dict) else None
                if kind in MEDIA_PARTS:
                    raise ValueError(
                        f"a content part of type {kind!r} cannot be rendered: "
                        "this renderer is text only and nothing expands the "
                        "part's placeholder"
                    )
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
            **output,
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
        tool_parser=qwen3_coder.parse_tool_call,
        tool_call_start=qwen3_coder.tool_call_start,
        tool_call_end=qwen3_coder.tool_call_end,
    )
    wrapper._tool_parser_type = "qwen3_coder"
    # The format writes no line break around the end marker.
    wrapper._think_close_tokens = tuple(wrapper.think_end_tokens)
    return wrapper

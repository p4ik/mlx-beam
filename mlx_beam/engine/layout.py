"""Where a model class keeps its text model."""

from __future__ import annotations

from typing import Any, NamedTuple


class TextModel(NamedTuple):
    # Holds the lm_head and what the model does to the logits after it.
    owner: Any
    # Returns the post-norm hidden state.
    inner: Any
    # The text model's sizes.
    args: Any


def text_model(model: Any) -> TextModel:
    """The text model of a checkpoint, under each layout the vendored model
    classes have: a text model (`model.model`, `model.lm_head`,
    `model.args`); mlx-lm's multimodal wrappers (`model.model.language_model`,
    `model.lm_head`, `model.args.text`, or `model.args` where the wrapper has
    no args of its own); a wrapper that holds the text model with no level
    between (`model.model`, `model.lm_head`, `model.args.text`: qwen4_exp); a
    wrapper with the whole text model one level down (`model.language_model`,
    the vendored tree's own Granite Vision view). A part the class does not
    have is None."""
    nested = getattr(model, "language_model", None)
    if nested is not None:
        return TextModel(
            nested, getattr(nested, "model", None), getattr(nested, "args", None)
        )
    inner = getattr(model, "model", None)
    args = getattr(model, "args", None)
    args = getattr(args, "text", args)
    return TextModel(model, getattr(inner, "language_model", inner), args)

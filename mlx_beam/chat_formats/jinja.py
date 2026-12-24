"""The checkpoint's own Jinja chat template, rendered by the tokenizer."""

from mlx_beam.chat_formats.prompt_format import PromptFormat

FORMAT = PromptFormat(name="jinja")

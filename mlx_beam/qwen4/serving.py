"""The Qwen4 tokenizer as the server loads it: the engine's tokenizer
wrapper around the native object, with what the wrapper cannot read from
a template - the tool-call parser, the bytes of a token for the stream,
and the close a reasoning budget forces."""

from __future__ import annotations

import json
import os
from functools import partial

from mlx_beam.api import repair
from mlx_beam.qwen4 import chat, vocabulary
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
    """The tokenizer as the API calls it: text parts in `apply_chat_template`, image
    parts too in `encode_with_images`, and the template arguments the format reads."""

    # What the format reads, for the API: no template text to search.
    effort_kwarg = "reasoning_effort"
    reasoning_keys_read = ("reasoning_content",)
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


def parse_tool_call(text: str, tools=None):
    """One call: qwen3_coder's reading of the markup, its CRLF line ends
    read as LF first, and each value typed by `decode_value`. A parameter
    named twice, or one a closed schema rules out, raises `ValueError`."""
    from mlx_beam._vendor.mlx_lm.tool_parsers import qwen3_coder as parser

    found = parser._function_regex.findall(_markup_lf(text))
    if not found:
        raise ValueError("No function provided.")
    head = parser._name_regex.match(found[0])
    if head is None:
        raise ValueError("No function name provided.")
    name = head.group(1)
    # Read as the ladder that checks the call reads it, a flat tool's too.
    schema = repair.schema_for(tools, name) or {}
    schemas = schema.get("properties")
    schemas = schemas if isinstance(schemas, dict) else {}
    closed = set(schemas) if schema.get("additionalProperties") is False else None
    arguments = {}
    for chunk in parser._parameter_bodies(found[0][head.end() :]):
        match = parser._name_regex.match(chunk)
        if match is None:
            continue
        key = match.group(1)
        if key in arguments:
            raise ValueError(f"Parameter {key!r} given twice.")
        if closed is not None and key not in closed:
            raise ValueError(f"Parameter {key!r} is not in the schema.")
        value = chunk[match.end() :]
        value = value[1:] if value.startswith("\n") else value
        value = value[:-1] if value.endswith("\n") else value
        arguments[key] = decode_value(value, schemas.get(key))
    return {"name": name, "arguments": arguments}


def schema_type(schema) -> str | None:
    """The JSON type a parameter's schema names, inferred as the family's
    serving parser infers it; None when it names none."""
    if not isinstance(schema, dict):
        return None
    named = schema.get("type")
    if isinstance(named, str):
        return named.lower()
    if isinstance(named, list):
        return next((str(t).lower() for t in named if t != "null"), "null")
    for union in ("anyOf", "oneOf"):
        if isinstance(schema.get(union), list):
            kinds = [schema_type(branch) for branch in schema[union]]
            return next((k for k in kinds if k and k != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [v for v in schema["enum"] if v is not None]
        if not values:
            return "null"
        if all(isinstance(v, str) for v in values):
            return "string"
        if all(isinstance(v, bool) for v in values):
            return "boolean"
        if not any(isinstance(v, bool) for v in values):
            if all(isinstance(v, int) for v in values):
                return "integer"
            if all(isinstance(v, (int, float)) for v in values):
                return "number"
    return None


def admits_null(schema) -> bool:
    """Whether a parameter's schema takes null: `null` among its types, as
    its `const`, in its `enum`, or in a branch of `anyOf` or `oneOf`."""
    if not isinstance(schema, dict):
        return False
    named = schema.get("type")
    if named == "null" or (isinstance(named, list) and "null" in named):
        return True
    if "const" in schema and schema["const"] is None:
        return True
    if isinstance(schema.get("enum"), list) and None in schema["enum"]:
        return True
    branches = [schema.get(union) for union in ("anyOf", "oneOf")]
    return any(
        admits_null(branch)
        for union in branches
        if isinstance(union, list)
        for branch in union
    )


def decode_value(raw: str, schema=None):
    """A parameter's text typed by its schema: `null` is None where null is
    admitted, a string keeps the text, another type takes the JSON value of
    that type or else the text, and no type takes any JSON value."""
    # The format writes a None argument as null, a nullable string's too.
    if raw.strip(" \t\r\n") == "null" and admits_null(schema):
        return None
    kind = schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
        # The arguments go out as JSON, which has no NaN or Infinity.
        json.dumps(value, allow_nan=False)
    except (ValueError, RecursionError):
        return raw
    if kind is None:
        return value
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    fits = {
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "null": value is None,
    }
    return value if fits.get(kind, True) else raw


def _markup_lf(text: str) -> str:
    """`text` with each `\\r\\n` of the call's markup as `\\n`: at the call's
    end, after a parameter's name and before its end tag. The places are
    found as qwen3_coder finds them, so a value keeps every character, a
    literal end tag and its line ends included."""
    from mlx_beam._vendor.mlx_lm.tool_parsers import qwen3_coder as parser

    if text.endswith("</function>\r\n"):
        text = text[:-2] + "\n"
    call = parser._function_regex.search(text)
    if call is None:
        return text
    body = call.group(1)
    starts = [m.end() for m in parser._parameter_start.finditer(body)]
    out = [body[: starts[0]] if starts else body]
    for i, start in enumerate(starts):
        stop = starts[i + 1] - len("<parameter=") if i + 1 < len(starts) else None
        chunk = body[start:stop]
        # The parameter ends at the last end tag before the next one starts.
        close = chunk.rfind(parser._parameter_end)
        name = parser._name_regex.match(chunk)
        if close >= 0 and name is not None and name.end() <= close:
            value = chunk[name.end() : close]
            if value.startswith("\r\n"):
                value = value[1:]
            if value.endswith("\r\n"):
                value = value[:-2] + "\n"
            chunk = chunk[: name.end()] + value + chunk[close:]
        if i:
            out.append("<parameter=")
        out.append(chunk)
    return text[: call.start(1)] + "".join(out) + text[call.end(1) :]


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
    # The parser that runs is `parse_tool_call` above; the name is no JSON
    # dialect, so the call's markup is not mended as JSON, as for qwen3_coder.
    wrapper._tool_parser_type = "qwen4"
    # The format writes no line break around the end marker.
    wrapper._think_close_tokens = tuple(wrapper.think_end_tokens)
    return wrapper

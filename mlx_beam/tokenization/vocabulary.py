"""The family's vocabulary, read from the checkpoint's own files.

The rank table comes from `tiktoken.model` if the folder has it, otherwise
from `tokenizer.json`. With neither the load stops, and a file that is
there but not usable stops it too: nothing is fetched from another place,
and no second source stands in for a broken first one.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from dataclasses import dataclass
from pathlib import Path

from mlx_beam.tokenization.bpe import SPLIT_EXPRESSION, merge_list
from mlx_beam.chat_formats.qwen4 import (
    IM_END,
    IM_START,
    THINK_CLOSE,
    THINK_OPEN,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
)

TIKTOKEN_MODEL = "tiktoken.model"
TOKENIZER_JSON = "tokenizer.json"
TOKENIZER_CONFIG = "tokenizer_config.json"

# The ids after the last rank belong to control tokens; one the checkpoint
# gives no name gets the family's reserved name.
CONTROL_SLOTS = 276
RESERVED_NAME = "<|reserved_token_{id}|>"
# Without one of these as a control token, the served format would encode
# that marker as plain text.
FORMAT_CONTROLS = (
    IM_START,
    IM_END,
    THINK_OPEN,
    THINK_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
)

# What the family's own tokenizer.json sets around its BPE model: the engine
# adds no token, decodes bytes, and reads a control token as it stands.
_BYTE_LEVEL = {
    "type": "ByteLevel",
    "add_prefix_space": False,
    "trim_offsets": False,
    "use_regex": False,
}
_ADDED_TOKEN_FLAGS = ("lstrip", "rstrip", "normalized", "single_word")


class VocabularyError(ValueError):
    """The checkpoint's files give no usable vocabulary."""


@dataclass(frozen=True)
class Vocabulary:
    # The token of each rank, as bytes.
    tokens: list[bytes]
    # Every control token's text and id, the reserved ones included.
    controls: dict[str, int]
    # The file the rank table was read from.
    source: str
    eos_token: str
    pad_token: str | None
    # tokenizer_config.json as it is in the folder.
    config: dict


class _Unusable(Exception):
    pass


def byte_alphabet() -> dict[str, int]:
    """The character a byte-level vocabulary writes each byte as: the byte's
    own where that prints, otherwise one moved past U+0100."""
    printing = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    out = {chr(b): b for b in printing}
    moved = (b for b in range(256) if chr(b) not in out)
    out.update({chr(0x100 + n): b for n, b in enumerate(moved)})
    return out


def read(folder: str | os.PathLike) -> Vocabulary:
    """The vocabulary of the checkpoint in `folder`; `VocabularyError` when
    its files give none."""
    folder = Path(folder)

    def stop(reason: str) -> VocabularyError:
        return VocabularyError(
            f"{reason}. The vocabulary of this model is read from {folder}: "
            f"{TIKTOKEN_MODEL} if it is there, otherwise {TOKENIZER_JSON}; "
            "nothing is fetched from another place."
        )

    added = None
    try:
        # lexists: a link that leads nowhere is a broken first source, not
        # a missing one.
        if os.path.lexists(folder / TIKTOKEN_MODEL):
            source = TIKTOKEN_MODEL
            tokens = _read_tiktoken_model(folder / source)
        elif os.path.lexists(folder / TOKENIZER_JSON):
            source = TOKENIZER_JSON
            tokens, added = _read_tokenizer_json(folder / source)
        else:
            raise stop(f"Neither {TIKTOKEN_MODEL} nor {TOKENIZER_JSON} is there")
    except _Unusable as e:
        raise stop(f"{source} is not usable: {e}") from None

    try:
        config, named, eos, pad = _read_config(folder / TOKENIZER_CONFIG, len(tokens))
        if added is not None and added != named:
            raise _Unusable(
                f"its control tokens are not the added_tokens of {TOKENIZER_JSON}"
            )
        missing = [text for text in FORMAT_CONTROLS if text not in named.values()]
        if missing:
            raise _Unusable(
                "it does not name the control tokens the chat format writes: "
                + ", ".join(missing)
            )
        first = len(tokens)
        controls = {
            named.get(i, RESERVED_NAME.format(id=i)): i
            for i in range(first, first + CONTROL_SLOTS)
        }
        if len(controls) != CONTROL_SLOTS:
            raise _Unusable("two control tokens have the same text")
    except _Unusable as e:
        raise stop(f"{TOKENIZER_CONFIG} is not usable: {e}") from None
    return Vocabulary(tokens, controls, source, eos, pad, config)


def _rank_table(ranks: dict[bytes, int]) -> list[bytes]:
    """The tokens by rank. The engine relies on ranks without a gap (control
    ids follow the last one) and on a token for every single byte (where
    each piece starts)."""
    values = ranks.values()
    if any(type(v) is not int for v in values) or set(values) != set(range(len(ranks))):
        raise _Unusable("the ranks are not 0 to n-1, each once")
    if b"" in ranks or any(bytes([b]) not in ranks for b in range(256)):
        raise _Unusable("it does not hold the 256 single bytes as tokens")
    tokens = [b""] * len(ranks)
    for token, rank in ranks.items():
        tokens[rank] = token
    return tokens


def _read_tiktoken_model(path: Path) -> list[bytes]:
    try:
        lines = path.read_bytes().splitlines()
    except OSError as e:
        raise _Unusable(f"it cannot be read ({e.strerror or e})") from None
    ranks: dict[bytes, int] = {}
    for number, line in enumerate(lines, 1):
        if not line:
            continue
        try:
            word, rank = line.split()
            token = base64.b64decode(word, validate=True)
            ranks[token] = int(rank)
        except (ValueError, binascii.Error):
            raise _Unusable(f"line {number} is not '<base64> <rank>'") from None
    if len(ranks) != sum(1 for line in lines if line):
        raise _Unusable("a token is listed twice")
    return _rank_table(ranks)


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise _Unusable(f"it cannot be read ({e.strerror or e})") from None
    except ValueError:
        raise _Unusable("it is not valid JSON") from None
    if not isinstance(data, dict):
        raise _Unusable("it is not a JSON object")
    return data


def _read_tokenizer_json(path: Path) -> tuple[list[bytes], dict[int, str]]:
    """The rank table and the added tokens of a `tokenizer.json` that
    describes this engine: no normalizer, the family's split, and a BPE model
    that takes a piece that is a token whole. Any other file would give
    other ids through the same vocabulary."""
    data = _load_json(path)
    if data.get("normalizer") is not None:
        raise _Unusable("it has a normalizer, the family's tokenizer has none")
    if data.get("truncation") is not None or data.get("padding") is not None:
        raise _Unusable("it truncates or pads, the family's tokenizer does neither")
    if data.get("decoder") != _BYTE_LEVEL:
        raise _Unusable("its decoder is not the family's ByteLevel decoder")
    if data.get("post_processor") != _BYTE_LEVEL:
        raise _Unusable("its post_processor is not the family's ByteLevel one")
    pre = _object(data.get("pre_tokenizer"))
    steps = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not (isinstance(steps, list) and len(steps) == 2):
        raise _Unusable("its pre_tokenizer is not a Split followed by ByteLevel")
    split, byte_level = map(_object, steps)
    if not (
        split.get("type") == "Split"
        and split.get("pattern") == {"Regex": SPLIT_EXPRESSION}
        and split.get("behavior") == "Isolated"
        and not split.get("invert")
    ):
        raise _Unusable("its Split is not the family's expression, isolated")
    # Named and false: the tokenizers library reads a missing `use_regex` as
    # true (0.23.3), which splits text the family's tokenizer keeps whole.
    if not (
        byte_level.get("type") == "ByteLevel"
        and byte_level.get("add_prefix_space") is False
        and byte_level.get("use_regex") is False
    ):
        raise _Unusable(
            "its second pre_tokenizer is not ByteLevel without prefix space and "
            "regex: add_prefix_space and use_regex must both be false"
        )
    model = _object(data.get("model"))
    if model.get("type") != "BPE" or model.get("ignore_merges") is not True:
        raise _Unusable("its model is not BPE with ignore_merges: true")
    if (
        model.get("dropout") is not None
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
    ):
        raise _Unusable("its BPE model has dropout or a subword affix")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict):
        raise _Unusable("its model has no vocab")
    alphabet = byte_alphabet()
    ranks: dict[bytes, int] = {}
    try:
        for word, rank in vocab.items():
            ranks[bytes(alphabet[ch] for ch in word)] = rank
    except KeyError:
        raise _Unusable("its vocab is not in the byte-level alphabet") from None
    tokens = _rank_table(ranks)
    _check_merges(model.get("merges"), tokens, alphabet)
    added: dict[int, str] = {}
    try:
        for entry in data.get("added_tokens") or []:
            added[int(entry["id"])] = str(entry["content"])
            if any(entry.get(flag) is not False for flag in _ADDED_TOKEN_FLAGS):
                raise _Unusable(
                    "its added_tokens set lstrip, rstrip, normalized or "
                    "single_word; the family's are all false"
                )
    except (KeyError, TypeError, ValueError):
        raise _Unusable("its added_tokens have no id and content") from None
    return tokens, added


def _check_merges(listed, tokens: list[bytes], alphabet: dict[str, int]) -> None:
    """A BPE model merges by its list, the engine by rank: the list must be
    the one the ranks imply, or the same file gives other ids elsewhere.
    1.3 s of the 1.75 s read of the family's file (2026-12-06, Mac mini M4 Pro)."""
    pairs = []
    try:
        for entry in listed:
            left, right = entry.split(" ") if isinstance(entry, str) else entry
            pairs.append(
                (bytes(alphabet[c] for c in left), bytes(alphabet[c] for c in right))
            )
    except (KeyError, TypeError, ValueError):
        raise _Unusable("its merges are not a list of pairs") from None
    implied = merge_list(tokens)
    if pairs != implied:
        first = next(
            (i for i, (a, b) in enumerate(zip(pairs, implied, strict=False)) if a != b),
            min(len(pairs), len(implied)),
        )
        raise _Unusable(
            "its merges are not the ones the rank algorithm forms from its vocab "
            f"(they differ from merge {first} on)"
        )


def _token_text(value) -> str | None:
    # transformers writes a token as its text or as an object with `content`.
    if isinstance(value, dict):
        value = value.get("content")
    return value if isinstance(value, str) else None


def _read_config(
    path: Path, first: int
) -> tuple[dict, dict[int, str], str, str | None]:
    """`tokenizer_config.json`: the named control tokens, eos and pad. The
    rank table has none of them."""
    if not os.path.lexists(path):
        raise _Unusable("it is missing, and it names the control tokens")
    config = _load_json(path)
    expression = config.get("pretokenize_regex")
    if expression is not None and expression != SPLIT_EXPRESSION:
        raise _Unusable("its pretokenize_regex is not the family's expression")
    decoder = config.get("added_tokens_decoder")
    if not isinstance(decoder, dict) or not decoder:
        raise _Unusable("it has no added_tokens_decoder")
    named: dict[int, str] = {}
    for key, value in decoder.items():
        text = _token_text(value)
        try:
            token_id = int(key)
        except (TypeError, ValueError):
            token_id = -1
        if text is None or not first <= token_id < first + CONTROL_SLOTS:
            raise _Unusable(
                f"added_tokens_decoder entry {key!r} is no control token: the "
                f"{CONTROL_SLOTS} control ids start at {first}, after the last rank"
            )
        named[token_id] = text
    names = set(named.values())
    eos = _token_text(config.get("eos_token"))
    if eos not in names:
        raise _Unusable(f"its eos_token {eos!r} is not a named control token")
    pad = _token_text(config.get("pad_token"))
    if config.get("pad_token") is not None and pad not in names:
        raise _Unusable(f"its pad_token {pad!r} is not a named control token")
    return config, named, eos, pad

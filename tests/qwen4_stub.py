"""Small rank tables and checkpoint folders in the Qwen4 tokenizer's file
formats, for tests that need no real vocabulary."""

from __future__ import annotations

import base64
import json
import random
from pathlib import Path

import regex

SPLIT_EXPRESSION = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# The family's 33 named control tokens, in id order from the first control id.
NAMED_CONTROLS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
)
CONTROL_SLOTS = 276

CORPUS = (
    "Die Würde des Menschen ist unantastbar. Sie zu achten und zu schützen ist "
    "Verpflichtung aller staatlichen Gewalt. It's 3,5 % von 1.000 €, we'll see "
    "- they'RE done, I'M not, don't.\n\n"
    "def merge(parts, ranks):\n    while len(parts) > 1:\n\t\treturn [ranks[p] "
    "for p in parts]  # {'x': 0x1F}\r\n"
    "<think>Reasoning effort is set to high.</think> <|im_start|>user\n"
    "日本語のテキスト 한국어 العربية ελληνικά עברית 🫠🙂👍🏽 é ạ̈ "
    "x²³ ½ ٣ Ⅷ   　 end"
)

# Ranks by hand: what the engine does with them is worked out in the tests.
TINY = [bytes([b]) for b in range(256)] + [
    b"bc",  # 256
    b"ab",  # 257
    b"abcd",  # 258: no two tokens join to it
    b"aa",  # 259
    b"aaaa",  # 260
    b"\xf0\x9f",  # 261: the head of an emoji, no character
    b" abcd",  # 262
]


def bytes_to_unicode() -> dict[int, str]:
    """The byte-level alphabet as GPT-2's encoder writes it."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, map(chr, cs), strict=True))


def rank_table(seed: int = 7) -> list[bytes]:
    """The 256 single bytes in a shuffled order, then byte substrings of the
    corpus's words, two thirds of them, shuffled: deep merge chains, tokens
    no merge reaches, and tokens that cut a character."""
    rnd = random.Random(seed)
    singles = [bytes([b]) for b in range(256)]
    rnd.shuffle(singles)
    found: set[bytes] = set()
    for word in CORPUS.split(" "):
        for data in (word.encode(), b" " + word.encode()):
            for i in range(len(data)):
                for j in range(i + 2, min(len(data), i + 7) + 1):
                    found.add(data[i:j])
    many = sorted(found)
    rnd.shuffle(many)
    return singles + many[: len(many) * 2 // 3]


def controls(first: int) -> dict[str, int]:
    """All control tokens of a vocabulary with `first` ranks."""
    named = dict(enumerate(NAMED_CONTROLS, first))
    return {
        named.get(i, f"<|reserved_token_{i}|>"): i
        for i in range(first, first + CONTROL_SLOTS)
    }


def tiktoken_model(tokens: list[bytes]) -> bytes:
    return b"".join(
        base64.b64encode(token) + b" %d\n" % rank for rank, token in enumerate(tokens)
    )


def merged(data: bytes, ranks: dict[bytes, int], stop: int = 1) -> list[bytes]:
    """The parts the rank algorithm leaves of `data`, `stop` or more."""
    parts = [data[i : i + 1] for i in range(len(data))]
    while len(parts) > stop:
        pairs = [
            (ranks[parts[i] + parts[i + 1]], i)
            for i in range(len(parts) - 1)
            if parts[i] + parts[i + 1] in ranks
        ]
        if not pairs:
            break
        i = min(pairs)[1]
        parts[i : i + 2] = [parts[i] + parts[i + 1]]
    return parts


def merges(tokens: list[bytes]) -> list[tuple[bytes, bytes]]:
    """For each token by rank, the two parts the rank algorithm leaves of its
    bytes: the merge list the family's own tokenizer.json carries."""
    ranks = {token: rank for rank, token in enumerate(tokens)}
    found = (merged(token, ranks, stop=2) for token in tokens)
    return [(parts[0], parts[1]) for parts in found if len(parts) == 2]


def rank_ids(tokens: list[bytes], text: str, special: dict[str, int]) -> list[int]:
    """The ids of `text` by the rank algorithm written out; the text of a
    control token in `special` is its id."""
    ranks = {token: rank for rank, token in enumerate(tokens)}
    names = "|".join(map(regex.escape, special))
    ids = []
    for part in regex.split(f"({names})", text) if special else [text]:
        if part in special:
            ids.append(special[part])
            continue
        for piece in regex.findall(SPLIT_EXPRESSION, part):
            data = piece.encode()
            left = [data] if data in ranks else merged(data, ranks)
            ids += [ranks[token] for token in left]
    return ids


def tokenizer_json(tokens: list[bytes]) -> dict:
    """A file the `tokenizers` library loads as it is."""
    alphabet = bytes_to_unicode()
    first = len(tokens)

    def written(token: bytes) -> str:
        return "".join(alphabet[b] for b in token)

    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": i,
                "content": name,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for i, name in enumerate(NAMED_CONTROLS, first)
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": SPLIT_EXPRESSION},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": {written(token): rank for rank, token in enumerate(tokens)},
            "merges": [[written(a), written(b)] for a, b in merges(tokens)],
        },
    }


def tokenizer_config(first: int) -> dict:
    return {
        "added_tokens_decoder": {
            str(i): {"content": name, "special": True}
            for i, name in enumerate(NAMED_CONTROLS, first)
        },
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "pretokenize_regex": SPLIT_EXPRESSION,
        "tokenizer_class": "Qwen4Tokenizer",
    }


def write_checkpoint(
    folder: Path,
    tokens: list[bytes],
    *,
    with_tiktoken_model: bool = True,
    with_tokenizer_json: bool = False,
    config: dict | None = None,
    json_edit=None,
) -> Path:
    """A folder with the files asked for; `json_edit` changes tokenizer.json
    before it is written, `config` replaces tokenizer_config.json."""
    folder.mkdir(parents=True, exist_ok=True)
    if with_tiktoken_model:
        (folder / "tiktoken.model").write_bytes(tiktoken_model(tokens))
    if with_tokenizer_json:
        data = tokenizer_json(tokens)
        if json_edit is not None:
            json_edit(data)
        (folder / "tokenizer.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
    if config is None:
        config = tokenizer_config(len(tokens))
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder

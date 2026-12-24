"""The rank BPE engine of the Qwen4 tokenizer: ranks worked out by hand on a
tiny table, and tiktoken on a synthetic one where it is installed."""

from __future__ import annotations

import random
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import pytest
import regex

from mlx_beam.tokenization import unicode_classes
from mlx_beam.tokenization.bpe import SPLIT_EXPRESSION, RankBPE, _spans, splitter
from tests import qwen4_stub as stub

ROOT = Path(__file__).parent.parent
CLASSES = {
    "L": unicode_classes.LETTER,
    "M": unicode_classes.MARK,
    "N": unicode_classes.NUMBER,
    "s": unicode_classes.WHITE_SPACE,
}
TINY = RankBPE(stub.TINY, stub.controls(len(stub.TINY)))
THINK = stub.controls(len(stub.TINY))["<think>"]


def _members(ranges: str) -> set[int]:
    return {cp for low, high in _spans(ranges) for cp in range(low, high + 1)}


def _plain(text: str) -> list[int]:
    return TINY.encode(text, allow_special=False)


def _texts(seed: int = 3, count: int = 400) -> list[str]:
    rnd = random.Random(seed)
    words = stub.CORPUS.split(" ")
    marks = [" ", "", "\n", "'s", "'LL", "ſ", "<think>", "<|im_end|>", "\t", "🫠"]
    out = [
        stub.CORPUS,
        "",
        " ",
        "\n\n",
        "abcd",
        " abcd",
        "'ſ 'S 's",
        "a\r\n\r\nb  \n c",
    ]
    for _ in range(count):
        parts = rnd.choices(words + marks, k=rnd.randint(1, 12))
        out.append(rnd.choice(["", " ", "\n"]).join(parts))
    for _ in range(count):
        out.append("".join(rnd.choices(stub.CORPUS, k=rnd.randint(1, 40))))
    return out


def test_expression_is_the_one_the_checkpoints_write():
    assert SPLIT_EXPRESSION == stub.SPLIT_EXPRESSION


def test_a_piece_that_is_a_token_is_taken_whole():
    # "abcd" is rank 258, and no merge leads there: "bc" goes first, and
    # neither "abc" nor "bcd" is a token.
    assert _plain("abcd") == [258]
    assert _plain(" abcd") == [262]
    assert _plain("abcdx") == [97, 256, 100, 120]


def test_the_lowest_rank_merges_first_not_the_leftmost_pair():
    # "ab" (257) is left of "bc" (256); the lower rank wins.
    assert _plain("abc") == [97, 256]
    assert _plain("xab") == [120, 257]


def test_equal_ranks_merge_from_the_left():
    assert _plain("aaa") == [259, 97]
    assert _plain("aaaaa") == [260, 97]
    assert _plain("aaaaaa") == [260, 259]
    assert _plain("aaaaaaa") == [260, 259, 97]
    assert _plain("aaaaaaaa") == [260, 260]


def test_pieces_are_encoded_one_by_one():
    # "abcd" after a digit is its own piece; inside a word it is not.
    assert _plain("1abcd") == [49, 258]
    assert _plain("abcd abcd") == [258, 262]
    assert _plain("abcd\nabcd") == [258, 10, 258]
    assert _plain("") == []


def test_a_token_may_cut_a_character():
    assert _plain("🫠") == [261, 0xAB, 0xA0]
    assert TINY.token_bytes(261) == b"\xf0\x9f"
    assert TINY.decode([261, 0xAB, 0xA0]) == "🫠"


def test_decode_replaces_bytes_that_form_no_character():
    assert TINY.decode([261]) == "�"
    assert TINY.decode([72, 261, 0xAB]) == "H�"
    assert TINY.decode([0xA0, 72, 0xAB]) == "�H�"
    assert TINY.decode_bytes([0xA0, 261]) == b"\xa0\xf0\x9f"


def test_control_text_is_a_control_token_only_when_allowed():
    text = "ab<think>abcd"

    assert TINY.encode(text, allow_special=True) == [257, THINK, 258]
    plain = _plain(text)
    assert THINK not in plain
    assert TINY.decode(plain) == text
    assert TINY.decode([THINK]) == "<think>"
    assert TINY.token_bytes(THINK) == b"<think>"


def test_control_tokens_cut_the_text_before_the_split():
    # What stands between two control tokens is split by itself.
    controls = stub.controls(len(stub.TINY))
    reserved = controls[f"<|reserved_token_{len(stub.TINY) + 275}|>"]
    text = f"<think> abcd<|reserved_token_{len(stub.TINY) + 275}|><think>"

    assert TINY.encode(text, allow_special=True) == [THINK, 262, reserved, THINK]
    # One past the last slot is no control token.
    late = f"<|reserved_token_{len(stub.TINY) + 276}|>"
    assert all(i < len(stub.TINY) for i in TINY.encode(late, allow_special=True))


def test_ids_outside_the_vocabulary_raise():
    assert len(TINY) == len(stub.TINY) + 276
    with pytest.raises(KeyError):
        TINY.token_bytes(len(TINY))
    with pytest.raises(KeyError):
        TINY.decode([-1])


def test_a_lone_surrogate_is_replaced_as_the_reference_does():
    assert _plain("a\ud83eb") == _plain("a�b")
    # A pair written as two surrogates is the character.
    pair = chr(0xD83E) + chr(0xDEE0)
    assert _plain(pair) == _plain("🫠") != _plain("��")
    encoding = stub.tiktoken_encoding(stub.TINY)
    assert encoding.encode_ordinary(pair) == _plain("🫠")


def test_contraction_suffixes_fold_case_as_the_reference_does():
    split = splitter()

    assert split("it's IT'S it'ſ") == ["it", "'s", " IT", "'S", " it", "'ſ"]
    assert split("we'LL they'Re") == ["we", "'LL", " they", "'Re"]
    assert split("o'clock 'tis") == ["o", "'clock", " '", "tis"]


def test_split_keeps_every_character():
    split = splitter()
    for text in _texts():
        assert "".join(split(text)) == text
        assert "".join(split.pinned(text)) == text


def test_both_class_paths_cut_alike_where_the_classes_agree():
    split = splitter()
    for text in _texts():
        if split.differ.isdisjoint(text):
            assert split.pinned(text) == split._own.findall(text), text


def test_a_code_point_newer_than_the_tables_is_split_by_the_tables():
    split = splitter()
    known = set().union(*map(_members, CLASSES.values()))
    newer = sorted(
        cp
        for cp in map(ord, split.differ)
        if regex.fullmatch(r"\p{L}", chr(cp)) and cp not in known
    )
    if not newer:
        pytest.skip("the installed regex has no letter newer than the tables")
    text = "abcd" + chr(newer[0])

    # To the tables it is no letter, so "abcd" is a piece and a token.
    assert split(text) == ["abcd", chr(newer[0])]
    assert _plain(text)[0] == 258
    # The control: regex's own classes make one word of it.
    assert split._own.findall(text) == [text]


def test_tables_are_the_pinned_unicode_version():
    if unicodedata.unidata_version != unicode_classes.UNICODE_VERSION:
        pytest.skip(f"unicodedata is {unicodedata.unidata_version}")
    every = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]

    for name in "LMN":
        found = {cp for cp in every if unicodedata.category(chr(cp))[0] == name}
        assert found == _members(CLASSES[name]), name
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "gen_unicode_classes.py"), "--check"]
    )
    assert done.returncode == 0


def test_white_space_is_the_unicode_property():
    # str.isspace() also takes the four separators U+001C to U+001F.
    space = {cp for cp in range(0x110000) if chr(cp).isspace()} - set(range(0x1C, 0x20))

    assert _members(CLASSES["s"]) == space


@pytest.mark.parametrize("name", ["L", "M", "N", "s"])
def test_tables_are_the_classes_of_tiktoken(name):
    tiktoken = pytest.importorskip("tiktoken")
    every = "".join(chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)
    pattern = r"\s" if name == "s" else rf"\p{{{name}}}"
    probe = tiktoken.Encoding(
        name="class",
        pat_str=pattern,
        mergeable_ranks={bytes([b]): b for b in range(256)},
        special_tokens={},
    )

    # tiktoken drops what the expression does not match.
    kept = probe.decode(probe.encode_ordinary(every))

    assert set(map(ord, kept)) == _members(CLASSES[name])


def test_ids_worked_out_by_hand_are_tiktoken_s():
    reference = stub.tiktoken_encoding(stub.TINY)
    texts = ["abcd", " abcd", "abcdx", "abc", "xab", "1abcd", "abcd abcd", "abcd\nabcd"]
    texts += ["a" * n for n in range(1, 18)] + ["🫠", "ab<think>abcd", "<think> abcd"]

    for text in texts:
        assert _plain(text) == reference.encode(text, disallowed_special=()), text
        assert TINY.encode(text, allow_special=True) == reference.encode(
            text, allowed_special="all"
        ), text


def test_engine_gives_the_ids_of_tiktoken():
    tokens = stub.rank_table()
    reference = stub.tiktoken_encoding(tokens)
    engine = RankBPE(tokens, stub.controls(len(tokens)))

    merged = 0
    for text in _texts():
        plain = engine.encode(text, allow_special=False)
        assert plain == reference.encode(text, disallowed_special=()), text
        assert engine.encode(text, allow_special=True) == reference.encode(
            text, allowed_special="all"
        ), text
        assert engine.decode_bytes(plain) == reference.decode_bytes(plain)
        merged += len(plain) < len(text.encode("utf-8", "replace"))
    # The table is no list of single bytes: most texts need merges.
    assert merged > len(_texts()) // 2


def test_engine_gives_tiktoken_s_ids_for_newer_code_points():
    tokens = stub.rank_table()
    reference = stub.tiktoken_encoding(tokens)
    engine = RankBPE(tokens, stub.controls(len(tokens)))
    rnd = random.Random(5)
    newer = sorted(splitter().differ)
    if not newer:
        pytest.skip("the installed regex knows no code point the tables do not")

    for _ in range(300):
        parts = rnd.choices(stub.CORPUS.split(" "), k=4) + rnd.choices(newer, k=3)
        rnd.shuffle(parts)
        text = rnd.choice(["", " "]).join(parts)
        assert engine.encode(text, allow_special=False) == reference.encode(
            text, disallowed_special=()
        ), [hex(ord(c)) for c in text if c in splitter().differ]


def test_every_token_s_bytes_are_tiktoken_s():
    tokens = stub.rank_table()
    reference = stub.tiktoken_encoding(tokens)
    engine = RankBPE(tokens, stub.controls(len(tokens)))

    assert len(engine) == reference.n_vocab
    for token_id in range(len(engine)):
        assert engine.token_bytes(token_id) == reference.decode_single_token_bytes(
            token_id
        )


@pytest.mark.parametrize("kind", ["words", "one-letter"])
def test_a_long_single_piece_is_not_quadratic(kind):
    tokens = stub.rank_table()
    engine = RankBPE(tokens, stub.controls(len(tokens)))
    rnd = random.Random(11)
    words = [w for w in stub.CORPUS.split(" ") if w.isalpha()]
    if kind == "words":
        text = "".join(rnd.choices(words, k=40_000))[:200_000]
    else:
        # Every merge makes a new pair with its neighbour here.
        engine, text = TINY, "a" * 200_000
    assert splitter()(text) == [text]

    start = time.perf_counter()
    ids = engine.encode(text, allow_special=False)
    spent = time.perf_counter() - start

    assert engine.decode(ids) == text
    assert len(ids) < len(text) // 2
    if kind == "one-letter":
        assert ids == [260] * 50_000
    # 0.4 s for 200,000 letters (2026-12-06, Mac mini M4 Pro); a loop that
    # scans the piece again for every merge takes minutes.
    assert spent < 20

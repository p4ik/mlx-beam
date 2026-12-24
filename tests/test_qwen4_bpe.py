"""The rank BPE engine of the Qwen4 tokenizer: ranks worked out by hand on a
tiny table, and the rank algorithm written out on a synthetic one."""

from __future__ import annotations

import hashlib
import random
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import tiktoken

from mlx_beam.tokenization import bpe
from mlx_beam.tokenization.bpe import SPLIT_EXPRESSION, RankBPE
from tests import qwen4_stub as stub

ROOT = Path(__file__).parent.parent
SINGLES = [bytes([b]) for b in range(256)]
TINY = RankBPE(stub.TINY, stub.controls(len(stub.TINY)))
THINK = stub.controls(len(stub.TINY))["<think>"]


def _plain(text: str) -> list[int]:
    return TINY.encode(text, allow_special=False)


def _pieces(text: str) -> list[str]:
    """Where the expression cuts `text`: with every part of the text a token,
    each piece is one."""
    data = text.encode()
    ends = range(len(data) + 1)
    parts = {data[i:j] for i in ends for j in ends[i + 2 :]}
    engine = RankBPE(SINGLES + sorted(parts), {})
    ids = engine.encode(text, allow_special=False)
    return [engine.token_bytes(i).decode() for i in ids]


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
    # The replacement comes first: it can be the text of a control token.
    engine = RankBPE(SINGLES, {"�": 256})
    assert engine.encode("a\ud83eb", allow_special=True) == [97, 256, 98]


def test_contraction_suffixes_fold_case_as_the_reference_does():
    assert _pieces("it's IT'S it'ſ") == ["it", "'s", " IT", "'S", " it", "'ſ"]
    assert _pieces("we'LL they'Re") == ["we", "'LL", " they", "'Re"]
    assert _pieces("o'clock 'tis") == ["o", "'clock", " '", "tis"]


def test_white_space_is_cut_as_the_expression_says():
    # The last character before a word goes with the word.
    assert _pieces("a   b") == ["a", "  ", " b"]
    assert _pieces("a   ") == ["a", "   "]
    assert _pieces("a \n\n  b") == ["a", " \n\n", " ", " b"]
    # U+001C is no white space, U+3000 is.
    assert _pieces("a\x1c\u3000\u3000b") == ["a", "\x1c", "\u3000", "\u3000b"]


@pytest.mark.parametrize(
    "name,count,digest",
    [
        (r"\p{L}", 141028, "8192a1dcc0cae66e"),
        (r"\p{M}", 2501, "f2e91f17799b5a98"),
        (r"\p{N}", 1911, "08fc258c1e391e3d"),
        (r"\s", 25, "c15308e40d85febd"),
    ],
)
def test_the_classes_of_tiktoken_are_those_of_unicode_16(name, count, digest):
    # A tiktoken with other tables gives other ids to a text with such a
    # character. Then either cap tiktoken in pyproject.toml, or, if the
    # model's authors moved to the new tables, record them here.
    every = "".join(chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)
    ranks = {token: rank for rank, token in enumerate(SINGLES)}
    probe = tiktoken.Encoding(
        "class", pat_str=name, mergeable_ranks=ranks, special_tokens={}
    )

    # tiktoken drops what the expression does not match.
    members = probe.decode_bytes(probe.encode_ordinary(every))

    found = len(members.decode()), hashlib.sha256(members).hexdigest()[:16]
    assert found == (count, digest)


def test_engine_gives_the_ids_of_the_rank_algorithm():
    tokens = stub.rank_table()
    controls = stub.controls(len(tokens))
    engine = RankBPE(tokens, controls)

    merged = 0
    for text in _texts():
        plain = engine.encode(text, allow_special=False)
        assert plain == stub.rank_ids(tokens, text, {}), text
        assert engine.decode(plain) == text
        ids = engine.encode(text, allow_special=True)
        assert ids == stub.rank_ids(tokens, text, controls), text
        merged += len(plain) < len(text.encode())
    # The table is no list of single bytes: most texts need merges.
    assert merged > len(_texts()) // 2


def test_every_id_has_the_bytes_of_the_table():
    tokens = stub.rank_table()
    controls = stub.controls(len(tokens))
    engine = RankBPE(tokens, controls)

    assert [engine.token_bytes(i) for i in range(len(engine))] == (
        tokens + [name.encode() for name in controls]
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

    start = time.perf_counter()
    ids = engine.encode(text, allow_special=False)
    spent = time.perf_counter() - start

    assert engine.decode(ids) == text
    assert len(ids) < len(text) // 2
    if kind == "one-letter":
        assert ids == [260] * 50_000
    # 0.03 s for 200,000 letters, 9 s with tiktoken 0.12.0, which scans the
    # piece again for every merge (2026-12-24, M5 Ultra).
    assert spent < 3


SPACES = SINGLES + [b"  ", b"    ", b" x", b" <"]
TWO, FOUR, SPACE_X, SPACE_LT = range(256, 260)
SPACES_THINK = stub.controls(len(SPACES))["<think>"]


# tiktoken itself takes the first length and refuses the second.
@pytest.mark.parametrize("length", [999_998, 1_000_002])
@pytest.mark.parametrize(
    "end,allow_special,tail",
    [
        ("", False, [TWO]),
        # The last one goes with the word, and a line break takes them all.
        ("x", False, [32, SPACE_X]),
        ("\n", False, [TWO, 10]),
        ("<think>", False, [32, SPACE_LT, *b"think>"]),
        ("<think>", True, [TWO, SPACES_THINK]),
    ],
)
def test_white_space_of_any_length_is_encoded(length, end, allow_special, tail):
    engine = RankBPE(SPACES, stub.controls(len(SPACES)))

    ids = engine.encode(" " * length + end, allow_special=allow_special)

    assert ids == [FOUR] * (length // 4) + tail


def test_the_shortest_white_space_that_tiktoken_refuses_is_encoded():
    engine = RankBPE(SPACES, stub.controls(len(SPACES)))

    ids = engine.encode(" " * 999_999, allow_special=False)

    assert ids == [FOUR] * 249_999 + [TWO, 32]


class Recorded:
    """An encoding that notes the length of each text and its thread."""

    def __init__(self, encoding):
        self.encoding = encoding
        self.calls: list[tuple[int, int]] = []

    def encode(self, text, **keywords):
        self.calls.append((len(text), threading.get_ident()))
        return self.encoding.encode(text, **keywords)


def test_a_text_with_long_white_space_is_encoded_once(monkeypatch):
    engine = RankBPE(SPACES, stub.controls(len(SPACES)))
    recorded = Recorded(engine._encoding)
    monkeypatch.setattr(engine, "_encoding", recorded)

    engine.encode("abcd" * 1000 + " " * 1_000_002 + "x", allow_special=False)

    assert [length for length, _ in recorded.calls] == [4000, 2]


def test_cut_white_space_gives_the_ids_of_the_whole_text(monkeypatch):
    tokens = stub.rank_table() + [b"  ", b"   ", b"\t ", b" \n", b"\xc2\xa0 "]
    engine = RankBPE(tokens, stub.controls(len(tokens)))
    monkeypatch.setattr(bpe, "LONG_SPACE", 2)
    rnd = random.Random(13)
    parts = [" ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u3000", "\x1c", "ab", "1"]
    parts += [".", "'s", "\ud83e"]

    for _ in range(2000):
        text = "".join(rnd.choices(parts, k=rnd.randint(1, 12)))
        whole = engine._encoding.encode(text, disallowed_special=())
        assert engine._around_long_space(text) == whole, text


def test_threads_share_one_engine():
    tokens = stub.rank_table()
    engine = RankBPE(tokens, stub.controls(len(tokens)))
    texts = _texts(count=100)
    alone = [engine.encode(text, allow_special=True) for text in texts]
    seen: dict[int, list] = {}

    def work(n: int) -> None:
        seen[n] = [engine.encode(text, allow_special=True) for text in texts]

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert [seen.get(n) for n in range(8)] == [alone] * 8


def test_long_texts_of_all_threads_are_encoded_by_one(monkeypatch):
    engine = RankBPE(stub.TINY, stub.controls(len(stub.TINY)))
    recorded = Recorded(engine._encoding)
    monkeypatch.setattr(engine, "_encoding", recorded)
    # Long as a whole, not in the parts between the control tokens.
    long, short = "abcd" * 24_999 + "<think>abcd", "ab"

    def work() -> None:
        for text in (long, short):
            engine.encode(text, allow_special=True)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    of_long = [ident for length, ident in recorded.calls if length > 2]
    of_short = [ident for length, ident in recorded.calls if length == 2]
    assert (len(of_long), len(of_short)) == (16, 8)
    # tiktoken keeps memory for each thread that encodes a long text.
    assert len(set(of_long)) == 1
    assert set(of_short).isdisjoint(of_long)


def test_an_error_in_the_thread_of_the_long_texts_reaches_the_caller(monkeypatch):
    engine = RankBPE(stub.TINY, stub.controls(len(stub.TINY)))
    text = "abcd" * 25_000
    ids = engine.encode(text, allow_special=False)

    # A panic in tiktoken is no Exception.
    def panic(*args):
        raise BaseException("panic")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_encode", panic)
        with pytest.raises(BaseException, match="panic"):
            engine.encode(text, allow_special=False)

    assert engine.encode(text, allow_special=False) == ids


def _script(code: str) -> tuple[int, float]:
    """The exit code of a new interpreter with one engine, and its seconds."""
    begin = (
        "import os, signal, threading, time\n"
        "from mlx_beam.tokenization.bpe import RankBPE\n"
        "from tests import qwen4_stub as stub\n"
        "engine = RankBPE(stub.TINY, {})\n"
        "text = 'abcd' * 25_000\n"
    )
    start = time.perf_counter()
    done = subprocess.run([sys.executable, "-c", begin + code], cwd=ROOT)
    return done.returncode, time.perf_counter() - start


def test_the_end_of_the_process_does_not_wait_for_a_long_text():
    code, spent = _script(
        "began = threading.Event()\n"
        "RankBPE._encode = lambda *args: (began.set(), time.sleep(20))\n"
        "encode = lambda: engine.encode(text, allow_special=False)\n"
        "threading.Thread(target=encode, daemon=True).start()\n"
        "began.wait()\n"
    )

    assert code == 0
    assert spent < 15


def test_a_long_text_is_encoded_in_a_forked_process_too():
    code, _ = _script(
        "ids = engine.encode(text, allow_special=False)\n"
        "child = os.fork()\n"
        "if not child:\n"
        "    signal.alarm(10)\n"
        "    os._exit(engine.encode(text, allow_special=False) != ids)\n"
        "os._exit(os.waitpid(child, 0)[1] != 0)\n"
    )

    assert code == 0


def test_nothing_is_fetched_and_no_file_is_written(monkeypatch, tmp_path):
    # tiktoken's own loader keeps a copy of each vocabulary here.
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))

    def refuse(*args, **kwargs):
        raise AssertionError("a connection was opened")

    monkeypatch.setattr(socket, "socket", refuse)
    engine = RankBPE(stub.TINY, stub.controls(len(stub.TINY)))

    assert engine.encode("abcd<think>", allow_special=True) == [258, THINK]
    assert list(tmp_path.iterdir()) == []

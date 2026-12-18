import codecs

import pytest

from mlx_beam.engine.utf8 import UTF8Table, missing_after


@pytest.mark.parametrize(
    "missing, data, left",
    [
        (0, b"ab", 0),
        (0, b"\xe2", 2),
        (0, b"\xe2\x82", 1),
        (0, b"\xe2\x82\xac", 0),
        (0, b"\xf0\x9f", 2),
        (0, b"\xc3", 1),
        (2, b"\x82", 1),
        (1, b"\xac", 0),
        (1, b"a", 0),
        (2, b"\xc3", 1),
        (0, b"\x80", 0),
        (1, b"\xac\xe2", 2),
    ],
    ids=[
        "ascii",
        "a-lead-of-three",
        "a-lead-and-one",
        "a-whole-character",
        "four-bytes-half",
        "a-lead-of-two",
        "one-of-two",
        "the-last",
        "not-a-continuation",
        "a-new-lead",
        "a-stray-continuation",
        "an-end-and-a-new-lead",
    ],
)
def test_missing_after_reads_the_bytes_a_character_still_needs(missing, data, left):
    assert missing_after(missing, data) == left


def test_only_a_byte_that_can_start_a_character_leaves_one_open():
    """As the decoder that writes the text reads it: 0xC0, 0xC1 and 0xF5 up
    start none."""
    for b in range(256):
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        decoder.decode(bytes([b]))
        is_open = bool(decoder.getstate()[0])
        assert (missing_after(0, bytes([b])) > 0) == is_open, hex(b)


VOCAB = [b"a", b"\xe2", b"\x82", b"\x82\xac", b"\xe2\x82", b"\xf0"]


def test_the_table_reads_each_token_and_the_tokens_that_only_continue():
    table = UTF8Table(VOCAB)
    assert table.reserve == 3
    assert [table.need(0, t) for t in range(6)] == [0, 2, 0, 0, 1, 3]
    assert [table.need(2, t) for t in range(6)] == [0, 2, 1, 0, 1, 3]
    # A model's vocabulary can be wider than the tokenizer's.
    assert table.need_row(2, 8).tolist() == [0, 2, 1, 0, 1, 3, 0, 0]
    assert table.wait(1, 8).tolist() == [False, False, True] + [False] * 5
    assert table.wait(2, 6).tolist() == [False, False, True, True, False, False]
    assert table.need(1, 7) == 0


def test_a_vocabulary_that_cannot_finish_a_character_is_refused():
    with pytest.raises(ValueError, match="one continuation byte"):
        UTF8Table([b"a", b"\xe2", b"\x82\xac"])
    # Without a token that leaves a character open nothing needs finishing.
    assert UTF8Table([b"a", b"\x82\xac"]).reserve == 0

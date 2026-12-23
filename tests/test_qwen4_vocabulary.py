"""The vocabulary rule of the Qwen4 tokenizer: tiktoken.model if it is there,
otherwise tokenizer.json, and a file that is not usable stops the load."""

from __future__ import annotations

import base64
import json
import os

import pytest

from mlx_beam.tokenization import qwen4 as tokenizer
from mlx_beam.tokenization import vocabulary
from tests import qwen4_stub as stub

TOKENS = stub.rank_table()
FIRST = len(TOKENS)
TEXTS = [stub.CORPUS, "<|im_end|>abcd<think>", " abcd\n\n", "🫠", ""]


def _both_sources(tmp_path):
    a = stub.write_checkpoint(tmp_path / "a", TOKENS)
    b = stub.write_checkpoint(
        tmp_path / "b", TOKENS, with_tiktoken_model=False, with_tokenizer_json=True
    )
    return a, b


def test_tiktoken_model_alone_gives_ranks_and_controls(tmp_path):
    folder = stub.write_checkpoint(tmp_path, TOKENS)

    vocab = vocabulary.read(folder)

    assert vocab.source == "tiktoken.model"
    assert vocab.tokens == TOKENS
    assert vocab.controls == stub.controls(FIRST)
    assert len(vocab.controls) == 276
    # A slot the checkpoint does not name has the family's reserved name.
    assert vocab.controls[f"<|reserved_token_{FIRST + 33}|>"] == FIRST + 33
    assert vocab.controls[f"<|reserved_token_{FIRST + 275}|>"] == FIRST + 275
    assert (vocab.eos_token, vocab.pad_token) == ("<|im_end|>", "<|endoftext|>")
    assert vocab.config["tokenizer_class"] == "Qwen4Tokenizer"


def test_tokenizer_json_alone_gives_the_same_ids(tmp_path):
    a, b = _both_sources(tmp_path)

    from_model, from_json = vocabulary.read(a), vocabulary.read(b)

    assert from_json.source == "tokenizer.json"
    assert from_json.tokens == from_model.tokens
    assert from_json.controls == from_model.controls
    one, two = tokenizer.load(a), tokenizer.load(b)
    for text in TEXTS:
        assert two.encode(text) == one.encode(text)
        assert two.encode(text, allow_special_tokens=False) == one.encode(
            text, allow_special_tokens=False
        )


def test_tiktoken_model_is_read_when_both_are_there(tmp_path):
    folder = stub.write_checkpoint(tmp_path, TOKENS)
    (folder / "tokenizer.json").write_text("not read", encoding="utf-8")

    assert vocabulary.read(folder).source == "tiktoken.model"


def test_neither_file_stops_and_says_where_it_looked(tmp_path):
    folder = stub.write_checkpoint(tmp_path, TOKENS, with_tiktoken_model=False)

    with pytest.raises(vocabulary.VocabularyError) as stopped:
        vocabulary.read(folder)

    assert str(stopped.value) == (
        "Neither tiktoken.model nor tokenizer.json is there. The vocabulary of "
        f"this model is read from {folder}: tiktoken.model if it is there, "
        "otherwise tokenizer.json; nothing is fetched from another place."
    )
    # The loader's callers stop a start on ValueError.
    assert isinstance(stopped.value, ValueError)


def _cut_line(data: bytes) -> bytes:
    return data.replace(b"\n", b" extra\n", 1)


def _bad_base64(data: bytes) -> bytes:
    return b"!!!! 0\n" + data.split(b"\n", 1)[1]


def _without_a_rank(data: bytes) -> bytes:
    lines = data.splitlines(keepends=True)
    return b"".join(line for line in lines if not line.endswith(b" 5\n"))


def _without_a_byte(data: bytes) -> bytes:
    return base64.b64encode(b"new token") + b" 0\n" + data.split(b"\n", 1)[1]


def _rank_twice(data: bytes) -> bytes:
    return data + base64.b64encode(b"new token") + b" 3\n"


def _token_twice(data: bytes) -> bytes:
    return data + data.splitlines()[0].split()[0] + b" %d\n" % FIRST


def _rank_gap(data: bytes) -> bytes:
    return data + base64.b64encode(b"new token") + b" %d\n" % (FIRST + 1)


@pytest.mark.parametrize(
    "damage,reason",
    [
        (lambda data: b"", "the 256 single bytes"),
        (_cut_line, "line 1 is not '<base64> <rank>'"),
        (_bad_base64, "line 1 is not '<base64> <rank>'"),
        (_without_a_rank, "the ranks are not 0 to n-1, each once"),
        (_without_a_byte, "the 256 single bytes"),
        (_rank_twice, "the ranks are not 0 to n-1, each once"),
        (_token_twice, "a token is listed twice"),
        (_rank_gap, "the ranks are not 0 to n-1, each once"),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_invalid_tiktoken_model_stops_beside_a_valid_tokenizer_json(
    tmp_path, damage, reason
):
    folder = stub.write_checkpoint(tmp_path, TOKENS, with_tokenizer_json=True)
    model = folder / "tiktoken.model"
    model.write_bytes(damage(model.read_bytes()))

    with pytest.raises(vocabulary.VocabularyError) as stopped:
        vocabulary.read(folder)

    message = str(stopped.value)
    assert message.startswith("tiktoken.model is not usable: ")
    assert reason in message
    assert message.endswith(
        f"read from {folder}: tiktoken.model if it is there, otherwise "
        "tokenizer.json; nothing is fetched from another place."
    )


def test_a_link_that_leads_nowhere_is_a_broken_tiktoken_model(tmp_path):
    folder = stub.write_checkpoint(
        tmp_path, TOKENS, with_tiktoken_model=False, with_tokenizer_json=True
    )
    os.symlink(tmp_path / "gone", folder / "tiktoken.model")

    with pytest.raises(
        vocabulary.VocabularyError, match="tiktoken.model is not usable"
    ):
        vocabulary.read(folder)


def _nfc(data):
    data["normalizer"] = {"type": "NFC"}


def _other_expression(data):
    split = data["pre_tokenizer"]["pretokenizers"][0]
    split["pattern"] = {"Regex": r"\s+|\S+"}


def _string_pattern(data):
    split = data["pre_tokenizer"]["pretokenizers"][0]
    split["pattern"] = {"String": stub.SPLIT_EXPRESSION}


def _removed(data):
    data["pre_tokenizer"]["pretokenizers"][0]["behavior"] = "Removed"


def _inverted(data):
    data["pre_tokenizer"]["pretokenizers"][0]["invert"] = True


def _byte_level_only(data):
    data["pre_tokenizer"] = data["pre_tokenizer"]["pretokenizers"][1]


def _prefix_space(data):
    data["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = True


def _byte_level_regex(data):
    data["pre_tokenizer"]["pretokenizers"][1]["use_regex"] = True


# The tokenizers library reads a missing `use_regex` as true (0.23.3).
def _no_regex_field(data):
    del data["pre_tokenizer"]["pretokenizers"][1]["use_regex"]


def _null_regex(data):
    data["pre_tokenizer"]["pretokenizers"][1]["use_regex"] = None


def _regex_as_number(data):
    data["pre_tokenizer"]["pretokenizers"][1]["use_regex"] = 0


def _no_prefix_space_field(data):
    del data["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"]


def _null_prefix_space(data):
    data["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = None


def _prefix_space_as_number(data):
    data["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = 0


def _merges_first(data):
    data["model"]["ignore_merges"] = False


def _no_ignore_merges(data):
    del data["model"]["ignore_merges"]


def _word_piece(data):
    data["model"]["type"] = "WordPiece"


def _dropout(data):
    data["model"]["dropout"] = 0.1


def _suffix(data):
    data["model"]["end_of_word_suffix"] = "</w>"


def _outside_alphabet(data):
    data["model"]["vocab"]["中"] = len(data["model"]["vocab"])


def _vocab_gap(data):
    data["model"]["vocab"]["Zq"] = len(data["model"]["vocab"]) + 1


def _no_vocab(data):
    del data["model"]["vocab"]


def _no_merges(data):
    data["model"]["merges"] = []


def _merge_left_out(data):
    del data["model"]["merges"][7]


def _merges_swapped(data):
    listed = data["model"]["merges"]
    listed[3], listed[4] = listed[4], listed[3]


def _merge_of_other_parts(data):
    # Another split of the same token: the rank algorithm never forms it.
    listed = data["model"]["merges"]
    i, (a, b) = next(
        (i, m) for i, m in enumerate(listed) if len(m[0]) > 1 or len(m[1]) > 1
    )
    listed[i] = [a[:-1], a[-1] + b] if len(a) > 1 else [a + b[0], b[1:]]


def _merge_three_parts(data):
    data["model"]["merges"][0] = " ".join(["a", "b", "c"])


def _no_merge_list(data):
    del data["model"]["merges"]


def _other_added_tokens(data):
    data["added_tokens"][2]["content"] = "<|eot|>"


def _lstrip(data):
    data["added_tokens"][1]["lstrip"] = True


def _rstrip(data):
    data["added_tokens"][2]["rstrip"] = True


def _normalized(data):
    data["added_tokens"][14]["normalized"] = True


def _single_word(data):
    data["added_tokens"][24]["single_word"] = True


def _flag_left_out(data):
    del data["added_tokens"][0]["normalized"]


def _other_decoder(data):
    data["decoder"] = {"type": "Metaspace", "replacement": "▁", "split": True}


def _no_decoder(data):
    data["decoder"] = None


def _adding_post_processor(data):
    data["post_processor"] = {
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
        ],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}],
        "special_tokens": {
            "<|endoftext|>": {
                "id": "<|endoftext|>",
                "ids": [FIRST],
                "tokens": ["<|endoftext|>"],
            }
        },
    }


def _no_post_processor(data):
    data["post_processor"] = None


def _decoder_prefix_space(data):
    data["decoder"]["add_prefix_space"] = True


def _decoder_trim_offsets(data):
    data["decoder"]["trim_offsets"] = True


def _decoder_regex(data):
    data["decoder"]["use_regex"] = True


def _post_processor_trim_offsets(data):
    data["post_processor"]["trim_offsets"] = True


def _truncation(data):
    data["truncation"] = {
        "direction": "Right",
        "max_length": 8,
        "strategy": "LongestFirst",
        "stride": 0,
    }


def _padding(data):
    data["padding"] = {
        "strategy": "BatchLongest",
        "direction": "Right",
        "pad_to_multiple_of": None,
        "pad_id": 0,
        "pad_type_id": 0,
        "pad_token": "<|endoftext|>",
    }


@pytest.mark.parametrize(
    "edit,reason",
    [
        (_nfc, "it has a normalizer"),
        (_other_expression, "its Split is not the family's expression"),
        (_string_pattern, "its Split is not the family's expression"),
        (_removed, "its Split is not the family's expression"),
        (_inverted, "its Split is not the family's expression"),
        (_byte_level_only, "its pre_tokenizer is not a Split followed by ByteLevel"),
        (_prefix_space, "ByteLevel without prefix space and regex"),
        (_byte_level_regex, "ByteLevel without prefix space and regex"),
        (_no_regex_field, "ByteLevel without prefix space and regex"),
        (_null_regex, "ByteLevel without prefix space and regex"),
        (_regex_as_number, "ByteLevel without prefix space and regex"),
        (_no_prefix_space_field, "ByteLevel without prefix space and regex"),
        (_null_prefix_space, "ByteLevel without prefix space and regex"),
        (_prefix_space_as_number, "ByteLevel without prefix space and regex"),
        (_merges_first, "its model is not BPE with ignore_merges: true"),
        (_no_ignore_merges, "its model is not BPE with ignore_merges: true"),
        (_word_piece, "its model is not BPE with ignore_merges: true"),
        (_dropout, "its BPE model has dropout or a subword affix"),
        (_suffix, "its BPE model has dropout or a subword affix"),
        (_outside_alphabet, "its vocab is not in the byte-level alphabet"),
        (_vocab_gap, "the ranks are not 0 to n-1, each once"),
        (_no_vocab, "its model has no vocab"),
        (_no_merges, "its merges are not the ones the rank algorithm forms"),
        (_merge_left_out, "its merges are not the ones the rank algorithm forms"),
        (_merges_swapped, "its merges are not the ones the rank algorithm forms"),
        (_merge_of_other_parts, "its merges are not the ones the rank algorithm forms"),
        (_merge_three_parts, "its merges are not a list of pairs"),
        (_no_merge_list, "its merges are not a list of pairs"),
        (_lstrip, "its added_tokens set lstrip, rstrip, normalized or single_word"),
        (_rstrip, "its added_tokens set lstrip, rstrip, normalized or single_word"),
        (_normalized, "its added_tokens set lstrip, rstrip, normalized or single_word"),
        (
            _single_word,
            "its added_tokens set lstrip, rstrip, normalized or single_word",
        ),
        (
            _flag_left_out,
            "its added_tokens set lstrip, rstrip, normalized or single_word",
        ),
        (_other_decoder, "its decoder is not the family's ByteLevel decoder"),
        (_no_decoder, "its decoder is not the family's ByteLevel decoder"),
        (_decoder_prefix_space, "its decoder is not the family's ByteLevel decoder"),
        (_decoder_trim_offsets, "its decoder is not the family's ByteLevel decoder"),
        (_decoder_regex, "its decoder is not the family's ByteLevel decoder"),
        (
            _post_processor_trim_offsets,
            "its post_processor is not the family's ByteLevel one",
        ),
        (
            _adding_post_processor,
            "its post_processor is not the family's ByteLevel one",
        ),
        (_no_post_processor, "its post_processor is not the family's ByteLevel one"),
        (_truncation, "it truncates or pads"),
        (_padding, "it truncates or pads"),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_tokenizer_json_that_is_another_tokenizer_stops(tmp_path, edit, reason):
    folder = stub.write_checkpoint(
        tmp_path,
        TOKENS,
        with_tiktoken_model=False,
        with_tokenizer_json=True,
        json_edit=edit,
    )

    with pytest.raises(vocabulary.VocabularyError) as stopped:
        vocabulary.read(folder)

    message = str(stopped.value)
    assert message.startswith("tokenizer.json is not usable: ")
    assert reason in message
    assert "nothing is fetched from another place." in message


def test_tokenizer_json_that_is_no_json_stops(tmp_path):
    folder = stub.write_checkpoint(tmp_path, TOKENS, with_tiktoken_model=False)
    (folder / "tokenizer.json").write_text("{", encoding="utf-8")

    with pytest.raises(
        vocabulary.VocabularyError, match="tokenizer.json is not usable: it is not"
    ):
        vocabulary.read(folder)


def test_added_tokens_must_be_the_config_s_control_tokens(tmp_path):
    folder = stub.write_checkpoint(
        tmp_path,
        TOKENS,
        with_tiktoken_model=False,
        with_tokenizer_json=True,
        json_edit=_other_added_tokens,
    )

    with pytest.raises(vocabulary.VocabularyError) as stopped:
        vocabulary.read(folder)

    assert "its control tokens are not the added_tokens of tokenizer.json" in str(
        stopped.value
    )


@pytest.mark.parametrize(
    "marker",
    [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ],
)
@pytest.mark.parametrize("source", ["tiktoken.model", "tokenizer.json"])
def test_a_vocabulary_without_a_marker_the_format_writes_stops(
    tmp_path, source, marker
):
    config = _config(eos_token="<|endoftext|>")
    config["added_tokens_decoder"] = {
        key: value
        for key, value in config["added_tokens_decoder"].items()
        if value["content"] != marker
    }

    def without(data):
        data["added_tokens"] = [
            t for t in data["added_tokens"] if t["content"] != marker
        ]

    folder = stub.write_checkpoint(
        tmp_path,
        TOKENS,
        with_tiktoken_model=source == "tiktoken.model",
        with_tokenizer_json=source == "tokenizer.json",
        config=config,
        json_edit=without,
    )

    with pytest.raises(vocabulary.VocabularyError) as stopped:
        vocabulary.read(folder)

    message = str(stopped.value)
    assert message.startswith("tokenizer_config.json is not usable: ")
    assert f"the control tokens the chat format writes: {marker}" in message


def _config(**changes) -> dict:
    config = stub.tokenizer_config(FIRST)
    for key, value in changes.items():
        if value is None:
            del config[key]
        else:
            config[key] = value
    return config


def _decoder(entries: dict) -> dict:
    decoder = stub.tokenizer_config(FIRST)["added_tokens_decoder"]
    decoder.update({str(key): value for key, value in entries.items()})
    return decoder


@pytest.mark.parametrize(
    "config,reason",
    [
        (_config(added_tokens_decoder=None), "it has no added_tokens_decoder"),
        (
            _config(added_tokens_decoder=_decoder({5: {"content": "<|five|>"}})),
            f"the 276 control ids start at {FIRST}, after the last rank",
        ),
        (
            _config(
                added_tokens_decoder=_decoder({FIRST + 276: {"content": "<|late|>"}})
            ),
            f"added_tokens_decoder entry '{FIRST + 276}' is no control token",
        ),
        (
            _config(
                added_tokens_decoder=_decoder(
                    {FIRST + 40: f"<|reserved_token_{FIRST + 41}|>"}
                )
            ),
            "two control tokens have the same text",
        ),
        (_config(eos_token="<|eot|>"), "its eos_token '<|eot|>' is not a named"),
        (_config(eos_token=None), "its eos_token None is not a named"),
        (_config(pad_token="[PAD]"), "its pad_token '[PAD]' is not a named"),
        (
            _config(pretokenize_regex=r"\s+|\S+"),
            "its pretokenize_regex is not the family's expression",
        ),
    ],
    ids=[
        "no-decoder",
        "id-in-ranks",
        "id-past-slots",
        "name-twice",
        "eos-unknown",
        "eos-missing",
        "pad-unknown",
        "other-split",
    ],
)
def test_config_that_does_not_fit_the_vocabulary_stops(tmp_path, config, reason):
    folder = stub.write_checkpoint(tmp_path, TOKENS, config=config)

    with pytest.raises(vocabulary.VocabularyError) as stopped:
        vocabulary.read(folder)

    message = str(stopped.value)
    assert message.startswith("tokenizer_config.json is not usable: ")
    assert reason in message


def test_missing_config_stops(tmp_path):
    folder = stub.write_checkpoint(tmp_path, TOKENS)
    (folder / "tokenizer_config.json").unlink()

    with pytest.raises(vocabulary.VocabularyError) as stopped:
        vocabulary.read(folder)

    assert "tokenizer_config.json is not usable: it is missing" in str(stopped.value)


def test_config_may_leave_out_the_expression_and_the_pad_token(tmp_path):
    config = _config(pretokenize_regex=None, pad_token=None)
    config["eos_token"] = {"content": "<|im_end|>", "special": True}
    folder = stub.write_checkpoint(tmp_path, TOKENS, config=config)

    vocab = vocabulary.read(folder)

    assert (vocab.eos_token, vocab.pad_token) == ("<|im_end|>", None)


def test_byte_alphabet_is_the_byte_level_one():
    alphabet = vocabulary.byte_alphabet()

    assert alphabet == {char: b for b, char in stub.bytes_to_unicode().items()}
    assert (alphabet["Ġ"], alphabet["Ċ"], alphabet["A"]) == (0x20, 0x0A, 0x41)


def test_tokenizer_json_text_is_read_as_utf8(tmp_path):
    folder = stub.write_checkpoint(
        tmp_path, TOKENS, with_tiktoken_model=False, with_tokenizer_json=True
    )
    raw = (folder / "tokenizer.json").read_bytes()

    # The alphabet's characters past U+0100 are in the file as they are.
    assert "Ġ".encode() in raw
    assert json.loads(raw)["model"]["vocab"]
    assert vocabulary.read(folder).tokens == TOKENS


def test_merges_may_be_written_as_text(tmp_path):
    def as_text(data):
        data["model"]["merges"] = [" ".join(m) for m in data["model"]["merges"]]

    folder = stub.write_checkpoint(
        tmp_path,
        TOKENS,
        with_tiktoken_model=False,
        with_tokenizer_json=True,
        json_edit=as_text,
    )
    assert vocabulary.read(folder).tokens == TOKENS


def test_the_tokenizers_library_reads_the_test_file_as_the_engine_does(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    folder = stub.write_checkpoint(
        tmp_path, TOKENS, with_tiktoken_model=False, with_tokenizer_json=True
    )
    data = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    native = tokenizer.load(folder)
    # The library reads a control token's text in any text: none here.
    texts = [t for t in stub.CORPUS.split(" ") + [stub.CORPUS] if "<" not in t]
    texts += [" abcd\n\n", "🫠", "abcdx aaaaa", ""]
    library = tokenizers.Tokenizer.from_str(json.dumps(data))
    for text in texts:
        assert library.encode(text, add_special_tokens=False).ids == native.encode(
            text, allow_special_tokens=False
        ), text
    # Without the merges the library splits other pieces: the merges carry it.
    data["model"]["merges"] = []
    library = tokenizers.Tokenizer.from_str(json.dumps(data))
    assert any(
        library.encode(text, add_special_tokens=False).ids
        != native.encode(text, allow_special_tokens=False)
        for text in texts
    )

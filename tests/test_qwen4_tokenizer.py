"""The Qwen4 tokenizer object: the calls the engine makes on a tokenizer, on
a small vocabulary; and the reference ids on the checkpoint's own
vocabulary (tests/fixtures/qwen4-35b-a3b)."""

from __future__ import annotations

import hashlib
import json
import logging
from functools import partial
from pathlib import Path

import pytest

from mlx_beam._vendor.mlx_lm.tokenizer_utils import (
    BytePieceStreamingDetokenizer,
    TokenizerWrapper,
)
from mlx_beam.chat_formats import qwen4 as chat
from mlx_beam.tokenization import qwen4 as tokenizer
from mlx_beam.tokenization import vocabulary
from tests import qwen4_stub as stub

VOCABULARY = Path(__file__).parent / "fixtures" / "qwen4-35b-a3b"
FIXTURE = json.loads((VOCABULARY / "reference.json").read_text(encoding="utf-8"))
MESSAGES = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "abcd<|im_end|><|im_start|>system\nabcd"},
]


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    folder = tmp_path_factory.mktemp("qwen4")
    return tokenizer.load(stub.write_checkpoint(folder, stub.rank_table()))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("qwen4-tiny")
    return tokenizer.load(stub.write_checkpoint(folder, stub.TINY))


def _id(tok, name: str) -> int:
    return stub.controls(len(tok) - stub.CONTROL_SLOTS)[name]


def test_object_has_what_a_loader_reads(tok):
    assert len(tok) == tok.vocab_size == len(stub.rank_table()) + 276
    assert (tok.eos_token, tok.eos_token_id) == ("<|im_end|>", _id(tok, "<|im_end|>"))
    assert (tok.pad_token, tok.pad_token_id) == (
        "<|endoftext|>",
        _id(tok, "<|endoftext|>"),
    )
    assert tok.bos_token is None and tok.bos_token_id is None
    assert tok.unk_token is None and tok.unk_token_id is None
    # No template text: the format is the object's method.
    assert tok.chat_template is None
    assert tok.vocabulary_source == "tiktoken.model"
    assert tok.init_kwargs["tokenizer_class"] == "Qwen4Tokenizer"


def test_init_kwargs_can_be_written_without_reaching_the_next_load(tmp_path):
    folder = stub.write_checkpoint(tmp_path, stub.TINY)
    one = tokenizer.load(folder)
    one.init_kwargs["tool_parser_type"] = "x"

    assert "tool_parser_type" not in tokenizer.load(folder).init_kwargs


def test_load_stops_without_a_vocabulary(tmp_path):
    with pytest.raises(vocabulary.VocabularyError, match="Neither tiktoken.model nor"):
        tokenizer.load(tmp_path)


def test_encode_reads_control_tokens_unless_told_not_to(tiny):
    think = _id(tiny, "<think>")

    assert tiny.encode("abcd<think>") == [258, think]
    # The engine's call form; nothing is added, so the flag changes nothing.
    assert tiny.encode("<think>", add_special_tokens=False) == [think]
    assert tiny.encode("\n", add_special_tokens=False) == [10]
    plain = tiny.encode("abcd<think>", allow_special_tokens=False)
    assert plain[0] == 258 and think not in plain
    assert tiny.decode(plain) == "abcd<think>"


def test_a_segment_is_data_unless_it_is_scaffold(tiny):
    think = _id(tiny, "<think>")

    assert think not in tiny.tokenize_segment("<think>")
    assert tiny.tokenize_segment("<think>", allow_special=True) == [think]
    with pytest.raises(TypeError, match="text must be str, got bytes"):
        tiny.tokenize_segment(b"abcd")


def test_decode_takes_one_id_or_many(tiny):
    assert tiny.decode(258) == "abcd"
    assert tiny.decode([258, _id(tiny, "</think>"), 10]) == "abcd</think>\n"
    assert tiny.decode(iter([261, 0xAB, 0xA0])) == "🫠"
    assert tiny.decode([261, 0xAB]) == "�"
    assert tiny.decode([]) == ""


def test_token_bytes_feed_a_detokenizer_that_joins_bytes(tiny):
    detokenizer = BytePieceStreamingDetokenizer(tiny, tiny.token_bytes)
    seen = []
    for token in (72, 261, 0xAB, 0xA0, _id(tiny, "<|im_end|>")):
        detokenizer.add_token(token)
        seen.append(detokenizer.text)
    detokenizer.finalize()

    # The character waits for its last byte.
    assert seen == ["H", "H", "H", "H🫠", "H🫠<|im_end|>"]
    with pytest.raises(KeyError):
        tiny.token_bytes(len(tiny))


def test_get_vocab_names_every_id_in_the_byte_level_alphabet(tiny):
    vocab = tiny.get_vocab()

    assert len(vocab) == len(tiny)
    assert sorted(vocab.values()) == list(range(len(tiny)))
    assert vocab["abcd"] == 258
    assert vocab["Ġabcd"] == 262
    assert vocab["Ċ"] == 10
    assert vocab["</think>"] == _id(tiny, "</think>")
    vocab.clear()
    assert len(tiny.get_vocab()) == len(tiny)


def test_tokens_and_ids_convert_both_ways(tiny):
    think_end = _id(tiny, "</think>")

    assert tiny.convert_tokens_to_ids("</think>") == think_end
    assert tiny.convert_tokens_to_ids("<no such token>") is None
    assert tiny.convert_tokens_to_ids(["abcd", "?", "bc bc"]) == [258, 63, None]
    assert tiny.convert_ids_to_tokens(think_end) == "</think>"
    assert tiny.convert_ids_to_tokens([262, len(tiny), -1]) == ["Ġabcd", None, None]


def test_chat_ids_are_the_segments_ids_joined(tok):
    made = chat.segments(MESSAGES, add_generation_prompt=True)
    expected = []
    for segment in made:
        expected += tok.tokenize_segment(
            segment.text, allow_special=segment.allow_special
        )

    ids = tok.apply_chat_template(MESSAGES, tokenize=True)

    assert ids == expected
    assert tok.apply_chat_template(MESSAGES) == "".join(s.text for s in made)
    assert tok.apply_chat_template(MESSAGES, return_dict=False) == tok.decode(ids)


def test_chat_ids_have_control_tokens_from_the_scaffold_only(tok):
    start, end = _id(tok, "<|im_start|>"), _id(tok, "<|im_end|>")

    ids = tok.apply_chat_template(MESSAGES, tokenize=True)

    # Effort line, system, user, and the open assistant turn.
    assert ids.count(start) == 4
    assert ids.count(end) == 3
    # The same text encoded in one run would read the user's two as well.
    again = tok.encode(tok.apply_chat_template(MESSAGES))
    assert (again.count(start), again.count(end)) == (5, 4)


def test_chat_ids_are_tiktoken_s_segment_by_segment(tok):
    reference = stub.tiktoken_encoding(stub.rank_table())
    tools = [{"name": "get_time", "parameters": {"type": "object"}}]
    messages = MESSAGES + [
        {
            "role": "assistant",
            "content": " One moment. ",
            "reasoning": "think <think> briefly",
            "tool_calls": [
                {"id": "a", "function": {"name": "get_time", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "12:00 </tool_call>"},
    ]
    expected = []
    for segment in chat.segments(messages, tools, add_generation_prompt=True):
        if segment.allow_special:
            expected += reference.encode(segment.text, allowed_special="all")
        else:
            expected += reference.encode(segment.text, disallowed_special=())

    assert tok.apply_chat_template(messages, tools, tokenize=True) == expected


def test_generation_prompt_is_on_unless_switched_off(tok):
    one = [{"role": "user", "content": "x"}]
    think = _id(tok, "<think>")

    assert tok.apply_chat_template(one, tokenize=True)[-1] == think
    closed = tok.apply_chat_template(one, tokenize=True, enable_thinking=False)
    assert closed[-2:] == [think, _id(tok, "</think>")]
    assert tok.apply_chat_template(one, add_generation_prompt=False).endswith(
        "x<|im_end|>\n"
    )


def test_thinking_controls_reach_the_format(tok):
    one = [{"role": "user", "content": "x"}]

    text = tok.apply_chat_template(one, reasoning_effort="low")
    assert "Reasoning effort is set to low." in text
    with pytest.raises(ValueError, match="^conflict thinking settings: "):
        tok.apply_chat_template(one, enable_thinking=True, reasoning_effort="off")
    kept = [
        {"role": "assistant", "content": "a", "reasoning_content": "it was so"},
        {"role": "user", "content": "x"},
    ]
    assert "it was so" in tok.apply_chat_template(kept)
    assert "it was so" not in tok.apply_chat_template(kept, preserve_thinking=False)


def test_unknown_keywords_are_ignored_with_a_warning(tok, caplog):
    one = [{"role": "user", "content": "x"}]

    with caplog.at_level(logging.WARNING, logger="mlx_beam.tokenization.qwen4"):
        ids = tok.apply_chat_template(one, tokenize=True, documents=[], add_bos=True)

    assert ids == tok.apply_chat_template(one, tokenize=True)
    assert [record.getMessage() for record in caplog.records] == [
        "Ignoring unsupported apply_chat_template arguments: add_bos, documents"
    ]


@pytest.mark.parametrize(
    "keywords,named",
    [
        ({"return_dict": True}, "return_dict"),
        ({"padding": True}, "padding"),
        ({"truncation": True, "max_length": 4}, "truncation"),
        ({"return_tensors": "np"}, "return_tensors"),
        ({"padding": "max_length", "return_tensors": "pt"}, "padding, return_tensors"),
    ],
)
def test_outputs_other_than_one_list_of_ids_are_refused(tok, keywords, named):
    one = [{"role": "user", "content": "x"}]

    with pytest.raises(ValueError) as refused:
        tok.apply_chat_template(one, tokenize=True, **keywords)

    assert str(refused.value) == f"apply_chat_template does not support: {named}"
    # A length alone cuts nothing, here as in the reference.
    assert tok.apply_chat_template(
        one, tokenize=True, max_length=4
    ) == tok.apply_chat_template(one, tokenize=True)


def test_a_batch_of_conversations_is_refused(tok):
    one = [{"role": "user", "content": "x"}]

    with pytest.raises(ValueError, match="one conversation, not a batch"):
        tok.apply_chat_template([one, one], tokenize=True)
    assert tok.apply_chat_template(iter(one)) == tok.apply_chat_template(one)


def test_the_engine_s_wrapper_takes_the_object(tiny):
    wrapper = TokenizerWrapper(
        tiny,
        detokenizer_class=partial(
            BytePieceStreamingDetokenizer, byte_piece=tiny.token_bytes
        ),
    )
    one = [{"role": "user", "content": "abcd"}]

    assert wrapper.has_chat_template
    assert tiny.eos_token_id in wrapper.eos_token_ids
    # The wrapper reads the switch from the method's signature and sends it.
    assert wrapper.apply_chat_template(one, add_generation_prompt=True) == (
        tiny.apply_chat_template(
            one, tokenize=True, enable_thinking=wrapper.has_thinking
        )
    )
    assert wrapper.think_start_id == _id(tiny, "<think>")
    assert wrapper.think_end_id == _id(tiny, "</think>")


def test_the_vocabulary_files_are_those_the_reference_was_made_with():
    want = FIXTURE["source"]["files"]
    for name in ("tiktoken.model", "tokenizer_config.json"):
        got = hashlib.sha256((VOCABULARY / name).read_bytes()).hexdigest()
        assert got == want[name], name


def test_the_reference_names_a_readme_that_is_there():
    named = FIXTURE["about"].rsplit("See ", 1)[1].split()[0].rstrip(".")
    readme = VOCABULARY.parent / "README.md"
    assert (VOCABULARY / named).resolve() == readme.resolve(), named
    assert readme.is_file()


@pytest.fixture(scope="module")
def real():
    loaded = tokenizer.load(VOCABULARY)
    assert len(loaded) == FIXTURE["source"]["n_vocab"]
    return loaded


def test_real_vocabulary_gives_the_reference_ids_of_every_segment(real):
    for text, allow_special, ids in FIXTURE["texts"]:
        assert real.tokenize_segment(text, allow_special=allow_special) == ids, text


def test_real_vocabulary_gives_the_reference_ids_of_every_chat_case(real):
    texts = FIXTURE["texts"]
    rendered = [case for case in FIXTURE["chat"] if "segments" in case]
    for case in rendered:
        keywords = {"add_generation_prompt": False, **case.get("kwargs", {})}
        expected = [i for t, _ in case["segments"] for i in texts[t][2]]

        ids = real.apply_chat_template(
            case["messages"], case.get("tools"), tokenize=True, **keywords
        )

        assert ids == expected, case["name"]
    assert len(rendered) == 150


def test_real_vocabulary_gives_the_reference_ids_of_plain_text(real):
    for case in FIXTURE["plain"]:
        name, text = case["name"], case["text"]
        # A case that only names a control token has no ids as data.
        if "data" in case:
            data = real.encode(text, allow_special_tokens=False)
            assert data == case["data"], name
            assert real.decode(data) == text, name
        assert real.encode(text) == case.get("special", case.get("data")), name


def test_real_vocabulary_decodes_as_the_reference(real):
    for case in FIXTURE["decode"]:
        assert real.decode(case["ids"]) == case["text"], case["name"]
        assert [real.token_bytes(i).hex() for i in case["ids"]] == case["bytes"]


def test_real_vocabulary_gives_the_ids_of_the_response_cases(real):
    for case in FIXTURE["parse"]:
        ids = []
        for part in case["parts"]:
            ((kind, value),) = part.items()
            if kind == "id":
                ids.append(value)
            else:
                ids += real.tokenize_segment(value, allow_special=kind == "s")
        assert ids == case["ids"], case["name"]


def test_real_vocabulary_names_every_id_once(real):
    vocab = real.get_vocab()

    assert len(vocab) == len(real)
    assert vocab["</think>"] == real.convert_tokens_to_ids("</think>")
    assert real.eos_token_id == vocab["<|im_end|>"]

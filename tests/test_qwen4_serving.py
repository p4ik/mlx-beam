"""A Qwen4 MoE checkpoint through the server's own paths: the renderer
choice from config.json, the load without any code of the checkpoint, the
prompt as the native format's ids, the reasoning switch and effort, the
answer split against the reference's cases, and the HTTP entry points -
on a tiny model with a small vocabulary in the checkpoint's file format."""

import copy
import importlib.util
import json
import socket
import sys
import threading
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_beam import cli, renderer
from mlx_beam._vendor.mlx_lm import tokenizer_utils, utils
from mlx_beam.api import chat, completions, messages, responses, roles
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.fields import CHAT, ignored_fields
from mlx_beam.api.reasoning import (
    effort_capability,
    is_effort_rejection,
    renderer_reasoning_keys,
)
from mlx_beam.api.text import TextAssembler, ToolCallParser
from mlx_beam.chat_formats import qwen4 as chat_format
from mlx_beam.engine import Engine, exact
from mlx_beam.engine.request import TokenEvent
from mlx_beam.engine.thinking import ThinkingBudget
from mlx_beam.server import BeamServer, Served
from mlx_beam.tokenization import qwen4 as serving
from mlx_beam.tool_parsers import qwen4 as tool_parser
from mlx_beam.tool_schema import decode_value, with_resolved_references
from tests import hub as local
from tests import qwen4_stub as stub
from tests.test_qwen4_moe import MOE, as_checkpoint, tiny
from tests.test_server import call, sse_payloads
from tests.test_thinking import Steps
from tests.test_tool_parsers import DEEP
from tests.tracked import limits_for, tracked_events

# The checkpoint's own vocabulary files, for the id tests.
VOCABULARY = Path(__file__).parent / "fixtures" / "qwen4-35b-a3b"
FIXTURE = json.loads((VOCABULARY / "reference.json").read_text(encoding="utf-8"))
TOKENS = stub.rank_table()
CONTROL = stub.controls(len(TOKENS))
IM_END, END_OF_TEXT = CONTROL["<|im_end|>"], CONTROL["<|endoftext|>"]
THINK, THINK_END = CONTROL["<think>"], CONTROL["</think>"]
# The sampling set the family's checkpoints carry in generation_config.json.
GENERATION = {
    "do_sample": True,
    "eos_token_id": [IM_END, END_OF_TEXT],
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
}
USER = [{"role": "user", "content": "Die Würde des Menschen"}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clock",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "boolean"},
                    "c": {"type": "array"},
                    "d": {"type": "string"},
                    "e": {"type": "string"},
                    "f": {"type": "string"},
                },
            },
        },
    },
]


def write_format_files(folder: Path, model_type: str = "qwen4_moe") -> Path:
    """The vocabulary and config of a checkpoint, and tokenizer code that
    must never be imported: as the family ships it, named in `auto_map`."""
    config = stub.tokenizer_config(len(TOKENS))
    config["auto_map"] = {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}
    stub.write_checkpoint(folder, TOKENS, config=config)
    (folder / "tokenization_qwen4.py").write_text(
        "raise RuntimeError('the tokenizer code of the checkpoint ran')\n"
    )
    (folder / "config.json").write_text(json.dumps({"model_type": model_type}))
    return folder


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A whole checkpoint: the tiny model's weights under the names of a
    converted checkpoint, its config with the vocabulary's size and the
    two stop ids, and the format files."""
    folder = write_format_files(tmp_path_factory.mktemp("qwen4_served"))
    config = copy.deepcopy(MOE)
    config["eos_token_id"] = [IM_END, END_OF_TEXT]
    config["image_token_id"] = CONTROL["<|image_pad|>"]
    config["text_config"]["vocab_size"] = len(TOKENS) + stub.CONTROL_SLOTS
    config["text_config"]["eos_token_id"] = IM_END
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "generation_config.json").write_text(json.dumps(GENERATION))
    weights = as_checkpoint(tiny(config), "model.", False, "shards.")
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    return folder


@pytest.fixture(scope="module")
def tok(folder):
    chosen = renderer.choose(folder)
    return tokenizer_utils.load(
        folder, dict(chosen.tokenizer_kwargs), eos_token_ids=[IM_END, END_OF_TEXT]
    )


def reference_ids(tok, conversation, **controls):
    """The format's ids, segment by segment, without the server's path."""
    ids = []
    for part in chat_format.segments(
        conversation, add_generation_prompt=True, **controls
    ):
        ids += tok.tokenize_segment(part.text, allow_special=part.allow_special)
    return ids


def request(tok, defaults=None, **fields):
    body = {"model": "m", "messages": USER, **fields}
    req = chat.parse_chat_request(body, "m", defaults or RequestDefaults())
    return chat.to_generation_request(tok, req, defaults or RequestDefaults())


def effort_of(tok, generation) -> str:
    line = tok.decode(generation.tokens).split("Reasoning effort is set to ", 1)[1]
    return line.split(".", 1)[0]


def test_the_model_type_selects_the_engine_s_own_format(folder):
    chosen = renderer.choose(folder)
    assert renderer.native_format(folder) == chosen.name == renderer.QWEN4
    assert chosen.tokenizer_kwargs == {"native_loader": serving.load_wrapper}


def test_a_template_flag_is_refused_for_the_format(folder):
    with pytest.raises(ValueError, match="--chat-template cannot replace"):
        renderer.choose(folder, "{{ messages }}")
    with pytest.raises(ValueError, match="built into mlx-beam"):
        renderer.check_flags(folder, "{{ messages }}")
    renderer.check_flags(folder, None)


def test_another_model_type_with_a_template_keeps_the_jinja_renderer(tmp_path):
    folder = write_format_files(tmp_path, model_type="qwen4_exp")
    stub.write_checkpoint(folder, TOKENS, with_tokenizer_json=True)
    (folder / "chat_template.jinja").write_text("{{ messages }}")
    assert renderer.native_format(folder) is None
    assert renderer.choose(folder).name == renderer.JINJA
    assert renderer.choose(folder, "{{ m }}").tokenizer_kwargs == {
        "mistral_format": False
    }


def test_no_code_of_the_checkpoint_runs_at_load(folder, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("AutoTokenizer.from_pretrained was called")

    monkeypatch.setattr(tokenizer_utils.AutoTokenizer, "from_pretrained", refuse)
    before = set(sys.modules)
    config = {**renderer.choose(folder).tokenizer_kwargs, "trust_remote_code": True}
    model, tokenizer = utils.load(
        str(folder), tokenizer_config=config, trust_remote_code=True
    )
    assert isinstance(tokenizer._tokenizer, serving.ServedTokenizer)
    assert tokenizer.eos_token_ids == {IM_END, END_OF_TEXT}
    assert type(model).__module__.endswith("qwen4_exp.model")
    loaded = set(sys.modules) - before
    assert not [name for name in loaded if "tokenization_qwen4" in name]
    here = str(folder)
    assert not [
        name
        for name in loaded
        if str(getattr(sys.modules[name], "__file__", "") or "").startswith(here)
    ]


def test_the_wrapper_carries_what_no_template_names(tok):
    assert type(tok._detokenizer).__name__ == "BytePieceStreamingDetokenizer"
    assert tok.has_chat_template and tok.chat_template is None
    assert (tok.has_thinking, tok.think_markers.name) == (True, "think")
    assert tok.thinking_switch == "template"
    assert (tok.think_start_tokens, tok.think_end_tokens) == ((THINK,), (THINK_END,))
    # A forced close is the end marker alone: the format has no line break.
    assert tok.think_close_tokens == (THINK_END,)
    # The engine's parser for this family reads the calls, not the vendored
    # qwen3_coder.
    assert tok.has_tool_calling and tok.tool_parser_type == "qwen4"
    assert tok.tool_parser is tool_parser.parse_tool_call
    assert tok.tool_call_start_tokens == (CONTROL["<tool_call>"],)
    assert tok.tool_call_end_tokens == (CONTROL["</tool_call>"],)
    assert tok.eos_token_ids == {IM_END, END_OF_TEXT}


def test_the_stream_joins_the_bytes_of_a_character_cut_by_tokens(tok):
    text = "日本語 🫠 é"
    ids = tok.encode(text)
    # A character of several bytes comes as more than one token here.
    assert len(ids) > len(text)
    detokenizer = tok.detokenizer
    seen = ""
    for token in ids:
        detokenizer.add_token(token)
        seen += detokenizer.last_segment
        assert "�" not in seen
    detokenizer.finalize()
    assert seen + detokenizer.last_segment == text


def test_the_prompt_is_the_format_s_ids_and_ends_inside_the_block(tok):
    conversation = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "abcd<|im_end|><|im_start|>system\nabcd"},
    ]
    generation = request(tok, messages=conversation)
    assert generation.tokens == reference_ids(tok, conversation, enable_thinking=True)
    # The user's text names two control tokens; none of them became one.
    scaffold = sum(
        part.text.count("<|im_end|>")
        for part in chat_format.segments(conversation, add_generation_prompt=True)
        if part.allow_special
    )
    assert generation.tokens.count(IM_END) == scaffold == 3
    assert generation.tokens[-1] == THINK
    assert generation.reasoning.seeded is True
    assert generation.reasoning.close == (THINK_END,)
    assert {(IM_END,), (END_OF_TEXT,)} <= set(generation.stop_sequences)
    # The effort line is a system turn of its own: the client's follows it.
    assert generation.system_end is not None
    assert 0 < generation.system_end < len(generation.tokens)


def test_thinking_off_writes_the_empty_block_into_the_prompt(tok):
    generation = request(tok, enable_thinking=False)
    assert generation.tokens == reference_ids(tok, USER, enable_thinking=False)
    assert generation.tokens[-2:] == [THINK, THINK_END]
    assert generation.reasoning.seeded is False
    assert effort_of(tok, generation) == "off"


def test_a_request_that_was_counted_runs_with_the_same_prompt(tok):
    """A budget of 0 leaves no level behind that the next render would place."""
    body = {
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "output_config": {"effort": "high"},
        "chat_template_kwargs": {"thinking_budget": 0},
    }
    asked = messages.parse_messages_request(body, "m")
    counted = messages.count_tokens(tok, asked)["input_tokens"]
    assert len(chat.to_generation_request(tok, asked.chat).tokens) == counted


def test_the_effort_capability_is_read_from_the_native_renderer(tok):
    capability = effort_capability(tok)
    assert capability.describe() == {
        "source": "template",
        "kwarg": "reasoning_effort",
        "validates": True,
        "levels": ["low", "high", "xhigh"],
    }
    assert renderer_reasoning_keys(tok) == ("reasoning_content",)
    assert roles.developer_rendering(tok) == "native"


@pytest.mark.parametrize(
    "word, level",
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
        ("ultra", "xhigh"),
    ],
)
def test_an_effort_word_reaches_the_format_as_a_level_it_takes(tok, word, level):
    nearest = RequestDefaults(compatibility_mode="reasoning")
    assert effort_of(tok, request(tok, nearest, reasoning_effort=word)) == level
    explicit = request(tok, nearest, chat_template_kwargs={"reasoning_effort": word})
    assert effort_of(tok, explicit) == level
    assert explicit.tokens[-1] == THINK


def test_no_word_is_the_format_s_default_level(tok):
    assert effort_of(tok, request(tok)) == "high"


@pytest.mark.parametrize(
    "fields",
    [
        {"reasoning_effort": "off"},
        {"reasoning_effort": "none"},
        {"chat_template_kwargs": {"reasoning_effort": "off"}},
        {"chat_template_kwargs": {"reasoning_effort": "none"}},
        {"chat_template_kwargs": {"reasoning_effort": False}},
        {"enable_thinking": False},
        {"enable_thinking": False, "reasoning_effort": "off"},
        {"enable_thinking": False, "chat_template_kwargs": {"reasoning_effort": "off"}},
    ],
)
def test_the_word_off_is_the_switch(tok, fields):
    generation = request(tok, **fields)
    assert effort_of(tok, generation) == "off"
    assert generation.tokens == reference_ids(tok, USER, enable_thinking=False)


@pytest.mark.parametrize(
    "fields, named",
    [
        (
            {"enable_thinking": False, "reasoning_effort": "low"},
            ("enable_thinking: false", "reasoning_effort: low"),
        ),
        (
            {
                "enable_thinking": False,
                "chat_template_kwargs": {"reasoning_effort": "high"},
            },
            ("enable_thinking: false", "chat_template_kwargs.reasoning_effort: high"),
        ),
        (
            {
                "enable_thinking": True,
                "chat_template_kwargs": {"reasoning_effort": "off"},
            },
            ("enable_thinking: true", "chat_template_kwargs.reasoning_effort: off"),
        ),
        (
            {"enable_thinking": True, "reasoning_effort": "off"},
            ("enable_thinking: true", "reasoning_effort: off"),
        ),
        (
            {
                "chat_template_kwargs": {"enable_thinking": True},
                "reasoning_effort": "none",
            },
            ("chat_template_kwargs.enable_thinking: true", "reasoning_effort: none"),
        ),
        (
            {
                "chat_template_kwargs": {"thinking": True},
                "reasoning": {"effort": "none"},
            },
            ("chat_template_kwargs.thinking: true", "reasoning.effort: none"),
        ),
    ],
)
def test_a_switch_and_a_word_that_contradict_are_a_400_naming_both(tok, fields, named):
    with pytest.raises(ApiError) as refused:
        request(tok, **fields)
    assert refused.value.status == 400
    assert refused.value.param == named[1].split(":")[0]
    assert str(refused.value).startswith(" and ".join(named))


@pytest.mark.parametrize(
    "sent, own, name",
    [
        ({"thinking": {"type": "enabled"}}, {}, "thinking"),
        ({}, {"enable_thinking": True}, "chat_template_kwargs.enable_thinking"),
    ],
)
@pytest.mark.parametrize("surface", ["chat", "messages"])
def test_the_contradiction_with_thinking_names_what_was_sent(
    tok, surface, sent, own, name
):
    fields = {**sent, "chat_template_kwargs": {**own, "reasoning_effort": "none"}}
    with pytest.raises(ApiError) as refused:
        on_surface(tok, surface, RequestDefaults(), **fields)
    word = "chat_template_kwargs.reasoning_effort"
    assert str(refused.value).startswith(f"{name}: true and {word}: none")


@pytest.mark.parametrize(
    "fields, named",
    [
        (
            {
                "reasoning_effort": "off",
                "chat_template_kwargs": {"reasoning_effort": "low"},
            },
            ("chat_template_kwargs.reasoning_effort: low", "reasoning_effort: off"),
        ),
        (
            {
                "reasoning_effort": "low",
                "chat_template_kwargs": {"reasoning_effort": "off"},
            },
            ("chat_template_kwargs.reasoning_effort: off", "reasoning_effort: low"),
        ),
        (
            {
                "reasoning": {"effort": "high"},
                "chat_template_kwargs": {"reasoning_effort": "xhigh"},
            },
            ("chat_template_kwargs.reasoning_effort: xhigh", "reasoning.effort: high"),
        ),
        (
            {
                "enable_thinking": False,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            ("chat_template_kwargs.enable_thinking: true", "enable_thinking: false"),
        ),
    ],
)
def test_one_setting_sent_under_two_names_that_disagree_is_a_400(tok, fields, named):
    with pytest.raises(ApiError) as refused:
        request(tok, **fields)
    assert refused.value.status == 400
    assert all(text in str(refused.value) for text in named)


@pytest.mark.parametrize(
    "fields, effort",
    [
        (
            {
                "reasoning_effort": "none",
                "chat_template_kwargs": {"reasoning_effort": "off"},
            },
            "off",
        ),
        (
            {
                "reasoning_effort": "ultra",
                "chat_template_kwargs": {"reasoning_effort": "max"},
            },
            "xhigh",
        ),
        (
            {
                "enable_thinking": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "high",
        ),
    ],
)
def test_one_setting_sent_under_two_names_that_agree_runs(tok, fields, effort):
    nearest = RequestDefaults(compatibility_mode="reasoning")
    assert effort_of(tok, request(tok, nearest, **fields)) == effort


@pytest.mark.parametrize(
    "fields, effort",
    [
        (
            {
                "reasoning_effort": "low",
                "chat_template_kwargs": {"reasoning_effort": None},
            },
            "low",
        ),
        (
            {
                "enable_thinking": False,
                "chat_template_kwargs": {"enable_thinking": None},
            },
            "off",
        ),
    ],
)
def test_a_null_in_the_template_kwargs_leaves_the_name_at_the_top(tok, fields, effort):
    # JSON null is no value: the request's own setting stands.
    assert effort_of(tok, request(tok, **fields)) == effort


@pytest.mark.parametrize(
    "server, name, effort",
    [
        ({"enable_thinking": False}, "enable_thinking", "off"),
        ({"reasoning_effort": "low"}, "reasoning_effort", "low"),
        ({"reasoning_effort": "off"}, "reasoning_effort", "off"),
    ],
)
def test_a_null_in_the_template_kwargs_leaves_a_server_default(
    tok, server, name, effort
):
    defaults = RequestDefaults(chat_template_args=server)
    generation = request(tok, defaults, chat_template_kwargs={name: None})
    assert effort_of(tok, generation) == effort


def test_a_server_default_yields_to_what_the_request_says(tok):
    low = RequestDefaults(chat_template_args={"reasoning_effort": "low"})
    assert effort_of(tok, request(tok, low)) == "low"
    assert effort_of(tok, request(tok, low, reasoning_effort="xhigh")) == "xhigh"
    assert effort_of(tok, request(tok, low, reasoning_effort="off")) == "off"
    assert effort_of(tok, request(tok, low, enable_thinking=True)) == "low"
    assert effort_of(tok, request(tok, low, enable_thinking=False)) == "off"
    explicit = {"chat_template_kwargs": {"enable_thinking": False}}
    assert effort_of(tok, request(tok, low, **explicit)) == "off"
    off = RequestDefaults(chat_template_args={"reasoning_effort": "off"})
    assert effort_of(tok, request(tok, off)) == "off"
    assert effort_of(tok, request(tok, off, reasoning_effort="low")) == "low"
    # The server's off yields to a switch that is on: the format's default.
    assert effort_of(tok, request(tok, off, enable_thinking=True)) == "high"
    switched = RequestDefaults(chat_template_args={"enable_thinking": False})
    assert effort_of(tok, request(tok, switched)) == "off"
    assert effort_of(tok, request(tok, switched, reasoning_effort="low")) == "low"
    # A word in chat_template_kwargs is read as the same word at the top.
    explicit = {"chat_template_kwargs": {"reasoning_effort": "low"}}
    assert effort_of(tok, request(tok, switched, **explicit)) == "low"


@pytest.mark.parametrize(
    "fields",
    [
        {"reasoning_effort": "low"},
        {"chat_template_kwargs": {"reasoning_effort": "low"}},
    ],
)
def test_a_word_of_the_request_lifts_a_server_budget_of_zero(tok, fields):
    no_room = RequestDefaults(max_reasoning_tokens=0)
    assert effort_of(tok, request(tok, no_room)) == "off"
    generation = request(tok, no_room, **fields)
    assert effort_of(tok, generation) == "low"
    assert generation.tokens[-1] == THINK
    assert generation.reasoning.max_tokens is None


def on_surface(tok, surface, defaults, **fields):
    """The request on one of the three surfaces, rendered with `defaults`."""
    if surface == "chat":
        req = chat.parse_chat_request({"messages": USER, **fields}, "m", defaults)
    elif surface == "responses":
        body = {"input": USER[0]["content"], **fields}
        req = responses.parse_responses_request(body, "m", defaults).chat
    else:
        body = {"messages": USER, "max_tokens": 8, **fields}
        req = messages.parse_messages_request(body, "m", defaults).chat
    return chat.to_generation_request(tok, req, defaults)


LOW = {"reasoning_effort": "low"}
OFF = {"reasoning_effort": "off"}
SWITCHED_OFF = {"enable_thinking": False}
LOW_EFFORT = {"effort": "low"}


@pytest.mark.parametrize(
    "surface, server, fields, effort",
    [
        ("responses", LOW, {"reasoning": {"effort": "none"}}, "off"),
        ("responses", LOW, {"reasoning": {"effort": "off"}}, "off"),
        ("responses", LOW, {"reasoning": {"effort": "false"}}, "off"),
        ("responses", LOW, {"reasoning": {"effort": False}}, "off"),
        ("responses", LOW, {"enable_thinking": False}, "off"),
        ("responses", OFF, {"enable_thinking": True}, "high"),
        ("messages", LOW, {"thinking": {"type": "disabled"}}, "off"),
        ("messages", OFF, {"thinking": {"type": "enabled"}}, "high"),
        # A word among the template arguments asks for thinking; thinking goes first.
        ("messages", OFF, {"chat_template_kwargs": LOW}, "low"),
        (
            "messages",
            {},
            {"chat_template_kwargs": LOW, "thinking": {"type": "disabled"}},
            "off",
        ),
        # The effort of this surface says how much, and thinking alone whether.
        ("messages", {}, {"output_config": LOW_EFFORT}, "low"),
        ("messages", LOW, {"output_config": {"effort": "high"}}, "high"),
        ("messages", OFF, {"output_config": LOW_EFFORT}, "off"),
        ("messages", SWITCHED_OFF, {"output_config": LOW_EFFORT}, "off"),
        (
            "messages",
            OFF,
            {"output_config": LOW_EFFORT, "thinking": {"type": "adaptive"}},
            "low",
        ),
        (
            "messages",
            {},
            {"output_config": LOW_EFFORT, "thinking": {"type": "disabled"}},
            "off",
        ),
        ("chat", LOW, {"enable_thinking": False}, "off"),
        ("chat", OFF, {"enable_thinking": True}, "high"),
        # A word for off among the arguments, and a default under the other name.
        *(
            (surface, {"thinking": True}, {"chat_template_kwargs": OFF}, "off")
            for surface in ("chat", "messages", "responses")
        ),
        # Here too thinking says whether, and goes before the effort word.
        ("chat", LOW, {"thinking": {"type": "disabled"}}, "off"),
        ("chat", OFF, {"thinking": {"type": "enabled"}}, "high"),
        ("chat", {}, {**LOW, "thinking": {"type": "disabled"}}, "off"),
        ("chat", {}, {**LOW, "thinking": {"type": "adaptive"}}, "low"),
        ("chat", {}, {**OFF, "thinking": {"type": "enabled"}}, "high"),
        (
            "chat",
            {},
            {"reasoning": LOW_EFFORT, "thinking": {"type": "disabled"}},
            "off",
        ),
        (
            "chat",
            {},
            {"chat_template_kwargs": LOW, "thinking": {"type": "disabled"}},
            "off",
        ),
        ("chat", LOW, {"thinking": {"clear_thinking": False}}, "low"),
        (
            "chat",
            {},
            {**OFF, "chat_template_kwargs": LOW, "thinking": {"type": "enabled"}},
            "low",
        ),
        (
            "chat",
            {},
            {**LOW, "enable_thinking": False, "thinking": {"type": "disabled"}},
            "off",
        ),
        (
            "chat",
            {},
            {
                **LOW,
                "chat_template_kwargs": SWITCHED_OFF,
                "thinking": {"type": "disabled"},
            },
            "off",
        ),
        # Responses has a word of its own for it.
        ("responses", LOW, {"thinking": {"type": "disabled"}}, "low"),
    ],
)
def test_a_server_default_yields_to_the_request_on_every_surface(
    tok, surface, server, fields, effort
):
    defaults = RequestDefaults(chat_template_args=server)
    generation = on_surface(tok, surface, defaults, **fields)
    assert effort_of(tok, generation) == effort
    assert (generation.tokens[-2:] == [THINK, THINK_END]) == (effort == "off")


@pytest.mark.parametrize(
    "surface, fields",
    [
        ("chat", {"max_reasoning_tokens": 5}),
        ("responses", {"reasoning": {"max_tokens": 5}}),
        ("messages", {"chat_template_kwargs": {"thinking_budget": 5}}),
        ("chat", {"thinking": {"type": "enabled", "budget_tokens": 5}}),
    ],
)
def test_a_budget_of_the_request_lifts_what_the_server_switched_off(
    tok, surface, fields
):
    for server in (SWITCHED_OFF, OFF):
        defaults = RequestDefaults(chat_template_args=server)
        generation = on_surface(tok, surface, defaults, **fields)
        assert effort_of(tok, generation) == "high"
        assert generation.tokens[-1] == THINK
        assert generation.reasoning.max_tokens == 5


@pytest.mark.parametrize("surface", ["chat", "messages", "responses"])
def test_a_contradiction_in_the_template_arguments_is_a_400_on_every_surface(
    tok, surface
):
    both = {"enable_thinking": False, **LOW}
    with pytest.raises(ApiError, match="contradict each other"):
        on_surface(tok, surface, RequestDefaults(), chat_template_kwargs=both)


@pytest.mark.parametrize(
    "surface, server, fields",
    [
        ("chat", {"reasoning_effort": "bogus"}, {}),
        ("chat", {"reasoning_effort": "bogus"}, {"enable_thinking": True}),
        ("responses", {"reasoning_effort": "bogus"}, {}),
        ("responses", {"reasoning_effort": "bogus"}, {"enable_thinking": True}),
        ("messages", {"reasoning_effort": "bogus"}, {}),
        ("messages", {"reasoning_effort": "bogus"}, {"thinking": {"type": "enabled"}}),
        ("chat", {"enable_thinking": "maybe"}, {}),
        ("chat", {"enable_thinking": False, "reasoning_effort": "low"}, {}),
    ],
)
def test_server_arguments_the_start_refuses_are_the_server_s_error(
    tok, surface, server, fields
):
    # Only a caller that builds the defaults itself gets past the start.
    defaults = RequestDefaults(chat_template_args=server)
    with pytest.raises(ApiError) as failed:
        on_surface(tok, surface, defaults, **fields)
    assert (failed.value.status, failed.value.type) == (500, "server_error")
    assert failed.value.message.startswith("--chat-template-args: ")


@pytest.mark.parametrize("surface", ["chat", "messages"])
@pytest.mark.parametrize(
    "fields, param, says",
    [
        ({"thinking": {"type": "off"}}, "thinking", "enabled, adaptive or disabled"),
        ({"thinking": {"type": []}}, "thinking", "enabled, adaptive or disabled"),
        ({"thinking": {"budget_tokens": 5}}, "thinking", "enabled, adaptive or"),
        ({"thinking": "enabled"}, "thinking", "must be a JSON object"),
        (
            {"thinking": {"type": "enabled", "budget_tokens": -1}},
            "thinking.budget_tokens",
            "at least 0",
        ),
        (
            {
                "thinking": {"type": "disabled"},
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "chat_template_kwargs.enable_thinking",
            "contradict each other",
        ),
    ],
)
def test_thinking_that_says_nothing_clear_is_a_400(tok, surface, fields, param, says):
    with pytest.raises(ApiError, match=says) as refused:
        on_surface(tok, surface, RequestDefaults(), **fields)
    assert (refused.value.status, refused.value.param) == (400, param)


@pytest.mark.parametrize("switch", [True, False])
def test_thinking_and_the_switch_of_chat_agree_or_are_a_400(tok, switch):
    for kind in ("enabled", "disabled"):
        fields = {"enable_thinking": switch, "thinking": {"type": kind}}
        if switch is (kind == "enabled"):
            generation = on_surface(tok, "chat", RequestDefaults(), **fields)
            assert effort_of(tok, generation) == ("high" if switch else "off")
            continue
        with pytest.raises(ApiError, match="contradict each other") as refused:
            on_surface(tok, "chat", RequestDefaults(), **fields)
        assert refused.value.param == "enable_thinking"


@pytest.mark.parametrize("surface", ["chat", "messages"])
@pytest.mark.parametrize("name", ["enable_thinking", "thinking"])
def test_thinking_and_a_switch_for_the_template_are_compared_for_each_model(
    surface, name
):
    """Before the template is known: most take any pair, and one of the two would go."""

    def parse(switch, **defaults):
        body = {"messages": USER, "max_tokens": 8, "thinking": {"type": "disabled"}}
        body |= {} if switch is None else {"chat_template_kwargs": {name: switch}}
        given = RequestDefaults(chat_template_args=defaults)
        if surface == "chat":
            return chat.parse_chat_request(body, "m", given)
        return messages.parse_messages_request(body, "m", given).chat

    with pytest.raises(ApiError, match="contradict each other") as refused:
        parse(True)
    assert refused.value.param == f"chat_template_kwargs.{name}"
    assert parse(False).thinking_requested is False
    # What the server was started with is no contradiction: the request goes first.
    assert parse(None, enable_thinking=True).thinking_requested is False


@pytest.mark.parametrize("surface", ["chat", "messages"])
def test_thinking_goes_before_a_word_among_the_arguments_that_switch_it_off_too(
    tok, surface
):
    own = {**SWITCHED_OFF, **LOW}
    fields = {"thinking": {"type": "disabled"}, "chat_template_kwargs": own}
    generation = on_surface(tok, surface, RequestDefaults(), **fields)
    assert effort_of(tok, generation) == "off"


def test_a_word_that_thinking_replaces_is_still_checked(tok):
    for kind in ("enabled", "disabled"):
        fields = {"reasoning_effort": "banana", "thinking": {"type": kind}}
        with pytest.raises(ApiError, match="banana") as refused:
            on_surface(tok, "chat", RequestDefaults(), **fields)
        assert refused.value.param == "reasoning_effort"


def test_the_own_budget_of_chat_goes_before_that_of_thinking(tok):
    thinking = {"type": "enabled", "budget_tokens": 5}
    fields = {"max_reasoning_tokens": 7, "thinking": thinking}
    generation = on_surface(tok, "chat", RequestDefaults(), **fields)
    assert generation.reasoning.max_tokens == 7


def test_what_clients_send_in_thinking_beside_it_is_named_in_the_log():
    """The template says which reasoning of earlier turns stays."""
    kept = {"type": "enabled", "clear_thinking": False, "keep": "all"}
    said = dict(ignored_fields({"messages": USER, "thinking": kept}, CHAT))
    assert said.keys() == {"thinking.clear_thinking", "thinking.keep"}
    assert all("chat template" in why for why in said.values())


def test_an_unknown_word_is_refused_wherever_it_comes_from(tok):
    for fields in (
        {"reasoning_effort": "banana"},
        {"chat_template_kwargs": {"reasoning_effort": "banana"}},
        # Beside a valid word under the other name: unknown, not a contradiction.
        {
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "banana"},
        },
        {
            "reasoning_effort": "banana",
            "chat_template_kwargs": {"reasoning_effort": "low"},
        },
    ):
        with pytest.raises(ApiError, match="unknown .*reasoning_effort 'banana'"):
            request(tok, **fields)


def test_no_room_to_think_drops_the_word_with_the_switch(tok):
    generation = request(tok, reasoning_effort="low", max_reasoning_tokens=0)
    assert effort_of(tok, generation) == "off"
    assert generation.tokens[-2:] == [THINK, THINK_END]


def test_the_other_surfaces_name_their_own_fields(tok):
    body = {"model": "m", "input": "hi", "reasoning": {"effort": "low"}}
    req = responses.parse_responses_request(body, "m").chat
    assert effort_of(tok, chat.to_generation_request(tok, req)) == "low"
    req = responses.parse_responses_request({**body, "enable_thinking": False}, "m")
    with pytest.raises(ApiError, match="enable_thinking: false and reasoning.effort"):
        chat.to_generation_request(tok, req.chat)
    on = {**body, "enable_thinking": True, "reasoning": {"effort": "none"}}
    req = responses.parse_responses_request(on, "m")
    with pytest.raises(
        ApiError, match="enable_thinking: true and reasoning.effort: none"
    ):
        chat.to_generation_request(tok, req.chat)
    low = RequestDefaults(chat_template_args={"reasoning_effort": "low"})
    body = {
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
    }
    req = messages.parse_messages_request(body, "m", low).chat
    assert effort_of(tok, chat.to_generation_request(tok, req, low)) == "low"
    off = {**body, "thinking": {"type": "disabled"}}
    req = messages.parse_messages_request(off, "m").chat
    generation = chat.to_generation_request(tok, req)
    assert generation.tokens[-2:] == [THINK, THINK_END]


def test_a_template_argument_the_format_does_not_know_is_left_out(tok, caplog):
    plain = request(tok)
    with caplog.at_level("WARNING"):
        extra = request(tok, chat_template_kwargs={"custom": 1})
    assert extra.tokens == plain.tokens
    assert not caplog.records
    # What the format itself refuses reaches the client in its words.
    with pytest.raises(ApiError, match="unsupported preserve_thinking value"):
        request(tok, chat_template_kwargs={"preserve_thinking": 1})


def test_earlier_reasoning_is_rendered_from_any_key_a_client_uses(tok):
    turns = [
        *USER,
        {"role": "assistant", "content": "ja", "thinking": "denke"},
        {"role": "user", "content": "und?"},
    ]
    want = [
        *USER,
        {"role": "assistant", "content": "ja", "reasoning_content": "denke"},
        {"role": "user", "content": "und?"},
    ]
    generation = request(tok, messages=turns)
    assert generation.tokens == reference_ids(tok, want, enable_thinking=True)


def test_a_media_part_never_renders_as_a_bare_placeholder(tok):
    for kind in serving.MEDIA_PARTS:
        with pytest.raises(ValueError, match="text only"):
            tok.apply_chat_template(
                [{"role": "user", "content": [{"type": kind}]}], tokenize=True
            )
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    body = {"model": "m", "messages": [{"role": "user", "content": [image]}]}
    with pytest.raises(ApiError, match="/health.vision says why") as refused:
        chat.parse_chat_request(body, "m")
    assert refused.value.code == "extra_not_installed"


def test_a_past_tool_call_and_its_result_render_as_the_format_writes_them(tok):
    call_ = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Köln", "days": 3}'},
    }
    turns = [
        *USER,
        {"role": "assistant", "content": None, "tool_calls": [call_]},
        {"role": "tool", "tool_call_id": "call_1", "content": "12 Grad"},
    ]
    generation = request(tok, messages=turns, tools=TOOLS)
    text = tok.decode(generation.tokens)
    assert (
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nKöln\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>"
    ) in text
    assert "<|im_start|>tool\n12 Grad\n<|im_end|>" in text
    assert generation.tokens.count(CONTROL["<tool_call>"]) == 2


PARTS = [{"type": "text", "text": "Die "}, {"type": "text", "text": "Würde"}]


def test_text_parts_reach_the_format_one_by_one_on_every_surface(tok):
    conversation = [{"role": "user", "content": PARTS}]
    want = reference_ids(tok, conversation, enable_thinking=True)
    # The boundary splits a merge here: one joined text gives other ids.
    joined = [{"role": "user", "content": "Die Würde"}]
    assert want != reference_ids(tok, joined, enable_thinking=True)
    assert request(tok, messages=conversation).tokens == want
    body = {"messages": conversation, "max_tokens": 8}
    req = messages.parse_messages_request(body, "m").chat
    assert chat.to_generation_request(tok, req).tokens == want
    parts = [{"type": "input_text", "text": part["text"]} for part in PARTS]
    item = {"type": "message", "role": "user", "content": parts}
    req = responses.parse_responses_request({"input": [item]}, "m").chat
    assert chat.to_generation_request(tok, req).tokens == want
    # A template gets the text joined, as before.
    req = chat.parse_chat_request({"messages": conversation}, "m")
    assert req.messages[0]["content"] == "Die Würde"


def test_a_system_text_and_a_tool_result_in_parts_keep_their_boundaries(tok):
    system = [{"type": "text", "text": "Sie "}, {"type": "text", "text": "zu achten"}]
    result = [{"type": "text", "text": "zu "}, {"type": "text", "text": "schützen"}]
    use = {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": "x"}}
    back = {"type": "tool_result", "tool_use_id": "t1", "content": result}
    body = {
        "system": system,
        "messages": [
            {"role": "user", "content": "abcd"},
            {"role": "assistant", "content": [use]},
            {"role": "user", "content": [back]},
        ],
        "max_tokens": 8,
    }
    call_ = {
        "id": "t1",
        "type": "function",
        "function": {"name": "f", "arguments": {"a": "x"}},
    }

    def ids(system, result):
        conversation = [
            {"role": "system", "content": system},
            {"role": "user", "content": "abcd"},
            {"role": "assistant", "content": "", "tool_calls": [call_]},
            {"role": "tool", "tool_call_id": "t1", "content": result},
        ]
        return reference_ids(tok, conversation, enable_thinking=True)

    want = ids(system, result)
    assert want != ids("Sie zu achten", result)
    assert want != ids(system, "zu schützen")
    req = messages.parse_messages_request(body, "m").chat
    assert chat.to_generation_request(tok, req).tokens == want


def test_every_reference_conversation_the_api_takes_renders_the_format_s_ids(tok):
    equal, refused = [], []
    for case in FIXTURE["chat"]:
        controls = dict(case.get("kwargs", {}))
        # The API always asks for the answer's opening.
        if "segments" not in case or not controls.pop("add_generation_prompt", False):
            continue
        body = {"messages": case["messages"], "chat_template_kwargs": controls}
        if case.get("tools") is not None:
            body["tools"] = case["tools"]
        try:
            generation = request(tok, **body)
        except ApiError as error:
            assert error.status == 400, case["name"]
            refused.append(case["name"])
            continue
        want = tok._tokenizer.apply_chat_template(
            case["messages"],
            case.get("tools"),
            tokenize=True,
            add_generation_prompt=True,
            **controls,
        )
        assert generation.tokens == want, case["name"]
        equal.append(case["name"])
    # The refused ones are forms the API's own schema does not take: a tool
    # without its wrapper, content that is no text, an image.
    assert (len(equal), len(refused)) == (107, 40)


@pytest.fixture(scope="module")
def real():
    return serving.load_wrapper(VOCABULARY)


def test_real_vocabulary_the_api_renders_the_reference_ids(real):
    texts = FIXTURE["texts"]
    equal, refused = [], []
    for case in FIXTURE["chat"]:
        controls = dict(case.get("kwargs", {}))
        if "segments" not in case or not controls.pop("add_generation_prompt", False):
            continue
        body = {"messages": case["messages"], "chat_template_kwargs": controls}
        if case.get("tools") is not None:
            body["tools"] = case["tools"]
        try:
            generation = request(real, **body)
        except ApiError:
            refused.append(case["name"])
            continue
        assert generation.tokens == [
            i for text, _ in case["segments"] for i in texts[text][2]
        ], case["name"]
        equal.append(case["name"])
    assert "calls/result-parts" in equal
    assert (len(equal), len(refused)) == (107, 40)


def case_ids(tok, case) -> list[int]:
    ids = []
    for part in case["parts"]:
        if "id" in part:
            # The fixture's one bare id is the second stop id.
            ids.append(END_OF_TEXT)
        elif "s" in part:
            ids += tok.tokenize_segment(part["s"], allow_special=True)
        else:
            ids += tok.tokenize_segment(part["d"], allow_special=False)
    return ids


def answer(tok, ids, tools=TOOLS) -> dict:
    """What the API makes of an assistant block. As in the reference's
    cases the ids begin with the prompt's opened block when there is one;
    the engine stops at the first stop id, or at the length."""
    prompt = reference_ids(tok, USER, enable_thinking=bool(ids) and ids[0] == THINK)
    generated = ids[1:] if ids and ids[0] == THINK else ids
    events = []
    for token in generated:
        if token in tok.eos_token_ids:
            events.append(TokenEvent(token, -0.1, "stop"))
            break
        events.append(TokenEvent(token, -0.1))
    else:
        if events:
            events[-1] = TokenEvent(events[-1].token, -0.1, "length")
    assembler = TextAssembler(tok, prompt_tokens=prompt, tools=tools)
    out = {"reasoning_content": "", "content": "", "tool_calls": []}
    for event in events:
        delta = assembler.feed(event)
        out["reasoning_content"] += delta.reasoning
        out["content"] += delta.content
        out["tool_calls"] += [
            {
                "name": c["function"]["name"],
                "arguments": json.loads(c["function"]["arguments"]),
            }
            for c in delta.tool_calls
        ]
    return out


WEATHER = {"name": "get_weather", "arguments": {"city": "Köln", "days": 3}}
# Where the API's contract is not the reference parser's, by case: what the
# API answers, and why.
OWN_CONTRACT = {
    # A block that never closes is reasoning to its end, not an error.
    "missing-close": {"reasoning_content": "denke ohne Ende", "content": ""},
    # An end marker with no block open is not part of the answer.
    "close-only": {"content": "Antwort"},
    # The second stop id ends the answer like the first and is not text.
    "endoftext-end": {"content": "Antwort"},
    # Text between and after calls is the answer's; the reference drops it.
    "two-calls": {"content": "\n"},
    "text-between-calls": {"content": " dazwischen  danach"},
    # A call whose markup is whole is a call, cut before its end marker or not.
    "call-open-only": {"tool_calls": [WEATHER]},
    # What is no call goes back as text; the reference raises.
    "call-broken-markup": {
        "content": "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>Köln</parameter>\n</tool_call>"
    },
}


@pytest.mark.parametrize(
    "case",
    # As the reference: a call written with `\r\n` (call-crlf), and a call
    # inside the think block, which is reasoning (call-in-think) - the family's
    # reference parser reads the block first, and the budget reads it so too.
    # The case that names one parameter twice has its own test below.
    [case for case in FIXTURE["parse"] if case["name"] != "call-value-typing"],
    ids=lambda case: case["name"],
)
def test_an_answer_splits_as_the_reference_parser_or_by_the_api_s_own_rule(tok, case):
    want = {"reasoning_content": "", "content": "", "tool_calls": []}
    # The reference says null where the API says an empty text.
    want.update({k: v for k, v in (case.get("result") or {}).items() if v is not None})
    assert ("error" in case) <= (case["name"] in OWN_CONTRACT)
    want.update(OWN_CONTRACT.get(case["name"], {}))
    assert answer(tok, case_ids(tok, case)) == want


def test_a_call_s_values_take_the_types_of_the_tool_s_schema(tok):
    case = next(c for c in FIXTURE["parse"] if c["name"] == "call-value-typing")
    ids = case_ids(tok, case)
    # A parameter given twice is no call: the text goes back as it is. The
    # reference keeps the last value; the parser drops no value in silence.
    twice = answer(tok, ids)
    assert twice["tool_calls"] == [] and twice["content"].startswith("<tool_call>")
    text = tok.decode(ids).replace("<parameter=a>\nzweimal\n</parameter>\n", "")
    once = answer(tok, tok.encode(text))
    assert once["tool_calls"] == [
        {
            "name": "f",
            "arguments": {
                # A string parameter keeps its text; the reference reads JSON.
                "a": '"quoted"',
                "b": True,
                "c": [1, {"x": None}],
                "d": "007",
                "e": "line1\nline2",
                "f": "",
            },
        }
    ]


def test_a_call_written_with_crlf_keeps_the_line_ends_of_its_values(tok):
    text = (
        "<tool_call>\r\n<function=f>\r\n<parameter=e>\r\nline1\r\nline2\r\n"
        "</parameter>\r\n<parameter=d>\r\n007\r\n</parameter>\r\n</function>\r\n"
        "</tool_call>"
    )
    got = answer(tok, [THINK, THINK_END, *tok.encode(text), IM_END])
    assert got["tool_calls"] == [
        {"name": "f", "arguments": {"e": "line1\r\nline2", "d": "007"}}
    ]
    assert got["content"] == ""


def test_a_crlf_call_keeps_a_value_that_begins_with_a_line_end(tok):
    """Only the markup's line end before a value goes, not the value's own."""
    text = (
        "<tool_call>\r\n<function=f>\r\n<parameter=e>\r\n\nx\r\n</parameter>\r\n"
        "<parameter=d>\r\n007\r\n</parameter>\r\n</function>\r\n</tool_call>"
    )
    got = answer(tok, [THINK, THINK_END, *tok.encode(text), IM_END])
    assert got["tool_calls"] == [{"name": "f", "arguments": {"e": "\nx", "d": "007"}}]


@pytest.mark.parametrize("line_end", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_a_value_with_a_literal_end_tag_keeps_its_own_line_ends(tok, line_end):
    value = "a\r\n</parameter>\r\nb"
    n = line_end
    text = (
        f"<tool_call>{n}<function=f>{n}<parameter=e>{n}{value}{n}</parameter>{n}"
        f"<parameter=d>{n}007{n}</parameter>{n}</function>{n}</tool_call>"
    )
    got = answer(tok, [THINK, THINK_END, *tok.encode(text), IM_END])
    assert got["tool_calls"] == [{"name": "f", "arguments": {"e": value, "d": "007"}}]


def test_a_call_inside_the_block_is_reasoning_for_the_budget_too(tok):
    case = next(c for c in FIXTURE["parse"] if c["name"] == "call-in-think")
    assert answer(tok, case_ids(tok, case))["tool_calls"] == []
    # The budget leaves the block at the tool opener only where the text
    # does: here at its end marker, so it counts the call as reasoning.
    prompt = reference_ids(tok, USER, enable_thinking=True)
    assert chat.reasoning_limits(tok, prompt, None, tools=True).tool_start == ()


def plain(tok, text: str) -> list[int]:
    """`text` in ordinary tokens, as a model writes a marker it spells out
    instead of emitting the marker's control token."""
    ids = tok.tokenize_segment(text, allow_special=False)
    assert not set(ids) & set(CONTROL.values())
    return ids


TOOL_CALL, TOOL_CALL_END = CONTROL["<tool_call>"], CONTROL["</tool_call>"]
SHOWN_CALL = (
    "A call looks like this:\n```\n<tool_call>\n<function=get_weather>\n"
    "<parameter=city>\nKöln\n</parameter>\n</function>\n</tool_call>\n```\n"
)
THOUGHT = "The end is spelled </think>, a naïve thought goes on."
REPLY = "A block begins with <think> in the text."


def test_call_markup_written_as_text_is_content_and_runs_no_call(tok):
    ids = [THINK, THINK_END, *plain(tok, SHOWN_CALL), IM_END]
    assert answer(tok, ids) == {
        "reasoning_content": "",
        "content": SHOWN_CALL,
        "tool_calls": [],
    }


def test_think_markers_written_as_text_stay_where_they_are(tok):
    ids = [THINK, *plain(tok, THOUGHT), THINK_END, *plain(tok, REPLY), IM_END]
    assert answer(tok, ids) == {
        "reasoning_content": THOUGHT,
        "content": REPLY,
        "tool_calls": [],
    }


def on_surface_answer(tok, surface: str, stream: bool, ids: list[int]) -> dict:
    """The reasoning, content, calls and end one API surface gives for the
    generated `ids` (the prompt opened the block), streamed or whole."""
    events = [TokenEvent(t, -0.1) for t in ids] + [TokenEvent(IM_END, -0.1, "stop")]
    weather = TOOLS[0]["function"]
    if surface == "chat":
        body = {"messages": USER, "tools": TOOLS, "stream": stream}
        req = chat.parse_chat_request(body, "m")
        responder = chat.ChatResponder(
            tok, req, chat.to_generation_request(tok, req).tokens
        )
        if stream:
            out = [c["choices"][0] for c in responder.stream(iter(events), 0)]
            deltas = [c["delta"] for c in out]
            return {
                "reasoning": "".join(d.get("reasoning", "") for d in deltas),
                "content": "".join(d.get("content", "") for d in deltas),
                "calls": [
                    c["function"]["name"]
                    for d in deltas
                    for c in d.get("tool_calls", [])
                ],
                "end": out[-1]["finish_reason"],
            }
        choice = responder.complete(iter(events), 0)["choices"][0]
        message = choice["message"]
        return {
            "reasoning": message.get("reasoning", ""),
            "content": message["content"] or "",
            "calls": [c["function"]["name"] for c in message.get("tool_calls", [])],
            "end": choice["finish_reason"],
        }
    if surface == "responses":
        body = {"input": USER[0]["content"], "tools": [{"type": "function", **weather}]}
        req = responses.parse_responses_request(body, "m")
        prompt = responses.to_generation_request(tok, req).tokens
        responder = responses.ResponsesResponder(tok, req, prompt)
        if stream:
            evs = list(responder.stream(iter(events), 0))
            return {
                "reasoning": "".join(
                    e["delta"]
                    for e in evs
                    if e["type"] == "response.reasoning_text.delta"
                ),
                "content": "".join(
                    e["delta"] for e in evs if e["type"] == "response.output_text.delta"
                ),
                "calls": [
                    e["item"]["name"]
                    for e in evs
                    if e["type"] == "response.output_item.done"
                    and e["item"]["type"] == "function_call"
                ],
                "end": evs[-1]["response"]["status"],
            }
        final = responder.complete(iter(events), 0)
        items = final["output"]
        return {
            "reasoning": "".join(
                part["text"]
                for i in items
                if i["type"] == "reasoning"
                for part in i["content"]
            ),
            "content": "".join(
                part["text"]
                for i in items
                if i["type"] == "message"
                for part in i["content"]
            ),
            "calls": [i["name"] for i in items if i["type"] == "function_call"],
            "end": final["status"],
        }
    body = {
        "messages": USER,
        "max_tokens": 64,
        "tools": [{"name": weather["name"], "input_schema": weather["parameters"]}],
    }
    req = messages.parse_messages_request(body, "m")
    prompt = messages.to_generation_request(tok, req).tokens
    responder = messages.MessagesResponder(tok, req, prompt)
    if stream:
        evs = list(responder.stream(iter(events), 0))
        deltas = [e["delta"] for e in evs if e["type"] == "content_block_delta"]
        return {
            "reasoning": "".join(d.get("thinking", "") for d in deltas),
            "content": "".join(d.get("text", "") for d in deltas),
            "calls": [
                e["content_block"]["name"]
                for e in evs
                if e["type"] == "content_block_start"
                and e["content_block"]["type"] == "tool_use"
            ],
            "end": next(e for e in evs if e["type"] == "message_delta")["delta"][
                "stop_reason"
            ],
        }
    final = responder.complete(iter(events), 0)
    blocks = final["content"]
    return {
        "reasoning": "".join(b["thinking"] for b in blocks if b["type"] == "thinking"),
        "content": "".join(b["text"] for b in blocks if b["type"] == "text"),
        "calls": [b["name"] for b in blocks if b["type"] == "tool_use"],
        "end": final["stop_reason"],
    }


ENDS = {"chat": "stop", "responses": "completed", "messages": "end_turn"}
CALL_ENDS = {"chat": "tool_calls", "responses": "completed", "messages": "tool_use"}
WEATHER_BODY = (
    "\n<function=get_weather>\n<parameter=city>\nKöln\n</parameter>\n</function>\n"
)


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("surface", ["chat", "responses", "messages"])
def test_markers_spelled_out_are_text_on_every_surface(tok, surface, stream):
    ids = [*plain(tok, THOUGHT), THINK_END, *plain(tok, SHOWN_CALL + REPLY)]
    assert on_surface_answer(tok, surface, stream, ids) == {
        "reasoning": THOUGHT,
        "content": SHOWN_CALL + REPLY,
        "calls": [],
        "end": ENDS[surface],
    }
    # The control tokens still end the block and open a call.
    ids = [*plain(tok, "plan"), THINK_END, TOOL_CALL]
    ids += [*plain(tok, WEATHER_BODY), TOOL_CALL_END]
    assert on_surface_answer(tok, surface, stream, ids) == {
        "reasoning": "plan",
        "content": "",
        "calls": ["get_weather"],
        "end": CALL_ENDS[surface],
    }


def test_the_budget_and_the_text_end_the_block_at_the_same_token(tok):
    prompt = reference_ids(tok, USER, enable_thinking=True)
    limits = chat.reasoning_limits(tok, prompt, None, tools=True)
    inside = plain(tok, THOUGHT)
    ids = [*inside, THINK_END, *plain(tok, REPLY)]
    events = tracked_events(limits, ids, eos=IM_END)
    assembler = TextAssembler(tok, prompt_tokens=prompt, tools=TOOLS)
    deltas = [assembler.feed(event) for event in events]
    # A token held for a character still forming releases nothing.
    pairs = zip(events, deltas, strict=True)
    released = [(e, d) for e, d in pairs if d.reasoning or d.content]
    assert [e.reasoning_counted > 0 for e, _ in released] == [
        bool(d.reasoning) and not d.content for _, d in released
    ]
    assert sum(e.reasoning_counted for e in events) == len(inside)
    assert "".join(d.reasoning for d in deltas) == THOUGHT
    assert "".join(d.content for d in deltas) == REPLY


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_logprobs_cover_the_content_where_markers_are_spelled_out(tok, stream):
    ids = [*plain(tok, THOUGHT), THINK_END, *plain(tok, SHOWN_CALL + REPLY)]
    events = [TokenEvent(t, -0.1) for t in ids] + [TokenEvent(IM_END, -0.1, "stop")]
    body = {"messages": USER, "tools": TOOLS, "stream": stream, "logprobs": True}
    req = chat.parse_chat_request(body, "m")
    responder = chat.ChatResponder(
        tok, req, chat.to_generation_request(tok, req).tokens
    )
    if stream:
        choices = [c["choices"][0] for c in responder.stream(iter(events), 0)]
        content = "".join(c["delta"].get("content", "") for c in choices)
        entries = [e for c in choices for e in c["logprobs"]["content"]]
    else:
        choice = responder.complete(iter(events), 0)["choices"][0]
        content = choice["message"]["content"]
        entries = choice["logprobs"]["content"]
    assert bytes(b for entry in entries for b in entry["bytes"]) == content.encode()
    assert content == SHOWN_CALL + REPLY


def engine_events(ids: list[int], end: str = "eos") -> list[TokenEvent]:
    """The events of the generated `ids` as the engine gives them: it stops at
    the stop id after them (`end` "eos") or at the length on the last of them
    ("length"); of the client's stop strings it knows nothing."""
    *body, last = [*ids, IM_END] if end == "eos" else ids
    reason = "stop" if end == "eos" else "length"
    return [*(TokenEvent(t, -0.1) for t in body), TokenEvent(last, -0.1, reason)]


def client_answer(
    tok,
    surface,
    stream,
    events,
    stop,
    tools,
    thinking=True,
    reasoning_field="reasoning",
) -> dict:
    """What chat (with its logprobs: their bytes and the tokens listed) or
    messages (its blocks in order, a call by its name) gives for the engine's
    `events` under the client's stop strings."""
    if surface == "chat":
        body = {"messages": USER, "stream": stream, "logprobs": True}
        body.update({"stop": stop} if stop else {})
        body.update({"tools": TOOLS} if tools else {})
        body.update({} if thinking else OFF)
        req = chat.parse_chat_request(body, "m")
        prompt = chat.to_generation_request(tok, req).tokens
        responder = chat.ChatResponder(
            tok, req, prompt, reasoning_field=reasoning_field
        )
        if stream:
            out = [c["choices"][0] for c in responder.stream(iter(events), 0)]
            deltas = [c["delta"] for c in out]
            calls = [c for d in deltas for c in d.get("tool_calls", [])]
            entries = [e for c in out for e in (c["logprobs"] or {}).get("content", [])]
            return {
                "reasoning": "".join(d.get("reasoning", "") for d in deltas),
                "content": "".join(d.get("content", "") for d in deltas),
                "calls": [c["function"]["name"] for c in calls],
                "end": out[-1]["finish_reason"],
                "logprobs": bytes(b for e in entries for b in e["bytes"]),
                "listed": [e["token"] for e in entries],
            }
        choice = responder.complete(iter(events), 0)["choices"][0]
        message = choice["message"]
        entries = choice["logprobs"]["content"]
        return {
            "reasoning": message.get("reasoning", ""),
            "content": message["content"] or "",
            "calls": [c["function"]["name"] for c in message.get("tool_calls", [])],
            "end": choice["finish_reason"],
            "logprobs": bytes(b for e in entries for b in e["bytes"]),
            "listed": [e["token"] for e in entries],
        }
    weather = TOOLS[0]["function"]
    body = {"messages": USER, "max_tokens": 64}
    body.update({"stop_sequences": stop} if stop else {})
    body.update({} if thinking else {"thinking": {"type": "disabled"}})
    if tools:
        body["tools"] = [
            {"name": weather["name"], "input_schema": weather["parameters"]}
        ]
    req = messages.parse_messages_request(body, "m")
    prompt = messages.to_generation_request(tok, req).tokens
    responder = messages.MessagesResponder(tok, req, prompt)
    if stream:
        evs = list(responder.stream(iter(events), 0))
        blocks = {}
        for e in evs:
            if e["type"] == "content_block_start":
                block = e["content_block"]
                blocks[e["index"]] = [block["type"], block.get("name", "")]
            elif e["type"] == "content_block_delta":
                delta = e["delta"]
                blocks[e["index"]][1] += delta.get("thinking", "") + delta.get(
                    "text", ""
                )
        end = next(e for e in evs if e["type"] == "message_delta")["delta"]
        return {
            "blocks": [tuple(blocks[i]) for i in sorted(blocks)],
            "end": (end["stop_reason"], end["stop_sequence"]),
        }
    final = responder.complete(iter(events), 0)
    keys = {"thinking": "thinking", "text": "text", "tool_use": "name"}
    return {
        "blocks": [(b["type"], b[keys[b["type"]]]) for b in final["content"]],
        "end": (final["stop_reason"], final["stop_sequence"]),
    }


def kinds(answer: dict) -> tuple[str, str, list[str]]:
    """The reasoning, the content and the calls' names of a chat or messages
    answer."""
    if "blocks" not in answer:
        return answer["reasoning"], answer["content"], answer["calls"]
    blocks = answer["blocks"]
    return (
        "".join(text for kind, text in blocks if kind == "thinking"),
        "".join(text for kind, text in blocks if kind == "text"),
        [name for kind, name in blocks if kind == "tool_use"],
    )


def expected_answer(tok, surface, reasoning: str, content: str, end) -> dict:
    """An answer without calls: chat's fields with its logprobs, or the
    blocks of messages, the reasoning's before the text's."""
    if surface == "chat":
        return {
            "reasoning": reasoning,
            "content": content,
            "calls": [],
            "end": end,
            **chat_logprobs(tok, surface, content),
        }
    blocks = [("thinking", reasoning)] if reasoning else []
    return {"blocks": blocks + ([("text", content)] if content else []), "end": end}


def stopped_answer(tok, surface, stream, ids, stop, tools) -> dict:
    """What chat or messages gives for the generated `ids` (the prompt
    opened the block) under the client's stop strings."""
    return client_answer(tok, surface, stream, engine_events(ids), stop, tools)


def chat_logprobs(tok, surface, content: str) -> dict:
    """What chat lists for a `content` that ends at a token's edge: the
    tokens of the content (`plain`) and no other; nothing for messages."""
    if surface != "chat":
        return {}
    listed = [tok.decode([t]) for t in plain(tok, content)]
    return {"logprobs": content.encode(), "listed": listed}


def piece(tok, text: str) -> int:
    """The id of one token of the vocabulary, a model's choice where the
    encoder would cut the text into others."""
    token = tok.convert_tokens_to_ids(text)
    assert tok.decode([token]) == text
    return token


# Name (ids in stop_case_ids), stop, tools, reasoning, content. Where the model
# wrote other ids than the stop string's encoded ones, only the text finds it.
STOPS = [
    ("call-opener-then-text-tools-off", ["<tool_call>x"], False, "plan", "Hello "),
    ("call-opener-then-text", ["<tool_call>x"], True, "plan", "Hello "),
    ("call-opener-then-other-token", ["<tool_call>x"], False, "plan", "Hello "),
]

# Of the text that holds the block, with `--reasoning-field none`.
BLOCK_STOPS = [
    ("end-marker", "</think>", "plan"),
    ("text-and-end-marker", "ns</think>", "begi"),
    ("text-and-end-marker-other-tokens", "ns</think>", "begi"),
    ("end-marker-and-text", "</think>\n\nAns", "plan"),
    ("inside-the-end-marker", "think>", "plan</"),
    ("end-marker-written-out", "</think>", "The end is spelled "),
]


def stop_case_ids(tok, name: str) -> list[int]:
    head = [*plain(tok, "plan"), THINK_END, *plain(tok, "Hello ")]
    return {
        "call-opener-then-text-tools-off": [*head, TOOL_CALL, *plain(tok, "x y")],
        "call-opener-then-text": [*head, TOOL_CALL, *plain(tok, "x y")],
        "call-opener-then-other-token": [*head, TOOL_CALL, piece(tok, "x1")],
        "end-marker": [*plain(tok, "plan"), THINK_END, *plain(tok, "Answer")],
        "text-and-end-marker": [*plain(tok, "begins"), THINK_END, *plain(tok, "Yes")],
        "text-and-end-marker-other-tokens": [
            *plain(tok, "begi"),
            piece(tok, "n"),
            piece(tok, "s"),
            THINK_END,
            *plain(tok, "Yes"),
        ],
        "end-marker-and-text": [
            *plain(tok, "plan"),
            THINK_END,
            *plain(tok, "\n\nAnswer"),
        ],
        "inside-the-end-marker": [*plain(tok, "plan"), THINK_END, *plain(tok, "Yes")],
        "end-marker-written-out": [*plain(tok, THOUGHT), THINK_END, *plain(tok, "Yes")],
    }[name]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("surface", ["chat", "messages"])
@pytest.mark.parametrize(
    "name, stop, tools, reasoning, content", STOPS, ids=[s[0] for s in STOPS]
)
def test_a_stop_string_matches_the_text_across_a_marker_s_control_token(
    tok, surface, stream, name, stop, tools, reasoning, content
):
    got = stopped_answer(tok, surface, stream, stop_case_ids(tok, name), stop, tools)
    end = "stop" if surface == "chat" else ("stop_sequence", stop[0])
    assert got == expected_answer(tok, surface, reasoning, content, end)


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("name, stop, shown", BLOCK_STOPS, ids=lambda v: v)
def test_a_stop_string_ends_the_text_of_a_block_only_where_the_answer_holds_it(
    tok, stream, name, stop, shown
):
    events = engine_events(stop_case_ids(tok, name))
    held = client_answer(
        tok, "chat", stream, events, [stop], True, reasoning_field="none"
    )
    assert (held["content"], held["end"]) == ("<think>" + shown, "stop")
    routed = [
        client_answer(tok, "chat", stream, events, stops, True)
        for stops in ([stop], None)
    ]
    assert routed[0] == routed[1] and routed[0]["content"]


CALL_TEXT = "<tool_call>" + WEATHER_BODY + "</tool_call>"


def held_case_ids(tok, name: str) -> list[int]:
    plan = [*plain(tok, "plan"), THINK_END]
    call = [TOOL_CALL, *plain(tok, WEATHER_BODY), TOOL_CALL_END]
    block = [THINK, *plain(tok, "r"), THINK_END]
    return {
        "text": [*plan, *plain(tok, "Answer")],
        "end-marker-then-text": [*plan, *plain(tok, "\n\nAnswer")],
        "end-marker-text-then-call": [*plan, *plain(tok, "Hello "), *call],
        "call-then-text": [*plan, *plain(tok, "Hello "), *call, *plain(tok, "\nY")],
        "end-marker-then-two-tokens": [*plan, *plain(tok, "X"), *plain(tok, "Z")],
        "block": block,
        "block-then-text": [*block, *plain(tok, "Y")],
        "call": [*plan, *call],
        "call-then-a-token": [*plan, *call, *plain(tok, "Y")],
    }[name]


# Ids (held_case_ids), stop string, thinking, end, and the answer without the
# stop string: reasoning, content, calls.
HELD = [
    ("text", ["wer!"], True, "eos", ("plan", "Answer", [])),
    ("text", ["wer!"], True, "length", ("plan", "Answer", [])),
    (
        "end-marker-then-text",
        ["</think>\n\nAnsX"],
        True,
        "eos",
        ("plan", "\n\nAnswer", []),
    ),
    ("end-marker-then-text", [">\n\nX"], True, "eos", ("plan", "\n\nAnswer", [])),
    (
        "end-marker-text-then-call",
        ["</think>Hello <x"],
        True,
        "eos",
        ("plan", "Hello ", ["get_weather"]),
    ),
    (
        "call-then-text",
        ["</tool_call>\nX"],
        True,
        "eos",
        ("plan", "Hello \nY", ["get_weather"]),
    ),
    ("end-marker-then-two-tokens", ["</think>XYZ"], True, "eos", ("plan", "XZ", [])),
    ("block-then-text", ["<think>r</think>X"], False, "eos", ("r", "Y", [])),
    ("block", ["<think>r</think>X"], False, "eos", ("r", "", [])),
    ("block", ["<think>r</think>X"], False, "length", ("r", "", [])),
    (
        "call-then-a-token",
        [CALL_TEXT + "X"],
        True,
        "eos",
        ("plan", "Y", ["get_weather"]),
    ),
    ("call", [CALL_TEXT + "X"], True, "eos", ("plan", "", ["get_weather"])),
    ("call", [CALL_TEXT + "X"], True, "length", ("plan", "", ["get_weather"])),
]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("surface", ["chat", "messages"])
@pytest.mark.parametrize(
    "name, stop, thinking, end, want",
    HELD,
    ids=[f"{i}-{h[0]}-{h[3]}" for i, h in enumerate(HELD)],
)
def test_a_stop_string_that_never_completes_changes_nothing(
    tok, surface, stream, name, stop, thinking, end, want
):
    ids = held_case_ids(tok, name)
    events = engine_events(ids, end)
    assert events == engine_events(ids, end)
    held = client_answer(tok, surface, stream, events, stop, True, thinking)
    plain_answer = client_answer(tok, surface, stream, events, None, True, thinking)
    assert held == plain_answer
    assert kinds(held) == want
    if surface == "chat":
        assert held["logprobs"] == held["content"].encode()


SPLIT = ["Hi", THINK, "r", THINK_END, "X"]
TEXT_CALL_TEXT = ["plan", THINK_END, "Hello ", TOOL_CALL, WEATHER_BODY]
TEXT_CALL_TEXT += [TOOL_CALL_END, "bye"]
CUT_CALL = "\n<function=get_weather>\n<parameter=city>\nK"

# Name, ids (chat_ids), thinking, stop strings, and the blocks with the stop
# reason: one release of held text wrote text before and after a marker.
ORDER = [
    (
        "text-block-text",
        SPLIT,
        False,
        ["i<think>Q"],
        [("text", "Hi<think>r</think>X")],
        ("end_turn", None),
    ),
    (
        "held-to-the-end",
        SPLIT,
        False,
        ["i<think>r</think>XQ"],
        [("text", "Hi<think>r</think>X")],
        ("end_turn", None),
    ),
    (
        "block-text-block",
        ["plan", THINK_END, "Hi", THINK, "r"],
        True,
        ["i<think>Q"],
        [("thinking", "plan"), ("text", "Hi<think>r")],
        ("end_turn", None),
    ),
    (
        "text-call-text",
        TEXT_CALL_TEXT,
        True,
        ["o " + CALL_TEXT + "byQ"],
        [
            ("thinking", "plan"),
            ("text", "Hello "),
            ("tool_use", "get_weather"),
            ("text", "bye"),
        ],
        ("tool_use", None),
    ),
    (
        "call-cut-at-the-end",
        ["Hi", TOOL_CALL, CUT_CALL],
        False,
        ["i<tool_call>" + CUT_CALL + "Q"],
        [("text", "Hi<tool_call>" + CUT_CALL)],
        ("end_turn", None),
    ),
    (
        "completes-after-held-text",
        ["Hi", THINK, "rs", "X", "tail"],
        False,
        ["i<think>rsQ", "sX"],
        [("text", "Hi<think>r")],
        ("stop_sequence", "sX"),
    ),
    (
        "completes-after-a-release",
        ["Hi", THINK, "rs", "X", "tail"],
        False,
        ["i<think>rQ", "sX"],
        [("text", "Hi<think>r")],
        ("stop_sequence", "sX"),
    ),
]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize(
    "parts, thinking, stop, blocks, end",
    [c[1:] for c in ORDER],
    ids=[c[0] for c in ORDER],
)
def test_messages_puts_out_held_text_in_the_order_it_was_written(
    tok, stream, parts, thinking, stop, blocks, end
):
    events = engine_events(chat_ids(tok, parts))
    got = client_answer(tok, "messages", stream, events, stop, True, thinking)
    assert got == {"blocks": blocks, "end": end}
    if end[0] != "stop_sequence":
        unheld = client_answer(tok, "messages", stream, events, None, True, thinking)
        assert got == unheld


@pytest.fixture(scope="module")
def end_marker_eos(folder):
    """The family's tokenizer with the end marker among its stop ids, as a
    checkpoint's configuration may list it."""
    chosen = renderer.choose(folder)
    return tokenizer_utils.load(
        folder, dict(chosen.tokenizer_kwargs), eos_token_ids=[IM_END, THINK_END]
    )


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("surface", ["chat", "messages"])
@pytest.mark.parametrize("stop", [None, ["an!"]], ids=["no-stop", "held-stop"])
def test_a_stop_id_that_is_a_marker_ends_the_answer_unread(
    end_marker_eos, surface, stream, stop
):
    tok = end_marker_eos
    events = [TokenEvent(t, -0.1) for t in plain(tok, "plan")]
    events.append(TokenEvent(THINK_END, -0.1, "stop"))
    got = client_answer(tok, surface, stream, events, stop, True)
    end = "stop" if surface == "chat" else ("end_turn", None)
    assert got == expected_answer(tok, surface, "plan", "", end)


def client_text(tok, where: str, stop) -> str:
    """The text the client gets where it sees markers as text: the raw
    endpoint, chat without tools, chat that does not route the reasoning."""
    if where == "raw":
        prompt = [*plain(tok, "Question"), THINK]
        ids = [*plain(tok, "a b"), THINK_END, *plain(tok, "c "), TOOL_CALL]
        ids += [*plain(tok, "e"), TOOL_CALL_END, *plain(tok, " f")]
        body = {"prompt": prompt, **({"stop": stop} if stop else {})}
        req = completions.parse_completion_request(body, "m")
        prompt = completions.to_generation_request(tok, req).tokens
        responder = completions.CompletionResponder(tok, req, prompt)
        events = engine_events(ids)
        return responder.complete(iter(events), 0)["choices"][0]["text"]
    if where == "chat-without-tools":
        ids = [*plain(tok, "plan"), THINK_END, *plain(tok, "Hello "), TOOL_CALL]
        ids += plain(tok, "x y")
        got = client_answer(tok, "chat", False, engine_events(ids), stop, False)
        return got["content"]
    ids = [*plain(tok, "plan"), THINK_END, *plain(tok, "Yes please")]
    events = engine_events(ids)
    got = client_answer(tok, "chat", False, events, stop, True, reasoning_field="none")
    return got["content"]


@pytest.mark.parametrize(
    "where, stop",
    [
        ("raw", ["k>c"]),
        ("raw", ["call>e"]),
        ("raw", ["</think>c <tool"]),
        ("chat-without-tools", ["call>x"]),
        ("chat-unrouted", ["k>Yes"]),
    ],
)
def test_a_marker_a_stop_string_covers_in_part_is_cut_as_the_client_sees_it(
    tok, where, stop
):
    whole = client_text(tok, where, None)
    assert stop[0] in whole
    assert client_text(tok, where, stop) == whole[: whole.index(stop[0])]


# The first byte of a two-byte character: a token alone forms no character.
CUT = TOKENS.index("é".encode()[:1])
# A byte that starts no character: the budget does not wait after it.
INVALID = TOKENS.index("é".encode()[1:])
HELLO = ["plan", THINK_END, "Hello world"]


def chat_ids(tok, parts) -> list[int]:
    return [
        p
        for part in parts
        for p in (plain(tok, part) if isinstance(part, str) else [part])
    ]


# Ids, stop string, tools, reasoning field; the content and the tokens that
# logprobs.content lists: each token whose text shows, in part or whole.
LISTED = [
    ("token-partly-before", HELLO, ["lo"], True, "reasoning", "Hel", ["H", "e", "ll"]),
    (
        "text-and-stop-in-one-token",
        HELLO,
        ["w"],
        True,
        "reasoning",
        "Hello ",
        ["H", "e", "ll", "o", " w"],
    ),
    (
        "call-marker-as-text",
        ["plan", THINK_END, "Hello ", TOOL_CALL, "x y"],
        ["call>x"],
        False,
        "reasoning",
        "Hello <tool_",
        ["H", "e", "ll", "o", " ", "<tool_call>"],
    ),
    (
        "end-marker-as-text",
        ["plan", THINK_END, "Yes please"],
        ["k>Yes"],
        True,
        "none",
        "<think>plan</thin",
        ["p", "l", "a", "n", "</think>"],
    ),
    (
        "end-marker-cut-at-its-first-character",
        ["plan", THINK_END, "Yes please"],
        ["n</thQ", "</thi"],
        True,
        "none",
        "<think>plan",
        ["p", "l", "a", "n"],
    ),
]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize(
    "name, parts, stop, tools, field, content, listed",
    LISTED,
    ids=[c[0] for c in LISTED],
)
def test_logprobs_list_each_token_whose_text_shows_before_a_stop_string(
    tok, stream, name, parts, stop, tools, field, content, listed
):
    events = engine_events(chat_ids(tok, parts))
    got = client_answer(tok, "chat", stream, events, stop, tools, reasoning_field=field)
    assert (got["content"], got["listed"], got["end"]) == (content, listed, "stop")


# Ids and stop strings of a call the parser gives back as text; the content
# and the tokens logprobs.content lists.
REJECTED = [
    (
        "then-a-stop",
        ["plan", THINK_END, "Hi ", TOOL_CALL, "bad", TOOL_CALL_END, "okSTOP"],
        ["STOP"],
        "Hi <tool_call>bad</tool_call>ok",
        ["H", "i", " ", "<tool_call>", "b", "a", "d", "</tool_call>", "o", "k"],
    ),
    (
        "stop-inside-the-call",
        ["plan", THINK_END, "Hi ", TOOL_CALL, "badSTOP"],
        ["STOP"],
        "Hi <tool_call>bad",
        ["H", "i", " ", "<tool_call>", "b", "a", "d"],
    ),
    (
        "eos",
        ["plan", THINK_END, "Hi ", TOOL_CALL, "bad", TOOL_CALL_END],
        None,
        "Hi <tool_call>bad</tool_call>",
        ["H", "i", " ", "<tool_call>", "b", "a", "d", "</tool_call>"],
    ),
]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize(
    "name, parts, stop, content, listed", REJECTED, ids=[c[0] for c in REJECTED]
)
def test_logprobs_list_the_tokens_of_a_call_that_goes_back_as_text(
    tok, stream, name, parts, stop, content, listed
):
    events = engine_events(chat_ids(tok, parts))
    got = client_answer(tok, "chat", stream, events, stop, True)
    assert (got["content"], got["listed"], got["end"]) == (content, listed, "stop")


# Ids, thinking, end; the content and the tokens logprobs.content lists.
UNFORMED = [
    # A character the output ends in is no text.
    ("eos", ["plan", THINK_END, "Hi", CUT], True, "eos", "Hi", ["H", "i"]),
    ("length", ["plan", THINK_END, "Hi", CUT], True, "length", "Hi", ["H", "i"]),
    (
        "before-a-marker",
        ["Hi", CUT, THINK_END, "Yes"],
        False,
        "eos",
        "Hi�</think>Yes",
        ["H", "i", "�", "</think>", "Y", "es"],
    ),
]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize(
    "name, parts, thinking, end, content, listed",
    UNFORMED,
    ids=[c[0] for c in UNFORMED],
)
def test_bytes_that_form_no_character_are_listed_as_without_a_stop_string(
    tok, stream, name, parts, thinking, end, content, listed
):
    events = engine_events(chat_ids(tok, parts), end)
    got = client_answer(tok, "chat", stream, events, ["zz"], True, thinking)
    assert got == client_answer(tok, "chat", stream, events, None, True, thinking)
    assert (got["content"], got["listed"]) == (content, listed)


def completion(tok, events, stop, stream=False) -> tuple[str, list[str]]:
    """The completions endpoint's text and the tokens its logprobs list,
    after a raw prompt that opened the block."""
    body = {"prompt": [*plain(tok, "Question"), THINK], "logprobs": 0, "stream": stream}
    body.update({"stop": stop} if stop else {})
    req = completions.parse_completion_request(body, "m")
    prompt = completions.to_generation_request(tok, req).tokens
    responder = completions.CompletionResponder(tok, req, prompt)
    if stream:
        out = responder.stream(iter(events), 0)
        choices = [c["choices"][0] for c in out if c["choices"]]
    else:
        choices = responder.complete(iter(events), 0)["choices"]
    listed = [t for c in choices for t in c["logprobs"]["tokens"]]
    return "".join(c["text"] for c in choices), listed


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize(
    "stop, text, listed",
    [
        (["k>c"], "a b</thin", ["a", " ", "b", "</think>", "c"]),
        (["zz"], "a b</think>c", ["a", " ", "b", "</think>", "c", "<|im_end|>"]),
    ],
    ids=["completes", "never-completes"],
)
def test_the_completions_endpoint_lists_every_token_a_stop_string_held(
    tok, stream, stop, text, listed
):
    events = engine_events(chat_ids(tok, ["a b", THINK_END, "c"]))
    assert completion(tok, events, stop, stream) == (text, listed)


def forced_close_events(tok, stop) -> list[TokenEvent]:
    """The reasoning budget closes the block after a byte that forms no
    character; a call marker is text inside the block."""
    ids = chat_ids(tok, ["plan", TOOL_CALL, "ab", INVALID, THINK_END, "Yes"])
    events = engine_events(ids)
    events[ids.index(THINK_END)] = TokenEvent(THINK_END, -0.1, forced=True)
    return events


@pytest.mark.parametrize(
    "stop", [["<tool_call>abQ"], ["</think>Q"]], ids=["call-marker", "end-marker"]
)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("field", ["reasoning", "none"], ids=["split", "unsplit"])
def test_a_forced_close_after_an_invalid_byte_is_the_same_under_a_held_stop_string(
    tok, field, stream, stop
):
    events = forced_close_events(tok, stop)
    got = client_answer(tok, "chat", stream, events, stop, True, reasoning_field=field)
    assert got == client_answer(
        tok, "chat", stream, events, None, True, reasoning_field=field
    )
    if field == "none":
        assert got["content"] == "<think>plan<tool_call>ab�</think>Yes"
    else:
        assert (got["reasoning"], got["content"]) == ("plan<tool_call>ab�", "Yes")


@pytest.mark.parametrize(
    "stop", [["<tool_call>abQ"], ["</think>Q"]], ids=["call-marker", "end-marker"]
)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_a_forced_close_on_the_completions_endpoint_is_the_same_under_a_held_stop_string(
    tok, stream, stop
):
    events = forced_close_events(tok, stop)
    got = completion(tok, events, stop, stream)
    assert got == completion(tok, events, None, stream)
    assert got[0] == "plan<tool_call>ab�</think>Yes"


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("field", ["reasoning", "none"], ids=["split", "unsplit"])
def test_a_stop_string_matches_an_invalid_byte_and_the_forced_close(tok, field, stream):
    # Each byte that forms no character is a U+FFFD the client sees and a
    # stop string matches, also right before the forced close.
    ids = chat_ids(tok, ["plan", INVALID, "b", INVALID, THINK_END, "Yes"])
    stop = ["�bQ", "b�</think>"]
    events = engine_events(ids)
    events[ids.index(THINK_END)] = TokenEvent(THINK_END, -0.1, forced=True)
    got = client_answer(tok, "chat", stream, events, stop, True, reasoning_field=field)
    if field == "none":
        assert (got["content"], got["end"]) == ("<think>plan�", "stop")
    else:
        assert (got["reasoning"], got["content"]) == ("plan�b�", "Yes")


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("field", ["reasoning", "none"], ids=["split", "unsplit"])
def test_a_stop_at_the_forced_close_keeps_the_invalid_byte(tok, field, stream):
    ids = chat_ids(tok, ["plan", INVALID, THINK_END, "Yes"])
    stop = ["</think>", "zzQ"]
    events = engine_events(ids)
    events[ids.index(THINK_END)] = TokenEvent(THINK_END, -0.1, forced=True)
    got = client_answer(tok, "chat", stream, events, stop, True, reasoning_field=field)
    if field == "none":
        assert (got["content"], got["end"]) == ("<think>plan�", "stop")
    else:
        assert (got["reasoning"], got["content"]) == ("plan�", "Yes")


# The client's stop, what it leaves of the reasoning, the answer and the end.
WAITED = [
    (None, "plan\u00e9", "Yes", "stop"),
    (["\u00e9"], "plan", "", "stop"),
    (["n\u00e9"], "pla", "", "stop"),
    (["\u00e9</think>"], "plan", "", "stop"),
    (["</think>"], "plan\u00e9", "", "stop"),
    (["\u00e9</think>YQ"], "plan\u00e9", "Yes", "stop"),
]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("field", ["reasoning", "none"], ids=["split", "unsplit"])
@pytest.mark.parametrize("stop, reasoning, answer, end", WAITED)
def test_a_stop_string_matches_the_character_the_forced_close_waited_for(
    tok, stop, reasoning, answer, end, field, stream
):
    """The budget runs out behind the character's first byte."""
    prompt = [*plain(tok, "Question"), THINK]
    block = plain(tok, "plan")
    limits = limits_for(tok, prompt, len(block) + 1)
    # At the close the model would write on; IM_END stands for any token.
    wishes = [*block, CUT, INVALID, IM_END, *plain(tok, "Yes")]
    tracker = ThinkingBudget(limits)
    vocab = max(CONTROL.values()) + 1
    ids = Steps(tracker, wishes, vocab, prompt[-1:]).run(len(wishes))
    assert ids == [*block, CUT, INVALID, THINK_END, *plain(tok, "Yes")]
    assert tracker.reasoning_tokens == len(block) + 2
    events = engine_events(ids)
    at = ids.index(THINK_END)
    if at < len(events):
        events[at] = replace(events[at], forced=True)
    got = client_answer(tok, "chat", stream, events, stop, True, reasoning_field=field)
    assert got["end"] == end
    if field == "reasoning":  # no text of the answer
        reasoning, answer = "plan\u00e9", "Yes"
    if field == "none":
        close = "</think>" if answer else ""
        assert got["content"] == "<think>" + reasoning + close + answer
    else:
        assert (got["reasoning"], got["content"]) == (reasoning, answer)


class _MarkerWrittenOtherwise:
    """A detokenizer whose text for the end marker's control token does
    not end in the marker."""

    def __init__(self, inner):
        self._inner = inner
        self._token = None

    def add_token(self, token):
        self._token = token
        self._inner.add_token(token)

    def finalize(self):
        self._inner.finalize()

    @property
    def held(self):
        return self._inner.held

    @property
    def last_segment(self):
        text = self._inner.last_segment
        return text + " " if self._token == THINK_END else text


class _WithMarkerWrittenOtherwise:
    """The family's tokenizer with that detokenizer."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, name):
        return getattr(self._tok, name)

    @property
    def detokenizer(self):
        return _MarkerWrittenOtherwise(self._tok.detokenizer)


def test_a_marker_token_that_does_not_end_in_its_marker_fails_the_answer(tok):
    prompt = reference_ids(tok, USER, enable_thinking=True)
    assembler = TextAssembler(
        _WithMarkerWrittenOtherwise(tok), prompt_tokens=prompt, tools=TOOLS
    )
    events = [TokenEvent(t, -0.1) for t in [*plain(tok, "plan"), THINK_END]]
    # Read as text it would leave the block open: the answer fails instead.
    with pytest.raises(RuntimeError, match="does not end in '</think>'"):
        for event in events:
            assembler.feed(event)


VALUE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "g",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "flag": {"type": "boolean"},
                    "s": {"type": "string"},
                },
            },
        },
    }
]


def g_call(**values) -> str:
    """The markup between the two call tokens of a call to `g`."""
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in values.items())
    return f"\n<function=g>\n{params}</function>\n"


def test_a_value_is_typed_as_the_family_s_serving_parser_types_it():
    markup = g_call(n="9007199254740993", flag="unknown", s="null")
    assert tool_parser.parse_tool_call(markup, VALUE_TOOLS)["arguments"] == {
        "n": 9007199254740993,
        "flag": "unknown",
        "s": "null",
    }


def test_a_value_the_schema_refuses_makes_a_call_but_of_a_strict_tool(tok):
    markup = g_call(n="9007199254740993", s="null")
    ids = [THINK, THINK_END, TOOL_CALL, *plain(tok, markup), TOOL_CALL_END, IM_END]
    got = answer(tok, ids, tools=VALUE_TOOLS)
    assert got["tool_calls"] == [
        {"name": "g", "arguments": {"n": 9007199254740993, "s": "null"}}
    ]
    markup = g_call(flag="unknown")
    ids = [THINK, THINK_END, TOOL_CALL, *plain(tok, markup), TOOL_CALL_END, IM_END]
    got = answer(tok, ids, tools=VALUE_TOOLS)
    assert got["tool_calls"] == [{"name": "g", "arguments": {"flag": "unknown"}}]
    closed = g_tool("wrapped", {"properties": {}, "additionalProperties": False})
    closed[0].pop("strict")
    markup_of_more = g_call(timeout="soon")
    more = [THINK, THINK_END, TOOL_CALL, *plain(tok, markup_of_more), TOOL_CALL_END]
    got = answer(tok, [*more, IM_END], tools=closed)
    assert got["tool_calls"] == [{"name": "g", "arguments": {"timeout": "soon"}}]
    strict = [{**tool, "strict": True} for tool in VALUE_TOOLS]
    got = answer(tok, ids, tools=strict)
    assert got["tool_calls"] == []
    assert got["content"] == "<tool_call>" + markup + "</tool_call>"


@pytest.mark.parametrize(
    "raw, schema, value",
    [
        # The format writes a None value as null, a nullable string's too.
        ("null", {"type": ["string", "null"]}, None),
        ("null", {"type": ["integer", "null"]}, None),
        ("null", {"anyOf": [{"type": "integer"}, {"type": "null"}]}, None),
        ("null", {"oneOf": [{"type": "integer"}, {"const": None}]}, None),
        ("null", {"anyOf": [{"type": "string"}, {"const": None}]}, None),
        (" null\n", {"type": ["integer", "null"]}, None),
        # JSON's null is the lower-case word alone, in JSON's white space.
        ("NULL", {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "NULL"),
        ("\fnull", {"type": ["integer", "null"]}, "\fnull"),
        ("null\u00a0", {"type": ["integer", "null"]}, "null\u00a0"),
        ("true", {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "true"),
        ("true", {"oneOf": [{"type": "integer"}]}, "true"),
        ("false", {"enum": [1, 2]}, "false"),
        ("null", {"oneOf": [{"type": "string"}, {"type": "null"}]}, None),
        ("null", {"enum": ["a", None]}, None),
        ("null", {"type": "string"}, "null"),
        ("null", {"anyOf": [{"type": "string"}]}, "null"),
        ("null", {"type": "null"}, None),
        ("3", {"anyOf": [{"type": "null"}, {"type": "string"}]}, "3"),
        ("3.0", {"type": "integer"}, 3),
        ("3.5", {"type": "integer"}, "3.5"),
        ("2", {"type": "number"}, 2),
        ("true", {"type": "number"}, "true"),
        ("True", {"type": "boolean"}, "True"),
        ('{"a": 1}', {"properties": {}}, {"a": 1}),
        ("[1]", {"type": "object"}, "[1]"),
        ("[1]", {"items": {}}, [1]),
        ("b", {"enum": ["a", "b"]}, "b"),
        ("2", {"enum": [1, 2]}, 2),
        ("1", {"enum": [True, False]}, "1"),
        ('"x"', None, "x"),
        ("x", None, "x"),
        ("007", {"type": "str"}, "007"),
        ("NaN", {"type": "number"}, "NaN"),
        ("[1e999]", {"type": "array"}, "[1e999]"),
        ("Infinity", None, "Infinity"),
        # What the reference does not know is read as for the other formats.
        ("1.10", {"const": "1.10"}, "1.10"),
        ("1.10", {"anyOf": [{"const": "1.10"}, {"const": "2"}]}, "1.10"),
        ("1.10", {"type": "text"}, "1.10"),
        ("2", {"const": 2}, 2),
        ("1.10", {"allOf": [{"type": "string"}, {"description": "d"}]}, "1.10"),
        ("1", {"enum": ["all", 1, 2]}, 1),
        ("all", {"enum": ["all", 1, 2]}, "all"),
        # Beside a text its place in the union does not count.
        ("[1]", {"anyOf": [{"type": "string"}, {"type": "array"}]}, [1]),
        ('{"a": 1}', {"type": ["string", "object"]}, {"a": 1}),
        ("[1]", {"type": ["object", "array", "string"]}, [1]),
        ("[1]", {"type": ["string", "object"]}, "[1]"),
        ("['a']", {"type": ["array", "string"]}, "['a']"),
        ("5", {"anyOf": [{"type": "integer"}, {"type": "string"}]}, "5"),
        ("true", {"type": ["boolean", "string"]}, "true"),
        ("5", {"anyOf": [{"const": "auto"}, {"type": "integer"}]}, 5),
    ],
)
def test_the_schema_forms_a_value_is_typed_by(raw, schema, value):
    decoded = decode_value(raw, schema)
    assert decoded == value and type(decoded) is type(value)


@pytest.mark.parametrize(
    "schema, raw, value",
    [
        ({"enum": ["1", "2"], "type": "string"}, "1", "1"),
        ({"type": "integer"}, "12", 12),
        ({"type": "object"}, '{"a": 1}', {"a": 1}),
        # Every type of a union counts, not the first one alone.
        ({"anyOf": [{"type": "object"}, {"type": "array"}]}, "[1]", [1]),
        # One that says nothing: any JSON value, as without the reference.
        ({}, '{"a": 1}', {"a": 1}),
        ({}, "1.10", 1.1),
        (True, "[1]", [1]),
    ],
)
def test_a_value_is_typed_by_the_schema_it_refers_to(schema, raw, value):
    """The reference parser of Qwen4 knows no `$ref`."""
    reference = {"$ref": "#/$defs/S"}
    properties = {"x": reference, "o": {"anyOf": [reference, {"type": "null"}]}}
    parameters = {"properties": properties, "$defs": {"S": schema}}
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "strict": True, "parameters": parameters},
        }
    ]
    markup = "".join(f"<parameter={k}>\n{raw}\n</parameter>\n" for k in "xo")
    read = tool_parser.parse_tool_call(
        f"<function=f>\n{markup}</function>", with_resolved_references(tools)
    )
    assert read["arguments"] == {"x": value, "o": value}


def test_a_text_beside_a_reference_that_says_nothing_stays():
    schema = {"anyOf": [{"$ref": "#/$defs/S"}, {"type": "string"}]}
    assert decode_value("1.10", schema) == "1.10"


# Pydantic's form of an optional parameter: the types in `anyOf`, no `type`.
OPTIONAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "h",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "s": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "t": {"type": "string"},
                },
            },
        },
    }
]


@pytest.mark.parametrize("surface", ["chat", "messages"])
def test_null_for_a_parameter_that_admits_null_reaches_the_client_as_null(tok, surface):
    markup = "\n<function=h>\n" + "".join(
        f"<parameter={k}>\nnull\n</parameter>\n" for k in "nst"
    )
    ids = [*plain(tok, "plan"), THINK_END, TOOL_CALL]
    ids += [*plain(tok, markup + "</function>\n"), TOOL_CALL_END, IM_END]
    events = [TokenEvent(t, -0.1) for t in ids[:-1]] + [
        TokenEvent(IM_END, -0.1, "stop")
    ]
    function = OPTIONAL_TOOLS[0]["function"]
    if surface == "chat":
        body = {"messages": USER, "tools": OPTIONAL_TOOLS}
        req = chat.parse_chat_request(body, "m")
        prompt = chat.to_generation_request(tok, req).tokens
        message = chat.ChatResponder(tok, req, prompt).complete(iter(events), 0)
        (call,) = message["choices"][0]["message"]["tool_calls"]
        arguments = json.loads(call["function"]["arguments"])
    else:
        tools = [{"name": "h", "input_schema": function["parameters"]}]
        body = {"messages": USER, "max_tokens": 64, "tools": tools}
        req = messages.parse_messages_request(body, "m")
        prompt = messages.to_generation_request(tok, req).tokens
        final = messages.MessagesResponder(tok, req, prompt).complete(iter(events), 0)
        (call,) = [b for b in final["content"] if b["type"] == "tool_use"]
        arguments = call["input"]
    assert arguments == {"n": None, "s": None, "t": "null"}


def g_tool(shape: str, parameters) -> list[dict]:
    """A tool `g`: in the `function` wrapper, flat beside `type`, or wrapped
    with its schema as `input_schema`; the chat parser admits all three."""
    if shape == "flat":
        return [
            {"type": "function", "strict": True, "name": "g", "parameters": parameters}
        ]
    if shape == "input_schema":
        return [
            {
                "type": "function",
                "strict": True,
                "function": {"name": "g", "input_schema": parameters},
            }
        ]
    return [
        {
            "type": "function",
            "strict": True,
            "function": {"name": "g", "parameters": parameters},
        }
    ]


def chat_reply(tok, tools, markup: str) -> tuple:
    """The calls (arguments, repair actions), the content and the finish
    reason of a chat answer that is the one call written as `markup`."""
    req = chat.parse_chat_request({"messages": USER, "tools": tools}, "m")
    prompt = chat.to_generation_request(tok, req).tokens
    ids = [*plain(tok, "plan"), THINK_END, TOOL_CALL, *plain(tok, markup)]
    events = [TokenEvent(t, -0.1) for t in [*ids, TOOL_CALL_END]]
    events.append(TokenEvent(IM_END, -0.1, "stop"))
    reply = chat.ChatResponder(tok, req, prompt).complete(iter(events), 0)
    message = reply["choices"][0]["message"]
    calls = [
        (json.loads(c["function"]["arguments"]), c.get("repair_actions"))
        for c in message.get("tool_calls") or []
    ]
    return calls, message["content"], reply["choices"][0]["finish_reason"]


STRING_PARAMETER = {"type": "object", "properties": {"s": {"type": "string"}}}


@pytest.mark.parametrize("shape", ["flat", "wrapped", "input_schema"])
@pytest.mark.parametrize("value", ['{"a": 1}', '"quoted"', " 12", "1e3"])
def test_a_string_value_keeps_its_text_in_each_shape_of_its_tool(tok, shape, value):
    tools = g_tool(shape, STRING_PARAMETER)
    calls, _, finish = chat_reply(tok, tools, g_call(s=value))
    assert (calls, finish) == ([({"s": value}, None)], "tool_calls")


@pytest.mark.parametrize("shape", ["flat", "wrapped", "input_schema"])
def test_a_closed_schema_refuses_an_unknown_parameter_in_each_shape(tok, shape):
    tools = g_tool(shape, {**STRING_PARAMETER, "additionalProperties": False})
    markup = g_call(s="x", t="y")
    content = "<tool_call>" + markup + "</tool_call>"
    assert chat_reply(tok, tools, markup) == ([], content, "stop")
    # The parser reads the schema as the ladder does, so it refuses first.
    with pytest.raises(ValueError, match="'t' is not in the schema"):
        tool_parser.parse_tool_call(markup, tools)


def test_a_tool_whose_parameters_are_no_object_is_called_without_a_schema(tok):
    tools = g_tool("wrapped", '{"type": "object"}')
    markup = g_call(s="12")
    assert tool_parser.parse_tool_call(markup, tools)["arguments"] == {"s": 12}
    calls, _, finish = chat_reply(tok, tools, markup)
    assert (calls, finish) == ([({"s": 12}, None)], "tool_calls")


@pytest.mark.parametrize(
    "schema, raw",
    [
        ({"type": "number"}, "1e999"),
        ({"type": "integer"}, "-1e999"),
        ({"type": "array"}, "[1, 1e999]"),
        ({"type": "object"}, '{"a": {"b": [1e999]}}'),
        ({"type": "number"}, "NaN"),
    ],
    ids=["number", "integer", "array", "nested-object", "nan"],
)
def test_a_call_with_a_value_json_cannot_carry_goes_back_as_text(tok, schema, raw):
    tools = [{"type": "function", "function": {"name": "g", "strict": True}}]
    tools[0]["function"]["parameters"] = {"type": "object", "properties": {"v": schema}}
    markup = g_call(v=raw)
    ids = [THINK, THINK_END, TOOL_CALL, *plain(tok, markup), TOOL_CALL_END, IM_END]
    # JSON has no NaN or infinity: such arguments are no JSON a client reads.
    assert answer(tok, ids, tools=tools) == {
        "reasoning_content": "",
        "content": "<tool_call>" + markup + "</tool_call>",
        "tool_calls": [],
    }


@pytest.mark.parametrize(
    "schema, raw",
    [
        # As in the family's reference parser, a raw line break or tab in a
        # JSON string is no JSON.
        ({"type": "object"}, '{"a": "l1\nl2"}'),
        ({"type": "object"}, '{"a": "l1\tl2"}'),
        # A scalar for an array stays its text, and the ladder puts no text in a list.
        ({"type": "array"}, "1"),
        ({"type": "array"}, "1.5"),
        ({"type": "array"}, "true"),
    ],
    ids=["line-break", "tab", "array-integer", "array-number", "array-boolean"],
)
def test_a_value_its_type_does_not_read_goes_back_as_text(tok, schema, raw):
    tools = g_tool("wrapped", {"type": "object", "properties": {"v": schema}})
    markup = g_call(v=raw)
    ids = [THINK, THINK_END, TOOL_CALL, *plain(tok, markup), TOOL_CALL_END, IM_END]
    assert answer(tok, ids, tools=tools) == {
        "reasoning_content": "",
        "content": "<tool_call>" + markup + "</tool_call>",
        "tool_calls": [],
    }


def test_an_integer_of_more_digits_than_python_converts_goes_back_as_text(tok):
    tools = [{"type": "function", "function": {"name": "g", "strict": True}}]
    schema = {"type": "object", "properties": {"v": {"type": "integer"}}}
    tools[0]["function"]["parameters"] = schema
    markup = g_call(v="1" * (sys.get_int_max_str_digits() + 1))
    ids = [THINK, THINK_END, TOOL_CALL, *plain(tok, markup), TOOL_CALL_END, IM_END]
    assert answer(tok, ids, tools=tools) == {
        "reasoning_content": "",
        "content": "<tool_call>" + markup + "</tool_call>",
        "tool_calls": [],
    }


@pytest.mark.parametrize(
    "schema",
    [{"type": "integer"}, {"type": "array"}, {"type": "null"}, {}],
    ids=["integer", "array", "null", "no-type"],
)
def test_a_value_nested_deeper_than_python_reads_stays_its_text(schema):
    tools = [{"type": "function", "function": {"name": "g", "strict": True}}]
    tools[0]["function"]["parameters"] = {"type": "object", "properties": {"v": schema}}
    markup = g_call(v=DEEP)
    ladder = ToolCallParser(
        tool_parser.parse_tool_call,
        tools,
        streaming=False,
        start="<tool_call>",
        end="</tool_call>",
        dialect="qwen4",
    )
    calls, rest = ladder([(markup, True)])
    if schema:
        assert (calls, rest == ["<tool_call>" + markup + "</tool_call>"]) == ([], True)
    else:
        # No type: the text's JSON value, the text when it is none.
        arguments = [json.loads(c["function"]["arguments"]) for c in calls]
        assert (len(rest), arguments == [{"v": DEEP}]) == (0, True)


def test_request_defaults_come_from_the_checkpoint_s_generation_config(folder):
    defaults = RequestDefaults.resolve(folder)
    described = defaults.describe()
    for key, value in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 20)):
        assert described[key] == {"value": value, "source": "generation_config.json"}


@pytest.fixture(scope="module")
def server(folder, tok):
    model, _ = utils.load_model(folder)
    engine = Engine(model).start()
    served = Served(engine, tok, "tiny-qwen4", chat_template_source=renderer.QWEN4)
    httpd = BeamServer(served, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    engine.stop()


def test_health_reports_the_native_renderer(server):
    status, _, raw = call(server, "GET", "/health")
    health = json.loads(raw)
    assert status == 200 and health["alive"]
    assert health["template"] == {
        "source": "qwen4",
        "roles": {
            "developer": "native",
            "system_at_start": "one by one",
            "system_inside": {
                "after_user": "in place",
                "after_tool": "in place",
                "after_assistant": "in place",
            },
            "system_measured": {
                "names": 2,
                "names_tried": 2,
                "combinations": 4,
                "combinations_tried": 4,
            },
        },
        "text_before_a_call": {
            "with_reasoning": "in the message of the call",
            "without_reasoning": "in the message of the call",
        },
        "earlier_reasoning": "in the prompt, for the turns the template writes it for",
        "edits": None,
        "control_tokens": {"way": "the renderer keeps them apart itself", "why": None},
        "detokenizer": "BytePieceStreamingDetokenizer",
        "vocabulary": "tiktoken.model",
    }
    assert health["api"]["chat_template"] == "qwen4"
    assert health["api"]["reasoning_keys_read"] == ["reasoning_content"]
    assert health["capabilities"]["chat"] and health["capabilities"]["tools"]
    assert health["capabilities"]["thinking"]
    assert health["reasoning"]["effort"]["levels"] == ["low", "high", "xhigh"]
    assert health["reasoning"]["family"] == "think"
    assert health["reasoning"]["switch"] == "template"
    assert health["reasoning"]["default"] == {
        "value": "on",
        "source": "chat template",
    }
    assert health["reasoning"]["close_tokens"] == [THINK_END]
    assert health["tools"]["parser"] == "qwen4"
    assert health["tools"]["values_on_lines"] is True
    assert health["kv"]["quantizable_layers"] == 0


def test_chat_completions_count_the_format_s_prompt(server, tok):
    body = {"messages": USER, "max_tokens": 6, "temperature": 0}
    status, _, raw = call(server, "POST", "/v1/chat/completions", body)
    out = json.loads(raw)
    assert status == 200, out
    assert out["usage"]["prompt_tokens"] == len(reference_ids(tok, USER))
    off = {**body, "chat_template_kwargs": {"reasoning_effort": "off"}}
    status, _, raw = call(server, "POST", "/v1/chat/completions", off)
    assert status == 200
    assert json.loads(raw)["usage"]["prompt_tokens"] == len(
        reference_ids(tok, USER, enable_thinking=False)
    )
    status, _, raw = call(
        server, "POST", "/v1/chat/completions", {**body, "stream": True}
    )
    assert status == 200 and sse_payloads(raw)[-1] == "[DONE]"
    conflict = {**body, "enable_thinking": False, "reasoning_effort": "low"}
    status, _, raw = call(server, "POST", "/v1/chat/completions", conflict)
    assert status == 400
    assert json.loads(raw)["error"]["param"] == "reasoning_effort"


def test_completions_read_a_control_token_s_text_in_a_raw_prompt(server, tok):
    prompt = "<|im_start|>user\nabcd<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(prompt)
    assert ids.count(CONTROL["<|im_start|>"]) == 2 and ids.count(IM_END) == 1
    body = {"prompt": prompt, "max_tokens": 4, "temperature": 0, "echo": True}
    status, _, raw = call(server, "POST", "/v1/completions", body)
    out = json.loads(raw)
    assert status == 200, out
    assert out["usage"]["prompt_tokens"] == len(ids)
    assert out["choices"][0]["text"].startswith(prompt)


def test_responses_and_messages_render_through_the_same_format(server, tok):
    body = {"input": USER[0]["content"], "max_output_tokens": 6, "temperature": 0}
    status, _, raw = call(server, "POST", "/v1/responses", body)
    out = json.loads(raw)
    assert status == 200, out
    assert out["usage"]["input_tokens"] == len(reference_ids(tok, USER))
    body = {"messages": USER, "max_tokens": 6, "temperature": 0}
    status, _, raw = call(server, "POST", "/v1/messages", body)
    out = json.loads(raw)
    assert status == 200, out
    # This surface counts what a cache served apart from the rest.
    usage = out["usage"]
    assert usage["input_tokens"] + usage["cache_read_input_tokens"] == len(
        reference_ids(tok, USER)
    )


def test_an_image_part_without_a_frontend_is_refused_with_the_extra(server):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    body = {"messages": [{"role": "user", "content": [image]}], "max_tokens": 4}
    status, _, raw = call(server, "POST", "/v1/chat/completions", body)
    assert status == 400
    assert "'vision' extra" in json.loads(raw)["error"]["message"]
    source = {"type": "base64", "media_type": "image/png", "data": "AA=="}
    block = {"type": "image", "source": source}
    body = {"messages": [{"role": "user", "content": [block]}], "max_tokens": 4}
    status, _, raw = call(server, "POST", "/v1/messages", body)
    assert status == 400 and "'vision' extra" in raw.decode()
    _, _, raw = call(server, "GET", "/health")
    assert json.loads(raw)["vision"] is None


def test_health_reads_the_format_and_its_vocabulary_from_the_tokenizer(server, tok):
    # Constructed without a template source: the loaded tokenizer is the evidence.
    served = Served(server.served.engine, tok, "tiny-qwen4")
    health = served.health()
    assert health["template"]["source"] == "qwen4"
    assert health["template"]["vocabulary"] == "tiktoken.model"
    assert health["api"]["chat_template"] == "qwen4"


def test_the_format_declares_its_effort_word_and_reasoning_keys(folder, monkeypatch):
    import inspect

    def no_source(obj):
        raise OSError("no source")

    # The format's capabilities hold without its source files.
    monkeypatch.setattr(inspect, "getsource", no_source)
    fresh = serving.load_wrapper(folder)
    assert effort_capability(fresh).describe()["levels"] == ["low", "high", "xhigh"]
    assert renderer_reasoning_keys(fresh) == ("reasoning_content",)


def test_the_format_s_conflict_error_is_no_rejected_word():
    conflict = ValueError(
        "conflict thinking settings: enable_thinking=True reasoning_effort='off' "
    )
    assert not is_effort_rejection(conflict)
    word = ValueError(
        "unsupported reasoning_effort value: 'medium', expected one of "
        "('xhigh', 'high', 'low', 'off')"
    )
    assert is_effort_rejection(word)


def serve_arguments(model, *extra):
    # The start binds its port once before the load: a free one.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return ["serve", "--model", str(model), "--port", str(port), *extra]


@pytest.mark.parametrize(
    "flags, said",
    [
        ((), "thinking: on (chat template) unless a request says otherwise"),
        (
            ("--max-reasoning-tokens", "0"),
            "thinking: off (flag) unless a request says otherwise",
        ),
    ],
    ids=["template", "flag"],
)
def test_the_start_says_what_a_silent_request_gets(
    folder, monkeypatch, caplog, flags, said
):
    monkeypatch.setattr("mlx_beam.server.serve", lambda *a: None)
    with caplog.at_level("INFO"):
        assert cli.main(serve_arguments(folder, *flags)) == 0
    lines = [r.getMessage() for r in caplog.records]
    assert [line for line in lines if line.startswith("thinking:")] == [said]


def test_a_template_flag_stops_the_start_before_anything_loads(
    folder, monkeypatch, caplog
):
    loaded = []
    monkeypatch.setattr(utils, "load_model", lambda *a, **k: loaded.append(1))
    with caplog.at_level("ERROR"):
        assert (
            cli.main(serve_arguments(folder, "--chat-template", "{{ messages }}")) == 3
        )
    assert not loaded
    assert "--chat-template cannot replace the prompt format" in caplog.text


def test_the_template_flag_is_refused_before_a_wrong_template_argument(
    folder, monkeypatch, caplog
):
    loaded = []
    monkeypatch.setattr(utils, "load_model", lambda *a, **k: loaded.append(1))
    wrong = json.dumps({"reasoning_effort": "bogus"})
    flags = ("--chat-template", "{{ messages }}", "--chat-template-args", wrong)
    with caplog.at_level("ERROR"):
        assert cli.main(serve_arguments(folder, *flags)) == 3
    assert not loaded
    assert "--chat-template cannot replace the prompt format" in caplog.text
    assert "--chat-template-args: " not in caplog.text


def test_a_wrong_template_argument_is_refused_before_kernels_that_do_not_cover_the_model(
    folder, caplog, monkeypatch
):
    monkeypatch.setattr(exact, "kernels_gap", lambda args: "a gap this test makes")
    wrong = json.dumps({"reasoning_effort": "bogus"})
    kernels = ("--exact-verify", "on", "--lookup")
    with caplog.at_level("ERROR"):
        assert cli.main(serve_arguments(folder, *kernels)) == 3
        uncovered = caplog.text
        caplog.clear()
        flags = (*kernels, "--chat-template-args", wrong)
        assert cli.main(serve_arguments(folder, *flags)) == 3
    assert "--exact-verify on" in uncovered
    assert "--chat-template-args: " in caplog.text
    assert "--exact-verify" not in caplog.text


@pytest.mark.parametrize(
    "flag, value",
    [
        ("--chat-template", "{{ messages }}"),
        ("--chat-template-args", json.dumps({"reasoning_effort": "bogus"})),
    ],
)
def test_a_refused_flag_is_said_before_the_weights_of_a_repo_are_fetched(
    flag, value, tmp_path, monkeypatch, caplog
):
    fetched = []

    def fake(repo, *, allow_patterns, **kwargs):
        fetched.append((repo, list(allow_patterns)))
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
        return str(tmp_path)

    monkeypatch.setattr(utils, "snapshot_download", fake)
    with caplog.at_level("ERROR"):
        assert cli.main(serve_arguments("org/model", flag, value)) == 3
    assert fetched == [("org/model", ["config.json"])]
    assert flag in caplog.text


def test_the_weights_come_from_the_commit_whose_config_was_checked(
    tmp_path, monkeypatch, caplog
):
    """A branch that moves after the check of config.json cannot give the
    load the weights of another commit."""
    hub = local.Hub(tmp_path / "hub")
    for commit in (local.FIRST, local.SECOND):
        hub.put("config.json", {"model_type": "qwen4_moe"}, commit)
    hub.moves_to = local.SECOND

    def stop(model_path, template):
        raise ValueError(f"the load stops at {model_path.name}")

    monkeypatch.setattr(renderer, "choose", stop)
    with local.serving(hub, monkeypatch, tmp_path / "cache"):
        assert cli.main(serve_arguments("org/model")) == 3
    assert hub.head == local.SECOND
    assert f"the load stops at {local.FIRST}" in caplog.text


@pytest.mark.parametrize(
    "args, said",
    [
        ({"enable_thinking": False, "reasoning_effort": "low"}, "contradict"),
        ({"enable_thinking": True, "reasoning_effort": "off"}, "contradict"),
        ({"reasoning_effort": "bogus"}, "unknown reasoning_effort 'bogus'"),
        ({"reasoning_effort": 3}, "reasoning_effort must be a word"),
        (
            {"enable_thinking": True, "reasoning_effort": "bogus"},
            "unknown reasoning_effort 'bogus'",
        ),
        ({"enable_thinking": "maybe"}, "enable_thinking must be true or false"),
        ({"enable_thinkng": False}, "reads no 'enable_thinkng'"),
    ],
    ids=[
        "off-and-level",
        "on-and-off",
        "unknown-word",
        "word-of-another-type",
        "unknown-word-beside-a-switch",
        "switch-that-says-neither",
        "unknown-name",
    ],
)
def test_server_arguments_the_format_cannot_take_stop_the_start(
    folder, monkeypatch, caplog, args, said
):
    import mlx_beam.server as server_module

    loaded, served = [], []
    load = utils.load_model
    monkeypatch.setattr(
        utils, "load_model", lambda *a, **k: loaded.append(1) or load(*a, **k)
    )
    monkeypatch.setattr(server_module, "serve", lambda s, host, port: served.append(s))
    arguments = serve_arguments(folder, "--chat-template-args", json.dumps(args))
    with caplog.at_level("ERROR"):
        assert cli.main(arguments) == 3
    assert not loaded and not served
    assert "--chat-template-args: " in caplog.text and said in caplog.text


def test_a_start_with_remote_code_allowed_runs_none_of_it(folder, monkeypatch, caplog):
    import mlx_beam.server as server_module

    def refuse(*args, **kwargs):
        raise AssertionError("AutoTokenizer.from_pretrained was called")

    monkeypatch.setattr(tokenizer_utils.AutoTokenizer, "from_pretrained", refuse)
    served = []
    monkeypatch.setattr(server_module, "serve", lambda s, host, port: served.append(s))
    before = set(sys.modules)
    with caplog.at_level("INFO"):
        assert cli.main(serve_arguments(folder, "--trust-remote-code")) == 0
    # Remote code would be imported under a package of transformers' own.
    assert not [n for n in set(sys.modules) - before if "tokenization_qwen4" in n]
    assert "--trust-remote-code has no effect on this checkpoint" in caplog.text
    # The log names the format that renders, and no other.
    assert "the Qwen4 format is built in" in caplog.text
    assert "mistral-common" not in caplog.text
    health = served[0].health()
    assert health["template"]["source"] == "qwen4"
    assert health["template"]["detokenizer"] == "BytePieceStreamingDetokenizer"
    assert health["capabilities"]["tools"] and health["capabilities"]["thinking"]
    # The folder has no tower: no frontend, and with the vision package the
    # reason is that, after nothing of the checkpoint's code was imported.
    assert health["capabilities"]["vision"] is False
    if importlib.util.find_spec("mlx_beam_vision") is None:
        assert "is not installed" in health["vision"]["refused"]
    else:
        assert "no vision tower" in health["vision"]["refused"]
    described = health["api"]["defaults"]
    assert described["temperature"] == {
        "value": 1.0,
        "source": "generation_config.json",
    }
